import base64
import logging
import os
import re
import sys
import json
import uuid
import threading
import time
from collections import deque
from datetime import datetime, timedelta
from typing import Any

import psutil
from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
try:
    import docker
except ImportError:
    docker = None

current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from web.log import BotLogStore
from src.runtime_env import load_project_dotenv
from src.backup import env_ctl

dotenv_path = load_project_dotenv(__file__, parents=1)

template_dir = current_dir
static_dir = os.path.join(template_dir, "root")
login_page_path = os.path.join(static_dir, "html", "login.html")
main_page_path = os.path.join(static_dir, "html", "main.html")

web_app = FastAPI()
web_app.mount("/static", StaticFiles(directory=static_dir), name="static")


@web_app.middleware("http")
async def no_cache_static(request: Request, call_next):
    """静态文件一律不缓存，避免前端改动因浏览器缓存而看不到。"""
    response = await call_next(request)
    if request.url.path.startswith("/static"):
        response.headers["Cache-Control"] = "no-store"
    return response

logger = logging.getLogger("webui")
logger.setLevel(logging.INFO)
logger.propagate = False

multiline_token = os.getenv("WEBUI_ADMIN_TOKEN")
TOKEN_ARRAY = []
if multiline_token:
    TOKEN_ARRAY = [line.strip() for line in multiline_token.splitlines() if line.strip()]
else:
    logger.error("TOKEN Error: TOKEN未设置")

BOT_CONTAINER_NAME = os.getenv("BOT_CONTAINER_NAME", "Odysseia_Guidance")
WEB_CONTAINER_NAME = os.getenv("WEB_CONTAINER_NAME", "config_web")
WEBUI_REMEMBER_ME_MAX_AGE = int(
    os.getenv("WEBUI_REMEMBER_ME_MAX_AGE", str(60 * 60 * 24 * 30))
)
bot_log_dir = os.getenv("WEBUI_BOT_LOG_DIR", "logs/webui")
if not os.path.isabs(bot_log_dir):
    bot_log_dir = os.path.join(project_root, bot_log_dir)

BOT_LOG_MAX_BYTES = int(os.getenv("WEBUI_BOT_LOG_MAX_BYTES", str(1024 * 1024)))
BOT_LOG_BACKUP_COUNT = int(os.getenv("WEBUI_BOT_LOG_BACKUP_COUNT", "20"))
last_heartbeat_time = datetime.utcnow()
heartbeat_tolerance_seconds = 5.0
SYSTEM_STATS_HISTORY = deque(maxlen=1440)
WEBUI_LOG_TAIL_LINES = int(os.getenv("WEBUI_SERVER_LOG_TAIL_LINES", "1000"))
WEBUI_LOG_RESPONSE_LIMIT = int(os.getenv("WEBUI_SERVER_LOG_RESPONSE_LIMIT", "200"))
WEBUI_LOG_BUFFER = deque(maxlen=WEBUI_LOG_TAIL_LINES)
WEBUI_LOG_LAST_ID = 0
KNOWN_LOG_LEVELS = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
PERSISTED_LOG_LEVELS = {"INFO", "WARNING", "ERROR", "CRITICAL"}
BOT_LOG_PATTERN = re.compile(
    r"^\[(?P<timestamp>[^\]]+)\] "
    r"\[(?P<level>[A-Z]+)\] "
    r"\[(?P<logger>[^\]]+)\] "
    r"(?P<message>[\s\S]*)$"
)
WEBUI_LOG_PATTERN = re.compile(
    r"^(?P<timestamp>\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}(?:,\d{3})?) - "
    r"(?P<logger>.+?) - "
    r"(?P<level>[A-Z]+) - "
    r"(?P<message>[\s\S]*)$"
)
BOT_LOG_STORE = BotLogStore(
    log_dir=bot_log_dir,
    max_bytes=BOT_LOG_MAX_BYTES,
    backup_count=BOT_LOG_BACKUP_COUNT,
)


def normalize_log_level(value: Any) -> str:
    level = str(value or "UNKNOWN").upper()
    return level if level in KNOWN_LOG_LEVELS else "UNKNOWN"


def should_persist_log_level(level: str) -> bool:
    return level in PERSISTED_LOG_LEVELS


def stringify_log_value(value: Any, default: str = "") -> str:
    if value is None:
        return default
    return str(value)


def build_raw_log_line(
    timestamp: str,
    level: str,
    logger_name: str,
    message: str,
) -> str:
    if timestamp and logger_name:
        return f"[{timestamp}] [{level}] [{logger_name}] {message}"
    return message


def build_structured_log_entry(
    timestamp: str,
    level: str,
    logger_name: str,
    message: str,
    raw: str,
) -> dict[str, Any]:
    return {
        "timestamp": timestamp,
        "level": normalize_log_level(level),
        "logger": logger_name or "unknown",
        "message": message,
        "raw": raw or build_raw_log_line(timestamp, level, logger_name, message),
    }


def parse_raw_log_entry(raw: str, pattern: re.Pattern[str]) -> dict[str, Any]:
    match = pattern.match(raw)
    if not match:
        return build_structured_log_entry("", "UNKNOWN", "unknown", raw, raw)

    timestamp = stringify_log_value(match.group("timestamp"))
    level = normalize_log_level(match.group("level"))
    logger_name = stringify_log_value(match.group("logger"), "unknown")
    message = stringify_log_value(match.group("message"))
    return build_structured_log_entry(timestamp, level, logger_name, message, raw)


def normalize_bot_log_entry(log_entry: Any) -> dict[str, Any]:
    if isinstance(log_entry, dict):
        timestamp = stringify_log_value(log_entry.get("timestamp"))
        level = normalize_log_level(log_entry.get("level"))
        logger_name = stringify_log_value(
            log_entry.get("logger") or log_entry.get("name"),
            "unknown",
        )
        message = stringify_log_value(
            log_entry.get("message"),
            stringify_log_value(log_entry.get("raw")),
        )
        raw = stringify_log_value(
            log_entry.get("raw"),
            build_raw_log_line(timestamp, level, logger_name, message),
        )
        return build_structured_log_entry(timestamp, level, logger_name, message, raw)

    return parse_raw_log_entry(stringify_log_value(log_entry), BOT_LOG_PATTERN)


def normalize_webui_log_entry(log_entry: Any) -> dict[str, Any]:
    if isinstance(log_entry, dict):
        timestamp = stringify_log_value(log_entry.get("timestamp"))
        level = normalize_log_level(log_entry.get("level"))
        logger_name = stringify_log_value(
            log_entry.get("logger") or log_entry.get("name"),
            "unknown",
        )
        message = stringify_log_value(
            log_entry.get("message"),
            stringify_log_value(log_entry.get("raw")),
        )
        raw = stringify_log_value(
            log_entry.get("raw"),
            build_raw_log_line(timestamp, level, logger_name, message),
        )
        return build_structured_log_entry(timestamp, level, logger_name, message, raw)

    return parse_raw_log_entry(stringify_log_value(log_entry), WEBUI_LOG_PATTERN)


def build_structured_entry_from_record(
    record: logging.LogRecord,
    raw_message: str,
) -> dict[str, Any]:
    message = record.getMessage()
    exc_text = getattr(record, "exc_text", None)
    if exc_text:
        message = f"{message}\n{exc_text}"
    elif record.exc_info:
        formatter = logging.Formatter()
        message = f"{message}\n{formatter.formatException(record.exc_info)}"

    if record.stack_info:
        formatter = logging.Formatter()
        message = f"{message}\n{formatter.formatStack(record.stack_info)}"

    timestamp = datetime.fromtimestamp(record.created).isoformat(timespec="milliseconds")
    return build_structured_log_entry(
        timestamp,
        record.levelname,
        record.name,
        message,
        raw_message,
    )


def append_bot_log_entry(log_entry: Any):
    structured_entry = normalize_bot_log_entry(log_entry)
    if not should_persist_log_level(structured_entry["level"]):
        return None
    return BOT_LOG_STORE.append_entry(structured_entry)


def append_webui_log_entry(log_entry: Any):
    global WEBUI_LOG_LAST_ID
    structured_entry = normalize_webui_log_entry(log_entry)
    if not should_persist_log_level(structured_entry["level"]):
        return None
    WEBUI_LOG_LAST_ID += 1
    structured_entry["id"] = WEBUI_LOG_LAST_ID
    WEBUI_LOG_BUFFER.append(structured_entry)


def build_log_payload(
    buffer: deque,
    tail_lines: int,
    response_limit: int,
    after_id: int | None = None,
):
    records = list(buffer)
    last_id = records[-1]["id"] if records else 0
    oldest_id = records[0]["id"] if records else 0
    reset_required = False

    if after_id and records:
        if after_id < oldest_id:
            selected_records = records[-response_limit:]
            reset_required = True
        else:
            selected_records = [record for record in records if record["id"] > after_id]
    else:
        selected_records = records[-response_limit:]

    serialized_entries = [
        {
            "id": record["id"],
            "timestamp": record.get("timestamp", ""),
            "level": record.get("level", "UNKNOWN"),
            "logger": record.get("logger", "unknown"),
            "message": record.get("message", ""),
        }
        for record in selected_records
    ]

    return {
        "logs": "",
        "entries": serialized_entries,
        "last_id": last_id,
        "reset_required": reset_required,
        "tail_lines": tail_lines,
    }


def file_response_no_cache(path: str):
    return FileResponse(path, headers={"Cache-Control": "no-store"})


class DequeLogHandler(logging.Handler):
    def __init__(self, target_buffer: deque[str]):
        super().__init__()
        self.target_buffer = target_buffer

    def emit(self, record):
        try:
            message = self.format(record)
            if self.target_buffer is WEBUI_LOG_BUFFER:
                append_webui_log_entry(build_structured_entry_from_record(record, message))
            else:
                self.target_buffer.append(message)
        except Exception:
            self.handleError(record)


stream_handler = DequeLogHandler(WEBUI_LOG_BUFFER)
stream_handler.setLevel(logging.INFO)
stream_handler.setFormatter(
    logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")
)
if not logger.handlers:
    logger.addHandler(stream_handler)


def is_logged_in(request: Request) -> bool:
    token = request.cookies.get("webui_token", "")
    return token in TOKEN_ARRAY

def unauthorized_response(api: bool):
    if api:
        return JSONResponse(
            {"status": "error", "message": "Authentication required"},
            status_code=401,
        )
    return RedirectResponse(url="/", status_code=302)


def collect_system_stats():
    while True:
        try:
            cpu = psutil.cpu_percent(interval=1)
            mem = psutil.virtual_memory()
            disk = psutil.disk_usage("/").percent
            net_io = psutil.net_io_counters()

            SYSTEM_STATS_HISTORY.append(
                {
                    "timestamp": datetime.utcnow(),
                    "cpu_usage": cpu,
                    "ram_usage_percent": mem.percent,
                    "ram_usage_mb": mem.used / (1024**2),
                    "disk_usage_percent": disk,
                    "net_sent": net_io.bytes_sent,
                    "net_recv": net_io.bytes_recv,
                }
            )
        except Exception as exc:
            logger.error(f"Error collecting system stats: {exc}")
        time.sleep(60)


@web_app.post("/api/log")
async def receive_log(request: Request):
    global last_heartbeat_time
    last_heartbeat_time = datetime.utcnow()

    data = await request.json()
    if data:
        log_entries = data.get("entries")
        if log_entries is None:
            log_entries = data.get("logs")
    else:
        log_entries = None

    if log_entries:
        try:
            for log_entry in log_entries:
                append_bot_log_entry(log_entry)
        except Exception as exc:
            logger.error(f"Failed to write logs: {exc}")
            return PlainTextResponse("Error writing logs", status_code=500)

    return PlainTextResponse("OK")


@web_app.get("/")
def config_page(request: Request):
    if is_logged_in(request):
        return RedirectResponse(url="/main", status_code=302)
    return file_response_no_cache(login_page_path)


@web_app.post("/login")
async def login(request: Request):
    data = await request.json()
    token = data.get("token")
    remember_token = bool(data.get("rememberToken"))
    if token in TOKEN_ARRAY:
        response = JSONResponse({"message": "登录成功"})
        cookie_kwargs = {
            "key": "webui_token",
            "value": token,
            "httponly": True,
            "samesite": "lax",
            "path": "/",
        }
        if remember_token:
            cookie_kwargs["max_age"] = WEBUI_REMEMBER_ME_MAX_AGE
        response.set_cookie(**cookie_kwargs)
        return response
    return JSONResponse({"message": "无效的用户名或密码"}, status_code=401)


@web_app.get("/main")
def main_page(request: Request):
    if not is_logged_in(request):
        return unauthorized_response(api=False)
    return file_response_no_cache(main_page_path)


@web_app.get("/logout")
def logout(request: Request):
    response = RedirectResponse(url="/?logged_out=1", status_code=302)
    response.delete_cookie("webui_token", path="/")
    return response


@web_app.get("/api/status")
def get_status():
    global last_heartbeat_time
    time_diff = (datetime.utcnow() - last_heartbeat_time).total_seconds()
    status = "RUNNING" if time_diff < heartbeat_tolerance_seconds else "DOWN"
    return JSONResponse({"status": status})


@web_app.post("/api/bot/restart")
def restart_bot(request: Request):
    if not is_logged_in(request):
        return unauthorized_response(api=True)
    try:
        if docker is None:
            raise RuntimeError("Python package 'docker' is not installed.")
        client = docker.from_env()
        bot_container = client.containers.get(BOT_CONTAINER_NAME)
        bot_container.restart()
        return JSONResponse(
            {
                "status": "success",
                "message": f"Container '{BOT_CONTAINER_NAME}' is restarting.",
            }
        )
    except Exception as exc:
        return JSONResponse(
            {"status": "error", "message": str(exc)},
            status_code=500,
        )


@web_app.post("/api/bot/shutdown")
def shutdown_bot(request: Request):
    if not is_logged_in(request):
        return unauthorized_response(api=True)
    try:
        if docker is None:
            raise RuntimeError("Python package 'docker' is not installed.")
        client = docker.from_env()
        bot_container = client.containers.get(BOT_CONTAINER_NAME)
        bot_container.stop()
        return JSONResponse(
            {
                "status": "success",
                "message": f"Container '{BOT_CONTAINER_NAME}' is stopping.",
            }
        )
    except Exception as exc:
        return JSONResponse(
            {"status": "error", "message": str(exc)},
            status_code=500,
        )


@web_app.post("/api/web/restart")
def restart_web(request: Request):
    if not is_logged_in(request):
        return unauthorized_response(api=True)
    try:
        if docker is None:
            raise RuntimeError("Python package 'docker' is not installed.")
        client = docker.from_env()
        web_container = client.containers.get(WEB_CONTAINER_NAME)
        web_container.restart()
        return JSONResponse(
            {
                "status": "success",
                "message": f"Container '{WEB_CONTAINER_NAME}' is restarting.",
            }
        )
    except Exception as exc:
        return JSONResponse(
            {"status": "error", "message": str(exc)},
            status_code=500,
        )


# --- 数据备份 API ----------------------------------------------------------

BACKUP_BOT_CONTAINER = os.getenv("BOT_CONTAINER_NAME", "Odysseia_Guidance")
BACKUP_JOBS: dict[str, dict] = {}
BACKUP_JOBS_LOCK = threading.Lock()


def _docker_exec(container_name: str, cmd, env=None, timeout=3600):
    """在指定容器内执行命令，返回 (exit_code, stdout+stderr bytes)。"""
    if docker is None:
        raise RuntimeError("Python package 'docker' is not installed.")
    client = docker.from_env()
    container = client.containers.get(container_name)
    result = container.exec_run(
        cmd,
        environment=env,
        stdout=True,
        stderr=True,
        stream=False,
    )
    return result.exit_code, result.output


def _decode_output(output: Any) -> str:
    if output is None:
        return ""
    if isinstance(output, bytes):
        return output.decode("utf-8", errors="replace")
    return str(output)


def _last_json_line(output: str) -> dict:
    for line in reversed(output.splitlines()):
        line = line.strip()
        if line.startswith("{"):
            try:
                return json.loads(line)
            except json.JSONDecodeError:
                continue
    return {"status": "error", "message": output[-500:] or "无输出"}


def _run_backup_job(job_id: str):
    record = BACKUP_JOBS[job_id]
    record["status"] = "running"
    record["started"] = datetime.utcnow().isoformat()
    try:
        exit_code, output = _docker_exec(
            BACKUP_BOT_CONTAINER,
            ["python3", "-u", "-m", "src.backup.backup_ctl", "run"],
            timeout=3600,
        )
        record["log"] = _decode_output(output)[-12000:]
        record["exit_code"] = exit_code
        record["status"] = "success" if exit_code == 0 else "error"
    except Exception as exc:
        record["status"] = "error"
        record["log"] = str(exc)
    finally:
        record["finished"] = datetime.utcnow().isoformat()


@web_app.get("/api/backup/status")
def get_backup_status(request: Request):
    if not is_logged_in(request):
        return unauthorized_response(api=True)
    try:
        exit_code, output = _docker_exec(
            BACKUP_BOT_CONTAINER,
            ["python3", "-m", "src.backup.backup_ctl", "status"],
            timeout=60,
        )
        payload = _last_json_line(_decode_output(output))
        if exit_code != 0 and "config" not in payload:
            payload["warning"] = "backup_ctl status 返回非零退出码"
    except Exception as exc:
        logger.error(f"Error in get_backup_status: {exc}")
        return JSONResponse({"status": "error", "message": str(exc)}, status_code=500)

    with BACKUP_JOBS_LOCK:
        jobs = []
        for idx, rec in enumerate(list(BACKUP_JOBS.values())[-10:]):
            job_view = {
                "job_id": rec["job_id"],
                "status": rec["status"],
                "running": rec["running"],
                "started": rec["started"],
                "finished": rec["finished"],
            }
            if idx == 0:
                job_view["log"] = rec.get("log", "")
            jobs.append(job_view)
    payload["jobs"] = jobs
    return JSONResponse(payload)


@web_app.post("/api/backup/run")
def run_backup(request: Request):
    if not is_logged_in(request):
        return unauthorized_response(api=True)
    job_id = uuid.uuid4().hex
    record = {
        "job_id": job_id,
        "status": "queued",
        "running": True,
        "log": "",
        "started": "",
        "finished": "",
        "exit_code": None,
    }
    with BACKUP_JOBS_LOCK:
        BACKUP_JOBS[job_id] = record
    threading.Thread(target=_run_backup_job, args=(job_id,), daemon=True).start()
    return JSONResponse({"job_id": job_id, "status": "queued"})


@web_app.post("/api/backup/config")
async def save_backup_config(request: Request):
    if not is_logged_in(request):
        return unauthorized_response(api=True)
    try:
        body = await request.json()
    except Exception:
        return JSONResponse(
            {"status": "error", "message": "请求体必须是 JSON"},
            status_code=400,
        )
    env_json = {str(k): v for k, v in body.items() if v is not None}
    try:
        exit_code, output = _docker_exec(
            BACKUP_BOT_CONTAINER,
            ["python3", "-m", "src.backup.backup_ctl", "save_config"],
            env={"BACKUP_ENV_JSON": json.dumps(env_json)},
            timeout=60,
        )
    except Exception as exc:
        logger.error(f"Error in save_backup_config: {exc}")
        return JSONResponse({"status": "error", "message": str(exc)}, status_code=500)
    payload = _last_json_line(_decode_output(output))
    if exit_code != 0:
        payload["status"] = "error"
    return JSONResponse(payload)


# --- .env 配置管理 API -----------------------------------------------------

def _run_env_ctl(action: str, args: list[str] | None = None, payload: dict | None = None) -> dict:
    """在 Docker 模式下经 bot_app 执行 .env 读写/备份（config_web 挂载为 :ro）；本地直接调用。"""
    args = args or []
    if os.getenv("RUNNING_IN_DOCKER", "").lower() == "true":
        env = None
        if payload is not None:
            encoded = base64.b64encode(
                json.dumps(payload, ensure_ascii=False).encode("utf-8")
            ).decode("ascii")
            env = {"ENV_PAYLOAD_B64": encoded}
        exit_code, output = _docker_exec(
            BACKUP_BOT_CONTAINER,
            ["python3", "-m", "src.backup.env_ctl", action, *args],
            env=env,
            timeout=60,
        )
        result = _last_json_line(_decode_output(output))
        if exit_code != 0 and result.get("status") == "ok":
            result["status"] = "error"
        return result

    try:
        if action == "read":
            return env_ctl.read_env_state()
        if action == "save":
            return env_ctl.save_env_content(
                (payload or {}).get("content", ""),
                auto_backup=bool((payload or {}).get("auto_backup", True)),
            )
        if action == "backup":
            return env_ctl.backup_env_manual()
        if action == "read_backup":
            return env_ctl.read_env_backup(args[0])
        if action == "restore":
            return env_ctl.restore_env_backup(args[0])
        if action == "delete_backup":
            return env_ctl.delete_env_backup(args[0])
        return {"status": "error", "message": f"未知操作: {action}"}
    except Exception as exc:
        return {"status": "error", "message": str(exc)}


@web_app.get("/api/env")
def get_env_file(request: Request):
    if not is_logged_in(request):
        return unauthorized_response(api=True)
    try:
        result = _run_env_ctl("read")
        status_code = 200 if result.get("status") == "ok" else 500
        return JSONResponse(result, status_code=status_code)
    except Exception as exc:
        logger.error(f"Error in get_env_file: {exc}")
        return JSONResponse({"status": "error", "message": str(exc)}, status_code=500)


@web_app.post("/api/env")
async def save_env_file(request: Request):
    if not is_logged_in(request):
        return unauthorized_response(api=True)
    try:
        body = await request.json()
    except Exception:
        return JSONResponse(
            {"status": "error", "message": "请求体必须是 JSON"},
            status_code=400,
        )
    content = body.get("content")
    if not isinstance(content, str):
        return JSONResponse(
            {"status": "error", "message": "缺少有效的 content 字段"},
            status_code=400,
        )
    auto_backup = bool(body.get("auto_backup", True))
    try:
        result = _run_env_ctl("save", payload={"content": content, "auto_backup": auto_backup})
        status_code = 200 if result.get("status") == "ok" else 500
        return JSONResponse(result, status_code=status_code)
    except Exception as exc:
        logger.error(f"Error in save_env_file: {exc}")
        return JSONResponse({"status": "error", "message": str(exc)}, status_code=500)


@web_app.post("/api/env/backup")
def create_env_backup_api(request: Request):
    if not is_logged_in(request):
        return unauthorized_response(api=True)
    try:
        result = _run_env_ctl("backup")
        status_code = 200 if result.get("status") == "ok" else 500
        return JSONResponse(result, status_code=status_code)
    except Exception as exc:
        logger.error(f"Error in create_env_backup_api: {exc}")
        return JSONResponse({"status": "error", "message": str(exc)}, status_code=500)


@web_app.get("/api/env/download")
def download_env_file(request: Request, backup: str | None = None):
    if not is_logged_in(request):
        return unauthorized_response(api=True)
    try:
        if backup:
            result = _run_env_ctl("read_backup", [backup])
            if result.get("status") != "ok":
                return JSONResponse(result, status_code=400)
            filename = result.get("name", ".env.backup")
        else:
            result = _run_env_ctl("read")
            if result.get("status") != "ok":
                return JSONResponse(result, status_code=500)
            filename = f".env.backup.{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        return PlainTextResponse(
            content=result.get("content", ""),
            media_type="text/plain; charset=utf-8",
            headers={
                "Content-Disposition": f'attachment; filename="{filename}"',
                "Cache-Control": "no-store",
            },
        )
    except Exception as exc:
        logger.error(f"Error in download_env_file: {exc}")
        return JSONResponse({"status": "error", "message": str(exc)}, status_code=500)


@web_app.post("/api/env/restore")
async def restore_env_file(request: Request):
    if not is_logged_in(request):
        return unauthorized_response(api=True)
    try:
        body = await request.json()
    except Exception:
        return JSONResponse(
            {"status": "error", "message": "请求体必须是 JSON"},
            status_code=400,
        )
    name = str(body.get("name") or "").strip()
    if not name:
        return JSONResponse(
            {"status": "error", "message": "缺少备份文件名"},
            status_code=400,
        )
    try:
        result = _run_env_ctl("restore", [name])
        status_code = 200 if result.get("status") == "ok" else 400
        return JSONResponse(result, status_code=status_code)
    except Exception as exc:
        logger.error(f"Error in restore_env_file: {exc}")
        return JSONResponse({"status": "error", "message": str(exc)}, status_code=500)


@web_app.delete("/api/env/backup/{name}")
def delete_env_backup_api(request: Request, name: str):
    if not is_logged_in(request):
        return unauthorized_response(api=True)
    try:
        result = _run_env_ctl("delete_backup", [name])
        status_code = 200 if result.get("status") == "ok" else 400
        return JSONResponse(result, status_code=status_code)
    except Exception as exc:
        logger.error(f"Error in delete_env_backup_api: {exc}")
        return JSONResponse({"status": "error", "message": str(exc)}, status_code=500)


@web_app.get("/api/logs")
def get_logs(
    request: Request,
    date: str | None = None,
    after_id: int | None = None,
    before_file: str | None = None,
):
    if not is_logged_in(request):
        return unauthorized_response(api=True)
    current_date = datetime.utcnow().strftime("%Y-%m-%d")

    try:
        if before_file and after_id is not None:
            return JSONResponse(
                {"status": "error", "message": "before_file 和 after_id 不能同时使用"},
                status_code=400,
            )

        if before_file:
            payload = BOT_LOG_STORE.get_history_payload(before_file)
        else:
            payload = BOT_LOG_STORE.get_latest_payload(after_id)
        payload["date"] = current_date
        return JSONResponse(payload)
    except FileNotFoundError:
        return JSONResponse(
            {"status": "error", "message": "请求的历史日志文件不存在"},
            status_code=404,
        )
    except ValueError as exc:
        return JSONResponse(
            {"status": "error", "message": str(exc)},
            status_code=400,
        )
    except Exception as exc:
        logger.error(f"Error in get_logs: {exc}")
        return JSONResponse(
            {"status": "error", "message": "Internal server error"},
            status_code=500,
        )


@web_app.get("/api/webui-logs")
def get_webui_logs(request: Request, after_id: int | None = None):
    if not is_logged_in(request):
        return unauthorized_response(api=True)
    try:
        return JSONResponse(
            build_log_payload(
                WEBUI_LOG_BUFFER,
                WEBUI_LOG_TAIL_LINES,
                WEBUI_LOG_RESPONSE_LIMIT,
                after_id,
            )
        )
    except Exception as exc:
        logger.error(f"Error fetching webui logs from stream: {exc}")
        return JSONResponse(
            {"status": "error", "message": str(exc)},
            status_code=500,
        )


@web_app.get("/api/system-info")
def system_info(request: Request):
    if not is_logged_in(request):
        return unauthorized_response(api=True)
    try:
        cpu_usage_current = psutil.cpu_percent(interval=0.1)
        mem_current = psutil.virtual_memory()
        ram_usage_current_percent = mem_current.percent
        ram_usage_current_mb = mem_current.used / (1024**2)
        ram_total_mb = mem_current.total / (1024**2)
        disk_usage_details = psutil.disk_usage("/")
        net_io_current = psutil.net_io_counters()

        now = datetime.utcnow()
        past_24_hours = now - timedelta(hours=24)
        relevant_stats = [
            stat
            for stat in list(SYSTEM_STATS_HISTORY)
            if stat["timestamp"] > past_24_hours
        ]

        if relevant_stats:
            cpu_values = [stat["cpu_usage"] for stat in relevant_stats]
            ram_percent_values = [stat["ram_usage_percent"] for stat in relevant_stats]
            ram_mb_values = [stat["ram_usage_mb"] for stat in relevant_stats]
            cpu_avg_24h = sum(cpu_values) / len(cpu_values)
            cpu_peak_24h = max(cpu_values)
            ram_avg_24h_percent = sum(ram_percent_values) / len(ram_percent_values)
            ram_peak_24h_percent = max(ram_percent_values)
            ram_avg_24h_mb = sum(ram_mb_values) / len(ram_mb_values)
            ram_peak_24h_mb = max(ram_mb_values)
        else:
            cpu_avg_24h = cpu_peak_24h = 0
            ram_avg_24h_percent = ram_peak_24h_percent = 0
            ram_avg_24h_mb = ram_peak_24h_mb = 0

        return JSONResponse(
            {
                "current": {
                    "cpu_usage": cpu_usage_current,
                    "ram_usage_percent": ram_usage_current_percent,
                    "ram_usage_mb": ram_usage_current_mb,
                    "ram_total_mb": ram_total_mb,
                    "disk_usage": {
                        "total": f"{(disk_usage_details.total / (1024**3)):.2f} GB",
                        "used": f"{(disk_usage_details.used / (1024**3)):.2f} GB",
                        "free": f"{(disk_usage_details.free / (1024**3)):.2f} GB",
                        "percent": disk_usage_details.percent,
                    },
                    "net_io": {
                        "bytes_sent": net_io_current.bytes_sent,
                        "bytes_recv": net_io_current.bytes_recv,
                    },
                },
                "stats_24h": {
                    "cpu_avg": cpu_avg_24h,
                    "cpu_peak": cpu_peak_24h,
                    "ram_avg_percent": ram_avg_24h_percent,
                    "ram_peak_percent": ram_peak_24h_percent,
                    "ram_avg_mb": ram_avg_24h_mb,
                    "ram_peak_mb": ram_peak_24h_mb,
                    "sample_count": len(relevant_stats),
                },
            }
        )
    except Exception as exc:
        logger.error(f"Error in system_info: {exc}")
        return JSONResponse(
            {"status": "error", "message": "Internal server error"},
            status_code=500,
        )


logger.info("Initializing and starting background threads.")
stats_thread = threading.Thread(target=collect_system_stats, daemon=True)
stats_thread.start()
