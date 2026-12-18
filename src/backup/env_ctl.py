# -*- coding: utf-8 -*-
"""`.env` 文件读取、保存与备份控制器（供 WebUI 直接调用或通过 docker exec 在 bot_app 容器内调用）。

用法（在项目根目录执行）：
    python -m src.backup.env_ctl read
    python -m src.backup.env_ctl save
    python -m src.backup.env_ctl backup
    python -m src.backup.env_ctl read_backup <name>
    python -m src.backup.env_ctl restore <name>
    python -m src.backup.env_ctl delete_backup <name>
"""

import base64
import json
import os
import re
import shutil
import sys
from datetime import datetime

from src.runtime_env import resolve_project_root

PROJECT_ROOT = resolve_project_root(__file__, parents=2)
ENV_BACKUP_SUBDIR = "env_backups"
MAX_ENV_BACKUPS = 30
_BACKUP_NAME_RE = re.compile(r"^\.env\.(manual|auto)\.\d{8}_\d{6}(?:_\d+)?$")


def get_env_path() -> str:
    return os.path.join(PROJECT_ROOT, ".env")


def get_env_backup_dir() -> str:
    """优先使用容器挂载目录 /backup-output/env_backups，否则使用 src/backup/env_backups。"""
    mount = os.getenv("BACKUP_OUTPUT_MOUNT_PATH", "/backup-output")
    if os.path.isdir(mount):
        base = mount
    else:
        output = os.getenv("BACKUP_OUTPUT_DIR", "").strip()
        if output:
            base = output if os.path.isabs(output) else os.path.join(PROJECT_ROOT, output)
        else:
            base = os.path.join(PROJECT_ROOT, "src", "backup")
    return os.path.join(base, ENV_BACKUP_SUBDIR)


def _validate_backup_name(name: str) -> str:
    clean = os.path.basename(str(name or "").strip())
    if not clean or clean != name or not _BACKUP_NAME_RE.fullmatch(clean):
        raise ValueError("无效的备份文件名")
    return clean


def list_env_backups() -> list[dict]:
    backup_dir = get_env_backup_dir()
    if not os.path.isdir(backup_dir):
        return []

    items = []
    for name in os.listdir(backup_dir):
        if not _BACKUP_NAME_RE.fullmatch(name):
            continue
        path = os.path.join(backup_dir, name)
        if not os.path.isfile(path):
            continue
        try:
            stat = os.stat(path)
            kind = "manual" if ".manual." in name else "auto"
            items.append(
                {
                    "name": name,
                    "kind": kind,
                    "size": stat.st_size,
                    "mtime": stat.st_mtime,
                }
            )
        except OSError:
            continue

    items.sort(key=lambda item: (item["mtime"], item["name"]), reverse=True)
    return items


def _prune_old_backups(backup_dir: str, keep: int = MAX_ENV_BACKUPS) -> None:
    backups = list_env_backups()
    for item in backups[keep:]:
        try:
            os.remove(os.path.join(backup_dir, item["name"]))
        except OSError:
            pass


def create_env_backup(kind: str = "manual") -> str | None:
    env_path = get_env_path()
    if not os.path.isfile(env_path):
        return None

    kind = "manual" if kind == "manual" else "auto"
    backup_dir = get_env_backup_dir()
    os.makedirs(backup_dir, exist_ok=True)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    name = f".env.{kind}.{ts}"
    dst = os.path.join(backup_dir, name)
    idx = 1
    while os.path.exists(dst):
        name = f".env.{kind}.{ts}_{idx}"
        dst = os.path.join(backup_dir, name)
        idx += 1

    shutil.copy2(env_path, dst)
    _prune_old_backups(backup_dir)
    return name


def read_env_state() -> dict:
    env_path = get_env_path()
    if os.path.isfile(env_path):
        with open(env_path, "r", encoding="utf-8", errors="replace") as fh:
            content = fh.read()
        stat = os.stat(env_path)
        size = stat.st_size
        mtime = stat.st_mtime
        exists = True
    else:
        content = ""
        size = 0
        mtime = 0
        exists = False

    return {
        "status": "ok",
        "exists": exists,
        "path": env_path,
        "content": content,
        "size": size,
        "mtime": mtime,
        "backups": list_env_backups(),
    }


def save_env_content(content: str, auto_backup: bool = True) -> dict:
    if not isinstance(content, str):
        raise ValueError("content 必须是字符串")

    env_path = get_env_path()
    backup_name = None
    if auto_backup and os.path.isfile(env_path):
        backup_name = create_env_backup(kind="auto")

    # 统一使用 LF 换行，原位写入以保留 Docker 单文件 bind mount 的 inode
    normalized = content.replace("\r\n", "\n")
    os.makedirs(os.path.dirname(env_path), exist_ok=True)
    with open(env_path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(normalized)

    state = read_env_state()
    state["backup_name"] = backup_name
    state["message"] = (
        f".env 已保存（已自动备份旧版本: {backup_name}）"
        if backup_name
        else ".env 已保存"
    )
    return state


def backup_env_manual() -> dict:
    backup_name = create_env_backup(kind="manual")
    if not backup_name:
        return {"status": "error", "message": "未找到 .env 文件，无法创建备份"}
    return {
        "status": "ok",
        "backup_name": backup_name,
        "message": f"已创建备份: {backup_name}",
        "backups": list_env_backups(),
    }


def read_env_backup(name: str) -> dict:
    clean = _validate_backup_name(name)
    path = os.path.join(get_env_backup_dir(), clean)
    if not os.path.isfile(path):
        raise FileNotFoundError(f"备份文件不存在: {clean}")
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        content = fh.read()
    return {
        "status": "ok",
        "name": clean,
        "content": content,
    }


def restore_env_backup(name: str) -> dict:
    backup_data = read_env_backup(name)
    result = save_env_content(backup_data["content"], auto_backup=True)
    result["restored_from"] = backup_data["name"]
    result["message"] = f"已从 {backup_data['name']} 恢复 .env"
    return result


def delete_env_backup(name: str) -> dict:
    clean = _validate_backup_name(name)
    path = os.path.join(get_env_backup_dir(), clean)
    if not os.path.isfile(path):
        raise FileNotFoundError(f"备份文件不存在: {clean}")
    os.remove(path)
    return {
        "status": "ok",
        "deleted": clean,
        "message": f"已删除备份: {clean}",
        "backups": list_env_backups(),
    }


def _decode_b64_payload() -> dict:
    raw = os.getenv("ENV_PAYLOAD_B64", "")
    if not raw:
        raise ValueError("缺少 ENV_PAYLOAD_B64 环境变量")
    decoded = base64.b64decode(raw.encode("ascii")).decode("utf-8")
    return json.loads(decoded)


def main():
    if len(sys.argv) < 2:
        print(json.dumps({"status": "error", "message": "用法: read | save | backup | read_backup <name> | restore <name> | delete_backup <name>"}, ensure_ascii=False))
        sys.exit(2)

    cmd = sys.argv[1]
    try:
        if cmd == "read":
            res = read_env_state()
        elif cmd == "save":
            payload = _decode_b64_payload()
            res = save_env_content(
                payload.get("content", ""),
                auto_backup=bool(payload.get("auto_backup", True)),
            )
        elif cmd == "backup":
            res = backup_env_manual()
        elif cmd == "read_backup":
            if len(sys.argv) < 3:
                raise ValueError("缺少备份文件名")
            res = read_env_backup(sys.argv[2])
        elif cmd == "restore":
            if len(sys.argv) < 3:
                raise ValueError("缺少备份文件名")
            res = restore_env_backup(sys.argv[2])
        elif cmd == "delete_backup":
            if len(sys.argv) < 3:
                raise ValueError("缺少备份文件名")
            res = delete_env_backup(sys.argv[2])
        else:
            res = {"status": "error", "message": f"未知命令: {cmd}"}
    except Exception as exc:
        res = {"status": "error", "message": str(exc)}

    print(json.dumps(res, ensure_ascii=False))
    sys.exit(0 if res.get("status") == "ok" else 1)


if __name__ == "__main__":
    main()
