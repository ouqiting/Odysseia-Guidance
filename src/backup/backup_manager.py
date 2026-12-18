# -*- coding: utf-8 -*-

import os
import shutil
import logging
from datetime import datetime, timedelta

log = logging.getLogger(__name__)

# --- 路径配置 ---
# 项目根目录
BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# 源数据目录
DATA_DIR = os.path.join(BASE_DIR, "data")
# 备份目标目录
BACKUP_DIR = os.path.join(BASE_DIR, "src", "backup")
# 数据库文件扩展名
DB_EXTENSIONS = (".db", ".sqlite3")


def _get_keep_days() -> int:
    """备份保留天数（含今天），默认 3 天。"""
    return int(os.getenv("BACKUP_KEEP_DAYS", "3") or 3)


def _get_backup_output_mount_path() -> str:
    """返回容器内用于接收外部备份挂载的路径。"""
    return os.getenv("BACKUP_OUTPUT_MOUNT_PATH", "/backup-output")


def _is_managed_backup_file(filename: str) -> bool:
    """判断文件是否属于本模块管理的备份文件。"""
    return ".bak." in filename or ".pgbak." in filename


def _allowed_backup_dates(days: int) -> set:
    """返回最近 days 天（含今天）的 YYYYMMDD 集合，用于保留判定。"""
    today = datetime.now()
    return {
        (today - timedelta(days=i)).strftime("%Y%m%d")
        for i in range(max(1, days))
    }


def _cleanup_old_backups(target_dir: str, allowed_dates: set):
    """清理目标目录中的过期备份，仅保留 allowed_dates 中的日期。"""
    if not os.path.isdir(target_dir):
        return

    for filename in os.listdir(target_dir):
        if not _is_managed_backup_file(filename):
            continue
        if any(date_str in filename for date_str in allowed_dates):
            continue

        file_to_delete = os.path.join(target_dir, filename)
        try:
            os.remove(file_to_delete)
            log.info(f"已删除过期备份文件: '{file_to_delete}'")
        except Exception as e:
            log.error(f"删除过期备份 '{file_to_delete}' 失败: {e}", exc_info=True)


def _sync_backups_to_output_dir(allowed_dates: set):
    """
    将备份同步到外部输出目录，并执行同样的旧备份清理。

    - 容器模式下若挂载点（默认 /backup-output）存在，直接同步到该挂载点
      （即使未显式配置 BACKUP_OUTPUT_DIR，确保宿主机与 R2 上传都能读到最新备份）
    - 非容器模式下若配置了 BACKUP_OUTPUT_DIR，则同步到该目录；否则跳过
    """
    backup_output_dir = os.getenv("BACKUP_OUTPUT_DIR", "").strip()
    mount_path = _get_backup_output_mount_path()

    if os.path.isdir(mount_path):
        target_dir = mount_path
    elif backup_output_dir:
        target_dir = backup_output_dir
    else:
        return

    # 支持相对路径（相对项目根目录）
    if not os.path.isabs(target_dir):
        target_dir = os.path.join(BASE_DIR, target_dir)

    try:
        os.makedirs(target_dir, exist_ok=True)
    except Exception as e:
        log.error(f"创建备份输出目录失败 '{target_dir}': {e}", exc_info=True)
        return

    # 源目录与目标目录相同时跳过复制，避免 SameFileError
    try:
        if os.path.samefile(BACKUP_DIR, target_dir):
            return
    except OSError:
        pass

    # 复制当前备份目录中的受管理备份文件
    for filename in os.listdir(BACKUP_DIR):
        if not _is_managed_backup_file(filename):
            continue

        src_path = os.path.join(BACKUP_DIR, filename)
        dst_path = os.path.join(target_dir, filename)
        try:
            if os.path.getsize(src_path) == 0:
                log.warning(f"跳过空备份文件（同步）：'{src_path}'")
                continue
            shutil.copy2(src_path, dst_path)
            log.info(f"已同步备份文件到输出目录: '{dst_path}'")
        except Exception as e:
            log.error(f"同步备份文件失败 '{filename}' -> '{target_dir}': {e}", exc_info=True)

    _cleanup_old_backups(target_dir, allowed_dates)


def backup_databases():
    """
    将所有数据库文件备份到 src/backup 目录，并清理旧备份。
    仅保留最近 _get_keep_days() 天的备份。
    """
    # 确保备份目录存在
    os.makedirs(BACKUP_DIR, exist_ok=True)

    allowed_dates = _allowed_backup_dates(_get_keep_days())

    log.info("开始执行数据库备份任务...")

    # --- 步骤 1: 创建今天的备份 ---
    if not os.path.isdir(DATA_DIR):
        log.warning(f"数据目录 {DATA_DIR} 不存在，跳过本地 SQLite 备份。")
    else:
        for filename in os.listdir(DATA_DIR):
            if not filename.endswith(DB_EXTENSIONS):
                continue

            source_path = os.path.join(DATA_DIR, filename)
            backup_filename = f"{filename}.bak.{datetime.now().strftime('%Y%m%d')}"
            destination_path = os.path.join(BACKUP_DIR, backup_filename)

            try:
                shutil.copy2(source_path, destination_path)
                log.info(f"成功备份 '{filename}' 到 '{destination_path}'")
            except Exception as e:
                log.error(f"备份 '{filename}' 失败: {e}", exc_info=True)

    # --- 步骤 2: 清理过期的本地备份 ---
    log.info("开始清理过期备份...")
    _cleanup_old_backups(BACKUP_DIR, allowed_dates)

    # --- 步骤 3: 可选同步到外部备份目录 ---
    _sync_backups_to_output_dir(allowed_dates)

    log.info("数据库备份与清理任务完成。")


if __name__ == "__main__":
    # 用于直接运行测试
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
    )
    backup_databases()
