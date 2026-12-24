"""yolo_collect 入口：水尺难例图片自采。

对视频按帧间隔抽帧，同一帧分别交给 YOLO（多个 pt）和 VLX-Seek 识别
水尺与水尺数字；两侧结果不一致的帧，把原图和对比图上传到 Cloudreve。

用法：
    python -m app.main [--config config/config.ini]

    未指定 --config 时读环境变量 APP_CONFIG，再默认 config/config.ini。

两种模式（由配置项 [schedule] run_time 决定）：
    留空      全量模式：处理视频根目录下全部未处理的视频，完成后退出。
    HH:MM     定时模式：常驻，每天到点处理录制日期不晚于昨天、且尚未
              处理的视频。一轮跑满 max_round_hours 小时仍未完成则暂停，
              剩余视频留到下一次到点接着处理。

退出码：0 正常；1 运行失败；2 配置错误。
"""
import argparse
import datetime
import logging
import os
import sys
import time
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Optional, Sequence

from app.config import ConfigError, Settings, load_settings
from app.pipeline import run_round

logger = logging.getLogger("yolo_collect")

LOG_FORMAT = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
LOG_MAX_BYTES = 10 * 1024 * 1024
LOG_BACKUPS = 5


def seconds_until(now: datetime.datetime, run_time: datetime.time) -> float:
    """距离下一个执行时间还有多少秒；正好到点时算作明天。

    Args:
        now: 当前本地时间。
        run_time: 每日执行时间。

    Returns:
        大于 0 的秒数。
    """
    target = datetime.datetime.combine(now.date(), run_time)
    if target <= now:
        target += datetime.timedelta(days=1)
    return (target - now).total_seconds()


def _setup_logging(data_dir: Optional[Path]) -> None:
    """日志输出到标准错误；给了数据目录时同时写滚动日志文件。

    Raises:
        OSError: 日志目录无法创建或日志文件无法打开。
    """
    handlers: list = [logging.StreamHandler(sys.stderr)]
    if data_dir is not None:
        log_dir = data_dir / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        handlers.append(RotatingFileHandler(
            log_dir / "yolo_collect.log", maxBytes=LOG_MAX_BYTES,
            backupCount=LOG_BACKUPS, encoding="utf-8"))
    logging.basicConfig(level=logging.INFO, format=LOG_FORMAT,
                        handlers=handlers, force=True)


def _run_scheduled(settings: Settings) -> None:
    """定时模式：每天到点跑一轮，永不返回。

    任何时候只跑一轮。被时长上限暂停的一轮不立即续跑，等下一次到点；
    未设时长上限时一轮跑到完，期间错过的执行时间不补跑。
    """
    while True:
        delay = seconds_until(datetime.datetime.now(), settings.run_time)
        logger.info("下一轮在 %s 开始（%.0f 秒后）",
                    settings.run_time.strftime("%H:%M"), delay)
        time.sleep(delay)
        yesterday = datetime.date.today() - datetime.timedelta(days=1)
        try:
            run_round(settings, yesterday,
                      max_hours=settings.max_round_hours)
        except Exception:  # noqa: BLE001 常驻进程的兜底：一轮失败不退出
            logger.exception("本轮运行失败，等待下一次执行时间")


def main(argv: Optional[Sequence[str]] = None) -> int:
    """命令行入口。

    Args:
        argv: 命令行参数；None 时取 sys.argv。

    Returns:
        退出码：0 正常，1 运行失败，2 配置错误。
    """
    parser = argparse.ArgumentParser(description="水尺难例图片自采")
    parser.add_argument(
        "--config", default=os.environ.get("APP_CONFIG", "config/config.ini"),
        help="ini 配置文件路径")
    args = parser.parse_args(argv)
    try:
        settings = load_settings(Path(args.config))
        _setup_logging(settings.data_dir)
    except (ConfigError, OSError) as exc:
        _setup_logging(None)
        logger.error("配置错误：%s", exc)
        return 2
    logger.info("启动：配置 %s，视频根目录 %s，%s", args.config,
                settings.video_root,
                "全量模式" if settings.run_time is None else "定时模式")
    if settings.run_time is not None:
        _run_scheduled(settings)
    try:
        run_round(settings, None, max_hours=None)
    except Exception:  # noqa: BLE001 入口兜底：记录完整堆栈后以非零码退出
        logger.exception("运行失败")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
