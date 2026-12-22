"""在视频根目录下找出待处理的视频：只认已配置机场编号的会话目录。"""
import datetime
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence

logger = logging.getLogger(__name__)

# 最近这么多秒内仍被修改的视频视为录制中，本轮跳过
RECORDING_GRACE_SECONDS = 300
_SESSION_RE = re.compile(r"^(?P<sn>.+)_(?P<stamp>\d{8}-\d{6})$")


@dataclass(frozen=True)
class Video:
    """一个待处理的视频。

    Attributes:
        path: mp4 路径。
        rel: 相对视频根目录的路径（正斜杠），用作已处理记录的键。
        name: 文件名去扩展名。
        date: 会话目录名里的录制日期。
    """

    path: Path
    rel: str
    name: str
    date: datetime.date


def _session_date(name: str,
                  dock_sns: Sequence[str]) -> Optional[datetime.date]:
    """从会话目录名取录制日期；不是已配置机场的会话目录返回 None。"""
    match = _SESSION_RE.match(name)
    if not match or match.group("sn") not in dock_sns:
        return None
    try:
        return datetime.datetime.strptime(
            match.group("stamp"), "%Y%m%d-%H%M%S").date()
    except ValueError:
        logger.warning("会话目录名日期不合法，已忽略：%s", name)
        return None


def find_videos(root: Path, dock_sns: Sequence[str],
                max_date: Optional[datetime.date],
                now_ts: float) -> List[Video]:
    """列出根目录下符合条件的视频，按相对路径排序。

    Args:
        root: 视频根目录。
        dock_sns: 机场编号；目录名须为 <编号>_<YYYYMMDD>-<HHMMSS>。
        max_date: 只保留录制日期不晚于该日的视频；None 表示不限。
        now_ts: 当前时间戳，用于判断视频是否仍在录制。

    Returns:
        待处理视频列表。

    Raises:
        OSError: 根目录不存在或不可读。
    """
    videos: List[Video] = []
    for session in sorted(p for p in root.iterdir() if p.is_dir()):
        date = _session_date(session.name, dock_sns)
        if date is None or (max_date is not None and date > max_date):
            continue
        for mp4 in sorted((session / "video").glob("*.mp4")):
            if not mp4.is_file():
                continue
            if now_ts - mp4.stat().st_mtime < RECORDING_GRACE_SECONDS:
                logger.info("视频可能仍在录制，本轮跳过：%s", mp4)
                continue
            videos.append(Video(
                mp4, mp4.relative_to(root).as_posix(), mp4.stem, date))
    return videos
