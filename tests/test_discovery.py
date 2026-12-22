"""视频发现测试。"""
import datetime
import os
from pathlib import Path

from app.discovery import find_videos

SN = "DOCK0000000001"
NOW = 2_000_000_000.0


def _mk(root: Path, session: str, name: str = "video/main_1.mp4",
        age: float = 600) -> Path:
    """在会话目录下造一个文件，mtime 为 NOW - age。"""
    path = root / session / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"x")
    os.utime(path, (NOW - age, NOW - age))
    return path


def test_only_configured_sn(tmp_path: Path) -> None:
    good = _mk(tmp_path, f"{SN}_20261209-033252")
    _mk(tmp_path, "OTHERSN_20261209-033252")
    _mk(tmp_path, "pending_all/pending_1")
    _mk(tmp_path, f"{SN}X_20261209-033252")
    videos = find_videos(tmp_path, [SN], None, NOW)
    assert [v.path for v in videos] == [good]
    assert videos[0].name == "main_1"
    assert videos[0].date == datetime.date(2026, 12, 9)
    assert videos[0].rel == f"{SN}_20261209-033252/video/main_1.mp4"


def test_bad_date_ignored(tmp_path: Path) -> None:
    _mk(tmp_path, f"{SN}_20261340-000000")
    _mk(tmp_path, f"{SN}_2026120-000000")
    assert find_videos(tmp_path, [SN], None, NOW) == []


def test_max_date(tmp_path: Path) -> None:
    for day in ("08", "09", "10"):
        _mk(tmp_path, f"{SN}_202612{day}-010203")
    videos = find_videos(tmp_path, [SN], datetime.date(2026, 12, 9), NOW)
    assert [v.date.day for v in videos] == [8, 9]


def test_skip_recording(tmp_path: Path) -> None:
    _mk(tmp_path, f"{SN}_20261209-033252", "video/main_1.mp4", age=60)
    done = _mk(tmp_path, f"{SN}_20261209-033252", "video/main_2.mp4",
               age=600)
    videos = find_videos(tmp_path, [SN], None, NOW)
    assert [v.path for v in videos] == [done]


def test_only_mp4_in_video_dir(tmp_path: Path) -> None:
    session = f"{SN}_20261209-033252"
    good = _mk(tmp_path, session)
    _mk(tmp_path, session, "video/main.timing.json")
    _mk(tmp_path, session, "video/main.ffmpeg.log")
    _mk(tmp_path, session, "stray.mp4")
    _mk(tmp_path, session, "topics/a.mp4")
    assert [v.path for v in find_videos(tmp_path, [SN], None, NOW)] == [good]


def test_multiple_sns_sorted(tmp_path: Path) -> None:
    _mk(tmp_path, "B2_20261209-000000")
    _mk(tmp_path, "A1_20261210-000000")
    videos = find_videos(tmp_path, ["A1", "B2"], None, NOW)
    assert [v.rel.split("_")[0] for v in videos] == ["A1", "B2"]
