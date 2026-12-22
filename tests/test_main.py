"""入口与调度测试。"""
import datetime
from pathlib import Path
from typing import List

import pytest

from app import main as main_mod
from app.main import main, seconds_until
from app.pipeline import RoundStats
from helpers import EXAMPLE


def _config(tmp_path: Path, run_time: str = "") -> str:
    """基于示例配置生成临时配置，数据目录指到临时目录。"""
    text = EXAMPLE.read_text(encoding="utf-8")
    text = text.replace("data_dir = ./data", f"data_dir = {tmp_path}/data")
    text = text.replace("run_time =\n", f"run_time = {run_time}\n")
    path = tmp_path / "config.ini"
    path.write_text(text, encoding="utf-8")
    return str(path)


class Recorder:
    """替换 run_round：记录调用参数，按脚本返回或抛异常。"""

    def __init__(self, script: list) -> None:
        self.calls: List[dict] = []
        self._script = list(script)

    def __call__(self, settings, max_date, max_hours=None) -> RoundStats:
        self.calls.append({"max_date": max_date, "max_hours": max_hours})
        step = self._script.pop(0)
        if isinstance(step, BaseException):
            raise step
        return step


@pytest.fixture
def sleeps(monkeypatch: pytest.MonkeyPatch) -> List[float]:
    """把睡眠换成记录时长，不真的等待。"""
    record: List[float] = []
    monkeypatch.setattr(main_mod.time, "sleep", record.append)
    return record


def _patch_round(monkeypatch: pytest.MonkeyPatch, script: list) -> Recorder:
    recorder = Recorder(script)
    monkeypatch.setattr(main_mod, "run_round", recorder)
    return recorder


def test_seconds_until_later_today() -> None:
    now = datetime.datetime(2026, 12, 22, 8, 0, 0)
    assert seconds_until(now, datetime.time(9, 0)) == 3600


def test_seconds_until_tomorrow() -> None:
    now = datetime.datetime(2026, 12, 22, 9, 0, 1)
    assert seconds_until(now, datetime.time(9, 0)) == 86399


def test_seconds_until_exact_time_waits_a_day() -> None:
    now = datetime.datetime(2026, 12, 22, 9, 0, 0)
    assert seconds_until(now, datetime.time(9, 0)) == 86400


def test_main_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                   sleeps: List[float]) -> None:
    recorder = _patch_round(monkeypatch, [RoundStats()])
    assert main(["--config", _config(tmp_path)]) == 0
    assert recorder.calls == [{"max_date": None, "max_hours": None}]
    assert sleeps == []


def test_main_config_error(tmp_path: Path) -> None:
    assert main(["--config", str(tmp_path / "nope.ini")]) == 2


def test_main_once_failure(tmp_path: Path,
                           monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_round(monkeypatch, [RuntimeError("boom")])
    assert main(["--config", _config(tmp_path)]) == 1


def test_main_writes_log_file(tmp_path: Path,
                              monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_round(monkeypatch, [RoundStats()])
    main(["--config", _config(tmp_path)])
    log = tmp_path / "data" / "logs" / "yolo_collect.log"
    assert log.is_file() and log.stat().st_size > 0


def test_scheduled_args(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                        sleeps: List[float]) -> None:
    recorder = _patch_round(
        monkeypatch, [RoundStats(), KeyboardInterrupt()])
    with pytest.raises(KeyboardInterrupt):
        main(["--config", _config(tmp_path, "9：00")])
    yesterday = datetime.date.today() - datetime.timedelta(days=1)
    assert recorder.calls[0] == {"max_date": yesterday, "max_hours": 8}
    assert 0 < sleeps[0] <= 86400


def test_scheduled_sleeps_between_rounds(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
        sleeps: List[float]) -> None:
    paused = RoundStats(paused=True, remaining=3)
    recorder = _patch_round(monkeypatch, [paused, KeyboardInterrupt()])
    with pytest.raises(KeyboardInterrupt):
        main(["--config", _config(tmp_path, "09:00")])
    # 被暂停的一轮之后不立即续跑：两次调用之间又睡了一次
    assert len(recorder.calls) == 2
    assert len(sleeps) == 2


def test_scheduled_survives_round_error(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
        sleeps: List[float]) -> None:
    recorder = _patch_round(
        monkeypatch, [RuntimeError("boom"), KeyboardInterrupt()])
    with pytest.raises(KeyboardInterrupt):
        main(["--config", _config(tmp_path, "09:00")])
    assert len(recorder.calls) == 2
