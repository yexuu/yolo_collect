"""单轮编排测试：两侧检测器与上传器都用假的，视频为合成小视频。"""
import dataclasses
import datetime
import json
import os
import time
from pathlib import Path
from typing import Callable, List, Optional, Tuple

import cv2
import numpy as np
import pytest

from app.pipeline import run_round
from app.sampler import VideoError
from app.schema import Box, VlxResult
from app.vlx_seek import VlxDead
from helpers import gray_frames, make_settings, step_frames, write_video

SN = "DOCK1"
GAUGE = Box("draft_scale", (5, 5, 30, 40))
DIGIT = Box("8", (10, 10, 20, 20))
# 只有 VLX-Seek 识别出来的框（pt 侧没有）
EXTRA_GAUGE = Box("draft_scale", (40, 5, 60, 40))
EXTRA_DIGIT = Box("3", (30, 30, 40, 40))


class FakePt:
    """固定返回水尺和数字各一个框。"""

    def __init__(self, log: list) -> None:
        self._log = log

    def predict(self, frame: np.ndarray) -> List[Box]:
        self._log.append(("pt", id(frame)))
        return [GAUGE, DIGIT]


class FakeVlx:
    """按 behavior 回调决定每次 predict 的结果。"""

    def __init__(self, log: list, behavior: Callable[[], VlxResult]) -> None:
        self._log = log
        self._behavior = behavior
        self.closed = False

    def predict(self, frame: np.ndarray, keywords: dict) -> VlxResult:
        self._log.append(("vlx", id(frame)))
        return self._behavior()

    def close(self) -> None:
        self.closed = True


class FakeUploader:
    """不联网的上传器：记录调用，返回固定结果，不动文件。"""

    def __init__(self, log: list, result: Tuple[int, int] = (0, 0)) -> None:
        self._log = log
        self._result = result

    def flush(self, outbox: Path) -> Tuple[int, int]:
        self._log.append(("flush", 0))
        return self._result


class Harness:
    """一轮运行所需的全部假件。"""

    def __init__(self, tmp_path: Path) -> None:
        self.settings = make_settings(tmp_path, dock_sns=(SN,))
        self.log: list = []
        self.behavior: Callable[[], VlxResult] = self.same
        self.vlxs: List[FakeVlx] = []
        self.pt_count = 0
        self.uploader = FakeUploader(self.log)

    @staticmethod
    def same() -> VlxResult:
        return VlxResult([GAUGE, DIGIT], None)

    @staticmethod
    def missing_digit() -> VlxResult:
        return VlxResult([GAUGE], None)

    @staticmethod
    def extra_digit() -> VlxResult:
        return VlxResult([GAUGE, DIGIT, EXTRA_DIGIT], None)

    def add_video(self, day: str = "20261221", name: str = "main_1",
                  frames: Optional[list] = None) -> Path:
        path = (self.settings.video_root / f"{SN}_{day}-010203" / "video"
                / f"{name}.mp4")
        write_video(path, frames or gray_frames(150))
        old = time.time() - 3600
        os.utime(path, (old, old))
        return path

    def _pt(self) -> FakePt:
        self.pt_count += 1
        return FakePt(self.log)

    def _vlx(self) -> FakeVlx:
        self.vlxs.append(FakeVlx(self.log, lambda: self.behavior()))
        return self.vlxs[-1]

    def run(self, max_date: Optional[datetime.date] = None, **kwargs):
        return run_round(self.settings, max_date, pt_factory=self._pt,
                         vlx_factory=self._vlx, uploader=self.uploader,
                         **kwargs)

    def outbox_files(self) -> List[str]:
        box = self.settings.data_dir / "outbox"
        return sorted(p.relative_to(box).as_posix()
                      for p in box.rglob("*.jpg"))

    def processed(self) -> List[str]:
        path = self.settings.data_dir / "processed.jsonl"
        if not path.exists():
            return []
        with open(path, encoding="utf-8") as fh:
            return [json.loads(line)["rel"] for line in fh]


@pytest.fixture
def h(tmp_path: Path) -> Harness:
    return Harness(tmp_path)


def test_consistent_video_saves_nothing(h: Harness) -> None:
    h.add_video()
    stats = h.run()
    assert h.outbox_files() == []
    assert h.processed() == [f"{SN}_20261221-010203/video/main_1.mp4"]
    assert (stats.videos, stats.frames, stats.mismatches) == (1, 3, 0)


def test_mismatch_saved(h: Harness) -> None:
    h.add_video()
    h.behavior = h.extra_digit
    h.run()
    assert h.outbox_files() == ["20261221/digits/compare/main_1_f0.jpg",
                                "20261221/digits/origin/main_1_f0.jpg"]
    box = h.settings.data_dir / "outbox" / "20261221" / "digits"
    origin = cv2.imread(str(box / "origin" / "main_1_f0.jpg"))
    compare = cv2.imread(str(box / "compare" / "main_1_f0.jpg"))
    assert compare.shape[1] == 2 * origin.shape[1]
    assert compare.shape[0] == origin.shape[0]


def test_gauge_mismatch_saved_under_draft_scale(h: Harness) -> None:
    h.add_video()
    h.behavior = lambda: VlxResult([GAUGE, DIGIT, EXTRA_GAUGE], None)
    h.run()
    assert h.outbox_files() == [
        "20261221/draft_scale/compare/main_1_f0.jpg",
        "20261221/draft_scale/origin/main_1_f0.jpg"]


def test_both_levels_mismatch_saved_in_both_dirs(h: Harness) -> None:
    h.add_video()
    h.behavior = lambda: VlxResult(
        [GAUGE, DIGIT, EXTRA_GAUGE, EXTRA_DIGIT], None)
    stats = h.run()
    box = h.settings.data_dir / "outbox" / "20261221"
    assert h.outbox_files() == [
        f"20261221/{level}/{kind}/main_1_f0.jpg"
        for level in ("digits", "draft_scale")
        for kind in ("compare", "origin")]
    # 按帧计数，不按目录翻倍；后两帧画面重复，未送检测
    assert (stats.mismatches, stats.skipped) == (1, 2)
    # 各目录的对比图只画本类型的框，所以两张不同
    gauge = cv2.imread(str(box / "draft_scale/compare/main_1_f0.jpg"))
    digits = cv2.imread(str(box / "digits/compare/main_1_f0.jpg"))
    assert not np.array_equal(gauge, digits)


def test_type_dir_follows_pt_section_name(h: Harness) -> None:
    gauge, digits = h.settings.pt_models
    ship = dataclasses.replace(gauge, name="ship", classes={"boat": "ship"})
    h.settings = dataclasses.replace(
        h.settings,
        pt_models=(dataclasses.replace(gauge, name="gauge"), digits, ship))
    h.add_video()
    # VLX 多出一条船和一个水尺；数字一致
    h.behavior = lambda: VlxResult(
        [GAUGE, DIGIT, EXTRA_GAUGE, Box("ship", (1, 1, 40, 30))], None)
    h.run()
    assert h.outbox_files() == [
        f"20261221/{level}/{kind}/main_1_f0.jpg"
        for level in ("gauge", "ship")
        for kind in ("compare", "origin")]


def test_same_frame_object(h: Harness) -> None:
    h.add_video(frames=step_frames(150))
    h.run()
    pt_ids = [i for kind, i in h.log if kind == "pt"]
    vlx_ids = [i for kind, i in h.log if kind == "vlx"]
    assert len(pt_ids) == 3
    assert pt_ids == vlx_ids


def test_pt_only_box_not_saved(h: Harness) -> None:
    """pt 识别出来而 VLX-Seek 没识别出来的，不保存。"""
    h.add_video(frames=step_frames(150))
    h.behavior = h.missing_digit
    stats = h.run()
    assert h.outbox_files() == []
    assert (stats.mismatches, stats.deduped) == (3, 0)


def test_flagged_frame_follows_same_rule(h: Harness) -> None:
    """截断/报错的帧不再特殊对待：没有 VLX 独有的框就不保存。"""
    h.add_video(frames=step_frames(150))
    h.behavior = lambda: VlxResult([GAUGE, DIGIT], "truncated")
    stats = h.run()
    assert h.outbox_files() == []
    assert (stats.flagged, stats.mismatches, stats.deduped) == (3, 3, 0)


def test_flagged_frame_with_vlx_only_box_saved(h: Harness) -> None:
    h.add_video()
    h.behavior = lambda: VlxResult(
        [GAUGE, DIGIT, EXTRA_DIGIT], "truncated")
    h.run()
    assert h.outbox_files() == ["20261221/digits/compare/main_1_f0.jpg",
                                "20261221/digits/origin/main_1_f0.jpg"]


def test_similar_frames_skip_detection(h: Harness) -> None:
    """画面与上一个已检测帧几乎相同的抽样帧不送检测。"""
    h.add_video(frames=[np.full((48, 64, 3), 90, np.uint8)] * 150)
    h.behavior = h.extra_digit
    stats = h.run()
    assert len([1 for kind, _ in h.log if kind == "pt"]) == 1
    assert len([1 for kind, _ in h.log if kind == "vlx"]) == 1
    assert (stats.frames, stats.skipped) == (3, 2)
    assert (stats.mismatches, stats.deduped) == (1, 0)
    assert len(h.outbox_files()) == 2      # 一对图


def test_different_frames_all_detected(h: Harness) -> None:
    h.add_video(frames=step_frames(150))
    h.behavior = h.extra_digit
    stats = h.run()
    assert len([1 for kind, _ in h.log if kind == "pt"]) == 3
    assert (stats.frames, stats.skipped, stats.mismatches) == (3, 0, 3)
    assert len(h.outbox_files()) == 6


def test_upload_dedup_compares_with_last_saved(h: Harness) -> None:
    """场景 A（保存）→ B（一致）→ 回到 A：第三帧会检测，但不重复保存。"""
    scene_a, scene_b = step_frames(1)[0], step_frames(61)[60]
    h.add_video(frames=[scene_a] * 60 + [scene_b] * 60 + [scene_a] * 30)
    results = iter([h.extra_digit(), h.same(), h.extra_digit()])
    h.behavior = lambda: next(results)
    stats = h.run()
    assert (stats.skipped, stats.mismatches, stats.deduped) == (0, 2, 1)
    assert len(h.outbox_files()) == 2


def test_processed_video_skipped(h: Harness) -> None:
    h.add_video()
    h.run()
    stats = h.run()
    assert h.pt_count == 1
    assert len(h.vlxs) == 1
    assert stats.videos == 0


def test_corrupt_video_not_marked(h: Harness) -> None:
    good = h.add_video(name="main_2")
    bad = good.with_name("main_1.mp4")
    bad.write_text("not a video", encoding="utf-8")
    old = time.time() - 3600
    os.utime(bad, (old, old))
    h.run()
    assert h.processed() == [f"{SN}_20261221-010203/video/main_2.mp4"]


def test_max_date_filter(h: Harness) -> None:
    h.add_video(day="20261221")
    stats = h.run(max_date=datetime.date(2026, 12, 20))
    assert stats.videos == 0
    assert h.pt_count == 0


def _clock_jumping_after_first_video(h: Harness) -> Callable[[], float]:
    """假时钟：第一个视频的帧一处理完就跳到 8 小时零 1 秒。"""
    now = {"t": 0.0}
    inner = h.behavior

    def behavior() -> VlxResult:
        now["t"] = 8 * 3600 + 1
        return inner()
    h.behavior = behavior
    return lambda: now["t"]


def test_pause_after_budget(h: Harness) -> None:
    h.add_video(name="main_1")
    h.add_video(name="main_2")
    stats = h.run(max_hours=8, clock=_clock_jumping_after_first_video(h))
    assert h.processed() == [f"{SN}_20261221-010203/video/main_1.mp4"]
    assert stats.paused is True
    assert stats.remaining == 1
    assert h.vlxs[0].closed


def test_resume_after_pause(h: Harness) -> None:
    h.add_video(name="main_1", frames=step_frames(150))
    h.add_video(name="main_2", frames=step_frames(150))
    h.run(max_hours=8, clock=_clock_jumping_after_first_video(h))
    h.log.clear()
    stats = h.run(max_hours=8)
    assert [r.rsplit("/", 1)[1] for r in h.processed()] == [
        "main_1.mp4", "main_2.mp4"]
    assert stats.videos == 1
    assert stats.paused is False
    assert len([1 for kind, _ in h.log if kind == "pt"]) == 3


def test_no_budget_when_max_hours_none(h: Harness) -> None:
    h.add_video(name="main_1")
    h.add_video(name="main_2")
    stats = h.run(clock=_clock_jumping_after_first_video(h))
    assert len(h.processed()) == 2
    assert stats.paused is False


def test_vlx_restart_once(h: Harness) -> None:
    h.add_video()
    calls = {"n": 0}

    def behavior() -> VlxResult:
        calls["n"] += 1
        if calls["n"] == 1:
            raise VlxDead("gone")
        return h.same()
    h.behavior = behavior
    stats = h.run()
    assert len(h.vlxs) == 2
    assert h.vlxs[0].closed and h.vlxs[1].closed
    assert len(h.processed()) == 1
    assert stats.frames == 3               # 重做的视频不重复计数


def test_vlx_dead_twice_skips_video(h: Harness) -> None:
    h.add_video(name="main_1")
    h.add_video(name="main_2")
    calls = {"n": 0}

    def behavior() -> VlxResult:
        calls["n"] += 1
        if calls["n"] <= 2:                # 第一个视频两次都让子进程失效
            raise VlxDead("gone")
        return h.same()
    h.behavior = behavior
    stats = h.run()
    assert h.processed() == [f"{SN}_20261221-010203/video/main_2.mp4"]
    assert stats.videos == 1
    assert len(h.vlxs) == 3
    assert all(v.closed for v in h.vlxs)


def test_vlx_dead_on_two_videos_in_a_row_raises(h: Harness) -> None:
    h.add_video(name="main_1")
    h.add_video(name="main_2")
    h.add_video(name="main_3")

    def behavior() -> VlxResult:
        raise VlxDead("gone")
    h.behavior = behavior
    with pytest.raises(VlxDead):
        h.run()
    assert h.processed() == []
    assert all(v.closed for v in h.vlxs)


def test_unexpected_error_skips_only_that_video(h: Harness) -> None:
    h.add_video(name="main_1")
    h.add_video(name="main_2")
    calls = {"n": 0}

    def behavior() -> VlxResult:
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("CUDA out of memory")
        return h.same()
    h.behavior = behavior
    stats = h.run()
    assert h.processed() == [f"{SN}_20261221-010203/video/main_2.mp4"]
    assert stats.videos == 1


def test_failed_video_leaves_no_images(
        h: Harness, monkeypatch: pytest.MonkeyPatch) -> None:
    h.add_video()
    h.behavior = h.extra_digit

    def broken(video: Path, interval: int):
        yield 0, np.full((48, 64, 3), 90, np.uint8)
        raise VideoError("第 60 帧解码失败")
    monkeypatch.setattr("app.pipeline.iter_frames", broken)
    h.run()
    assert h.processed() == []
    assert h.outbox_files() == []          # 半截视频的图不进待传目录


def test_recorded_before_upload(h: Harness) -> None:
    h.add_video()
    seen: list = []

    class Recording(FakeUploader):
        def flush(self, outbox: Path) -> Tuple[int, int]:
            seen.append(len(h.processed()))
            return 0, 0
    h.uploader = Recording(h.log)
    h.run()
    assert seen == [0, 1]                  # 先记账再上传，上传慢也不重做


def test_upload_failure_does_not_stop(h: Harness) -> None:
    h.add_video()
    h.behavior = h.extra_digit
    h.uploader = FakeUploader(h.log, (0, 2))
    stats = h.run()
    assert len(h.outbox_files()) == 2
    assert stats.upload_failed == 2
    assert len(h.processed()) == 1


def test_outbox_flushed_at_start(h: Harness) -> None:
    h.add_video()
    h.run()
    assert h.log[0][0] == "flush"
    assert h.log[-1][0] == "flush"         # 每个视频结束后再传一次


def test_empty_root_is_fine(h: Harness) -> None:
    h.settings.video_root.mkdir(parents=True)
    stats = h.run()
    assert stats.videos == 0
    assert h.pt_count == 0
