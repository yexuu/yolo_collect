"""相邻帧去重测试。"""
import numpy as np

from app.dedup import Deduper, dhash, hamming


def _split(left: int, right: int) -> np.ndarray:
    """左右两半不同灰度的图。"""
    frame = np.full((48, 64, 3), left, np.uint8)
    frame[:, 32:] = right
    return frame


BLACK_WHITE = _split(0, 255)
WHITE_BLACK = _split(255, 0)


def test_dhash_identical() -> None:
    assert hamming(dhash(BLACK_WHITE), dhash(BLACK_WHITE.copy())) == 0


def test_dhash_different() -> None:
    assert hamming(dhash(BLACK_WHITE), dhash(WHITE_BLACK)) > 5


def test_deduper_first_passes() -> None:
    assert Deduper(5).should_upload("v", BLACK_WHITE)


def test_deduper_blocks_similar() -> None:
    deduper = Deduper(5)
    deduper.should_upload("v", BLACK_WHITE)
    assert not deduper.should_upload("v", BLACK_WHITE.copy())


def test_deduper_passes_after_change() -> None:
    deduper = Deduper(5)
    deduper.should_upload("v", BLACK_WHITE)
    assert deduper.should_upload("v", WHITE_BLACK)


def test_deduper_per_video() -> None:
    deduper = Deduper(5)
    deduper.should_upload("a", BLACK_WHITE)
    assert deduper.should_upload("b", BLACK_WHITE)


def test_deduper_blocked_does_not_update() -> None:
    deduper = Deduper(5)
    assert deduper.should_upload("v", BLACK_WHITE)
    assert not deduper.should_upload("v", BLACK_WHITE.copy())
    assert deduper.should_upload("v", WHITE_BLACK)
    assert deduper.should_upload("v", BLACK_WHITE)
