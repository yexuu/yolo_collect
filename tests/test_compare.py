"""框匹配测试。"""
import pytest

from app.compare import iou, match_boxes
from app.schema import Box


def test_iou_values() -> None:
    assert iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1.0
    assert iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0
    assert iou((0, 0, 10, 10), (5, 0, 15, 10)) == pytest.approx(1 / 3)


def test_iou_degenerate() -> None:
    assert iou((5, 5, 5, 5), (5, 5, 5, 5)) == 0.0
    assert iou((5, 5, 5, 5), (0, 0, 10, 10)) == 0.0
    assert iou((10, 10, 0, 0), (0, 0, 10, 10)) == 0.0


def test_both_empty_consistent() -> None:
    assert match_boxes([], [], 0.5).consistent


def test_same_boxes_consistent() -> None:
    boxes = [Box("draft_scale", (0, 0, 10, 40)), Box("8", (2, 2, 6, 8))]
    result = match_boxes(boxes, list(reversed(boxes)), 0.5)
    assert result.consistent
    assert result.pt_matched == [True, True]


def test_label_mismatch() -> None:
    result = match_boxes([Box("6", (0, 0, 10, 10))],
                         [Box("8", (0, 0, 10, 10))], 0.5)
    assert result.pt_matched == [False]
    assert result.vlx_matched == [False]
    assert not result.consistent


def test_missing_on_one_side() -> None:
    pt = [Box("8", (0, 0, 10, 10)), Box("8", (50, 50, 60, 60))]
    result = match_boxes(pt, [Box("8", (0, 0, 10, 10))], 0.5)
    assert result.pt_matched == [True, False]
    assert result.vlx_matched == [True]
    assert not result.consistent


def test_extra_on_vlx_side() -> None:
    result = match_boxes([], [Box("8", (0, 0, 10, 10))], 0.5)
    assert result.vlx_matched == [False]
    assert not result.consistent


def test_below_threshold() -> None:
    # 交 4、并 10，IoU 0.4
    result = match_boxes([Box("8", (0, 0, 7, 1))],
                         [Box("8", (3, 0, 10, 1))], 0.5)
    assert not result.consistent


def test_greedy_prefers_higher_iou() -> None:
    pt = [Box("8", (0, 0, 10, 12)), Box("8", (0, 0, 10, 10))]
    result = match_boxes(pt, [Box("8", (0, 0, 10, 10))], 0.5)
    assert result.pt_matched == [False, True]


def test_gauge_and_digit_independent() -> None:
    gauge = Box("draft_scale", (0, 0, 20, 100))
    result = match_boxes([gauge, Box("8", (2, 2, 8, 10))], [gauge], 0.5)
    assert result.pt_matched == [True, False]
    assert not result.consistent
