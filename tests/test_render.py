"""对比图测试。"""
import numpy as np

from app.render import GREEN, RED, render_compare
from app.schema import Box, MatchResult

FRAME = np.full((720, 960, 3), 128, np.uint8)
PT = [Box("draft_scale", (100, 100, 200, 500)), Box("8", (300, 300, 340, 360))]
VLX = [Box("draft_scale", (100, 100, 200, 500))]
MATCH = MatchResult([True, False], [True])


def test_render_shape() -> None:
    out = render_compare(FRAME, PT, VLX, MATCH, None)
    assert out.shape == (720, 1920, 3)
    assert out.dtype == np.uint8


def test_render_colors() -> None:
    out = render_compare(FRAME, PT, VLX, MATCH, None)
    # 左半（pt）：水尺已匹配为绿，数字 8 未匹配为红；取框左边线中点
    assert tuple(out[300, 100]) == GREEN
    assert tuple(out[330, 300]) == RED
    # 右半（vlx）：水尺为绿，没有数字框
    assert tuple(out[300, 960 + 100]) == GREEN
    assert tuple(out[330, 960 + 300]) == (128, 128, 128)


def test_render_does_not_mutate() -> None:
    before = FRAME.copy()
    render_compare(FRAME, PT, VLX, MATCH, "error")
    assert np.array_equal(FRAME, before)


def test_render_flag_differs() -> None:
    plain = render_compare(FRAME, PT, VLX, MATCH, None)
    flagged = render_compare(FRAME, PT, VLX, MATCH, "truncated")
    assert not np.array_equal(plain, flagged)
    # 差异只在右半
    assert np.array_equal(plain[:, :960], flagged[:, :960])
