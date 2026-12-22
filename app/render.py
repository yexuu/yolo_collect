"""绘制对比图：左半是 pt 结果，右半是 VLX-Seek 结果。"""
from typing import Optional, Sequence, Tuple

import cv2
import numpy as np

from app.schema import Box, MatchResult

Color = Tuple[int, int, int]
GREEN: Color = (0, 200, 0)      # 已匹配
RED: Color = (0, 0, 255)        # 未匹配
_FONT = cv2.FONT_HERSHEY_SIMPLEX


def _draw(frame: np.ndarray, boxes: Sequence[Box],
          matched: Sequence[bool], title: str) -> np.ndarray:
    """在帧的副本上画框、类别名和标题（cv2 只能画 ASCII 文字）。"""
    canvas = frame.copy()
    for box, ok in zip(boxes, matched):
        color = GREEN if ok else RED
        x1, y1, x2, y2 = (int(round(v)) for v in box.xyxy)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        cv2.putText(canvas, box.label, (x1, max(y1 - 6, 14)), _FONT, 0.6,
                    color, 2, cv2.LINE_AA)
    # 标题先描黑边再写白字，深浅背景上都能看清
    cv2.putText(canvas, title, (10, 30), _FONT, 0.9, (0, 0, 0), 4,
                cv2.LINE_AA)
    cv2.putText(canvas, title, (10, 30), _FONT, 0.9, (255, 255, 255), 2,
                cv2.LINE_AA)
    return canvas


def render_compare(frame: np.ndarray, pt: Sequence[Box],
                   vlx: Sequence[Box], match: MatchResult,
                   vlx_flag: Optional[str]) -> np.ndarray:
    """生成左右拼接的对比图，不修改传入的帧。

    Args:
        frame: BGR 原图。
        pt: pt 侧的框。
        vlx: VLX-Seek 侧的框。
        match: 两侧框的匹配结果，绿色为已匹配、红色为未匹配。
        vlx_flag: VLX-Seek 结果的异常标记（truncated / error），
            会写进右半的标题。

    Returns:
        宽度为原图两倍的 BGR 图像。
    """
    vlx_title = f"vlx-seek [{vlx_flag}]" if vlx_flag else "vlx-seek"
    left = _draw(frame, pt, match.pt_matched, "pt")
    right = _draw(frame, vlx, match.vlx_matched, vlx_title)
    return np.hstack([left, right])
