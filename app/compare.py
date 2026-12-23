"""比对两侧检测框：同类别内按 IoU 贪心一一匹配。"""
from typing import Sequence, Tuple

from app.schema import Box, MatchResult

Rect = Tuple[float, float, float, float]
GAUGE_LABEL = "draft_scale"
# 两级比对各自的类型名，也是上传时的类型子目录名
LEVELS = ("draft_scale", "digits")


def level_of(label: str) -> str:
    """类别所属的比对类型：水尺为 draft_scale，其余（0-9、M）为 digits。"""
    return LEVELS[0] if label == GAUGE_LABEL else LEVELS[1]


def iou(a: Rect, b: Rect) -> float:
    """两个框的交并比；零面积或坐标颠倒的框一律为 0。

    Args:
        a: (x1, y1, x2, y2)。
        b: (x1, y1, x2, y2)。

    Returns:
        [0, 1] 之间的交并比。
    """
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    inter = (max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
             * max(0.0, min(a[3], b[3]) - max(a[1], b[1])))
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def match_boxes(pt: Sequence[Box], vlx: Sequence[Box],
                iou_threshold: float) -> MatchResult:
    """匹配两侧的框。

    只在类别相同的框之间匹配；所有达到阈值的框对按 IoU 从高到低
    依次配对，每个框最多用一次。

    Args:
        pt: pt 侧的框。
        vlx: VLX-Seek 侧的框。
        iou_threshold: IoU 达到该值才算匹配。

    Returns:
        两侧每个框是否匹配上。
    """
    pairs = []
    for i, p in enumerate(pt):
        for j, v in enumerate(vlx):
            if p.label != v.label:
                continue
            score = iou(p.xyxy, v.xyxy)
            if score >= iou_threshold:
                pairs.append((score, i, j))
    pairs.sort(key=lambda item: item[0], reverse=True)
    pt_matched = [False] * len(pt)
    vlx_matched = [False] * len(vlx)
    for _, i, j in pairs:
        if not pt_matched[i] and not vlx_matched[j]:
            pt_matched[i] = vlx_matched[j] = True
    return MatchResult(pt_matched, vlx_matched)
