"""公共数据类型。"""
from dataclasses import dataclass
from typing import List, Optional, Tuple


@dataclass(frozen=True)
class Box:
    """一个检测框。

    Attributes:
        label: 统一类别名（draft_scale、0-9、M）。
        xyxy: 整帧像素坐标 (x1, y1, x2, y2)。
    """

    label: str
    xyxy: Tuple[float, float, float, float]


@dataclass(frozen=True)
class VlxResult:
    """VLX-Seek 对一帧的识别结果。

    Attributes:
        boxes: 检测框。
        flag: None 为正常；"truncated" 为输出被截断；"error" 为推理报错。
    """

    boxes: List[Box]
    flag: Optional[str]


@dataclass(frozen=True)
class MatchResult:
    """两侧检测框的匹配结果。

    Attributes:
        pt_matched: 与 pt 侧的框一一对应，True 表示已匹配。
        vlx_matched: 与 VLX-Seek 侧的框一一对应。
    """

    pt_matched: List[bool]
    vlx_matched: List[bool]

    @property
    def consistent(self) -> bool:
        """两侧的框是否全部匹配上。"""
        return all(self.pt_matched) and all(self.vlx_matched)
