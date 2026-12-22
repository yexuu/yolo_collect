"""相邻帧去重：用差值哈希（dHash）判断画面是否与上一张已上传帧相似。"""
from typing import Dict

import cv2
import numpy as np


def dhash(frame: np.ndarray) -> int:
    """计算 64 位差值哈希。

    Args:
        frame: BGR 或灰度图像。

    Returns:
        64 位整数；画面越相似，两个哈希的汉明距离越小。
    """
    gray = frame if frame.ndim == 2 else cv2.cvtColor(
        frame, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    bits = (small[:, 1:] > small[:, :-1]).flatten()
    return int("".join("1" if bit else "0" for bit in bits), 2)


def hamming(a: int, b: int) -> int:
    """两个哈希之间不同的位数。"""
    return bin(a ^ b).count("1")


class Deduper:
    """按视频记住上一张放行的帧，拦下与之相似的帧。"""

    def __init__(self, threshold: int) -> None:
        """初始化。

        Args:
            threshold: 汉明距离不超过该值视为相似。
        """
        self._threshold = threshold
        self._last: Dict[str, int] = {}

    def should_upload(self, video_name: str, frame: np.ndarray) -> bool:
        """判断该帧是否应上传；放行时记为该视频的最新参照帧。

        Args:
            video_name: 视频名，去重只在同一视频内进行。
            frame: BGR 图像。

        Returns:
            True 表示放行，False 表示与上一张放行的帧相似。
        """
        current = dhash(frame)
        last = self._last.get(video_name)
        if last is not None and hamming(current, last) <= self._threshold:
            return False
        self._last[video_name] = current
        return True
