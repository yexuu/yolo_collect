"""顺序解码视频，按固定帧间隔产出帧。

不使用跳转定位：部分 mp4 跳转后落在关键帧上，得到的不是指定序号的帧。
"""
import logging
from pathlib import Path
from typing import Iterator, Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)

# 读出的帧数低于文件声明帧数的这个比例时，认为视频损坏或不完整
COMPLETE_RATIO = 0.98


class VideoError(Exception):
    """视频无法打开或解码失败。"""


def iter_frames(video: Path,
                interval: int) -> Iterator[Tuple[int, np.ndarray]]:
    """产出第 0、interval、2×interval… 帧。

    Args:
        video: 视频文件路径。
        interval: 帧间隔，不小于 1。

    Yields:
        (帧序号, BGR 图像)。

    Raises:
        VideoError: 视频打不开，或抽中的帧解码失败。
    """
    capture = cv2.VideoCapture(str(video))
    try:
        if not capture.isOpened():
            raise VideoError(f"无法打开视频：{video}")
        index = 0
        # 未抽中的帧只 grab 不 retrieve，省去像素格式转换
        while capture.grab():
            if index % interval == 0:
                ok, frame = capture.retrieve()
                if not ok:
                    raise VideoError(f"第 {index} 帧解码失败：{video}")
                yield index, frame
            index += 1
        declared = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if index < declared * COMPLETE_RATIO:
            logger.warning("视频可能损坏或不完整：声明 %d 帧，只读出 %d 帧，"
                           "之后的内容未检测：%s", declared, index, video)
    finally:
        capture.release()
