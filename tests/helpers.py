"""测试公用工具：生成小视频、构造配置。"""
import dataclasses
from pathlib import Path
from typing import Any, List, Sequence

import cv2
import numpy as np

from app.config import Settings, load_settings

EXAMPLE = Path(__file__).resolve().parent.parent / "config" / \
    "config.example.ini"


def make_settings(tmp_path: Path, **overrides: Any) -> Settings:
    """以示例配置为底，把目录指到临时目录，再按需覆盖字段。"""
    values = {"video_root": tmp_path / "videos",
              "data_dir": tmp_path / "data"}
    values.update(overrides)
    return dataclasses.replace(load_settings(EXAMPLE), **values)


def gray_frames(count: int, height: int = 48,
                width: int = 64) -> List[np.ndarray]:
    """生成 count 帧纯色图，第 i 帧的灰度值为 i。"""
    return [np.full((height, width, 3), i, np.uint8) for i in range(count)]


def step_frames(count: int, period: int = 60, height: int = 48,
                width: int = 64) -> List[np.ndarray]:
    """生成 count 帧左暗右亮的图，明暗分界每 period 帧右移一次。

    按 period 抽样时相邻抽样帧的画面明显不同（不会被判为重复画面）。
    """
    frames = []
    for i in range(count):
        frame = np.zeros((height, width, 3), np.uint8)
        frame[:, (i // period + 1) * 16:] = 255
        frames.append(frame)
    return frames


def write_video(path: Path, frames: Sequence[np.ndarray]) -> Path:
    """把帧序列写成 mp4（mp4v 编码，30 帧/秒）。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    height, width = frames[0].shape[:2]
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30, (width, height))
    assert writer.isOpened()
    for frame in frames:
        writer.write(frame)
    writer.release()
    return path
