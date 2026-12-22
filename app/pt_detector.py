"""pt 侧检测：多个 YOLO 权重各管一部分类别，结果合并为一份。"""
import logging
from typing import Any, List, Sequence, Tuple

import numpy as np
import ultralytics

from app.config import ConfigError, PtModel
from app.schema import Box

logger = logging.getLogger(__name__)


class PtDetector:
    """加载全部 pt，对整帧推理并把类别映射为统一类别名。"""

    def __init__(self, models: Sequence[PtModel]) -> None:
        """加载权重。

        Args:
            models: pt 配置列表。

        Raises:
            ConfigError: 某个 pt 文件不存在。
        """
        self._loaded: List[Tuple[PtModel, Any]] = []
        for model in models:
            if not model.path.is_file():
                raise ConfigError(
                    f"[pt:{model.name}] 的权重文件不存在：{model.path}")
            logger.info("加载 pt 模型 %s：%s", model.name, model.path)
            self._loaded.append((model, ultralytics.YOLO(str(model.path))))

    def predict(self, frame: np.ndarray) -> List[Box]:
        """对一帧运行全部 pt。

        Args:
            frame: BGR 图像。

        Returns:
            各 pt 的框合并后的列表；类别不在该 pt 映射里的框被丢弃。
        """
        boxes: List[Box] = []
        for model, yolo in self._loaded:
            result = yolo.predict(frame, conf=model.conf, verbose=False)[0]
            for cls_id, xyxy in zip(result.boxes.cls.tolist(),
                                    result.boxes.xyxy.tolist()):
                label = model.classes.get(result.names[int(cls_id)])
                if label is not None:
                    boxes.append(Box(label, tuple(xyxy)))
        return boxes
