"""多 pt 检测器测试（用假 YOLO，不加载权重）。"""
from pathlib import Path
from types import SimpleNamespace
from typing import Any, List

import numpy as np
import pytest

from app.config import ConfigError, PtModel
from app.pt_detector import PtDetector
from app.schema import Box

FRAME = np.zeros((48, 64, 3), np.uint8)
# 假模型的输出：按权重文件名决定
OUTPUTS = {
    "ship.pt": ({0: "draft_scale", 1: "boat"},
                [0, 1], [[1, 2, 30, 40], [5, 5, 9, 9]]),
    "digits.pt": ({0: "0", 8: "8"}, [8], [[3, 4, 7, 9]]),
}


class FakeYolo:
    """记录调用参数并返回固定结果的假模型。"""

    calls: List[dict] = []

    def __init__(self, path: str) -> None:
        self._names, self._cls, self._xyxy = OUTPUTS[Path(path).name]

    def predict(self, frame: np.ndarray, **kwargs: Any) -> list:
        FakeYolo.calls.append(kwargs)
        boxes = SimpleNamespace(cls=np.array(self._cls, dtype=float),
                                xyxy=np.array(self._xyxy, dtype=float))
        return [SimpleNamespace(names=self._names, boxes=boxes)]


@pytest.fixture
def models(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> list:
    monkeypatch.setattr("app.pt_detector.ultralytics.YOLO", FakeYolo)
    FakeYolo.calls = []
    for name in OUTPUTS:
        (tmp_path / name).write_bytes(b"x")
    return [
        PtModel("ship", tmp_path / "ship.pt", 0.3,
                {"draft_scale": "draft_scale"}),
        PtModel("digits", tmp_path / "digits.pt", 0.4,
                {"0": "0", "8": "8"}),
    ]


def test_merge_and_map(models: list) -> None:
    boxes = PtDetector(models).predict(FRAME)
    assert boxes == [Box("draft_scale", (1.0, 2.0, 30.0, 40.0)),
                     Box("8", (3.0, 4.0, 7.0, 9.0))]


def test_unmapped_class_dropped(models: list) -> None:
    labels = [b.label for b in PtDetector(models).predict(FRAME)]
    assert "boat" not in labels


def test_conf_passed_per_model(models: list) -> None:
    PtDetector(models).predict(FRAME)
    assert [c["conf"] for c in FakeYolo.calls] == [0.3, 0.4]


def test_class_mapping_renames(models: list) -> None:
    models[0] = PtModel("ship", models[0].path, 0.3,
                        {"draft_scale": "gauge"})
    assert PtDetector(models).predict(FRAME)[0].label == "gauge"


def test_missing_pt_file(models: list, tmp_path: Path) -> None:
    models.append(PtModel("x", tmp_path / "nope.pt", 0.3, {"a": "a"}))
    with pytest.raises(ConfigError, match="nope.pt"):
        PtDetector(models)
