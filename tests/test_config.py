"""配置加载测试。"""
import datetime
from pathlib import Path

import pytest

from app.config import ConfigError, load_settings, parse_run_time

ROOT = Path(__file__).resolve().parent.parent
EXAMPLE = ROOT / "config" / "config.example.ini"
UNIFIED = {"draft_scale", "M"} | {str(i) for i in range(10)}


def _variant(tmp_path: Path, old: str, new: str) -> Path:
    """基于示例配置替换一段文本，写成临时配置文件。"""
    text = EXAMPLE.read_text(encoding="utf-8")
    assert old in text
    path = tmp_path / "config.ini"
    path.write_text(text.replace(old, new), encoding="utf-8")
    return path


@pytest.mark.parametrize("text", ["9:00", "09:00", "9：00", " 9:00 "])
def test_parse_run_time(text: str) -> None:
    assert parse_run_time(text) == datetime.time(9, 0)


@pytest.mark.parametrize("text", ["", "  "])
def test_parse_run_time_empty(text: str) -> None:
    assert parse_run_time(text) is None


@pytest.mark.parametrize("text", ["25:00", "abc", "9", "9:60"])
def test_parse_run_time_invalid(text: str) -> None:
    with pytest.raises(ConfigError):
        parse_run_time(text)


def test_load_example() -> None:
    s = load_settings(EXAMPLE)
    assert s.frame_interval == 60
    assert s.iou_threshold == 0.5
    assert s.hamming_threshold == 5
    assert s.max_round_hours == 8
    assert s.run_time is None
    assert len(s.pt_models) == 2
    assert set(s.vlx_keywords) == UNIFIED
    assert s.dock_sns == ("DOCK0000000001",)
    assert s.vlx_max_new_tokens == 4096
    assert s.pt_models[0].classes == {"draft_scale": "draft_scale"}


def test_missing_dock_sns(tmp_path: Path) -> None:
    path = _variant(tmp_path, "dock_sns = DOCK0000000001", "dock_sns =")
    with pytest.raises(ConfigError, match="dock_sns"):
        load_settings(path)


def test_multiple_dock_sns(tmp_path: Path) -> None:
    path = _variant(
        tmp_path, "dock_sns = DOCK0000000001", "dock_sns = A1, B2 ,")
    assert load_settings(path).dock_sns == ("A1", "B2")


def test_no_pt_section(tmp_path: Path) -> None:
    path = _variant(tmp_path, "[pt:", "[other:")
    with pytest.raises(ConfigError, match="pt"):
        load_settings(path)


def test_keywords_must_cover_pt_classes(tmp_path: Path) -> None:
    path = _variant(tmp_path, "M=letter M", "")
    with pytest.raises(ConfigError, match="M"):
        load_settings(path)


def test_bad_interval(tmp_path: Path) -> None:
    path = _variant(tmp_path, "frame_interval = 60", "frame_interval = 0")
    with pytest.raises(ConfigError, match="frame_interval"):
        load_settings(path)


def test_missing_file(tmp_path: Path) -> None:
    with pytest.raises(ConfigError):
        load_settings(tmp_path / "nope.ini")


def test_pt_section_names_are_type_dirs() -> None:
    names = [m.name for m in load_settings(EXAMPLE).pt_models]
    assert names == ["draft_scale", "digits"]


def test_same_label_in_two_pt_sections_rejected(tmp_path: Path) -> None:
    path = _variant(tmp_path, "classes = draft_scale=draft_scale",
                    "classes = draft_scale=draft_scale, eight=8")
    with pytest.raises(ConfigError, match="8"):
        load_settings(path)


@pytest.mark.parametrize("name", ["a/b", "..", "a b"])
def test_pt_name_unusable_as_dir_rejected(tmp_path: Path,
                                          name: str) -> None:
    path = _variant(tmp_path, "[pt:digits]", f"[pt:{name}]")
    with pytest.raises(ConfigError, match="pt:"):
        load_settings(path)


@pytest.mark.parametrize("value", ["", "   "])
def test_empty_max_round_hours_means_no_limit(tmp_path: Path,
                                              value: str) -> None:
    path = _variant(tmp_path, "max_round_hours = 8",
                    f"max_round_hours ={value}")
    assert load_settings(path).max_round_hours is None


@pytest.mark.parametrize("value", ["0", "-1", "abc"])
def test_bad_max_round_hours_rejected(tmp_path: Path, value: str) -> None:
    path = _variant(tmp_path, "max_round_hours = 8",
                    f"max_round_hours = {value}")
    with pytest.raises(ConfigError, match="max_round_hours"):
        load_settings(path)
