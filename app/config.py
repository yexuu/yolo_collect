"""读取 ini 配置并校验，产出不可变的 Settings。"""
import configparser
import datetime
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple, TypeVar

T = TypeVar("T", int, float)
PT_PREFIX = "pt:"
_TYPE_NAME = re.compile(r"[\w-]+")


class ConfigError(Exception):
    """配置缺失或不合法。"""


@dataclass(frozen=True)
class PtModel:
    """一个 YOLO 权重及其类别映射。

    Attributes:
        name: 配置段名里的名字，仅用于日志。
        path: pt 文件路径。
        conf: 置信度阈值。
        classes: pt 类别名 -> 统一类别名。
    """

    name: str
    path: Path
    conf: float
    classes: Dict[str, str]


@dataclass(frozen=True)
class Settings:
    """全部运行配置，字段含义见 config/config.example.ini。"""

    video_root: Path
    data_dir: Path
    dock_sns: Tuple[str, ...]
    frame_interval: int
    run_time: Optional[datetime.time]
    max_round_hours: Optional[float]
    iou_threshold: float
    pt_models: Tuple[PtModel, ...]
    vlx_repo_dir: Path
    vlx_model_dir: Path
    vlx_wedetect: Path
    vlx_python: Path
    vlx_ready_timeout: float
    vlx_request_timeout: float
    vlx_max_new_tokens: int
    vlx_keywords: Dict[str, str]
    dav_base_url: str
    dav_username: str
    dav_password: str
    dav_root_dir: str
    dav_timeout: float
    dav_retries: int
    hamming_threshold: int


def parse_run_time(text: str) -> Optional[datetime.time]:
    """解析每日执行时间。

    Args:
        text: "HH:MM"，兼容全角冒号；空白表示不定时。

    Returns:
        执行时间；不定时返回 None。

    Raises:
        ConfigError: 格式或取值不合法。
    """
    text = text.replace("：", ":").strip()
    if not text:
        return None
    try:
        hour, minute = (int(part) for part in text.split(":"))
        return datetime.time(hour, minute)
    except ValueError as exc:
        raise ConfigError(
            f"[schedule] run_time 应为 HH:MM，实际为 {text!r}") from exc


def _get(cp: configparser.ConfigParser, section: str, key: str) -> str:
    """取一个配置项的字符串值。

    Raises:
        ConfigError: 段或键不存在。
    """
    try:
        return cp.get(section, key).strip()
    except (configparser.NoSectionError, configparser.NoOptionError) as exc:
        raise ConfigError(f"缺少配置项 [{section}] {key}") from exc


def _num(cp: configparser.ConfigParser, section: str, key: str,
         cast: Callable[[str], T], minimum: float) -> T:
    """取一个数值配置项并检查下限。

    Raises:
        ConfigError: 不是数字或小于下限。
    """
    raw = _get(cp, section, key)
    try:
        value = cast(raw)
    except ValueError as exc:
        raise ConfigError(
            f"[{section}] {key} 应为数字，实际为 {raw!r}") from exc
    if value < minimum:
        raise ConfigError(
            f"[{section}] {key} 不能小于 {minimum}，实际为 {raw}")
    return value


def _pairs(text: str, where: str) -> Dict[str, str]:
    """解析逗号（或换行）分隔的 "左=右" 列表。

    Raises:
        ConfigError: 某一项不是 "左=右" 形式。
    """
    result: Dict[str, str] = {}
    for item in text.replace("\n", ",").split(","):
        item = item.strip()
        if not item:
            continue
        left, sep, right = (part.strip() for part in item.partition("="))
        if not (sep and left and right):
            raise ConfigError(f"{where} 的 {item!r} 应为 '左=右' 形式")
        result[left] = right
    return result


def _load_pt_models(cp: configparser.ConfigParser) -> Tuple[PtModel, ...]:
    """读取全部 [pt:<名>] 段。

    Raises:
        ConfigError: 一个 pt 段都没有，或某段不合法。
    """
    models = []
    for section in cp.sections():
        if not section.startswith(PT_PREFIX):
            continue
        classes = _pairs(_get(cp, section, "classes"),
                         f"[{section}] classes")
        if not classes:
            raise ConfigError(f"[{section}] classes 不能为空")
        models.append(PtModel(
            name=section[len(PT_PREFIX):],
            path=Path(_get(cp, section, "path")),
            conf=_num(cp, section, "conf", float, 0.0),
            classes=classes))
    if not models:
        raise ConfigError("至少需要一个 [pt:<名称>] 配置段")
    _check_pt_types(models)
    return tuple(models)


def _check_pt_types(models: List[PtModel]) -> None:
    """pt 段名同时是上传时的类型目录名，统一类别只能属于一个类型。

    Raises:
        ConfigError: 段名不能当目录名，或同一统一类别出现在两个段里。
    """
    owner: Dict[str, str] = {}
    for model in models:
        if not _TYPE_NAME.fullmatch(model.name):
            raise ConfigError(
                f"[pt:{model.name}] 的名称会用作上传目录名，只能包含"
                "字母、数字、汉字、下划线和连字符")
        for label in set(model.classes.values()):
            if label in owner:
                raise ConfigError(
                    f"统一类别 {label!r} 同时出现在 [pt:{owner[label]}] "
                    f"和 [pt:{model.name}]，一个类别只能属于一个类型")
            owner[label] = model.name


def _load_keywords(cp: configparser.ConfigParser,
                   models: Tuple[PtModel, ...]) -> Dict[str, str]:
    """读取 VLX 关键词，并确认覆盖了 pt 侧用到的全部统一类别。

    Raises:
        ConfigError: 有统一类别没有对应的关键词。
    """
    keywords = _pairs(_get(cp, "vlx", "keywords"), "[vlx] keywords")
    used = {label for m in models for label in m.classes.values()}
    missing = sorted(used - set(keywords))
    if missing:
        raise ConfigError(
            "[vlx] keywords 缺少这些类别的关键词：" + "、".join(missing))
    return keywords


def load_settings(path: Path) -> Settings:
    """读取并校验配置文件。

    Args:
        path: ini 文件路径。

    Returns:
        校验通过的配置。

    Raises:
        ConfigError: 文件不存在、无法解析或内容不合法。
    """
    cp = configparser.ConfigParser(interpolation=None)
    try:
        with open(path, encoding="utf-8") as fh:
            cp.read_file(fh)
    except (OSError, configparser.Error) as exc:
        raise ConfigError(f"无法读取配置文件 {path}：{exc}") from exc
    dock_sns = tuple(
        sn.strip() for sn in _get(cp, "paths", "dock_sns").split(",")
        if sn.strip())
    if not dock_sns:
        raise ConfigError("[paths] dock_sns 至少要配置一个机场编号")
    iou = _num(cp, "compare", "iou_threshold", float, 0.0)
    if not 0 < iou <= 1:
        raise ConfigError(f"[compare] iou_threshold 应在 (0, 1]，实际为 {iou}")
    # 留空表示不限时长：一轮一直跑到所有待处理视频检测完
    hours = None
    if _get(cp, "schedule", "max_round_hours"):
        hours = _num(cp, "schedule", "max_round_hours", float, 0.0)
        if hours <= 0:
            raise ConfigError("[schedule] max_round_hours 必须大于 0")
    models = _load_pt_models(cp)
    return Settings(
        video_root=Path(_get(cp, "paths", "video_root")),
        data_dir=Path(_get(cp, "paths", "data_dir")),
        dock_sns=dock_sns,
        frame_interval=_num(cp, "sample", "frame_interval", int, 1),
        run_time=parse_run_time(_get(cp, "schedule", "run_time")),
        max_round_hours=hours,
        iou_threshold=iou,
        pt_models=models,
        vlx_repo_dir=Path(_get(cp, "vlx", "repo_dir")),
        vlx_model_dir=Path(_get(cp, "vlx", "model_dir")),
        vlx_wedetect=Path(_get(cp, "vlx", "wedetect")),
        vlx_python=Path(_get(cp, "vlx", "python")),
        vlx_ready_timeout=_num(cp, "vlx", "ready_timeout", float, 1),
        vlx_request_timeout=_num(cp, "vlx", "request_timeout", float, 1),
        vlx_max_new_tokens=_num(cp, "vlx", "max_new_tokens", int, 1),
        vlx_keywords=_load_keywords(cp, models),
        dav_base_url=_get(cp, "cloudreve", "base_url").rstrip("/"),
        dav_username=_get(cp, "cloudreve", "username"),
        dav_password=_get(cp, "cloudreve", "password"),
        dav_root_dir=_get(cp, "cloudreve", "root_dir"),
        dav_timeout=_num(cp, "cloudreve", "timeout", float, 1),
        dav_retries=_num(cp, "cloudreve", "retries", int, 1),
        hamming_threshold=_num(cp, "dedup", "hamming_threshold", int, 0))
