"""单轮编排：找视频、抽帧、两侧识别、比对、落盘、上传、记账。"""
import datetime
import logging
import os
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np

from app.compare import match_boxes
from app.config import Settings
from app.dedup import Deduper
from app.discovery import Video, find_videos
from app.pt_detector import PtDetector
from app.render import render_compare
from app.sampler import VideoError, iter_frames
from app.schema import Box, VlxResult
from app.state import ProcessedStore
from app.uploader import WebDavUploader, save_pair
from app.vlx_seek import VlxDead, VlxSeek

logger = logging.getLogger(__name__)


@dataclass
class RoundStats:
    """一轮的统计。

    Attributes:
        videos: 处理完的视频数。
        frames: 抽样帧数。
        skipped: 其中画面与上一个已检测帧几乎相同、未送检测的帧数。
        mismatches: 不一致帧数（含 VLX 截断/报错的帧）。
        flagged: 其中 VLX 截断或报错的帧数。
        deduped: 因与上一张相似而未上传的不一致帧数。
        uploaded: 本轮上传成功的图片数。
        upload_failed: 最近一次上传后仍留在待传目录的图片数。
        paused: 是否因超过时长上限而暂停。
        remaining: 暂停时尚未处理的视频数。
    """

    videos: int = 0
    frames: int = 0
    skipped: int = 0
    mismatches: int = 0
    flagged: int = 0
    deduped: int = 0
    uploaded: int = 0
    upload_failed: int = 0
    paused: bool = False
    remaining: int = 0


Counts = Tuple[int, int, int, int, int]


def _save_levels(video: Video, settings: Settings, index: int,
                 frame: np.ndarray, pt_boxes: List[Box],
                 result: VlxResult, dedupers: Dict[str, Deduper],
                 outbox: Path) -> Tuple[bool, bool, bool]:
    """每个 pt 模型是一个类型，各自比对；只保存 pt 漏检的帧。

    类型名即配置段 [pt:<名称>] 的名称，该类型只看这个 pt 的 classes
    映射到的统一类别。只有 VLX-Seek 识别出来、pt 侧没有匹配框的才
    保存；pt 有而 VLX-Seek 没有的不保存，截断/报错的帧也按同一规则。
    每个类型目录里的对比图只画该类型的框；去重按类型分别进行。

    Returns:
        (该帧是否不一致, 是否有类型该保存, 是否至少存了一组图)。

    Raises:
        OSError: 图片写入失败。
    """
    mismatch = wanted = saved = False
    for model in settings.pt_models:
        level = model.name
        labels = set(model.classes.values())
        pt = [b for b in pt_boxes if b.label in labels]
        vlx = [b for b in result.boxes if b.label in labels]
        match = match_boxes(pt, vlx, settings.iou_threshold)
        mismatch = mismatch or not match.consistent
        if all(match.vlx_matched):
            continue
        wanted = True
        if not dedupers[level].should_upload(video.name, frame):
            continue
        compare = render_compare(frame, pt, vlx, match, result.flag)
        save_pair(outbox, video.date, level, f"{video.name}_f{index}",
                  frame, compare)
        saved = True
    return mismatch or result.flag is not None, wanted, saved


def _process_video(video: Video, settings: Settings, pt: PtDetector,
                   vlx: VlxSeek, outbox: Path) -> Counts:
    """处理一个视频，把放行的 pt 漏检帧写入 outbox 指定的目录。

    两侧识别用的是同一个帧对象，中间不落盘、不重新编码。画面与上一个
    已检测帧几乎相同的抽样帧直接跳过，不送检测（VLX-Seek 单帧要几秒，
    静止画面反复检测只是浪费时间）。

    Returns:
        (抽样帧数, 不一致帧数, 其中截断/报错帧数, 该保存但被去重
        拦下、一组图都没存的帧数, 画面重复未送检测的帧数)。

    Raises:
        VideoError: 视频打不开、解码失败或一帧都没有。
        VlxDead: VLX-Seek 子进程不可用。
        OSError: 图片写入失败。
    """
    dedupers = {model.name: Deduper(settings.hamming_threshold)
                for model in settings.pt_models}
    seen = Deduper(settings.hamming_threshold)
    frames = mismatches = flagged = deduped = skipped = 0
    for index, frame in iter_frames(video.path, settings.frame_interval):
        frames += 1
        if not seen.should_upload(video.name, frame):
            skipped += 1
            continue
        pt_boxes = pt.predict(frame)
        result = vlx.predict(frame, settings.vlx_keywords)
        mismatch, wanted, saved = _save_levels(
            video, settings, index, frame, pt_boxes, result, dedupers,
            outbox)
        mismatches += mismatch
        flagged += result.flag is not None
        deduped += wanted and not saved
    if frames == 0:
        raise VideoError(f"视频里没有可解码的帧：{video.path}")
    return frames, mismatches, flagged, deduped, skipped


def _flush(uploader: WebDavUploader, outbox: Path,
           stats: RoundStats) -> None:
    """上传待传目录并更新统计。"""
    ok, failed = uploader.flush(outbox)
    stats.uploaded += ok
    stats.upload_failed = failed


def _record(stats: RoundStats, video: Video, counts: Counts) -> None:
    """把一个视频的统计并入本轮统计并记日志。"""
    frames, mismatches, flagged, deduped, skipped = counts
    stats.videos += 1
    stats.frames += frames
    stats.skipped += skipped
    stats.mismatches += mismatches
    stats.flagged += flagged
    stats.deduped += deduped
    logger.info("完成 %s：抽样 %d 帧（画面重复跳过 %d），不一致 %d"
                "（截断/报错 %d），去重拦下 %d", video.rel, frames,
                skipped, mismatches, flagged, deduped)


def _promote(staging: Path, outbox: Path) -> None:
    """把暂存目录里的图片移入待传目录。

    Raises:
        OSError: 移动失败。
    """
    for src in sorted(staging.rglob("*.jpg")):
        dst = outbox / src.relative_to(staging)
        dst.parent.mkdir(parents=True, exist_ok=True)
        os.replace(src, dst)


def _try_video(video: Video, settings: Settings, pt: PtDetector,
               vlx: VlxSeek, vlx_factory: Callable[[], VlxSeek],
               staging: Path) -> Tuple[Optional[Counts], VlxSeek, bool]:
    """处理一个视频，图片先写暂存目录；出错只影响这一个视频。

    VLX-Seek 子进程失效时重启并重做一次，再次失效则放弃该视频。

    Returns:
        (统计或 None, 当前可用的 VLX-Seek, 是否因子进程两次失效而放弃)。

    Raises:
        VlxDead: 子进程重启失败。
        OSError: 图片写入失败（如磁盘满），继续跑没有意义。
    """
    for attempt in (1, 2):
        shutil.rmtree(staging, ignore_errors=True)
        try:
            return _process_video(video, settings, pt, vlx, staging), \
                vlx, False
        except VlxDead as exc:
            logger.error("VLX-Seek 子进程失效（%s 第 %d 次），重启：%s",
                         video.rel, attempt, exc)
            vlx.close()
            vlx = vlx_factory()
        except (VideoError, RuntimeError, cv2.error) as exc:
            logger.error("视频处理失败，已跳过（下一轮会重试）：%s：%s: %s",
                         video.rel, type(exc).__name__, exc)
            return None, vlx, False
    logger.error("%s 两次让 VLX-Seek 子进程失效，已跳过", video.rel)
    return None, vlx, True


def _run_videos(settings: Settings, pending: List[Video], pt: PtDetector,
                vlx_factory: Callable[[], VlxSeek],
                uploader: WebDavUploader, store: ProcessedStore,
                stats: RoundStats,
                over_budget: Callable[[], bool]) -> None:
    """逐个处理待处理视频；结束时关闭子进程以释放显存。

    Raises:
        VlxDead: 子进程重启失败，或连续两个视频都因它失效而放弃
            （说明问题在 VLX-Seek 本身而不在某个视频）。
    """
    outbox = settings.data_dir / "outbox"
    staging = settings.data_dir / "staging"
    vlx = vlx_factory()
    dead_streak = 0
    try:
        for index, video in enumerate(pending):
            if over_budget():
                stats.paused = True
                stats.remaining = len(pending) - index
                logger.warning("本轮已超过时长上限，暂停；剩余 %d 个视频"
                               "留到下一轮处理", stats.remaining)
                return
            counts, vlx, gave_up = _try_video(
                video, settings, pt, vlx, vlx_factory, staging)
            if gave_up:
                dead_streak += 1
                if dead_streak >= 2:
                    raise VlxDead("连续两个视频都让 VLX-Seek 子进程失效")
            if counts is None:
                continue
            dead_streak = 0
            _promote(staging, outbox)
            # 先记账再上传：上传很慢时进程被重启也不会重做这个视频
            store.add(video.rel, counts[0], counts[1])
            _record(stats, video, counts)
            _flush(uploader, outbox, stats)
    finally:
        vlx.close()
        shutil.rmtree(staging, ignore_errors=True)


def run_round(settings: Settings, max_date: Optional[datetime.date],
              max_hours: Optional[float] = None,
              pt_factory: Optional[Callable[[], PtDetector]] = None,
              vlx_factory: Optional[Callable[[], VlxSeek]] = None,
              uploader: Optional[WebDavUploader] = None,
              clock: Callable[[], float] = time.monotonic) -> RoundStats:
    """跑一轮检测。

    Args:
        settings: 运行配置。
        max_date: 只处理录制日期不晚于该日的视频；None 表示全部。
        max_hours: 本轮时长上限（小时）。超过后在视频之间暂停，剩余
            视频没有已处理记录，下一轮自动接着处理；None 表示不限。
        pt_factory: 构造 pt 检测器；None 时按配置构造。
        vlx_factory: 构造 VLX-Seek 封装；None 时按配置构造。
        uploader: 上传器；None 时按配置构造。
        clock: 单调时钟，测试可注入。

    Returns:
        本轮统计。

    Raises:
        VlxDead: VLX-Seek 子进程无法启动，或连续两个视频都让它失效。
        ConfigError: pt 权重文件不存在。
        OSError: 视频根目录不可读，或数据目录写入失败。
    """
    started = clock()
    stats = RoundStats()
    uploader = uploader or WebDavUploader(settings)
    _flush(uploader, settings.data_dir / "outbox", stats)
    store = ProcessedStore(settings.data_dir / "processed.jsonl")
    found = find_videos(settings.video_root, settings.dock_sns, max_date,
                        time.time())
    pending = [v for v in found if not store.contains(v.rel)]
    logger.info("找到 %d 个符合条件的视频，其中 %d 个待处理",
                len(found), len(pending))
    if not pending:
        return stats
    pt = pt_factory() if pt_factory else PtDetector(settings.pt_models)
    make_vlx = vlx_factory or (lambda: VlxSeek(settings))

    def over_budget() -> bool:
        return (max_hours is not None
                and clock() - started > max_hours * 3600)

    _run_videos(settings, pending, pt, make_vlx, uploader, store, stats,
                over_budget)
    logger.info("本轮结束：%s", stats)
    return stats
