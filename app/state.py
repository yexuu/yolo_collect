"""已处理视频记录：JSON Lines 文件，一行一个视频，只追加。"""
import datetime
import json
import logging
from pathlib import Path
from typing import Set

logger = logging.getLogger(__name__)


class ProcessedStore:
    """记录哪些视频已处理完，避免重复处理。"""

    def __init__(self, path: Path) -> None:
        """加载已有记录。

        Args:
            path: 记录文件路径；不存在时视为没有记录。

        Raises:
            OSError: 文件存在但无法读取。
        """
        self._path = path
        self._done: Set[str] = set()
        if not path.exists():
            return
        with open(path, encoding="utf-8") as fh:
            for number, line in enumerate(fh, 1):
                if not line.strip():
                    continue
                try:
                    self._done.add(json.loads(line)["rel"])
                except (ValueError, KeyError, TypeError):
                    logger.warning(
                        "已处理记录 %s 第 %d 行损坏，已跳过", path, number)

    def contains(self, rel: str) -> bool:
        """该视频是否已处理过。"""
        return rel in self._done

    def add(self, rel: str, frames: int, mismatches: int) -> None:
        """记下一个处理完的视频。

        Args:
            rel: 视频相对根目录的路径。
            frames: 抽样帧数。
            mismatches: 不一致帧数。

        Raises:
            OSError: 写入失败。
        """
        record = {
            "rel": rel,
            "finished_at": datetime.datetime.now().isoformat(
                timespec="seconds"),
            "frames": frames,
            "mismatches": mismatches,
        }
        self._path.parent.mkdir(parents=True, exist_ok=True)
        with open(self._path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        self._done.add(rel)
