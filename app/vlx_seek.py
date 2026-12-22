"""VLX-Seek 侧检测：在独立子进程里推理，本进程只负责收发与结果映射。

为什么用子进程：VLX-Seek 要求 transformers 5.x，与主环境的依赖装不进
同一个环境。子进程用配置项 [vlx] python 指向的解释器运行
vlx_worker.py，协议见该文件。
"""
import json
import logging
import os
import queue
import subprocess
import threading
from pathlib import Path
from typing import IO, Dict, Iterable, List, Optional

import cv2
import numpy as np

from app.config import Settings
from app.schema import Box, VlxResult

logger = logging.getLogger(__name__)

WORKER_SCRIPT = Path(__file__).with_name("vlx_worker.py")
CLOSE_TIMEOUT = 15          # 秒，等子进程自行退出的上限
LOG_TAIL_CHARS = 800


class VlxDead(RuntimeError):
    """VLX-Seek 子进程无法启动、已退出或失去响应。"""


def pick_lang(texts: Iterable[str]) -> str:
    """关键词里有中文就用中文提示模板，否则用英文。"""
    has_cjk = any("一" <= ch <= "鿿" for t in texts for ch in t)
    return "zh" if has_cjk else "en"


def _build_command(settings: Settings) -> List[str]:
    """按配置构造子进程命令。

    子进程启动后会切换工作目录，所以路径一律转成绝对路径；
    解释器路径不解析符号链接，否则会绕过虚拟环境。

    Raises:
        VlxDead: 解释器、代码或权重路径不存在。
    """
    paths = [settings.vlx_python, settings.vlx_repo_dir,
             settings.vlx_model_dir, settings.vlx_wedetect]
    for path in paths:
        if not path.exists():
            raise VlxDead(f"VLX-Seek 配置路径不存在：{path}")
    python, repo, model_dir, wedetect = (os.path.abspath(p) for p in paths)
    return [python, str(WORKER_SCRIPT),
            "--repo", repo, "--model-dir", model_dir,
            "--wedetect", wedetect,
            "--max-new-tokens", str(settings.vlx_max_new_tokens)]


class VlxSeek:
    """VLX-Seek 推理封装；构造时启动子进程并等它加载完模型。"""

    def __init__(self, settings: Settings,
                 command: Optional[List[str]] = None) -> None:
        """启动子进程并等待就绪。

        Args:
            settings: 运行配置。
            command: 子进程命令；None 时按配置构造（测试可注入假进程）。

        Raises:
            VlxDead: 配置路径缺失、启动失败或加载超时。
        """
        self._request_timeout = settings.vlx_request_timeout
        command = command or _build_command(settings)
        self._log_path = settings.data_dir / "vlx_worker.log"
        self._log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log: IO[bytes] = open(self._log_path, "ab")
        # 关闭进度条，避免日志被刷屏
        env = dict(os.environ, TQDM_DISABLE="1",
                   HF_HUB_DISABLE_PROGRESS_BARS="1")
        logger.info("启动 VLX-Seek 子进程：%s", " ".join(command))
        try:
            self._proc = subprocess.Popen(
                command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=self._log, env=env)
        except OSError as exc:
            self._log.close()
            raise VlxDead(f"启动 VLX-Seek 子进程失败：{exc}") from exc
        self._lines: "queue.Queue[Optional[bytes]]" = queue.Queue()
        threading.Thread(
            target=self._pump, name="vlx-reader", daemon=True).start()
        try:
            self._read(settings.vlx_ready_timeout)
        except VlxDead:
            self.close()
            raise
        logger.info("VLX-Seek 子进程就绪")

    def _pump(self) -> None:
        """读线程：把子进程回复逐行放入队列，管道关闭时放入 None。"""
        for line in self._proc.stdout:
            self._lines.put(line)
        self._lines.put(None)

    def _log_tail(self) -> str:
        """返回子进程日志末尾，用于拼进错误信息。"""
        if not self._log.closed:
            self._log.flush()
        try:
            text = self._log_path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return ""
        return text[-LOG_TAIL_CHARS:].strip()

    def _dead(self) -> VlxDead:
        """构造“子进程已退出”的异常，带退出码与日志末尾。"""
        try:
            code = self._proc.wait(timeout=CLOSE_TIMEOUT)
        except subprocess.TimeoutExpired:
            code = None
        return VlxDead(
            f"VLX-Seek 子进程已退出（退出码 {code}）：{self._log_tail()}")

    def _read(self, timeout: float) -> dict:
        """读一条回复。

        Raises:
            VlxDead: 超时、子进程退出或回复不是合法 JSON。
        """
        try:
            line = self._lines.get(timeout=timeout)
        except queue.Empty:
            self._proc.kill()
            raise VlxDead(
                f"VLX-Seek 子进程 {timeout:.0f} 秒内无回复，已终止") from None
        if line is None:
            self._lines.put(None)       # 之后的请求同样要报已退出
            raise self._dead()
        try:
            return json.loads(line)
        except ValueError as exc:
            self._proc.kill()           # 协议已错位，后续回复不可信
            raise VlxDead(f"VLX-Seek 回复无法解析：{line!r}") from exc

    def _request(self, header: dict, data: bytes) -> dict:
        """发送一帧并取回原始回复。

        Raises:
            VlxDead: 子进程已退出或超时。
        """
        if self._proc.poll() is not None:
            raise self._dead()
        payload = json.dumps(header, ensure_ascii=False).encode("utf-8")
        try:
            self._proc.stdin.write(payload + b"\n" + data)
            self._proc.stdin.flush()
        except (OSError, ValueError) as exc:
            raise self._dead() from exc
        return self._read(self._request_timeout)

    def predict(self, frame: np.ndarray,
                keywords: Dict[str, str]) -> VlxResult:
        """识别一帧：全部关键词一次查询，返回的类别名映射回统一类别名。

        Args:
            frame: BGR 图像。
            keywords: 统一类别名 -> VLX 关键词。

        Returns:
            识别结果。输出被截断时 flag 为 "truncated"；该帧推理报错
            或回复格式不对时 flag 为 "error" 且没有框。

        Raises:
            VlxDead: 子进程不可用。
        """
        height, width = frame.shape[:2]
        categories = list(keywords.values())
        header = {"width": width, "height": height,
                  "categories": categories, "lang": pick_lang(categories)}
        reply = self._request(
            header, cv2.cvtColor(frame, cv2.COLOR_BGR2RGB).tobytes())
        if "error" in reply:
            logger.warning("VLX-Seek 单帧推理失败：%s", reply["error"])
            return VlxResult([], "error")
        by_keyword = {kw.strip().lower(): label
                      for label, kw in keywords.items()}
        boxes: List[Box] = []
        strangers = set()
        try:
            for item in reply["boxes"]:
                name = str(item["label"]).strip()
                label = by_keyword.get(name.lower())
                if label is None:
                    strangers.add(name)
                    continue
                x1, y1, x2, y2 = (float(v) for v in item["box"])
                boxes.append(Box(label, (x1, y1, x2, y2)))
        except (KeyError, TypeError, ValueError) as exc:
            logger.warning("VLX-Seek 回复格式不对：%s: %s",
                           type(exc).__name__, exc)
            return VlxResult([], "error")
        if strangers:
            logger.warning("VLX-Seek 返回了未请求的类别，已丢弃：%s",
                           "、".join(sorted(strangers)))
        return VlxResult(boxes, "truncated" if reply.get("truncated")
                         else None)

    def close(self) -> None:
        """结束子进程，释放其显存；可重复调用。"""
        if self._proc.poll() is None:
            try:
                self._proc.stdin.close()
            except OSError:
                pass                    # 管道已断，子进程正在退出
            try:
                self._proc.wait(timeout=CLOSE_TIMEOUT)
            except subprocess.TimeoutExpired:
                logger.warning("VLX-Seek 子进程未按时退出，强制终止")
                self._proc.kill()
                self._proc.wait()
            logger.info("VLX-Seek 子进程已退出")
        self._log.close()
