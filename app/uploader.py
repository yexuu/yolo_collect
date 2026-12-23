"""待传目录与 Cloudreve（WebDAV）上传。

图片先写到本地待传目录，上传并校验成功后才删除；上传失败的留在原处，
下次 flush 时补传。上传在主循环里顺序执行：图片很小、数量有限，
不值得为此引入并发。
"""
import datetime
import logging
import os
import time
from pathlib import Path
from typing import Optional, Set, Tuple
from urllib.parse import quote
from xml.etree import ElementTree

import cv2
import numpy as np
import requests

from app.config import Settings

logger = logging.getLogger(__name__)

JPEG_QUALITY = 95
MAX_FAILURE_STREAK = 3
# 201 新建；其余表示目录已存在（Cloudreve V3 实测会返回 405/409/301/302）
_MKCOL_OK = (201, 405, 409, 301, 302)
_PUT_OK = (200, 201, 204)
_PROPFIND_BODY = (
    '<?xml version="1.0" encoding="utf-8"?>'
    '<D:propfind xmlns:D="DAV:"><D:prop><D:getcontentlength/>'
    "</D:prop></D:propfind>")
_STATUS_HINTS = {
    401: "用户名或密码错误（需使用 WebDAV 专用密码，而非登录密码）",
    403: "WebDAV 账号为只读，或所在用户组未开启 WebDAV",
}


class UploadError(Exception):
    """服务端拒绝了请求，或上传后校验不通过。"""


def save_pair(outbox: Path, date: datetime.date, level: str, stem: str,
              origin: np.ndarray, compare: np.ndarray) -> None:
    """把原图和对比图写入待传目录。

    Args:
        outbox: 待传目录。
        date: 视频录制日期，决定 YYYYMMDD 子目录。
        level: 不一致的类型（draft_scale / digits），决定类型子目录。
        stem: 文件名（不含扩展名），形如 <视频名>_f<帧号>。
        origin: 原图（BGR）。
        compare: 对比图（BGR）。

    Raises:
        OSError: 编码或写入失败。
    """
    day = date.strftime("%Y%m%d")
    for kind, image in (("origin", origin), ("compare", compare)):
        path = outbox / day / level / kind / f"{stem}.jpg"
        path.parent.mkdir(parents=True, exist_ok=True)
        ok, buffer = cv2.imencode(
            ".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
        if not ok:
            raise OSError(f"图片编码失败：{path}")
        # 先写临时文件再改名，进程中途被杀也不会留下半张 jpg 被上传
        tmp = path.with_suffix(".tmp")
        tmp.write_bytes(buffer.tobytes())
        if tmp.stat().st_size != len(buffer):
            raise OSError(f"图片写入不完整：{path}")
        os.replace(tmp, path)


def remote_url(base_url: str, root_dir: str, rel: str) -> str:
    """拼出远程地址，路径各段做 URL 编码且不产生重复的斜杠。

    Args:
        base_url: WebDAV 根地址。
        root_dir: 远程根目录。
        rel: 相对待传目录的路径（正斜杠）。

    Returns:
        完整的远程地址。
    """
    parts = [p for p in f"{root_dir}/{rel}".split("/") if p]
    return base_url.rstrip("/") + "/" + "/".join(quote(p) for p in parts)


class WebDavUploader:
    """把待传目录里的图片上传到 Cloudreve。"""

    def __init__(self, settings: Settings,
                 session: Optional[requests.Session] = None) -> None:
        """初始化。

        Args:
            settings: 运行配置。
            session: HTTP 会话；None 时新建（测试可注入假会话）。
        """
        self._settings = settings
        self._session = session or requests.Session()
        self._session.auth = (settings.dav_username, settings.dav_password)
        self._made_dirs: Set[str] = set()

    def _request(self, method: str, url: str, **kwargs) -> requests.Response:
        """发一个带超时的请求，不跟随重定向。

        跟随重定向时 PUT 会被改成 GET 并可能拿到 200（如登录页），
        从而把没传上去的文件误判为成功。
        """
        return self._session.request(
            method, url, timeout=self._settings.dav_timeout,
            allow_redirects=False, **kwargs)

    def _remote_size(self, url: str) -> Optional[int]:
        """查询远程文件大小；查不到返回 None。

        先用 HEAD；Cloudreve V3 会压缩 HEAD 响应使 Content-Length 失真，
        所以声明 identity，仍被压缩或没有长度时改用 PROPFIND。

        Raises:
            requests.exceptions.RequestException: 网络异常。
        """
        head = self._request(
            "HEAD", url, headers={"Accept-Encoding": "identity"})
        length = head.headers.get("Content-Length")
        if (head.status_code == 200 and length is not None
                and not head.headers.get("Content-Encoding")):
            return int(length)
        resp = self._request(
            "PROPFIND", url, data=_PROPFIND_BODY,
            headers={"Depth": "0", "Content-Type": "application/xml",
                     "Accept-Encoding": "identity"})
        if resp.status_code != 207:
            return None
        try:
            node = ElementTree.fromstring(resp.text).find(
                ".//{DAV:}getcontentlength")
        except ElementTree.ParseError:
            return None
        text = (node.text or "").strip() if node is not None else ""
        return int(text) if text.isdigit() else None

    def _ensure_dirs(self, rel_dir: str) -> None:
        """逐级创建远程目录，已建过的不再请求。

        Raises:
            UploadError: 服务端拒绝创建。
            requests.exceptions.RequestException: 网络异常。
        """
        s = self._settings
        parts = [p for p in f"{s.dav_root_dir}/{rel_dir}".split("/") if p]
        for depth in range(1, len(parts) + 1):
            url = remote_url(s.dav_base_url, "", "/".join(parts[:depth]))
            if url in self._made_dirs:
                continue
            status = self._request("MKCOL", url).status_code
            if status not in _MKCOL_OK:
                raise UploadError(
                    f"创建远程目录失败（状态码 {status}）"
                    f"{_STATUS_HINTS.get(status, '')}：{url}")
            self._made_dirs.add(url)

    def _upload(self, path: Path, rel: str) -> None:
        """上传一个文件并校验远程大小。

        Raises:
            UploadError: 服务端拒绝、大小不一致或无法确认大小。
            requests.exceptions.RequestException: 网络异常。
            OSError: 本地文件读取失败。
        """
        s = self._settings
        self._ensure_dirs(os.path.dirname(rel))
        url = remote_url(s.dav_base_url, s.dav_root_dir, rel)
        data = path.read_bytes()
        status = self._request("PUT", url, data=data).status_code
        if status not in _PUT_OK:
            raise UploadError(
                f"上传失败（状态码 {status}）"
                f"{_STATUS_HINTS.get(status, '')}：{url}")
        # 确认不了远程大小就当作失败，保留本地文件，宁可重传不可丢图
        size = self._remote_size(url)
        if size is None:
            raise UploadError(f"上传后无法确认远程文件大小：{url}")
        if size != len(data):
            raise UploadError(
                f"远程大小 {size} 与本地 {len(data)} 不一致：{url}")

    def _upload_with_retry(self, path: Path, rel: str) -> bool:
        """带重试地上传一个文件，返回是否成功；不向外抛异常。"""
        retries = self._settings.dav_retries
        for attempt in range(1, retries + 1):
            try:
                self._upload(path, rel)
                return True
            except (requests.exceptions.RequestException, UploadError,
                    OSError, ValueError) as exc:
                logger.warning("上传 %s 第 %d/%d 次失败：%s: %s",
                               rel, attempt, retries,
                               type(exc).__name__, exc)
                if attempt < retries:
                    time.sleep(2 ** (attempt - 1))
        logger.error("上传 %s 失败，文件保留在待传目录，下次运行补传", rel)
        return False

    def flush(self, outbox: Path) -> Tuple[int, int]:
        """上传待传目录下的全部图片，成功的删除本地文件。

        Args:
            outbox: 待传目录。

        Returns:
            (成功数, 仍留在待传目录的数量)。未配置 base_url 时不上传，
            返回 (0, 0)。连续 MAX_FAILURE_STREAK 个文件失败即停止本次
            上传，避免服务器不可用时把检测时间耗在重试上。
        """
        files = sorted(outbox.rglob("*.jpg")) if outbox.is_dir() else []
        if not files:
            return 0, 0
        if not self._settings.dav_base_url:
            logger.warning(
                "未配置 [cloudreve] base_url，%d 张图片留在 %s，未上传",
                len(files), outbox)
            return 0, 0
        ok = streak = 0
        for path in files:
            rel = path.relative_to(outbox).as_posix()
            if self._upload_with_retry(path, rel):
                path.unlink()
                ok += 1
                streak = 0
                continue
            streak += 1
            if streak >= MAX_FAILURE_STREAK:
                logger.error("连续 %d 个文件上传失败，服务器可能不可用，"
                             "本次不再继续，其余留到下次补传", streak)
                break
        failed = len(files) - ok
        logger.info("上传完成：成功 %d，未传 %d", ok, failed)
        return ok, failed
