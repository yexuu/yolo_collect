"""待传目录与 WebDAV 上传测试。"""
import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Tuple

import cv2
import numpy as np
import pytest
import requests

from app.uploader import WebDavUploader, remote_url, save_pair
from helpers import make_settings

DAY = datetime.date(2026, 12, 21)
BASE = "https://h/dav"


class FakeSession:
    """记录请求并按 handler 应答的假会话。"""

    def __init__(self, handler: Callable[..., Any]) -> None:
        self.calls: List[Tuple[str, str]] = []
        self.auth = None
        self._handler = handler

    def request(self, method: str, url: str, **kwargs: Any) -> Any:
        self.calls.append((method, url))
        return self._handler(method, url, kwargs)


def _reply(status: int, **headers: str) -> SimpleNamespace:
    return SimpleNamespace(status_code=status, headers=headers, text="")


def good_server() -> Callable[..., Any]:
    """行为正常的假服务端：记住 PUT 的大小，HEAD 时如实返回。"""
    sizes: Dict[str, int] = {}

    def handler(method: str, url: str, kwargs: dict) -> SimpleNamespace:
        if method == "MKCOL":
            return _reply(201)
        if method == "PUT":
            sizes[url] = len(kwargs["data"])
            return _reply(201)
        return _reply(200, **{"Content-Length": str(sizes[url])})
    return handler


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("app.uploader.time.sleep", lambda seconds: None)


@pytest.fixture
def outbox(tmp_path: Path) -> Path:
    """待传目录里放一对图（origin + compare）。"""
    box = tmp_path / "outbox"
    save_pair(box, DAY, "main_1_f60",
              np.zeros((48, 64, 3), np.uint8),
              np.zeros((48, 128, 3), np.uint8))
    return box


def _files(box: Path) -> List[str]:
    return sorted(p.relative_to(box).as_posix() for p in box.rglob("*.jpg"))


def _uploader(tmp_path: Path, handler: Callable[..., Any],
              base_url: str = BASE) -> Tuple[WebDavUploader, FakeSession]:
    session = FakeSession(handler)
    settings = make_settings(tmp_path, dav_base_url=base_url)
    return WebDavUploader(settings, session=session), session


def test_save_pair_layout(outbox: Path) -> None:
    assert _files(outbox) == ["20261221/compare/main_1_f60.jpg",
                              "20261221/origin/main_1_f60.jpg"]
    origin = cv2.imread(str(outbox / "20261221/origin/main_1_f60.jpg"))
    compare = cv2.imread(str(outbox / "20261221/compare/main_1_f60.jpg"))
    assert origin.shape == (48, 64, 3)
    assert compare.shape == (48, 128, 3)


def test_remote_url() -> None:
    rel = "20261221/origin/main_1_f60.jpg"
    want = "https://h/dav/yolo_collect/20261221/origin/main_1_f60.jpg"
    assert remote_url("https://h/dav/", "/yolo_collect", rel) == want
    assert remote_url("https://h/dav", "yolo_collect/", rel) == want
    assert remote_url("https://h/dav", "/", rel) == (
        "https://h/dav/20261221/origin/main_1_f60.jpg")


def test_flush_success_deletes_local(tmp_path: Path, outbox: Path) -> None:
    uploader, session = _uploader(tmp_path, good_server())
    assert uploader.flush(outbox) == (2, 0)
    assert _files(outbox) == []
    methods = [m for m, _ in session.calls]
    assert methods.index("MKCOL") < methods.index("PUT") < methods.index(
        "HEAD")
    assert ("PUT", f"{BASE}/yolo_collect/20261221/origin/main_1_f60.jpg"
            ) in session.calls
    # 三级目录各建一次，origin 与 compare 共用前两级
    assert methods.count("MKCOL") == 4


def test_flush_size_mismatch_keeps_file(tmp_path: Path,
                                        outbox: Path) -> None:
    def handler(method: str, url: str, kwargs: dict) -> SimpleNamespace:
        if method == "HEAD":
            return _reply(200, **{"Content-Length": "1"})
        return _reply(201)
    uploader, session = _uploader(tmp_path, handler)
    assert uploader.flush(outbox) == (0, 2)
    assert len(_files(outbox)) == 2
    assert [m for m, _ in session.calls].count("PUT") == 6


def test_flush_network_error_keeps_file(tmp_path: Path,
                                        outbox: Path) -> None:
    def handler(method: str, url: str, kwargs: dict) -> SimpleNamespace:
        raise requests.exceptions.ConnectionError("down")
    uploader, _ = _uploader(tmp_path, handler)
    assert uploader.flush(outbox) == (0, 2)
    assert len(_files(outbox)) == 2


def test_flush_retry_then_ok(tmp_path: Path, outbox: Path) -> None:
    good = good_server()
    failures = {"left": 2}

    def handler(method: str, url: str, kwargs: dict) -> SimpleNamespace:
        if method == "PUT" and failures["left"] > 0:
            failures["left"] -= 1
            raise requests.exceptions.Timeout("slow")
        return good(method, url, kwargs)
    uploader, _ = _uploader(tmp_path, handler)
    assert uploader.flush(outbox) == (2, 0)
    assert _files(outbox) == []


def test_flush_empty_base_url(tmp_path: Path, outbox: Path) -> None:
    uploader, session = _uploader(tmp_path, good_server(), base_url="")
    assert uploader.flush(outbox) == (0, 0)
    assert session.calls == []
    assert len(_files(outbox)) == 2


def test_mkcol_405_ok(tmp_path: Path, outbox: Path) -> None:
    good = good_server()

    def handler(method: str, url: str, kwargs: dict) -> SimpleNamespace:
        if method == "MKCOL":
            return _reply(405)
        return good(method, url, kwargs)
    uploader, _ = _uploader(tmp_path, handler)
    assert uploader.flush(outbox) == (2, 0)


def test_put_rejected_keeps_file(tmp_path: Path, outbox: Path) -> None:
    def handler(method: str, url: str, kwargs: dict) -> SimpleNamespace:
        return _reply(201 if method == "MKCOL" else 403)
    uploader, _ = _uploader(tmp_path, handler)
    assert uploader.flush(outbox) == (0, 2)
    assert len(_files(outbox)) == 2


def test_flush_missing_outbox(tmp_path: Path) -> None:
    uploader, session = _uploader(tmp_path, good_server())
    assert uploader.flush(tmp_path / "nope") == (0, 0)
    assert session.calls == []
