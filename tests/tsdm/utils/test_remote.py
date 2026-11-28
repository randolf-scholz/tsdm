r"""Tests for :mod:`tsdm.utils.remote`."""

from functools import partial
from pathlib import Path
from typing import Any
from zipfile import ZipFile

import pytest
from httpx2 import Client, MockTransport, Request, Response

from tsdm.utils import remote


def test_download_disables_read_timeout(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    r"""Downloads keep reading while a slow server is making progress."""
    captured_timeout: dict[str, Any] = {}

    def handler(request: Request) -> Response:
        captured_timeout.update(request.extensions["timeout"])
        return Response(200, content=b"test payload")

    monkeypatch.setattr(
        remote, "Client", partial(Client, transport=MockTransport(handler))
    )
    target = tmp_path / "data"
    remote.download("https://example.com/data", target)

    assert target.read_bytes() == b"test payload"
    expected_timeout = {
        "connect": 10,
        "read": None,
        "write": 10,
        "pool": 10,
    }
    assert captured_timeout == expected_timeout


def test_download_directory_visits_each_in_scope_listing_once(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    r"""Fetch only directory listings within the root and skip repeated links."""
    contents = {
        "/data/": b"""
            <a href="nested/?view=one">Nested directory</a>
            <a href="nested/#duplicate">Same directory</a>
            <a href="?view=two">Same root</a>
            <a href="https://outside.example/data/">Other origin</a>
            <a href="/outside/">Other directory</a>
            <a href="%2e%2e/outside/">Encoded parent directory</a>
        """,
        "/data/nested/": b'<a href="../">Parent</a><a href="file">File</a>',
        "/data/nested/file": b"test payload",
    }
    requested_urls: list[str] = []

    def handler(request: Request, /) -> Response:
        requested_urls.append(str(request.url))
        return Response(200, content=contents[request.url.path])

    monkeypatch.setattr(
        remote, "Client", partial(Client, transport=MockTransport(handler))
    )
    target = tmp_path / "data.zip"
    remote.download_directory_to_zip("https://example.com/data/", target)

    expected_urls = [
        "https://example.com/data/",
        "https://example.com/data/nested/?view=one",
        "https://example.com/data/nested/file",
    ]
    assert requested_urls == expected_urls
    with ZipFile(target) as archive:
        assert archive.namelist() == ["nested/file"]
        assert archive.read("nested/file") == b"test payload"
