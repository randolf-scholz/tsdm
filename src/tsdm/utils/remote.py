r"""Implements a downloader for the TSDM-package (httpx-based)."""

__all__ = [
    # Functions
    "download",
    "download_directory_to_zip",
]

import io
from collections import deque
from collections.abc import Iterator, Mapping
from contextlib import AbstractContextManager
from html.parser import HTMLParser
from io import IOBase
from pathlib import Path, PurePosixPath
from types import TracebackType
from typing import IO, Any
from urllib.parse import unquote, urljoin, urlparse, urlsplit
from zipfile import ZIP_DEFLATED, ZipFile

from httpx2 import Client, Timeout
from tqdm.auto import tqdm

from tsdm.types.aliases import FilePath, FileStream
from tsdm.validation import validate_file_hash

_DEFAULT_CHUNK_SIZE = 1024 * 1024
r"""Default chunk size for downloads (1 MiB)."""
_DEFAULT_TIMEOUT_SECONDS = 10
r"""Default timeout in seconds for non-streaming request operations."""
_DEFAULT_TIMEOUT = Timeout(_DEFAULT_TIMEOUT_SECONDS, read=None)
r"""Default timeout for downloads.

Connections, writes, and connection-pool acquisition time out after 10 seconds. Read
timeouts are disabled so a download is not aborted while the server continues to
stream a large file slowly.
"""


def download_directory_to_zip(
    url: str,
    zip_filename: FilePath,
    *,
    # zip options
    add_toplevel_dir: bool = False,
    zip_options: Mapping[str, Any] = frozendict(),
    # client options
    username: str | None = None,
    password: str | None = None,
    headers: Mapping[str, str] = frozendict(),
    timeout: Timeout | float | None = _DEFAULT_TIMEOUT,
    # auxiliary request options
    chunk_size: int = _DEFAULT_CHUNK_SIZE,
    request_options: Mapping[str, Any] = frozendict(),
) -> None:
    r"""Download a directory by streaming one file at a time into a ZIP archive."""
    zipfile_path = Path(zip_filename)
    prefix = PurePosixPath(zipfile_path.stem if add_toplevel_dir else ".")
    zip_options = {"mode": "w", "compression": ZIP_DEFLATED} | dict(zip_options)

    if zipfile_path.suffix != ".zip":
        raise ValueError(f"{zipfile_path=} must have .zip suffix!")

    auth = (
        (username, password) if username is not None and password is not None else None
    )
    with (
        _delete_if_failed(zipfile_path),
        ZipFile(zipfile_path, **zip_options) as archive,  # type: ignore
        Client(auth=auth, headers=headers, timeout=timeout) as client,
    ):
        if not (files := sorted(_yield_files(url, client=client))):
            raise RuntimeError(f"No files found at {url}.")

        for href, path in tqdm(files):
            with (
                client.stream("GET", href, **request_options) as response,
                archive.open(str(prefix / path), "w", force_zip64=True) as entry,
            ):
                response.raise_for_status()
                for chunk in response.iter_bytes(chunk_size=chunk_size):
                    entry.write(chunk)


def download(
    url: str,
    fname: FilePath | FileStream | None = None,
    *,
    # request options
    username: str | None = None,
    password: str | None = None,
    headers: Mapping[str, str] = frozendict(),
    request_options: Mapping[str, Any] = frozendict(),
    chunk_size: int = _DEFAULT_CHUNK_SIZE,
    # file options
    skip_existing: bool = False,
    hash_value: str | None = None,
    hash_algorithm: str | None = None,
) -> None:
    r"""Download a file from a URL.

    This is essentially a wrapper around `httpx` with a progress bar.
    If `fname` is omitted, the URL path must end in a filename.
    """
    if isinstance(fname, IOBase | IO):
        _download_io(
            url,
            fname,
            username=username,
            password=password,
            headers=headers,
            request_options=request_options,
            chunk_size=chunk_size,
        )
        return

    fname = urlsplit(url).path.rsplit("/", maxsplit=1)[-1] if fname is None else fname
    if not fname:
        raise ValueError("URL path has no filename. Pass `fname` explicitly.")
    path = Path(fname)

    if not (skip_existing and path.exists()):
        path.parent.mkdir(parents=True, exist_ok=True)
        with (
            _delete_if_failed(path),
            path.open("wb") as file,
        ):
            _download_io(
                url,
                file,
                username=username,
                password=password,
                headers=headers,
                request_options=request_options,
                chunk_size=chunk_size,
            )

    if hash_value is not None:
        validate_file_hash(path, hash_value, hash_algorithm=hash_algorithm)


def _download_io(
    url: str,
    file: io.Writer[bytes],
    *,
    username: str | None = None,
    password: str | None = None,
    # auxiliary request options
    headers: Mapping[str, str] = frozendict(),
    timeout: Timeout | float | None = _DEFAULT_TIMEOUT,
    chunk_size: int = _DEFAULT_CHUNK_SIZE,
    request_options: Mapping[str, Any] = frozendict(),
) -> None:
    r"""Download a file from a URL to an IO stream using httpx."""
    auth = None if username is None else (username, password)
    request_opts: Mapping[str, Any] = {"auth": auth} | dict(request_options)
    with (
        Client(headers=headers, timeout=timeout) as client,
        client.stream("GET", url, **request_opts) as response,  # ty: ignore[invalid-argument-type]
    ):
        response.raise_for_status()
        content_length = response.headers.get("Content-Length")
        with tqdm(
            desc=f"Downloading {url}",
            total=None if content_length is None else int(content_length),
            unit="iB",
            unit_scale=True,
            unit_divisor=1024,
            leave=False,
        ) as progress_bar:
            for data in response.iter_bytes(chunk_size=chunk_size):
                if data:
                    file.write(data)
                    progress_bar.update(len(data))


class _delete_if_failed(AbstractContextManager):
    r"""Delete a newly created file if an exception leaves the context.

    The path must not exist on entry and must exist on exit. Exceptions propagate
    after the partial file is deleted.
    """

    def __init__(self, path: Path, /) -> None:
        self.path = path
        if self.path.exists():
            raise FileExistsError(f"File {self.path} already exists!")

    def __enter__(self) -> None:
        pass

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        exc_tb: TracebackType | None,
        /,
    ) -> None:
        if not self.path.exists():
            raise RuntimeError(f"File {self.path} does not exist on exit!")
        if exc_value is not None:
            exc_value.add_note(
                f"Exception occurred while downloading {self.path},"
                f" deleting partially downloaded file."
            )
            self.path.unlink()


def _url_to_relative_path(base_url: str, url: str) -> PurePosixPath | None:
    r"""Return a validated relative path, or `None` for an out-of-scope or unsafe path.

    Both URLs must share a scheme and authority, and the decoded path must lie
    under the base path without traversing parents.

    Examples:
        ```pycon
        >>> base = "https://example.com/data/"
        >>> _url_to_relative_path(base, f"{base}nested/run%201.csv?download=1")
        PurePosixPath('nested/run 1.csv')
        >>> _url_to_relative_path(base, "https://example.com/other/file.csv") is None
        True

        ```
    """
    base = urlparse(base_url)
    target = urlparse(url)

    if (base.scheme, base.netloc) != (target.scheme, target.netloc):
        return None

    base_path = PurePosixPath(unquote(base.path))
    target_path = PurePosixPath(unquote(target.path))
    if not target_path.is_relative_to(base_path):
        return None

    path = target_path.relative_to(base_path)
    name = path.as_posix()
    if ".." in path.parts or "\\" in name or "\x00" in name:
        return None
    return path


class _LinkParser(HTMLParser):
    r"""Parse links from an HTML page."""

    def __init__(self, html: str, /) -> None:
        super().__init__()
        self.links: list[str] = []
        self.feed(html)

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "a":
            for name, value in attrs:
                if name == "href" and value is not None:
                    self.links.append(value)


def _iter_listing_links(url: str, /, *, client: Client) -> Iterator[str]:
    r"""Fetch a directory listing and resolve its links."""
    response = client.get(url).raise_for_status()
    return (urljoin(url, link) for link in _LinkParser(response.text).links)


def _yield_files(url: str, /, *, client: Client) -> Iterator[tuple[str, PurePosixPath]]:
    r"""Yield file URLs and relative paths from directory listings under the given URL."""
    root_path = PurePosixPath(".")
    visited = {root_path}

    pending = deque(_iter_listing_links(url, client=client))

    while pending:
        href = pending.popleft()
        path = _url_to_relative_path(url, href)

        if path != root_path and not urlsplit(href).path.endswith("/"):
            if path is None:
                raise ValueError(f"URL {href!r} has no safe path relative to {url!r}.")

            yield href, path
            continue

        if path is None or path in visited:
            continue

        visited.add(path)
        pending.extend(_iter_listing_links(href, client=client))
