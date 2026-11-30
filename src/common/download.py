"""Small checked downloader: streaming to a .part file, size and checksum verification, atomic rename.

The default User-Agent is ``curl/8.5.0`` because some public data servers reject the default Python agent.
If the environment variable named by ``LOG_ENV`` is set, one tab-separated provenance line is appended to
the file it names after each successful download. Without the variable nothing is logged.
"""
from __future__ import annotations

import hashlib
import os
import time
import urllib.request
from pathlib import Path

DEFAULT_USER_AGENT = "curl/8.5.0"
LOG_ENV = "DOWNLOAD_LOG"
CHUNK = 1 << 20


class DownloadError(RuntimeError):
    """Raised when a download fails or does not match the expected size or checksum."""


def _hasher(checksum: str):
    """Return (hash object, expected hex digest) for 'md5:<hex>', 'sha256:<hex>' or a bare hex string."""
    algo, _, digest = checksum.partition(":")
    if not digest:
        digest = algo
        algo = {32: "md5", 64: "sha256"}.get(len(digest), "")
    if algo not in ("md5", "sha256"):
        raise ValueError(f"unsupported checksum {checksum!r}; use 'md5:<hex>' or 'sha256:<hex>'")
    return hashlib.new(algo), digest.lower()


def _log(url: str, dest: Path, size: int, digest: str) -> None:
    target = os.environ.get(LOG_ENV)
    if not target:
        return
    row = [time.strftime("%Y-%m-%d %H:%M:%S"), url, str(dest), str(size), digest]
    with open(target, "a", encoding="utf-8") as f:
        f.write("\t".join(row) + "\n")


def download(url: str, dest: str | Path, *, expected_size: int | None = None, checksum: str | None = None,
             max_size: int | None = None, user_agent: str = DEFAULT_USER_AGENT, timeout: float = 120.0,
             overwrite: bool = False) -> Path:
    """Download ``url`` to ``dest`` and return the path.

    An existing non-empty file is kept unless ``overwrite`` is set. Raises ``DownloadError`` on a size cap
    violation, a byte-count mismatch or a checksum mismatch; the partial file is removed in that case.
    """
    dest = Path(dest)
    if dest.exists() and dest.stat().st_size > 0 and not overwrite:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    hasher, want = _hasher(checksum) if checksum else (hashlib.sha256(), None)
    req = urllib.request.Request(url, headers={"User-Agent": user_agent})
    written = 0
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp, open(part, "wb") as out:
            length = resp.headers.get("Content-Length")
            if max_size is not None and length is not None and int(length) > max_size:
                raise DownloadError(f"{url}: announced size {length} bytes exceeds the limit of {max_size} bytes")
            while True:
                chunk = resp.read(CHUNK)
                if not chunk:
                    break
                written += len(chunk)
                if max_size is not None and written > max_size:
                    raise DownloadError(f"{url}: more than {max_size} bytes received; download stopped")
                hasher.update(chunk)
                out.write(chunk)
        if expected_size is not None and written != expected_size:
            raise DownloadError(f"{url}: expected {expected_size} bytes, received {written}")
        got = hasher.hexdigest()
        if want is not None and got != want:
            raise DownloadError(f"{url}: checksum mismatch, expected {want}, computed {got}")
        part.replace(dest)
    except BaseException:
        part.unlink(missing_ok=True)
        raise
    _log(url, dest, written, got)
    return dest
