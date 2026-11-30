"""Metadata file for one run of scripts/fit_models.py: configuration, code version, data versions, seeds, time."""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

PACKAGES = ("numpy", "pandas", "scikit-learn", "scipy", "geopandas", "rasterio", "xarray")


def file_sha256(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def git_state(root: str | Path) -> dict[str, Any]:
    """Commit hash and whether tracked files have uncommitted changes. Values are None outside a git tree."""
    def run(*args: str) -> str | None:
        try:
            r = subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True, timeout=20)
        except (OSError, subprocess.TimeoutExpired):
            return None
        return r.stdout.strip() if r.returncode == 0 else None

    commit = run("rev-parse", "HEAD")
    status = run("status", "--porcelain", "--untracked-files=no")
    return {"commit": commit, "dirty": None if status is None else bool(status)}


def data_versions(paths: Mapping[str, str | Path | None]) -> dict[str, dict[str, Any]]:
    """Size and SHA-256 of each named input file. A missing or None path is recorded as absent."""
    out: dict[str, dict[str, Any]] = {}
    for name, p in paths.items():
        if p is not None and Path(p).is_file():
            out[name] = {"file": Path(p).name, "bytes": Path(p).stat().st_size, "sha256": file_sha256(p)}
        else:
            out[name] = {"file": None if p is None else Path(p).name, "bytes": None, "sha256": None}
    return out


def package_versions(names: Sequence[str] = PACKAGES) -> dict[str, str | None]:
    out: dict[str, str | None] = {}
    for n in names:
        try:
            out[n] = importlib.metadata.version(n)
        except importlib.metadata.PackageNotFoundError:
            out[n] = None
    return out


def _portable(text: str, root: str | Path) -> str:
    """Replace the repository root by `.` and the home directory by `~`, so the file holds no machine paths."""
    root_s = str(Path(root).resolve())
    return text.replace(root_s, ".").replace(str(Path.home()), "~")


def run_metadata(cfg: Mapping[str, Any], root: str | Path, seeds: Sequence[int], data: Mapping[str, str | Path | None],
                 command: Sequence[str] = (), extra: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Everything needed to identify a run. `cfg` is stored as given (after command-line overrides)."""
    meta = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "command": [_portable(str(c), root) for c in command],
        "seeds": [int(s) for s in seeds],
        "config": json.loads(json.dumps(cfg, default=str)),
        "git": git_state(root),
        "data": data_versions(data),
        "python": platform.python_version(),
        "packages": package_versions(),
    }
    if extra:
        meta.update(extra)
    return meta


def write_metadata(meta: Mapping[str, Any], out_dir: str | Path, name: str = "run_metadata.json") -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    p = out / name
    p.write_text(json.dumps(meta, indent=1, sort_keys=True))
    return p
