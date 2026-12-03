"""Atomic files, stage cache and detection chunks."""
from __future__ import annotations

import gzip
import hashlib
import json
import os
import shutil
from pathlib import Path

from ..utils.logs import log


class Interrupted(Exception):
    """Raised after SIGTERM/SIGINT once the current work has been saved."""


def atomic_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def write_json(path: Path, obj, indent: int | None = 2) -> None:
    data = json.dumps(obj, indent=indent, ensure_ascii=False, allow_nan=False).encode("utf-8")
    atomic_bytes(path, gzip.compress(data, 5) if path.suffix == ".gz" else data)


def read_json(path: Path):
    data = path.read_bytes()
    return json.loads(gzip.decompress(data) if path.suffix == ".gz" else data)


def digest(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:16]


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def video_fingerprint(path: Path) -> str:
    """Size plus hashes of the head, middle and tail; cheap for very large files."""
    size = path.stat().st_size
    h = hashlib.sha256(str(size).encode())
    with open(path, "rb") as f:
        for pos in (0, size // 2, max(0, size - (4 << 20))):
            f.seek(pos)
            h.update(f.read(4 << 20))
    return h.hexdigest()[:24]


class StageStore:
    """JSON result per stage. A result is reused only if its key matches."""

    def __init__(self, root: Path):
        self.root = root
        root.mkdir(parents=True, exist_ok=True)

    def load(self, name: str, key: str):
        p = self.root / f"{name}.json.gz"
        if not p.exists():
            return None
        try:
            d = read_json(p)
        except (OSError, ValueError, EOFError) as e:
            log.warning("stage %s: unreadable cache (%s); it will be recomputed", name, e)
            return None
        return d["result"] if d.get("key") == key else None

    def save(self, name: str, key: str, result) -> None:
        write_json(self.root / f"{name}.json.gz", {"key": key, "result": result}, indent=None)

    def drop(self, name: str) -> None:
        (self.root / f"{name}.json.gz").unlink(missing_ok=True)


class DetectionCache:
    """Detections in chunk files, each covering consecutive frames."""

    def __init__(self, root: Path, key: str):
        self.root, self.key = root, key
        meta = root / "cache_key.json"
        if root.exists() and (not meta.exists() or read_json(meta).get("key") != key):
            log.info("detection cache belongs to other settings; starting a new one")
            shutil.rmtree(root)
        root.mkdir(parents=True, exist_ok=True)
        if not meta.exists():
            write_json(meta, {"key": key})

    def save(self, rows: list[dict]) -> None:
        if rows:
            write_json(self.root / f"chunk_{rows[0]['frame']:08d}.json.gz", rows, indent=None)

    def load(self, start: int) -> list[dict]:
        """Contiguous rows from `start`. Anything after a gap or bad chunk is discarded."""
        rows: list[dict] = []
        bad = False
        for p in sorted(self.root.glob("chunk_*.json.gz")):
            if not bad:
                try:
                    part = read_json(p)
                    bad = part[0]["frame"] != start + len(rows)
                except (OSError, ValueError, EOFError, IndexError, KeyError):
                    bad = True
                if not bad:
                    rows.extend(part)
                    continue
            log.warning("discarding damaged or non-contiguous chunk %s", p.name)
            p.unlink()
        return rows

    @property
    def done_file(self) -> Path:
        return self.root / "COMPLETE.json"
