"""Sequential video reading. Frame numbers are always those of the original file."""
from __future__ import annotations

import queue
import threading
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np

from ..utils.logs import log

SUPPORTED = {".mp4", ".mov", ".avi", ".mkv", ".m4v"}


@dataclass
class VideoInfo:
    path: str
    fps: float
    width: int
    height: int
    frame_count: int  # as stated by the container; may be approximate
    duration_s: float
    codec: str
    rotation: int

    def to_dict(self) -> dict:
        return asdict(self)


def probe(path: Path) -> VideoInfo:
    if not path.is_file():
        raise FileNotFoundError(f"video not found: {path}")
    if path.suffix.lower() not in SUPPORTED:
        raise ValueError(f"unsupported video type {path.suffix}; expected one of {sorted(SUPPORTED)}")
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise ValueError(f"cannot open video: {path}")
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fourcc = int(cap.get(cv2.CAP_PROP_FOURCC))
        rot = int(cap.get(cv2.CAP_PROP_ORIENTATION_META) or 0)
        ok, frame = cap.read()
        if not ok:
            raise ValueError(f"cannot decode the first frame of {path}")
        if not (0 < fps < 1000):
            raise ValueError(f"video reports an invalid frame rate: {fps}")
        h, w = frame.shape[:2]  # decoded size, i.e. after rotation
        codec = "".join(chr((fourcc >> 8 * i) & 255) for i in range(4)).strip("\x00 ")
        return VideoInfo(str(path), fps, w, h, n, n / fps if n > 0 else 0.0, codec, rot)
    finally:
        cap.release()


@dataclass
class Frame:
    index: int
    ts: float
    image: np.ndarray | None  # None: decode failed, or not requested
    status: str  # OK / DECODE_FAILED / SKIPPED


def read_frames(
    info: VideoInfo,
    start: int = 0,
    stop: int | None = None,
    want=lambda i: True,
    max_failures: int = 60,
    tail_tolerance: int = 5,
) -> Iterator[Frame]:
    """Yield every frame slot in [start, stop).

    Frames that `want` refuses are grabbed but not converted (SKIPPED).
    A failed decode keeps its slot as DECODE_FAILED. After `max_failures` failures in a
    row the rest of the stated frame count is reported as failed, except that a shortfall of
    `tail_tolerance` frames or fewer is treated as an inexact container count.
    """
    cap = cv2.VideoCapture(info.path)
    if not cap.isOpened():
        raise OSError(f"cannot open video: {info.path}")
    pending: list[int] = []
    i = 0
    try:
        while stop is None or i < stop:
            ok = cap.grab()
            image = None
            if ok and i >= start and want(i):
                ok, image = cap.retrieve()
            if not ok:
                pending.append(i)
                i += 1
                if len(pending) >= max_failures or (info.frame_count and i >= info.frame_count):
                    break
                continue
            for j in pending:  # failures in the middle of the file
                if j >= start:
                    log.warning("frame %d could not be decoded", j)
                    yield Frame(j, j / info.fps, None, "DECODE_FAILED")
            pending.clear()
            if i >= start:
                if image is not None and image.shape[:2] != (info.height, info.width):
                    log.warning("frame %d changed size to %s", i, image.shape[:2])
                    image = cv2.resize(image, (info.width, info.height))
                # Container time is kept when sane, otherwise derived from the frame rate.
                ms = cap.get(cv2.CAP_PROP_POS_MSEC)
                ts = ms / 1000 if ms > 0 or i == 0 else i / info.fps
                yield Frame(i, ts, image, "OK" if image is not None else "SKIPPED")
            i += 1
    finally:
        cap.release()
    if pending:
        first = pending[0]
        end = max(info.frame_count, first) if info.frame_count else first
        if stop is not None:
            end = min(end, stop)
        if end - first <= tail_tolerance:
            if end > first:
                log.warning("container states %d frames but %d are readable", info.frame_count, first)
            return
        log.error("video unreadable from frame %d to %d", first, end - 1)
        for j in range(max(first, start), end):
            yield Frame(j, j / info.fps, None, "DECODE_FAILED")


def prefetch(it: Iterator, size: int) -> Iterator:
    """Run an iterator in a background thread with a bounded queue."""
    q: queue.Queue = queue.Queue(maxsize=max(1, size))
    stop = threading.Event()
    end = object()

    def put(x) -> bool:
        while not stop.is_set():
            try:
                q.put(x, timeout=0.2)
                return True
            except queue.Full:
                continue
        return False

    def work():
        try:
            for x in it:
                if not put(x):
                    return
            put(end)
        except BaseException as e:  # handed to the consumer
            put(e)
        finally:
            close = getattr(it, "close", None)
            if close:
                close()

    t = threading.Thread(target=work, daemon=True)
    t.start()
    try:
        while True:
            x = q.get()
            if x is end:
                return
            if isinstance(x, BaseException):
                raise x
            yield x
    finally:
        stop.set()
        t.join(timeout=10)
