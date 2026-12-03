"""Runs the detector over the video with caching, then applies thresholds and NMS."""
from __future__ import annotations

import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from ..config.schema import Config
from ..input.video import VideoInfo, prefetch, read_frames
from ..storage.store import DetectionCache, Interrupted, write_json
from ..utils.geometry import nms
from ..utils.logs import log, memory_text
from ..utils.types import Detection


def color_hist(img: np.ndarray, bbox) -> list[float]:
    x1, y1, x2, y2 = (int(v) for v in bbox)
    crop = img[y1 : max(y2, y1 + 1), x1 : max(x2, x1 + 1)]
    crop = crop[:: max(1, crop.shape[0] // 48), :: max(1, crop.shape[1] // 48)]
    parts = [cv2.calcHist([np.ascontiguousarray(crop)], [c], None, [8], [0, 256]).ravel() for c in range(3)]
    h = np.concatenate(parts)
    return [round(float(v), 3) for v in h / max(h.sum(), 1e-6)]


def run_detection(cfg: Config, info: VideoInfo, start: int, stop: int | None,
                  cache_dir: Path, key: str, make_detector, stop_flag) -> tuple[list[dict], dict]:
    """Returns one row per frame slot, plus detector details. Resumes from the last saved chunk."""
    cache = DetectionCache(cache_dir, key)
    rows = cache.load(start)
    if cache.done_file.exists():
        from ..storage.store import read_json

        done = read_json(cache.done_file)
        if done["rows"] == len(rows):
            log.info("detections: reusing all %d cached frames", len(rows))
            return rows, done["detector"]
        cache.done_file.unlink()
    if rows:
        log.info("detections: resuming after %d cached frames", len(rows))
    detector = make_detector()
    stride, bs = cfg.video_processing.stride, cfg.detector.batch_size
    resume_at = start + len(rows)
    chunk: list[dict] = []
    batch: list = []
    t0 = time.time()
    infer_s = 0.0
    counts: Counter = Counter()
    done_now = 0

    def flush_batch():
        nonlocal infer_s
        if not batch:
            return
        t = time.time()
        results = detector.predict([(f.index, f.image) for f, _ in batch])
        infer_s += time.time() - t
        for (f, row), dets in zip(batch, results):
            for d in dets:
                counts[d.class_id] += 1
                row["dets"].append([d.class_id, round(d.conf, 4), *(round(v, 1) for v in d.bbox),
                                    color_hist(f.image, d.bbox)])
        batch.clear()

    frames = prefetch(
        read_frames(info, resume_at, stop, lambda i: (i - start) % stride == 0, cfg.video_processing.max_decode_failures),
        cfg.video_processing.prefetch_frames,
    )
    try:
        for f in frames:
            status = {"OK": "PROCESSED", "SKIPPED": "NOT_SAMPLED"}.get(f.status, f.status)
            row = {"frame": f.index, "ts": round(f.ts, 6), "status": status, "dets": []}
            if f.image is not None:
                if float(f.image[::16, ::16].std()) < 1.0:
                    row["status"] = "PROCESSED_BLANK"
                    log.warning("frame %d is blank; it may be corrupted", f.index)
                batch.append((f, row))
                if len(batch) >= bs:
                    chunk.append(row)
                    flush_batch()
                    row = None
            if row is not None:
                chunk.append(row)
            done_now += 1
            if len(chunk) >= cfg.video_processing.chunk_frames or stop_flag.is_set():
                flush_batch()
                cache.save(chunk)
                rows.extend(chunk)
                chunk = []
                el = time.time() - t0
                log.info("detect: frame %d, %.1f frames/s, inference %.1f ms/frame, %s",
                         f.index, done_now / max(el, 1e-6), 1000 * infer_s / done_now, memory_text())
                if stop_flag.is_set():
                    raise Interrupted(f"stopped after frame {f.index}; run the same command to resume")
    finally:
        frames.close()
    flush_batch()
    cache.save(chunk)
    rows.extend(chunk)
    log.info("detections in this run by raw class ID: %s", dict(sorted(counts.items())))
    desc = detector.describe()
    write_json(cache.done_file, {"rows": len(rows), "detector": desc})
    return rows, desc


def to_detections(cfg: Config, rows: list[dict]) -> tuple[dict[int, list[Detection]], dict]:
    """Class mapping, per-class thresholds and duplicate removal."""
    out: dict[int, list[Detection]] = {}
    stats = {"raw": Counter(), "kept": Counter(), "below_threshold": Counter(), "duplicates": Counter()}
    unmapped = set()
    for row in rows:
        if not row["status"].startswith("PROCESSED"):
            continue
        by_class: dict[str, list[Detection]] = {}
        for cid, conf, x1, y1, x2, y2, hist in row["dets"]:
            c = cfg.detector.classes.get(cid)
            name = c.name if c else f"class_{cid}"
            if c is None:
                unmapped.add(cid)
            stats["raw"][name] += 1
            if conf < (c.threshold if c else 0.5):
                stats["below_threshold"][name] += 1
                continue
            group = next((i for i, g in enumerate(cfg.swap_groups) if name in g), name)
            by_class.setdefault(str(group), []).append(
                Detection(row["frame"], row["ts"], cid, name, conf, (x1, y1, x2, y2), hist))
        kept_all: list[Detection] = []
        for dets in by_class.values():
            kept, dropped = nms(dets, cfg.detector.nms_iou, cfg.detector.nms_containment)
            kept_all += kept
            for d in dropped:
                stats["duplicates"][d.class_name] += 1
        for d in kept_all:
            stats["kept"][d.class_name] += 1
        out[row["frame"]] = sorted(kept_all, key=lambda d: (d.class_id, d.bbox[0]))
    if unmapped:
        log.warning("model class IDs without a configured name: %s (kept as class_<id>)", sorted(unmapped))
    result = {k: dict(v) for k, v in stats.items()}
    result["unmapped_class_ids"] = sorted(unmapped)
    return out, result
