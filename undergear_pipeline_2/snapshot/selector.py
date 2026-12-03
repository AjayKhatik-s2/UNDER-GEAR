"""Best snapshot per physical object, from a second sequential pass over the video."""
from __future__ import annotations

import shutil
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from ..config.schema import SnapshotCfg
from ..input.video import VideoInfo, prefetch, read_frames
from ..storage.store import Interrupted, atomic_bytes
from ..tracking.core import Scene
from ..utils.logs import log
from ..utils.types import Detection, Track

NO_VALID = "NO_VALID_SNAPSHOT"


def image_quality(crop: np.ndarray, sharpness_k: float) -> dict[str, float]:
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    g = cv2.resize(gray, (160, max(8, round(160 * gray.shape[0] / gray.shape[1]))), interpolation=cv2.INTER_AREA)
    lap = float(cv2.Laplacian(g, cv2.CV_64F).var())
    clipped = float(np.mean((g < 5) | (g > 250)))
    return {
        "sharpness": lap / (lap + sharpness_k),
        "exposure": max(0.0, 1 - abs(float(g.mean()) - 118) / 118 - clipped),
    }


def score_observation(o: Detection, frame: np.ndarray, others: list[Detection], neighbours: list[Detection],
                      cfg: SnapshotCfg, scene: Scene) -> tuple[float, dict, str | None]:
    """(total score, breakdown, reason for rejection or None)."""
    x1, y1, x2, y2 = (int(round(v)) for v in o.bbox)
    crop = frame[max(0, y1) : y2, max(0, x1) : x2]
    if crop.size == 0 or min(crop.shape[:2]) < cfg.min_side_px:
        return 0.0, {}, "too_small"
    rw, rh = scene.ref(o)
    covered = 0.0
    for d in others:
        ix = min(o.bbox[2], d.bbox[2]) - max(o.bbox[0], d.bbox[0])
        iy = min(o.bbox[3], d.bbox[3]) - max(o.bbox[1], d.bbox[1])
        if ix > 0 and iy > 0:
            covered = max(covered, ix * iy / max(o.w * o.h, 1))
    change = [abs(n.w / o.w - 1) + abs(n.h / o.h - 1) for n in neighbours]
    parts = {
        "confidence": min(1.0, o.conf),
        **image_quality(crop, cfg.sharpness_k),
        "resolution": min(1.0, min(o.w, o.h) / cfg.target_side_px),
        "completeness": min(1.0, o.w / rw) * min(1.0, o.h / rh),
        "unoccluded": 1 - min(1.0, covered),
        "stability": max(0.0, 1 - 2 * float(np.mean(change))) if change else 0.5,
    }
    total = sum(cfg.weights[k] * v for k, v in parts.items()) / sum(cfg.weights.values())
    reason = None
    if parts["completeness"] < cfg.min_completeness:
        reason = "incomplete_object"
    elif parts["sharpness"] < cfg.min_sharpness:
        reason = "blurred"
    elif total < cfg.min_score:
        reason = "score_below_minimum"
    return total, {k: round(v, 4) for k, v in parts.items()}, reason


class Candidates:
    """Top-K valid views of one object. The best one is replaced whenever a better view appears."""

    def __init__(self, keep: int):
        self.keep = keep
        self.items: list[dict] = []
        self.history: list[dict] = []
        self.rejected: Counter = Counter()
        self.seen = 0

    def offer(self, score: float, parts: dict, reason: str | None, o: Detection, encode) -> bool:
        self.seen += 1
        if reason:
            self.rejected[reason] += 1
            return False
        if len(self.items) >= self.keep and score <= self.items[-1]["score"]:
            return False
        best = self.items[0]["score"] if self.items else None
        self.items.append({"score": score, "parts": parts, "obs": o, "jpeg": encode()})
        self.items.sort(key=lambda c: -c["score"])
        del self.items[self.keep :]
        if best is None or score > best:
            self.history.append({"frame": o.frame, "score": round(score, 4),
                                 "replaced_score": None if best is None else round(best, 4)})
            return True
        return False


def select_snapshots(tracks: list[Track], bogie_of: dict[str, str | None], dets: dict[int, list[Detection]],
                     info: VideoInfo, stop: int | None, cfg: SnapshotCfg, scene: Scene,
                     out_dir: Path, cand_dir: Path, stop_flag) -> dict[str, dict]:
    for d in (out_dir, cand_dir):
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True)
    by_frame: dict[int, list[tuple[Track, int]]] = {}
    for t in tracks:
        for i, o in enumerate(t.observations):
            by_frame.setdefault(o.frame, []).append((t, i))
    cands = {t.track_id: Candidates(cfg.keep_candidates) for t in tracks}
    results: dict[str, dict] = {}
    if by_frame:
        frames = prefetch(read_frames(info, min(by_frame), max(by_frame) + 1, lambda i: i in by_frame), 16)
        try:
            for f in frames:
                if stop_flag.is_set():
                    raise Interrupted("stopped during snapshot selection; the stage restarts on the next run")
                if f.image is None:
                    continue
                for t, i in by_frame.get(f.index, []):
                    o = t.observations[i]
                    others = [d for d in dets.get(f.index, []) if d.bbox != o.bbox]
                    near = [t.observations[j] for j in (i - 1, i + 1) if 0 <= j < len(t.observations)]
                    s, parts, reason = score_observation(o, f.image, others, near, cfg, scene)

                    def encode(o=o, img=f.image):
                        px, py = cfg.padding * o.w, cfg.padding * o.h
                        a, b = max(0, int(o.bbox[0] - px)), max(0, int(o.bbox[1] - py))
                        crop = img[b : int(o.bbox[3] + py) + 1, a : int(o.bbox[2] + px) + 1]
                        ok, buf = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, cfg.jpeg_quality])
                        if not ok:
                            raise RuntimeError("JPEG encoding failed")
                        return buf.tobytes()

                    cands[t.track_id].offer(s, parts, reason, o, encode)
                    if i == len(t.observations) - 1:  # complete: write it and free the memory
                        results[t.track_id] = _store(t, cands.pop(t.track_id), bogie_of, out_dir, cand_dir)
        finally:
            frames.close()
    for t in tracks:  # last frame unreadable in the second pass
        if t.track_id in cands:
            results[t.track_id] = _store(t, cands.pop(t.track_id), bogie_of, out_dir, cand_dir)
    log.info("snapshots: %d objects, %d without a valid snapshot, %d replacements", len(results),
             sum(r["status"] == NO_VALID for r in results.values()),
             sum(max(0, len(r["history"]) - 1) for r in results.values()))
    return results


def _store(t: Track, c: Candidates, bogie_of: dict, out_dir: Path, cand_dir: Path) -> dict:
    bogie = bogie_of.get(t.track_id)
    base = {
        "track_id": t.track_id, "class_name": t.class_name, "bogie_id": bogie,
        "observations_scored": c.seen, "rejected_observations": dict(c.rejected), "history": c.history,
    }
    if not c.items:
        return {**base, "status": NO_VALID, "file": None}
    folder = bogie or "UNASSIGNED"
    rel = Path(folder) / t.class_name / f"{folder}_{t.class_name}_{t.track_id}.jpg"
    atomic_bytes(out_dir / rel, c.items[0]["jpeg"])
    alternatives = []
    for rank, it in enumerate(c.items[1:], 2):
        p = cand_dir / t.track_id / f"rank_{rank}_frame_{it['obs'].frame}.jpg"
        atomic_bytes(p, it["jpeg"])
        alternatives.append({"frame": it["obs"].frame, "score": round(it["score"], 4), "file": p.name})
    o = c.items[0]["obs"]
    return {
        **base, "status": "OK", "file": f"snapshots/{rel.as_posix()}", "frame": o.frame, "ts": o.ts,
        "bbox": list(o.bbox), "confidence": round(o.conf, 4), "quality_score": round(c.items[0]["score"], 4),
        "breakdown": c.items[0]["parts"], "alternatives": alternatives,
        "reason": "highest weighted quality score among the acceptable observations",
    }
