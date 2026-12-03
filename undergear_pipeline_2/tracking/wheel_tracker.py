"""Wheel identities. Receives wheel detections only."""
from __future__ import annotations

from itertools import count

import numpy as np

from ..config.schema import TrackerCfg
from ..utils.types import Detection, WheelTrack, require_wheels
from .core import Scene, absorb, co_visible_apart, merge_by_motion, reject_motion_outliers, track_objects
from .odometry import Odometry

OUTLIER = "motion_inconsistent_with_train"


def track_wheels(dets: dict[int, list[Detection]], cfg: TrackerCfg, scene: Scene) -> list[WheelTrack]:
    n = count(1)
    tracks = track_objects(dets, cfg, scene, lambda: WheelTrack(f"w{next(n):06d}"))
    tracks = merge_by_motion(tracks, cfg, scene)
    reject_motion_outliers(tracks, scene)
    return tracks


def merge_by_position(tracks: list[WheelTrack], cfg: TrackerCfg, scene: Scene, odo: Odometry) -> list[WheelTrack]:
    """Join wheel tracks that sit at the same place on the train."""
    require_wheels(tracks)
    out: list[WheelTrack] = []
    for t in tracks:
        pos = None if OUTLIER in t.flags else odo.train_position(t, scene)
        target = None
        if pos is not None:
            rw, rh = scene.ref(t.observations[0])
            cy = np.median([q.cy for q in t.observations])
            for o in out:
                po = None if OUTLIER in o.flags else odo.train_position(o, scene)
                if po is None or po.segment != pos.segment:
                    continue
                sigma = odo.sigma(po.frame, pos.frame)
                if (sigma < cfg.merge_tol * rw
                        and abs(po.s - pos.s) < cfg.merge_tol * rw + sigma
                        and abs(np.median([q.cy for q in o.observations]) - cy) < 0.5 * rh
                        and not co_visible_apart(o, t, cfg.duplicate_iou)):
                    target = o
                    break
        if target is None:
            out.append(t)
        else:
            absorb(target, t, cfg.min_hits)
    return out


def number_tracks(tracks: list, prefix: str) -> list:
    """Final IDs, in order of appearance. Rejected tracks get their own series."""
    tracks.sort(key=lambda t: (t.first_frame, t.track_id))
    i = j = 0
    for t in tracks:
        if t.confirmed:
            i += 1
            t.track_id = f"{prefix}_{i:04d}"
        else:
            j += 1
            t.track_id = f"{prefix}_REJ_{j:04d}"
    return tracks
