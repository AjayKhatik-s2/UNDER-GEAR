"""Identities of non-wheel components. Uses wheel odometry as a hint, never the other way round."""
from __future__ import annotations

from itertools import count

import numpy as np

from ..config.schema import TrackerCfg
from ..utils.types import ComponentTrack, Detection
from .core import Scene, merge_by_motion, reject_motion_outliers, track_objects, track_velocity
from .odometry import Odometry


def track_components(dets: dict[int, list[Detection]], cfg: TrackerCfg, scene: Scene,
                     odo: Odometry | None) -> list[ComponentTrack]:
    n = count(1)
    prior = odo.speed if odo else (lambda f: None)
    tracks = track_objects(dets, cfg, scene, lambda: ComponentTrack(f"c{next(n):06d}"), prior)
    tracks = merge_by_motion(tracks, cfg, scene)
    reject_motion_outliers(tracks, scene)
    for t in tracks:
        if len(t.class_votes()) > 1:
            t.flags.append("class_label_varied")
    return tracks


def stride_risk(dets: dict[int, list[Detection]], tracks: list[ComponentTrack], scene: Scene, stride: int) -> dict:
    """Compare movement per processed frame with the spacing of look-alike neighbours."""
    gaps: list[float] = []
    for ds in dets.values():
        by: dict[str, list[float]] = {}
        for d in ds:
            by.setdefault(scene.group_of(d.class_name), []).append(scene.cx(d))
        for xs in by.values():
            gaps += list(np.diff(sorted(xs)))
    v = [abs(x) for t in tracks if t.confirmed and (x := track_velocity(t, scene)) is not None]
    if not gaps or not v:
        return {"checked": False, "risky": False}
    spacing, move = float(np.percentile(gaps, 10)), float(np.percentile(v, 90)) * stride
    return {"checked": True, "spacing_px": round(spacing, 1), "move_per_processed_frame_px": round(move, 1),
            "risky": bool(move > 0.4 * spacing)}
