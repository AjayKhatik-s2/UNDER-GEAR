"""Assign component tracks to bogies that are already final."""
from __future__ import annotations

import numpy as np

from ..config.schema import Config
from ..tracking.core import Scene
from ..tracking.odometry import Odometry
from ..utils.types import ASSIGNED, CONFIRMED, UNASSIGNED, UNCERTAIN, Association, Bogie, ComponentTrack


def slot_fit(u: float, slots) -> float:
    """1 inside an expected slot, falling to 0 at 0.15 bogie lengths outside."""
    dist = min(max(lo - u, u - hi, 0.0) for lo, hi in slots)
    return max(0.0, 1 - dist / 0.15)


def associate(components: list[ComponentTrack], bogies: list[Bogie], cfg: Config, scene: Scene,
              odo: Odometry) -> list[Association]:
    a = cfg.association
    tracks = [c for c in components if c.confirmed]
    spans = [b.s1 - b.s0 for b in bogies if b.status == CONFIRMED]
    typical = float(np.median(spans)) if spans else None
    height = {t.track_id: float(np.median([o.cy for o in t.observations])) for t in tracks}
    by_class: dict[str, list[float]] = {}
    for t in tracks:
        by_class.setdefault(t.class_name, []).append(height[t.track_id])
    out: list[Association] = []
    for t in tracks:
        pos = odo.train_position(t, scene)
        if pos is None:
            out.append(Association(t.track_id, UNASSIGNED, None, None, 0.0,
                                   {"reason": "train position unknown: no wheel-based motion at these frames"}))
            continue
        dy = abs(height[t.track_id] - float(np.median(by_class[t.class_name]))) / max(scene.ref(t.observations[0])[1], 1)
        height_fit = max(0.0, 1 - max(0.0, dy - 0.5))
        slots = cfg.class_cfg(t.class_name).slots
        transit = scene.width / max(abs(odo.speed(pos.frame) or 1.0), 1.0)  # frames to cross the view
        cands = []
        for b in bogies:
            two = len(b.axles) == 2
            length = b.s1 - b.s0 if two else typical
            if b.segment != pos.segment or not length:
                continue
            u = (pos.s - b.s0) / length
            lo, hi = -a.span_margin, (1 + a.span_margin if two else a.span_margin)
            if not lo <= u <= hi:
                continue
            err = min(odo.sigma(pos.frame, x.frame) for x in b.axles) / length
            near = t.first_frame <= b.last_frame + transit and t.last_frame >= b.first_frame - transit
            slot = slot_fit(u, slots) if two else 0.5
            conf = slot * height_fit * max(0.0, 1 - 0.5 * err / a.max_relative_sigma) * (1.0 if near else 0.5)
            cands.append((conf, b, {
                "position_in_bogie": round(u, 3), "expected_slots": [list(s) for s in slots],
                "slot_fit": round(slot, 3), "height_fit": round(height_fit, 3),
                "relative_position_error": round(err, 4), "visible_with_bogie": near, "train_segment": pos.segment,
            }))
        if not cands:
            out.append(Association(t.track_id, UNASSIGNED, None, None, 0.0,
                                   {"reason": "outside the span of every reconstructed bogie"}))
            continue
        cands.sort(key=lambda x: (-x[0], x[1].sequence))
        conf, b, ev = cands[0]
        second = cands[1][0] if len(cands) > 1 else 0.0
        ev["runner_up"] = (
            {"bogie_id": cands[1][1].bogie_id, "confidence": round(second, 3)} if len(cands) > 1 else None)
        why = []
        if b.status != CONFIRMED:
            why.append(f"the bogie itself is {b.status}")
        if conf < a.min_confidence:
            why.append("weak geometric match")
        if conf - second < a.min_margin:
            why.append("two bogies match about equally well")
        if ev["relative_position_error"] > a.max_relative_sigma:
            why.append("train motion too uncertain")
        ev["reason"] = "; ".join(why) if why else "position, height and timing fit this bogie"
        out.append(Association(t.track_id, UNCERTAIN if why else ASSIGNED, None if why else b.bogie_id,
                               b.bogie_id, round(conf, 3), ev))
    return out
