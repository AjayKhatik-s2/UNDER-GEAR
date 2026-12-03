"""Bogies from tracked wheels, and from nothing else."""
from __future__ import annotations

import numpy as np

from ..config.schema import BogieCfg
from ..tracking.core import Scene
from ..tracking.odometry import Odometry
from ..utils.types import CONFIRMED, INCOMPLETE, UNCERTAIN, Axle, Bogie, WheelTrack, require_wheels


def track_quality(t: WheelTrack, min_hits: int) -> float:
    return 0.5 * min(1.0, len(t.observations) / (3 * min_hits)) + 0.5 * t.mean_conf


def build_axles(wheels: list[WheelTrack], cfg: BogieCfg, scene: Scene, odo: Odometry,
                width: float | None, min_hits: int) -> list[Axle]:
    """Wheels at the same train position form one axle."""
    placed, loose = [], []
    for t in wheels:
        p = odo.train_position(t, scene)
        if p is None:
            loose.append(t)
        else:
            placed.append((p, t))
    groups: list[list] = []  # each a list of (position, track)
    for p, t in sorted(placed, key=lambda x: (x[0].segment, x[0].s)):
        first = groups[-1][0][0] if groups else None
        if first and width and first.segment == p.segment and p.s - first.s < cfg.axle_tolerance * width:
            groups[-1].append((p, t))
        else:
            groups.append([(p, t)])

    def axle(tracks, s, seg, frame) -> Axle:
        return Axle("", [t.track_id for t in tracks], s, seg, frame,
                    min(t.first_frame for t in tracks), max(t.last_frame for t in tracks),
                    float(np.mean([track_quality(t, min_hits) for t in tracks])))

    axles = [axle([t for _, t in g], float(np.mean([p.s for p, _ in g])), g[0][0].segment,
                  int(np.median([p.frame for p, _ in g]))) for g in groups]
    # Segments are consecutive in time, so (segment, s) is the order along the train.
    for t in loose:
        a = axle([t], 0.0, -1, (t.first_frame + t.last_frame) // 2)
        k = next((i for i, x in enumerate(axles) if x.frame > a.frame), len(axles))
        axles.insert(k, a)
    for i, a in enumerate(axles, 1):
        a.axle_id = f"AXLE_{i:04d}"
    return axles


def best_pairs(n: int, score: dict[int, float], banned: int | None = None) -> tuple[float, list[int]]:
    """Best set of non-overlapping neighbour pairs. Pair i joins axles i and i+1."""
    val, take = [0.0] * (n + 1), [False] * (n + 1)
    for k in range(2, n + 1):
        val[k] = val[k - 1]
        i = k - 2
        if i in score and i != banned and val[i] + score[i] > val[k]:
            val[k], take[k] = val[i] + score[i], True
    pairs, k = [], n
    while k >= 2:
        if take[k]:
            pairs.append(k - 2)
            k -= 2
        else:
            k -= 1
    return val[n], pairs[::-1]


def reference_spacing(spacings: list[float], cfg: BogieCfg) -> tuple[float | None, str]:
    """Axle spacing in wheel widths: configured, or the smallest value that repeats along the train."""
    if cfg.expected_spacing:
        return cfg.expected_spacing, "configured"
    s = sorted(spacings)
    for lo in s:
        near = [x for x in s if lo <= x <= lo * (1 + 2 * cfg.spacing_tolerance)]
        if len(near) >= cfg.min_reference_pairs:
            return float(np.median(near)), f"learned from {len(near)} repeated spacings"
    return None, "unavailable"


def reconstruct(wheels: list[WheelTrack], cfg: BogieCfg, scene: Scene, odo: Odometry,
                wheel_class: str, min_hits: int) -> tuple[list[Bogie], dict]:
    require_wheels(wheels)
    wheels = [w for w in wheels if w.confirmed]
    by_id = {w.track_id: w for w in wheels}
    ref = scene.refs.get(scene.group_of(wheel_class))
    width = cfg.wheel_width_px or (ref[0] if ref else None)
    axles = build_axles(wheels, cfg, scene, odo, width, min_hits)
    expected = 1 if cfg.view == "side" else 2

    spacing: dict[int, float] = {}  # in wheel widths, between axle i and i+1
    rel_sigma: dict[int, float] = {}
    if width:
        for i, (a, b) in enumerate(zip(axles, axles[1:])):
            if a.segment >= 0 and a.segment == b.segment:
                spacing[i] = (b.s - a.s) / width
                rel_sigma[i] = odo.sigma(a.frame, b.frame) / max(b.s - a.s, 1e-6)
    feasible = {i: s for i, s in spacing.items() if cfg.min_spacing <= s <= cfg.max_spacing}
    reference, how = reference_spacing(
        [s for i, s in feasible.items() if rel_sigma[i] <= cfg.max_relative_sigma], cfg)

    def fit(i: int) -> float:
        if reference is None:
            return 0.5
        return float(np.exp(-0.5 * ((feasible[i] / reference - 1) / cfg.spacing_tolerance) ** 2))

    score = {i: 0.2 + fit(i) for i in feasible}
    total, pairs = best_pairs(len(axles), score)
    bogies: list[Bogie] = []

    def make(members: list[Axle], status: str, conf: float, evidence: dict) -> None:
        ids = [w for a in members for w in a.wheel_ids]
        obs = [o for w in ids for o in (by_id[w].observations[0], by_id[w].observations[-1])]
        bogies.append(Bogie("", 0, status, round(conf, 3), members, ids,
                            min(o.frame for o in obs), max(o.frame for o in obs),
                            min(o.ts for o in obs), max(o.ts for o in obs), members[0].segment,
                            {"source": "wheel tracks only", "wheels_per_axle": [len(a.wheel_ids) for a in members],
                             **evidence}))

    used: set[int] = set()
    for i in pairs:
        a, b = axles[i], axles[i + 1]
        used |= {i, i + 1}
        margin = total - best_pairs(len(axles), score, banned=i)[0]
        counts = [len(a.wheel_ids), len(b.wheel_ids)]
        quality = min(a.quality, b.quality)
        reasons = []
        if reference is None:
            reasons.append("no reference axle spacing: too few repeated pairs and none configured")
        elif abs(feasible[i] / reference - 1) > cfg.spacing_tolerance:
            reasons.append("axle spacing differs from the reference")
        if rel_sigma[i] > cfg.max_relative_sigma:
            reasons.append("train motion between the two axles is too uncertain")
        if margin < cfg.min_margin:
            reasons.append("another grouping is almost as likely")
        if any(j in spacing and spacing[j] < feasible[i] * (1 + cfg.spacing_tolerance) for j in (i - 1, i + 1)):
            reasons.append("a neighbouring axle is about as close")
        if quality < cfg.min_track_quality:
            reasons.append("weak wheel track")
        if max(counts) > expected:
            reasons.append("more wheels on an axle than this camera view allows")
        status = UNCERTAIN if reasons else CONFIRMED
        if not reasons and min(counts) < expected:
            status = INCOMPLETE
            reasons.append(f"{expected} wheels per axle expected in this view, found {counts}")
        conf = 0.4 * fit(i) + 0.3 * quality + 0.3 * max(0.0, 1 - rel_sigma[i] / cfg.max_relative_sigma)
        make([a, b], status, conf, {
            "axle_spacing_wheel_widths": round(feasible[i], 3),
            "reference_spacing": round(reference, 3) if reference else None, "reference_origin": how,
            "relative_position_error": round(rel_sigma[i], 4), "grouping_margin": round(margin, 3),
            "time_between_axles_s": round((b.frame - a.frame) / scene.fps, 3), "reasons": reasons,
        })
    for i, a in enumerate(axles):
        if i in used:
            continue
        reasons = ["only one axle was observed; the other is not assumed"]
        if a.segment < 0:
            reasons.append("train motion is unavailable here")
        too_close = any(j in spacing and spacing[j] < cfg.min_spacing for j in (i - 1, i))
        if too_close:
            reasons.append("closer to a neighbouring axle than a bogie allows")
        make([a], UNCERTAIN if too_close else INCOMPLETE, 0.3 * a.quality, {"reasons": reasons})

    order = {a.axle_id: i for i, a in enumerate(axles)}
    bogies.sort(key=lambda b: order[b.axles[0].axle_id])
    prefix = {CONFIRMED: "BOGIE", UNCERTAIN: "UNCERTAIN_BOGIE", INCOMPLETE: "INCOMPLETE_BOGIE"}
    n = dict.fromkeys(prefix, 0)
    for k, b in enumerate(bogies, 1):
        n[b.status] += 1
        b.sequence, b.bogie_id = k, f"{prefix[b.status]}_{n[b.status]:03d}"
    members = [w for b in bogies for w in b.wheel_ids]
    if len(members) != len(set(members)):
        raise AssertionError("a wheel track belongs to more than one bogie")
    return bogies, {
        "axles": len(axles), "wheel_tracks_used": len(wheels), "wheel_width_px": round(width, 1) if width else None,
        "reference_spacing": round(reference, 3) if reference else None, "reference_origin": how,
        "view": cfg.view, "status_counts": n,
    }
