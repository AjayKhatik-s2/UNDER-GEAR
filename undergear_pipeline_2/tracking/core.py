"""Shared tracking utilities: Kalman filter, Hungarian assignment, fragment merging."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
from scipy.optimize import linear_sum_assignment

from ..config.schema import TrackerCfg
from ..utils.geometry import corrected_cx, cut_sides, iou
from ..utils.types import CONFIRMED, EXPIRED, LOST, REJECTED, TENTATIVE, Detection, Track


@dataclass
class Scene:
    width: int
    height: int
    fps: float
    margin: float
    refs: dict[str, tuple[float, float]]  # group -> full (w, h)
    group_of: Callable[[str], str]

    def ref(self, d: Detection) -> tuple[float, float]:
        return self.refs.get(self.group_of(d.class_name), (d.w, d.h))

    def cx(self, d: Detection) -> float:
        r = self.refs.get(self.group_of(d.class_name))
        return corrected_cx(d, r[0] if r else None, self.width, self.margin)


class Kalman:
    """State: cx, cy, w, h, vx, vy."""

    def __init__(self, z: np.ndarray, vx: float | None, scale: float):
        self.x = np.array([*z, vx or 0.0, 0.0], float)
        self.scale = scale
        vs = 0.02 if vx is not None else 0.25
        self.P = np.diag([0.03, 0.03, 0.05, 0.05, vs, 0.02]) ** 2 * scale**2

    def predict(self, dt: float) -> None:
        F = np.eye(6)
        F[0, 4] = F[1, 5] = dt
        Q = np.diag([0.01, 0.01, 0.02, 0.02, 0.004, 0.002]) ** 2 * self.scale**2 * dt
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q

    def update(self, z: np.ndarray) -> None:
        H = np.eye(4, 6)
        R = np.diag([0.02, 0.02, 0.05, 0.05]) ** 2 * self.scale**2
        K = self.P @ H.T @ np.linalg.inv(H @ self.P @ H.T + R)
        self.x = self.x + K @ (z - H @ self.x)
        self.P = (np.eye(6) - K @ H) @ self.P


def _hist_distance(a: Detection, b: Detection) -> float:
    if not a.hist or not b.hist:
        return 0.0
    return 1.0 - float(np.sum(np.sqrt(np.array(a.hist) * np.array(b.hist))))


def track_objects(dets: dict[int, list[Detection]], cfg: TrackerCfg, scene: Scene, new_track,
                  velocity_prior: Callable[[int], float | None] = lambda f: None) -> list[Track]:
    """Frame-by-frame tracking of all given detections. Returns every track, confirmed or not."""
    max_age = cfg.max_age_s * scene.fps
    tent_age = max(cfg.tentative_max_age_s * scene.fps, 1)
    active: list[tuple[Track, Kalman, int]] = []  # track, filter, frame of the filter state
    finished: list[Track] = []
    previous = None
    for frame in sorted(dets):
        step = 1 if previous is None else frame - previous
        previous = frame
        current = dets[frame]
        alive = []
        for t, k, f in active:
            k.predict(frame - f)
            limit = max_age if t.confirmed else tent_age
            if frame - t.last_frame > max(limit, step * (2 if t.confirmed else 1)):
                t.state = EXPIRED if t.confirmed else REJECTED
                finished.append(t)
            else:
                alive.append((t, k, frame))
        active = alive
        n, m = len(active), len(current)
        cost = np.full((n, m), 1e6)
        for i, (t, k, _) in enumerate(active):
            px, py, pw, ph = k.x[:4]
            box = (px - pw / 2, py - ph / 2, px + pw / 2, py + ph / 2)
            last = t.observations[-1]
            grow = min(1.5, 1 + 0.05 * max(0, frame - t.last_frame - step))
            for j, d in enumerate(current):
                if scene.group_of(d.class_name) != scene.group_of(last.class_name):
                    continue
                rw, rh = scene.ref(d)
                dx = abs(scene.cx(d) - px) / (cfg.gate_x * rw * grow)
                dy = abs(d.cy - py) / (cfg.gate_y * rh * grow)
                if dx > 1 or dy > 1:
                    continue
                cost[i, j] = (
                    cfg.w_distance * (dx + dy) / 2
                    + cfg.w_iou * (1 - iou(box, d.bbox))
                    + cfg.w_size * min(1.0, abs(np.log(d.h / max(last.h, 1))))
                    + cfg.w_conf * (1 - d.conf)
                    + cfg.w_appearance * _hist_distance(last, d)
                )
        used = set()
        if n and m:
            for i, j in zip(*linear_sum_assignment(cost)):
                if cost[i, j] > cfg.max_cost:
                    continue
                t, k, _ = active[i]
                d = current[j]
                w = scene.ref(d)[0] if any(cut_sides(d.bbox, scene.width, scene.margin)) else d.w
                k.update(np.array([scene.cx(d), d.cy, w, d.h]))
                t.observations.append(d)
                used.add(j)
                if len(t.observations) >= cfg.min_hits:
                    t.confirmed = True
                t.state = CONFIRMED if t.confirmed else TENTATIVE
        for t, _, _ in active:
            if t.last_frame < frame and t.confirmed:
                t.state = LOST
        moving = [k.x[4] for t, k, _ in active if t.confirmed and frame - t.last_frame <= step]
        prior = velocity_prior(frame)
        vx = prior if prior is not None else (float(np.median(moving)) if moving else None)
        for j, d in enumerate(current):
            if j not in used:
                t = new_track()
                t.observations.append(d)
                if cfg.min_hits <= 1:
                    t.confirmed, t.state = True, CONFIRMED
                rw = scene.ref(d)[0]
                active.append((t, Kalman(np.array([scene.cx(d), d.cy, max(d.w, 1), d.h]), vx, rw), frame))
    for t, _, _ in active:
        t.state = EXPIRED if t.confirmed else REJECTED
        finished.append(t)
    return sorted(finished, key=lambda t: (t.first_frame, t.track_id))


def displacements(t: Track, scene: Scene) -> list[tuple[int, int, float]]:
    """(frame a, frame b, dx) between observations, using only edges the frame border does not cut."""
    out = []
    for a, b in zip(t.observations, t.observations[1:]):
        la, ra = cut_sides(a.bbox, scene.width, scene.margin)
        lb, rb = cut_sides(b.bbox, scene.width, scene.margin)
        left, right = la or lb, ra or rb
        if left and right:
            continue
        dx = b.bbox[2] - a.bbox[2] if left else b.bbox[0] - a.bbox[0] if right else b.cx - a.cx
        out.append((a.frame, b.frame, float(dx)))
    return out


def track_velocity(t: Track, scene: Scene) -> float | None:
    d = displacements(t, scene)
    total = sum(b - a for a, b, _ in d)
    return sum(x for _, _, x in d) / total if total else None


def co_visible_apart(a: Track, b: Track, duplicate_iou: float) -> bool:
    """True if the two were seen in one frame as separate objects."""
    fb = {o.frame: o for o in b.observations}
    shared = [(o, fb[o.frame]) for o in a.observations if o.frame in fb]
    return bool(shared) and float(np.median([iou(x.bbox, y.bbox) for x, y in shared])) < duplicate_iou


def absorb(a: Track, b: Track, min_hits: int) -> None:
    """Merge b into a, keeping the more confident observation per frame."""
    best = {o.frame: o for o in a.observations}
    for o in b.observations:
        if o.frame not in best or o.conf > best[o.frame].conf:
            best[o.frame] = o
    a.observations = [best[f] for f in sorted(best)]
    a.merged_from += [b.track_id, *b.merged_from]
    a.flags = sorted(set(a.flags) | set(b.flags))
    a.confirmed = len(a.observations) >= min_hits
    a.state = EXPIRED if a.confirmed else REJECTED


def _link_error(a: Track, b: Track, cfg: TrackerCfg, scene: Scene) -> float | None:
    """Mismatch (in box widths) if b continues or duplicates a; None if it cannot."""
    if scene.group_of(a.class_name) != scene.group_of(b.class_name) or co_visible_apart(a, b, cfg.duplicate_iou):
        return None
    if b.first_frame <= a.last_frame:
        frames = {o.frame for o in a.observations}
        if any(o.frame in frames for o in b.observations):
            return 0.0  # overlapping boxes in shared frames: a duplicate
        o = b.observations[0]
        fr = [q.frame for q in a.observations]
        x = float(np.interp(o.frame, fr, [scene.cx(q) for q in a.observations]))
        y = float(np.interp(o.frame, fr, [q.cy for q in a.observations]))
    else:
        v = [x for x in (track_velocity(a, scene), track_velocity(b, scene)) if x is not None]
        if not v or (len(v) == 2 and abs(v[0] - v[1]) > 0.3 * max(abs(v[0]), abs(v[1]), 1.0)):
            return None
        last, o = a.observations[-1], b.observations[0]
        x = scene.cx(last) + float(np.mean(v)) * (o.frame - last.frame)
        y = last.cy
    rw, rh = scene.ref(o)
    err = abs(scene.cx(o) - x) / rw
    return err if err <= cfg.merge_tol and abs(o.cy - y) / rh <= cfg.merge_tol else None


def merge_by_motion(tracks: list[Track], cfg: TrackerCfg, scene: Scene) -> list[Track]:
    """Join fragments whose own motion connects them, and duplicates lying on the same object."""
    tracks = sorted(tracks, key=lambda t: (t.first_frame, t.track_id))
    gap = cfg.merge_gap_s * scene.fps
    i = 0
    while i < len(tracks):
        a = tracks[i]
        best = None
        for b in tracks[i + 1 :]:
            if b.first_frame > a.last_frame + gap:
                break  # sorted by first frame
            err = _link_error(a, b, cfg, scene)
            if err is not None and (best is None or (err, b.first_frame) < best[0]):
                best = ((err, b.first_frame), b)
        if best:
            absorb(a, best[1], cfg.min_hits)
            tracks.remove(best[1])  # a has grown: look again from the same track
        else:
            i += 1
    return tracks


def reject_motion_outliers(tracks: list[Track], scene: Scene, neighbours: int = 4) -> None:
    """Reject confirmed tracks that clearly do not move like the objects seen around the same time."""
    items = [(t, v) for t in tracks if t.confirmed and (v := track_velocity(t, scene)) is not None]
    flagged = []
    for t, v in items:
        mid = (t.first_frame + t.last_frame) / 2
        near = sorted((x for x in items if x[0] is not t),
                      key=lambda x: abs((x[0].first_frame + x[0].last_frame) / 2 - mid))[:neighbours]
        if len(near) < 3:
            continue
        m = float(np.median([x[1] for x in near]))
        if abs(m) > 2 and abs(v - m) > 0.5 * abs(m):
            flagged.append(t)
    for t in flagged:
        t.confirmed, t.state = False, REJECTED
        t.flags.append("motion_inconsistent_with_train")
