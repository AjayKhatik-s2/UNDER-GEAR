"""Train motion from wheel tracks only.

v[k] is the train's image displacement from frame k to k+1 and D its running sum, so a point
fixed to the train keeps a constant `image x - D`. Steps without a wheel are interpolated between
wheel-observed speeds, with growing uncertainty. Gaps that are too long start a new segment;
positions in different segments are never compared.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..config.schema import OdometryCfg
from ..utils.types import Track, WheelTrack, require_wheels
from .core import Scene, displacements


@dataclass
class Position:
    s: float  # along the train, increasing in order of appearance
    segment: int
    frame: int


class Odometry:
    def __init__(self, start: int, v, segment, cumvar, source, direction: int):
        self.start = start
        self.v = np.asarray(v, float)
        self.segment = np.asarray(segment, int)  # per frame, -1 = unavailable
        self.cumvar = np.asarray(cumvar, float)
        self.source = list(source)
        self.direction = direction
        self.D = np.concatenate([[0.0], np.cumsum(self.v)])[: len(self.segment)]

    def at(self, frame: int) -> tuple[float, int] | None:
        i = frame - self.start
        if not 0 <= i < len(self.segment) or self.segment[i] < 0:
            return None
        return float(self.D[i]), int(self.segment[i])

    def speed(self, frame: int) -> float | None:
        if not len(self.v) or self.at(frame) is None:
            return None
        return float(self.v[min(frame - self.start, len(self.v) - 1)])

    def sigma(self, f1: int, f2: int) -> float:
        a, b = self.at(f1), self.at(f2)
        if a is None or b is None or a[1] != b[1]:
            return float("inf")
        return float(np.sqrt(abs(self.cumvar[f2 - self.start] - self.cumvar[f1 - self.start])))

    def train_position(self, t: Track, scene: Scene) -> Position | None:
        """Median train coordinate of a track, within the segment holding most of it."""
        by_seg: dict[int, list[tuple[float, int]]] = {}
        for o in t.observations:
            p = self.at(o.frame)
            if p:
                by_seg.setdefault(p[1], []).append((-self.direction * (scene.cx(o) - p[0]), o.frame))
        if not by_seg:
            return None
        seg = max(by_seg, key=lambda k: len(by_seg[k]))
        vals = by_seg[seg]
        return Position(float(np.median([x for x, _ in vals])), seg, vals[len(vals) // 2][1])

    def image_x(self, s: float, segment: int, frame: int) -> float | None:
        p = self.at(frame)
        return None if p is None or p[1] != segment else -self.direction * s + p[0]

    def summary(self) -> dict:
        n = max(len(self.segment), 1)
        obs = [abs(v) for v, s in zip(self.v, self.source) if s == "wheel"]
        return {
            "evidence": "wheel tracks only",
            "direction": {1: "left_to_right", -1: "right_to_left", 0: "unknown"}[self.direction],
            "segments": int(self.segment.max() + 1) if len(self.segment) else 0,
            "frames_from_wheels_pct": round(100 * self.source.count("wheel") / n, 2),
            "frames_interpolated_pct": round(100 * self.source.count("interpolated") / n, 2),
            "frames_unavailable_pct": round(100 * float(np.mean(self.segment < 0)) if len(self.segment) else 100.0, 2),
            "median_speed_px_per_frame": round(float(np.median(obs)), 2) if obs else None,
        }

    def to_dict(self) -> dict:
        return {
            "start": self.start, "v": [round(float(x), 5) for x in self.v], "segment": self.segment.tolist(),
            "cumvar": [round(float(x), 4) for x in self.cumvar], "source": self.source, "direction": self.direction,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Odometry":
        return cls(d["start"], d["v"], d["segment"], d["cumvar"], d["source"], d["direction"])


def build_odometry(tracks: list[WheelTrack], cfg: OdometryCfg, scene: Scene, start: int, stop: int) -> Odometry:
    require_wheels(tracks)
    n = stop - start
    seg = np.full(n, -1)
    v = np.zeros(max(n - 1, 0))
    var = np.zeros(max(n - 1, 0))  # position variance added per step
    source = ["unavailable"] * n
    samples: dict[int, list[float]] = {}
    for t in tracks:
        if t.confirmed:
            for a, b, dx in displacements(t, scene):
                for k in range(a, b):
                    samples.setdefault(k - start, []).append(dx / (b - a))
    raw = {k: float(np.median(samples[k])) for k in sorted(samples) if 0 <= k < n - 1}
    if not raw:
        return Odometry(start, v, seg, np.zeros(n), source, 0)

    runs: list[list[int]] = []
    for k in raw:
        if runs and k == runs[-1][-1] + 1:
            runs[-1].append(k)
        else:
            runs.append([k])
    half = cfg.smooth_frames // 2
    smooth: list[np.ndarray] = []
    residuals: list[float] = []
    for r in runs:
        x = np.array([raw[k] for k in r])
        s = np.array([np.median(x[max(0, i - half) : i + half + 1]) for i in range(len(x))])
        smooth.append(s)
        residuals += list(x - s)
    jitter = max(float(np.std(residuals)), 0.5)
    # Speed near each end of a run, from up to 15 steps, with its standard error.
    ends = []
    for s in smooth:
        m = min(len(s), 15)
        a, b = float(np.mean(s[:m])), float(np.mean(s[-m:]))
        ends.append((a, b, max(jitter / np.sqrt(m), cfg.velocity_noise * abs(b))))

    def fill(i0: int, i1: int, va: float, vb: float, se: float, label: str) -> None:
        """Steps i0..i1-1, with speed running from va to vb."""
        length = i1 - i0
        if length <= 0:
            return
        v[i0:i1] = np.linspace(va, vb, length + 2)[1:-1]
        sig = length * se + cfg.accel_uncertainty * max(abs(va), abs(vb)) * length**2 / 8
        var[i0:i1] = sig**2 / length
        source[i0:i1] = [label] * length

    max_gap = cfg.max_interp_s * scene.fps
    ext = int(cfg.max_extrap_s * scene.fps)
    sid = 0
    seg_start = max(0, runs[0][0] - ext)
    fill(seg_start, runs[0][0], ends[0][0], ends[0][0], ends[0][2], "extrapolated")
    for i, (r, s) in enumerate(zip(runs, smooth)):
        v[r[0] : r[-1] + 1] = s
        var[r[0] : r[-1] + 1] = jitter**2 / len(r)
        source[r[0] : r[-1] + 1] = ["wheel"] * len(r)
        tail = r[-1] + 1
        nxt = runs[i + 1][0] if i + 1 < len(runs) else None
        if nxt is not None and nxt - tail <= max_gap:
            # Independent errors at both ends, each weighted one half.
            se = 0.5 * float(np.hypot(ends[i][2], ends[i + 1][2]))
            fill(tail, nxt, ends[i][1], ends[i + 1][0], se, "interpolated")
            continue
        last = min(tail + ext, n - 1 if nxt is None else nxt - 1)
        fill(tail, last, ends[i][1], ends[i][1], ends[i][2], "extrapolated")
        seg[seg_start : last + 1] = sid
        if nxt is not None:
            sid += 1
            seg_start = max(nxt - ext, last + 1)
            fill(seg_start, nxt, ends[i + 1][0], ends[i + 1][0], ends[i + 1][2], "extrapolated")
    med = float(np.median(list(raw.values())))
    direction = 0 if abs(med) < 0.5 else (1 if med > 0 else -1)
    if direction == 0:
        seg[:] = -1  # no usable motion: positions along the train are unknown
    return Odometry(start, v, seg, np.concatenate([[0.0], np.cumsum(var)])[:n], source, direction)
