"""Synthetic trains with known truth. No real images, videos or model predictions are used."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from undergear_pipeline_2.config.schema import Config, load_config
from undergear_pipeline_2.tracking.core import Scene
from undergear_pipeline_2.utils.geometry import reference_size
from undergear_pipeline_2.utils.types import Detection

W, H, FPS = 480, 360, 60.0
IDS = {"axel_box": 1, "big_spring": 2, "small_spring": 3, "occulated_spring": 4, "wheel": 5}
WHEEL_W, AXLE = 200, 720  # bogie axle spacing exceeds the frame width, so axles are never in view together
SIZE = {"wheel": (WHEEL_W, 100), "axel_box": (60, 70), "big_spring": (70, 90), "small_spring": (46, 80),
        "occulated_spring": (46, 80)}
CY = {"wheel": 290, "axel_box": 130, "big_spring": 140, "small_spring": 125, "occulated_spring": 125}
COLOR = {"wheel": (60, 60, 200), "axel_box": (0, 180, 220), "big_spring": (60, 190, 60), "small_spring": (220, 140, 50),
         "occulated_spring": (200, 80, 200)}


@dataclass
class Part:
    cls: str
    s: float  # distance behind the front of the train
    bogie: int
    cy: float | None = None
    w: float | None = None


@dataclass
class Train:
    parts: list[Part]
    direction: int = 1  # +1: moves left to right
    speed: float = 17.0
    accel: float = 0.0  # px per frame squared
    frames: int = 0
    skip: dict = field(default_factory=dict)  # part index -> set of frames without a detection

    def __post_init__(self):
        if not self.frames:
            need = max(p.s for p in self.parts) + W + 2 * WHEEL_W
            while self.travel(self.frames) < need:
                self.frames += 1

    def travel(self, f: int) -> float:
        return self.speed * f + self.accel * f * f / 2

    def box(self, p: Part, f: int):
        """Visible box of a part in a frame, or None."""
        w, h = SIZE[p.cls]
        w = p.w or w
        x = self.travel(f) - p.s - WHEEL_W
        x = x if self.direction > 0 else W - x
        cy = p.cy if p.cy is not None else CY[p.cls]
        x1, x2 = max(0.0, x - w / 2), min(float(W), x + w / 2)
        return None if x2 - x1 < 0.3 * w else (x1, cy - h / 2, x2, cy + h / 2)

    def detections(self, rng=None, noise: float = 1.0, conf: float = 0.9) -> dict[int, list[Detection]]:
        rng = rng or np.random.default_rng(0)
        out: dict[int, list[Detection]] = {}
        for f in range(self.frames):
            out[f] = []
            for i, p in enumerate(self.parts):
                b = self.box(p, f)
                if b is None or f in self.skip.get(i, ()):
                    continue
                n = rng.normal(0, noise, 4)
                # Cut edges stay exactly on the border, as detectors clip there.
                x1 = 0.0 if b[0] <= 0 else max(0.0, b[0] + n[0])
                x2 = float(W) if b[2] >= W else min(float(W), b[2] + n[2])
                out[f].append(Detection(f, f / FPS, IDS[p.cls], p.cls, float(np.clip(conf + rng.normal(0, 0.03), 0.05, 1)),
                                        (x1, b[1] + n[1], x2, b[3] + n[3])))
        return out

    def write_video(self, path: Path) -> None:
        wr = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), FPS, (W, H))
        assert wr.isOpened()
        rng = np.random.default_rng(1)
        tex = rng.integers(-40, 40, (400, 400, 1), dtype=np.int16)
        bg = np.clip(110 + tex[:H, :1] // 2 + np.zeros((H, W, 3), np.int16), 0, 255).astype(np.uint8)
        for f in range(self.frames):
            img = bg.copy()
            for p in self.parts:
                b = self.box(p, f)
                if b:
                    x1, y1, x2, y2 = (int(v) for v in b)
                    if x2 > x1 and y2 > y1:
                        patch = np.array(COLOR[p.cls], np.int16) + tex[: y2 - y1, : x2 - x1]
                        img[y1:y2, x1:x2] = np.clip(patch, 0, 255)
            wr.write(img)
        wr.release()


def bogie_starts(n: int, coupling: float = 1150, inside: float = 2600) -> list[float]:
    """Front axle positions. Wagons hold two bogies; the first spacing is inside a wagon."""
    out, s = [], 0.0
    for i in range(n):
        out.append(s)
        s += AXLE + (inside if i % 2 == 0 else coupling)
    return out


def bogie_parts(s: float, k: int, components: bool = True, four_wheel: bool = False) -> list[Part]:
    parts = []
    for a in (s, s + AXLE):
        parts.append(Part("wheel", a, k))
        if four_wheel:
            parts.append(Part("wheel", a + 12, k, cy=170))
        if components:
            parts += [Part("axel_box", a, k), Part("small_spring", a - 72, k), Part("small_spring", a + 72, k)]
    if components:
        parts += [Part("big_spring", s + 0.41 * AXLE, k), Part("big_spring", s + 0.59 * AXLE, k)]
    return parts


def make_train(n: int, components: bool = True, four_wheel: bool = False, **kw) -> Train:
    return Train([p for k, s in enumerate(bogie_starts(n)) for p in bogie_parts(s, k, components, four_wheel)], **kw)


def make_config(**over) -> Config:
    return load_config(Path(__file__).parent.parent / "config" / "default.yaml", {"min_free_gb": 0, **over})


def make_scene(dets: dict[int, list[Detection]], cfg: Config) -> Scene:
    def group_of(name):
        return next((f"group{i}" for i, g in enumerate(cfg.swap_groups) if name in g), name)

    by: dict[str, list[Detection]] = {}
    for ds in dets.values():
        for d in ds:
            by.setdefault(group_of(d.class_name), []).append(d)
    refs = {g: r for g, x in by.items() if (r := reference_size(x, W, cfg.edge_margin_px))}
    return Scene(W, H, FPS, cfg.edge_margin_px, refs, group_of)


def analyse(dets: dict[int, list[Detection]], cfg: Config, frames: int):
    """Wheels -> odometry -> bogies, as in the pipeline."""
    from undergear_pipeline_2.bogie.reconstruction import reconstruct
    from undergear_pipeline_2.tracking.odometry import build_odometry
    from undergear_pipeline_2.tracking.wheel_tracker import merge_by_position, number_tracks, track_wheels

    scene = make_scene(dets, cfg)
    wd = {f: [d for d in ds if d.class_name == "wheel"] for f, ds in dets.items()}
    tracks = track_wheels(wd, cfg.wheel_tracking, scene)
    odo = build_odometry(tracks, cfg.odometry, scene, 0, frames)
    tracks = number_tracks(merge_by_position(tracks, cfg.wheel_tracking, scene, odo), "WHEEL")
    bogies, details = reconstruct(tracks, cfg.bogie, scene, odo, "wheel", cfg.wheel_tracking.min_hits)
    return scene, tracks, odo, bogies, details


def replay_json(dets: dict[int, list[Detection]]) -> dict:
    return {str(f): [[d.class_id, d.conf, *d.bbox] for d in ds] for f, ds in dets.items() if ds}
