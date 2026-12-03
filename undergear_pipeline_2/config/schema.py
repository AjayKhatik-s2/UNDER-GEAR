"""Configuration with validation. Unknown keys are errors, so typos cannot pass silently."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator


class M(BaseModel):
    model_config = ConfigDict(extra="forbid", protected_namespaces=())



class ClassCfg(M):
    name: str
    threshold: float = Field(0.5, ge=0, le=1)
    color: tuple[int, int, int] = (200, 200, 200)  # BGR
    # Expected positions along a bogie: 0 = first axle, 1 = second axle.
    slots: list[tuple[float, float]] = [(-0.25, 1.25)]


class DetectorCfg(M):
    backend: Literal["rfdetr", "replay"] = "rfdetr"
    replay_file: str | None = None
    variant: str = "auto"
    device: str = "cuda"
    allow_cpu_fallback: bool = False
    batch_size: int = Field(8, ge=1)
    resolution: int | None = None
    precision: Literal["fp32", "fp16"] = "fp32"
    antialias: bool = False
    score_floor: float = Field(0.2, ge=0.01, le=1)
    classes: dict[int, ClassCfg]
    wheel_class: str = "wheel"
    nms_iou: float = Field(0.6, gt=0, le=1)
    nms_containment: float = Field(0.85, gt=0, le=1)


class VideoCfg(M):
    stride: int = Field(1, ge=1)
    allow_risky_stride: bool = False
    chunk_frames: int = Field(500, ge=1)
    prefetch_frames: int = Field(24, ge=1)
    max_decode_failures: int = Field(60, ge=1)


class TrackerCfg(M):
    min_hits: int = Field(3, ge=1)
    max_age_s: float = Field(0.25, gt=0)
    tentative_max_age_s: float = Field(0.04, gt=0)
    gate_x: float = Field(0.5, gt=0)  # fraction of reference box width
    gate_y: float = Field(0.4, gt=0)  # fraction of reference box height
    w_distance: float = 1.0
    w_iou: float = 0.5
    w_size: float = 0.3
    w_conf: float = 0.1
    w_appearance: float = 0.2
    max_cost: float = 1.6
    merge_gap_s: float = Field(0.6, ge=0)
    merge_tol: float = Field(0.25, gt=0)
    duplicate_iou: float = Field(0.5, gt=0, le=1)


class OdometryCfg(M):
    max_interp_s: float = Field(2.5, gt=0)
    max_extrap_s: float = Field(0.5, ge=0)
    smooth_frames: int = Field(9, ge=1)
    accel_uncertainty: float = Field(0.0005, ge=0)  # speed change per frame, as share of speed
    velocity_noise: float = Field(0.01, ge=0)  # floor on speed error, as share of speed


class BogieCfg(M):
    view: Literal["side", "four_wheel"] = "side"
    min_spacing: float = Field(1.6, gt=0)  # axle spacing / wheel width
    max_spacing: float = Field(4.2, gt=0)
    expected_spacing: float | None = None
    spacing_tolerance: float = Field(0.12, gt=0)
    min_reference_pairs: int = Field(3, ge=2)
    axle_tolerance: float = Field(0.35, gt=0)  # wheel widths
    max_relative_sigma: float = Field(0.12, gt=0)
    min_margin: float = Field(0.3, ge=0)
    wheel_width_px: float | None = None
    min_track_quality: float = Field(0.35, ge=0, le=1)

    @model_validator(mode="after")
    def _order(self):
        if self.min_spacing >= self.max_spacing:
            raise ValueError("bogie.min_spacing must be below bogie.max_spacing")
        return self


class WagonCfg(M):
    enabled: bool = True
    min_gaps: int = Field(4, ge=2)
    min_ratio: float = Field(1.3, gt=1)
    tolerance: float = Field(0.2, gt=0)


class AssocCfg(M):
    span_margin: float = Field(0.35, ge=0)
    min_confidence: float = Field(0.5, ge=0, le=1)
    min_margin: float = Field(0.2, ge=0, le=1)
    max_relative_sigma: float = Field(0.15, gt=0)


class SnapshotCfg(M):
    weights: dict[str, float] = {
        "confidence": 0.15, "sharpness": 0.25, "exposure": 0.1, "resolution": 0.1,
        "completeness": 0.2, "unoccluded": 0.15, "stability": 0.05,
    }
    sharpness_k: float = Field(120.0, gt=0)
    min_score: float = Field(0.35, ge=0, le=1)
    min_side_px: int = Field(24, ge=1)
    min_completeness: float = Field(0.5, ge=0, le=1)
    min_sharpness: float = Field(0.05, ge=0, le=1)
    target_side_px: int = Field(300, ge=1)
    padding: float = Field(0.08, ge=0)
    keep_candidates: int = Field(3, ge=1)
    jpeg_quality: int = Field(95, ge=50, le=100)

    @model_validator(mode="after")
    def _weights(self):
        names = {"confidence", "sharpness", "exposure", "resolution", "completeness", "unoccluded", "stability"}
        if set(self.weights) != names:
            raise ValueError(f"snapshot.weights needs exactly these keys: {sorted(names)}")
        if min(self.weights.values()) < 0 or sum(self.weights.values()) <= 0:
            raise ValueError("snapshot.weights must be non-negative and not all zero")
        return self


class RenderCfg(M):
    encoder: Literal["auto", "h264_nvenc", "libx264"] = "auto"
    quality: int = Field(21, ge=0, le=51)
    preset: str = "veryfast"
    debug: bool = False
    ffmpeg: str | None = None


class ReportCfg(M):
    title: str = "Undergear Inspection Report"
    images_per_row: int = Field(3, ge=1, le=5)
    page_size: Literal["A4", "LETTER"] = "A4"


class Config(M):
    train_id: str = "TRAIN_001"
    video: str | None = None
    checkpoint: str | None = None
    output_dir: str = "output"
    min_free_gb: float = Field(5, ge=0)
    edge_margin_px: float = Field(6, ge=0)
    swap_groups: list[list[str]] = []
    detector: DetectorCfg
    video_processing: VideoCfg = VideoCfg()
    wheel_tracking: TrackerCfg = TrackerCfg()
    component_tracking: TrackerCfg = TrackerCfg(min_hits=4)
    odometry: OdometryCfg = OdometryCfg()
    bogie: BogieCfg = BogieCfg()
    wagon: WagonCfg = WagonCfg()
    association: AssocCfg = AssocCfg()
    snapshot: SnapshotCfg = SnapshotCfg()
    rendering: RenderCfg = RenderCfg()
    report: ReportCfg = ReportCfg()

    @model_validator(mode="after")
    def _check(self):
        names = [c.name for c in self.detector.classes.values()]
        if len(set(names)) != len(names):
            raise ValueError("detector.classes has duplicate names")
        if self.detector.wheel_class not in names:
            raise ValueError(f"wheel_class '{self.detector.wheel_class}' is not in detector.classes")
        for g in self.swap_groups:
            if self.detector.wheel_class in g:
                raise ValueError("the wheel class cannot be in swap_groups")
        low = [c.name for c in self.detector.classes.values() if c.threshold < self.detector.score_floor]
        if low:
            raise ValueError(f"threshold below detector.score_floor for: {low}")
        if self.detector.backend == "replay" and not self.detector.replay_file:
            raise ValueError("detector.replay_file is required for the replay backend")
        if not self.train_id.replace("_", "").replace("-", "").isalnum():
            raise ValueError("train_id may only contain letters, digits, '_' and '-'")
        return self

    def class_cfg(self, name: str) -> ClassCfg:
        for c in self.detector.classes.values():
            if c.name == name:
                return c
        return ClassCfg(name=name)


def _merge(a: dict, b: dict) -> dict:
    out = dict(a)
    for k, v in b.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_config(path: str | Path, overrides: dict | None = None) -> Config:
    """Read YAML on top of default.yaml. ${VAR} in values is expanded from the environment."""
    base = Path(__file__).with_name("default.yaml")
    data: dict = {}
    for p in dict.fromkeys([base.resolve(), Path(path).resolve()]):
        data = _merge(data, yaml.safe_load(p.read_text(encoding="utf-8")) or {})
    data = _merge(data, overrides or {})

    def expand(v):
        if isinstance(v, str):
            out = os.path.expandvars(v)
            if "${" in out:
                raise ValueError(f"environment variable not set in config value: {v}")
            return out
        if isinstance(v, dict):
            return {k: expand(x) for k, x in v.items()}
        if isinstance(v, list):
            return [expand(x) for x in v]
        return v

    return Config.model_validate(expand(data))
