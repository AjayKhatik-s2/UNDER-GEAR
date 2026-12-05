"""RF-DETR through its own Python API."""
from __future__ import annotations

import importlib.metadata
from pathlib import Path

import cv2
import numpy as np

from ..config.schema import DetectorCfg
from ..utils.logs import log
from . import checkpoint as ck
from .base import RawDetection


def choose_device(requested: str, allow_cpu: bool, torch) -> str:
    """Resolve the device. CPU is used only when asked for or explicitly allowed."""
    if requested == "cpu":
        return "cpu"
    if requested not in ("auto", "cuda") and not (requested.startswith("cuda:") and requested[5:].isdigit()):
        raise ValueError(f"invalid device '{requested}'; use cuda, cuda:N, auto or cpu")
    if torch.cuda.is_available():
        n = torch.cuda.device_count()
        index = int(requested[5:]) if requested.startswith("cuda:") else 0
        if index >= n:
            raise RuntimeError(f"{requested} requested but only {n} GPU(s) are visible")
        return f"cuda:{index}"
    if requested == "auto" or allow_cpu:
        log.warning("CUDA is not available; running on CPU, which is much slower")
        return "cpu"
    raise RuntimeError(
        "CUDA is not available and CPU fallback is off. Run scripts/verify_gpu.py, "
        "or set detector.allow_cpu_fallback: true."
    )


def is_oom(e: BaseException, torch) -> bool:
    cls = getattr(torch.cuda, "OutOfMemoryError", None)
    return (cls is not None and isinstance(e, cls)) or "out of memory" in str(e).lower()


class RFDETRDetector:
    def __init__(self, cfg: DetectorCfg, checkpoint_path: str):
        import rfdetr
        import torch

        self.torch, self.cfg = torch, cfg
        self.device = choose_device(cfg.device, cfg.allow_cpu_fallback, torch)
        path = Path(checkpoint_path).resolve()
        raw = ck.load_raw(path)
        self.info = ck.inspect(raw)
        specs = ck.variant_specs(rfdetr)
        self.variant = ck.match_variant(self.info, specs, cfg.variant)
        self.resolution = cfg.resolution or self.info.native_resolution
        ck.check_resolution(self.resolution, specs[self.variant])
        log.info("checkpoint: %s, %d classes, native %d px, running at %d px on %s",
                 self.variant, self.info.num_classes, self.info.native_resolution, self.resolution, self.device)
        model = getattr(rfdetr, self.variant)(
            pretrain_weights=str(path), num_classes=self.info.num_classes, device=self.device
        )
        net, original = model.model.model, ck.state_dict_of(raw)
        rebuilt = ck.verify_loaded(net.state_dict(), original, ck.schema_buffers(net, original))
        if rebuilt:
            log.info("checkpoint predates %s; using the model's own empty detection-only value", rebuilt)
        # fp16 uses the package's own predictor snapshot; compile=False keeps the batch size flexible.
        self.predictor = model
        if cfg.precision == "fp16":
            if self.device == "cpu":
                raise ValueError("precision fp16 needs a GPU")
            if self.resolution != self.info.native_resolution:
                raise ValueError("fp16 supports only the native resolution")
            if not hasattr(model, "inference"):
                raise RuntimeError("this rfdetr version has no inference(); use precision fp32")
            self.predictor = model.inference(compile=False, dtype=torch.float16)
        self.batch_size = cfg.batch_size
        # Fail before a long run, not during it, if the model cannot execute on this device.
        self._run([np.full((64, 64, 3), 114, np.uint8)])
        log.info("model check: one forward pass succeeded on %s", self.device)

    def describe(self) -> dict:
        return {
            "backend": "rfdetr",
            "rfdetr_version": importlib.metadata.version("rfdetr"),
            "torch_version": str(self.torch.__version__),
            "device": self.device,
            "variant": self.variant,
            "resolution": self.resolution,
            "checkpoint_info": self.info.to_dict(),
        }

    def _run(self, images: list[np.ndarray]) -> list:
        kw = {"threshold": self.cfg.score_floor, "include_source_image": False, "antialias": self.cfg.antialias}
        if self.resolution != self.info.native_resolution:
            kw["shape"] = (self.resolution, self.resolution)
        out = self.predictor.predict(images, **kw)
        return out if isinstance(out, list) else [out]

    def predict(self, frames: list[tuple[int, np.ndarray]]) -> list[list[RawDetection]]:
        images = [cv2.cvtColor(img, cv2.COLOR_BGR2RGB) for _, img in frames]
        results: list = []
        i = 0
        while i < len(images):
            batch = images[i : i + self.batch_size]
            oom = False
            try:
                out = self._run(batch)
            except RuntimeError as e:
                if not is_oom(e, self.torch) or self.batch_size == 1:
                    raise
                oom = True
            if oom:  # handled outside `except`, so the traceback no longer holds GPU tensors
                self.batch_size = max(1, min(self.batch_size, len(batch)) // 2)
                self.torch.cuda.empty_cache()
                log.warning("GPU out of memory; batch size reduced to %d", self.batch_size)
                continue
            if len(out) != len(batch):
                raise RuntimeError(f"model returned {len(out)} results for {len(batch)} images")
            results.extend(out)
            i += len(batch)
        return [self._parse(d, img.shape) for d, img in zip(results, images)]

    @staticmethod
    def _parse(det, shape) -> list[RawDetection]:
        h, w = shape[:2]
        out = []
        for box, conf, cid in zip(det.xyxy, det.confidence, det.class_id):
            x1, y1, x2, y2 = (float(v) for v in box)
            x1, x2 = max(0.0, x1), min(float(w), x2)
            y1, y2 = max(0.0, y1), min(float(h), y2)
            if x2 - x1 >= 2 and y2 - y1 >= 2 and np.isfinite(conf):
                out.append(RawDetection(int(cid), float(conf), (x1, y1, x2, y2)))
        return out
