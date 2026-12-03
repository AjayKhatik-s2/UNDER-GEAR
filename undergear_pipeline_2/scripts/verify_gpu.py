"""GPU and checkpoint check: driver, CUDA, weights, one forward pass, video encoder.

    python scripts/verify_gpu.py --config config/gcp_gpu.yaml
"""
import argparse
import subprocess
import sys

from _common import ROOT, config


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=str(ROOT / "config" / "gcp_gpu.yaml"))
    ap.add_argument("--checkpoint")
    a = ap.parse_args()
    failed = []

    def step(name, fn):
        try:
            print(f"[ OK ] {name}: {fn()}", flush=True)
        except Exception as e:
            failed.append(name)
            print(f"[FAIL] {name}: {e}", flush=True)

    def driver():
        q = ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"]
        return subprocess.run(q, capture_output=True, text=True, check=True).stdout.strip()

    def cuda():
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError(f"torch {torch.__version__} (CUDA build {torch.version.cuda}) sees no GPU")
        x = torch.randn(2048, 2048, device="cuda")
        value = float((x @ x).abs().mean())
        if value != value:
            raise RuntimeError("GPU computation returned NaN")
        return f"torch {torch.__version__}, CUDA {torch.version.cuda}, {torch.cuda.get_device_name(0)}"

    def model():
        import numpy as np

        from undergear_pipeline_2.detection.rfdetr_detector import RFDETRDetector

        cfg = config(a)
        det = RFDETRDetector(cfg.detector, cfg.checkpoint)
        det.predict([(0, np.full((720, 1280, 3), 114, np.uint8))])
        if not det.device.startswith("cuda"):
            raise RuntimeError(f"model ran on {det.device}, not on a GPU")
        where = next(det.predictor.model.model.parameters()).device if det.predictor.__class__.__name__ == det.variant else det.device
        return f"{det.variant}, every checkpoint tensor verified, forward pass done on {where}"

    def encoder():
        from undergear_pipeline_2.rendering.ffmpeg import choose_encoder, find_ffmpeg

        exe = find_ffmpeg()
        return f"{choose_encoder(exe, 'auto')} via {exe}"

    step("NVIDIA driver", driver)
    step("CUDA computation", cuda)
    step("RF-DETR checkpoint on GPU", model)
    step("H.264 encoder", encoder)
    print("\nFAILED: " + ", ".join(failed) if failed else "\nAll checks passed.")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
