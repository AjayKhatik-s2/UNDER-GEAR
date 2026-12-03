"""Measure inference speed and GPU memory for several batch sizes on the real video.

    python scripts/benchmark_gpu.py --config config/gcp_gpu.yaml --video VIDEO --batches 4 8 16 32
"""
import argparse
import sys
import time

from _common import ROOT, config, sample_frames


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(ROOT / "config" / "gcp_gpu.yaml"))
    ap.add_argument("--video", required=True)
    ap.add_argument("--checkpoint")
    ap.add_argument("--batches", type=int, nargs="+", default=[4, 8, 16, 32])
    ap.add_argument("--frames", type=int, default=64)
    a = ap.parse_args()
    import torch

    from undergear_pipeline_2.detection.rfdetr_detector import RFDETRDetector

    cfg = config(a)
    det = RFDETRDetector(cfg.detector, cfg.checkpoint)
    frames = list(sample_frames(a.video, a.frames))[: a.frames]
    det.predict(frames[:4])  # warm-up
    for b in a.batches:
        det.batch_size = b
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        t = time.perf_counter()
        for i in range(0, len(frames), b):
            det.predict(frames[i : i + b])
        dt = time.perf_counter() - t
        if det.batch_size != b:
            print(f"batch {b}: out of memory (reduced to {det.batch_size})")
            break
        mem = torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0
        print(f"batch {b:3d}: {len(frames) / dt:7.1f} frames/s, {1000 * dt / len(frames):6.1f} ms/frame, peak {mem:.2f} GB")
    print("Inference only; decoding, snapshots and video encoding come on top.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
