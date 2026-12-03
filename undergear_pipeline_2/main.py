"""UnderGear Pipeline 2.

    python main.py --config config/gcp_gpu.yaml --video /data/input/train.mp4

Run the same command again to resume. Exit codes: 0 success, 1 error, 2 partial, 3 failed output
checks, 75 interrupted.
"""
from __future__ import annotations

import argparse
import signal
import sys
import threading
from pathlib import Path

HERE = Path(__file__).resolve().parent
# Import as a package; the script folder itself must not shadow other modules (input, config, utils ...).
sys.path[:] = [str(HERE.parent)] + [p for p in sys.path if Path(p or ".").resolve() != HERE]

from undergear_pipeline_2.config.schema import load_config  # noqa: E402
from undergear_pipeline_2.input.video import probe  # noqa: E402
from undergear_pipeline_2.pipeline import STAGES, run  # noqa: E402
from undergear_pipeline_2.storage.store import Interrupted  # noqa: E402
from undergear_pipeline_2.utils.logs import log, setup_logging  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(HERE / "config" / "default.yaml"))
    ap.add_argument("--video", help="complete train video (never modified)")
    ap.add_argument("--checkpoint", help="RF-DETR checkpoint")
    ap.add_argument("--train-id")
    ap.add_argument("--output-dir")
    ap.add_argument("--debug-seconds", type=float, help="process only this many seconds")
    ap.add_argument("--start", type=float, default=0.0, help="start time in seconds")
    ap.add_argument("--debug-render", action="store_true", help="also draw uncertain and rejected items")
    ap.add_argument("--force-stage", choices=STAGES, help="recompute this stage and all later ones")
    ap.add_argument("--overwrite", action="store_true", help="allow replacing results of another video")
    ap.add_argument("--verbose", action="store_true")
    a = ap.parse_args(argv)
    over: dict = {}
    for name in ("video", "checkpoint", "train_id", "output_dir"):
        if getattr(a, name):
            over[name] = getattr(a, name)
    if a.debug_render:
        over["rendering"] = {"debug": True}
    stop = threading.Event()
    for s in (signal.SIGTERM, signal.SIGINT):
        signal.signal(s, lambda *_: stop.set())
    try:
        cfg = load_config(a.config, over)
        if a.debug_seconds or a.start:  # a partial run must not replace the full run's results
            cfg.train_id += "_SEGMENT"
        setup_logging(Path(cfg.output_dir) / cfg.train_id / "logs", a.verbose)
        start = frames = 0
        if a.debug_seconds or a.start:
            if not cfg.video:
                raise ValueError("no input video given (--video)")
            fps = probe(Path(cfg.video)).fps
            start, frames = round(a.start * fps), round((a.debug_seconds or 0) * fps)
        summary = run(cfg, start, frames or None, a.force_stage, a.overwrite, stop)
    except Interrupted as e:
        log.warning("interrupted: %s", e)
        return 75
    except Exception as e:
        log.exception("pipeline error") if log.handlers else None
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    return {"SUCCESS": 0, "PARTIAL": 2}.get(summary["status"], 3)


if __name__ == "__main__":
    sys.exit(main())
