"""Shared start-up for the helper scripts."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT.parent))


def config(args):
    """Load the config with the command line's checkpoint and video."""
    import logging

    from undergear_pipeline_2.config.schema import load_config

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    over = {k: v for k in ("checkpoint", "video") if (v := getattr(args, k, None))}
    return load_config(args.config, over)


def sample_frames(video: str, count: int):
    """Evenly spaced (frame number, image) pairs, read sequentially."""
    from undergear_pipeline_2.input.video import probe, read_frames

    info = probe(Path(video))
    step = max(1, info.frame_count // count)
    for f in read_frames(info, want=lambda i: i % step == 0):
        if f.image is not None:
            yield f.index, f.image
