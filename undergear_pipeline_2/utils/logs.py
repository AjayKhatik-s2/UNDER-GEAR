from __future__ import annotations

import logging
import sys
from pathlib import Path

log = logging.getLogger("undergear")


def setup_logging(log_dir: Path, verbose: bool = False) -> None:
    log_dir.mkdir(parents=True, exist_ok=True)
    for h in list(log.handlers):
        log.removeHandler(h)
        h.close()
    fmt = logging.Formatter("%(asctime)s %(levelname)-7s %(message)s")
    for h in (logging.StreamHandler(sys.stdout), logging.FileHandler(log_dir / "pipeline.log", encoding="utf-8")):
        h.setFormatter(fmt)
        log.addHandler(h)
    log.setLevel(logging.DEBUG if verbose else logging.INFO)
    log.propagate = False


def memory_text() -> str:
    parts = []
    try:
        import psutil

        parts.append(f"rss={psutil.Process().memory_info().rss / 1e9:.2f}GB")
    except ImportError:
        pass
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_available():
        parts.append(f"gpu_peak={torch.cuda.max_memory_allocated() / 1e9:.2f}GB")
    return " ".join(parts)
