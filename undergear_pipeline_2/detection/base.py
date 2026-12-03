from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np


@dataclass
class RawDetection:
    class_id: int
    conf: float
    bbox: tuple[float, float, float, float]


class Detector(Protocol):
    """Replace the model by implementing this; nothing downstream knows about RF-DETR."""

    def describe(self) -> dict: ...

    def predict(self, frames: list[tuple[int, np.ndarray]]) -> list[list[RawDetection]]:
        """(frame number, BGR image) pairs in, one list of detections per image out."""
        ...
