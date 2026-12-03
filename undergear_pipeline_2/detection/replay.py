"""Reads detections from a JSON file: {"frame": [[class_id, conf, x1, y1, x2, y2], ...]}.

Used by the synthetic tests, and to run the later stages on detections produced elsewhere.
"""
from __future__ import annotations

from pathlib import Path

from ..storage.store import file_sha256, read_json
from .base import RawDetection


class ReplayDetector:
    def __init__(self, path: str):
        self.path = Path(path)
        self.data = read_json(self.path)

    def describe(self) -> dict:
        return {"backend": "replay", "file": self.path.name, "sha256": file_sha256(self.path)}

    def predict(self, frames):
        return [
            [RawDetection(int(d[0]), float(d[1]), tuple(map(float, d[2:6]))) for d in self.data.get(str(i), [])]
            for i, _ in frames
        ]
