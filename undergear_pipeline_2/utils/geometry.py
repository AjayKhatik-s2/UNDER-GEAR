from __future__ import annotations

import numpy as np

from .types import Detection


def iou(a, b) -> float:
    ix = min(a[2], b[2]) - max(a[0], b[0])
    iy = min(a[3], b[3]) - max(a[1], b[1])
    if ix <= 0 or iy <= 0:
        return 0.0
    inter = ix * iy
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def containment(a, b) -> float:
    """Share of the smaller box that lies inside the other one."""
    ix = min(a[2], b[2]) - max(a[0], b[0])
    iy = min(a[3], b[3]) - max(a[1], b[1])
    if ix <= 0 or iy <= 0:
        return 0.0
    small = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return ix * iy / small if small > 0 else 0.0


def cut_sides(bbox, width: int, margin: float) -> tuple[bool, bool]:
    """(left cut, right cut) by the frame border."""
    return bbox[0] <= margin, bbox[2] >= width - margin


def corrected_cx(d: Detection, ref_w: float | None, width: int, margin: float) -> float:
    """Horizontal centre of the full object, even when the frame border cuts the box."""
    left, right = cut_sides(d.bbox, width, margin)
    if ref_w is None or left == right:
        return d.cx
    w = max(ref_w, d.w)
    return d.bbox[2] - w / 2 if left else d.bbox[0] + w / 2


def reference_size(dets: list[Detection], width: int, margin: float) -> tuple[float, float] | None:
    """Median (w, h) of boxes not cut at the left or right border."""
    ok = [d for d in dets if not any(cut_sides(d.bbox, width, margin))]
    if not ok:
        return None
    return float(np.median([d.w for d in ok])), float(np.median([d.h for d in ok]))


def nms(dets: list[Detection], iou_thr: float, contain_thr: float) -> tuple[list[Detection], list[Detection]]:
    """Greedy NMS over the given detections. Returns (kept, suppressed)."""
    kept: list[Detection] = []
    dropped: list[Detection] = []
    for d in sorted(dets, key=lambda x: -x.conf):
        if any(iou(d.bbox, k.bbox) > iou_thr or containment(d.bbox, k.bbox) > contain_thr for k in kept):
            dropped.append(d)
        else:
            kept.append(d)
    return kept, dropped
