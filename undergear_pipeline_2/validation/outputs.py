"""Checks on finished outputs. Every check reads the files back from disk."""
from __future__ import annotations

import csv
from pathlib import Path

import cv2

from ..storage.store import read_json
from ..utils.types import CONFIRMED


def check_video(path: Path, frames: int, fps: float, width: int, height: int) -> list[str]:
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            return ["annotated video cannot be opened"]
        errors = []
        n = 0
        while cap.grab():
            n += 1
        if n != frames:
            errors.append(f"annotated video has {n} frames, expected {frames}")
        if abs(cap.get(cv2.CAP_PROP_FPS) - fps) > 0.01 * fps:
            errors.append(f"annotated video runs at {cap.get(cv2.CAP_PROP_FPS):.3f} fps, expected {fps:.3f}")
        size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        if size != (width + width % 2, height + height % 2):
            errors.append(f"annotated video is {size}, expected {(width, height)}")
        return errors
    finally:
        cap.release()


def check_pdf(path: Path, confirmed_ids: list[str]) -> list[str]:
    from pypdf import PdfReader

    try:
        pages = [pg.extract_text() for pg in PdfReader(str(path)).pages]
    except Exception as e:
        return [f"PDF cannot be read: {e}"]
    errors = []
    heads = [t.strip().splitlines()[0].strip() if t.strip() else "" for t in pages]
    for b in confirmed_ids:
        starts = sum(1 for t in pages if b in [x.strip() for x in t.splitlines()])
        if starts != 1:
            errors.append(f"PDF has {starts} sections for {b}, expected 1")
    if not heads or not heads[0]:
        errors.append("PDF summary page is empty")
    return errors


def check_tables(out: Path) -> list[str]:
    errors = []
    try:
        s = read_json(out / "train_summary.json")
        with open(out / "bogie_summary.csv", encoding="utf-8", newline="") as f:
            bogies = list(csv.DictReader(f))
        with open(out / "component_inventory.csv", encoding="utf-8", newline="") as f:
            items = list(csv.DictReader(f))
    except (OSError, ValueError) as e:
        return [f"result tables cannot be read: {e}"]
    t = s["totals"]
    if sum(b["status"] == CONFIRMED for b in bogies) != t["confirmed_bogies"] or len(bogies) != len(s["bogies"]):
        errors.append("bogie counts differ between JSON and CSV")
    if len(items) != len(s["wheel_tracks"]) + len(s["component_tracks"]):
        errors.append("component counts differ between JSON and CSV")
    ids = [i["track_id"] for i in items]
    if len(ids) != len(set(ids)):
        errors.append("duplicate track IDs in the inventory")
    known = {b["bogie_id"] for b in bogies}
    if any(i["bogie_id"] and i["bogie_id"] not in known for i in items):
        errors.append("a component refers to an unknown bogie")
    listed = [c for b in s["bogies"] for c in b["component_ids"]]
    if len(listed) != len(set(listed)):
        errors.append("a component is listed under more than one bogie")
    for i in items:
        if i["snapshot_file"] and cv2.imread(str(out / i["snapshot_file"])) is None:
            errors.append(f"snapshot unreadable: {i['snapshot_file']}")
    return errors
