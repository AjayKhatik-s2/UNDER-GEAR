"""One summary dictionary feeds JSON, CSV and PDF, so their totals cannot drift apart."""
from __future__ import annotations

import csv
import io
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from ..config.schema import Config
from ..storage.store import atomic_bytes
from ..tracking.odometry import Odometry
from ..utils.types import ASSIGNED, CONFIRMED, INCOMPLETE, UNASSIGNED, UNCERTAIN, Association, Bogie, Track


def track_record(t: Track, snap: dict | None, bogie_id: str | None, link: dict | None) -> dict:
    d = t.to_dict()
    for o in d["observations"]:
        o.pop("hist", None)
    return {
        **d, "bogie_id": bogie_id, "first_frame": t.first_frame, "last_frame": t.last_frame,
        "first_ts": t.observations[0].ts, "last_ts": t.observations[-1].ts,
        "observation_count": len(t.observations), "mean_confidence": round(t.mean_conf, 4),
        "association": link, "snapshot": snap,
    }


def build_summary(cfg: Config, video: dict, segment: dict, detector: dict, det_stats: dict, rows: list[dict],
                  wheels: list[Track], comps: list[Track], bogies: list[Bogie], bogie_info: dict,
                  wagons: list[dict], assoc: list[Association], snaps: dict[str, dict], odo: Odometry,
                  warnings: list[str]) -> dict:
    links = {a.track_id: a.to_dict() for a in assoc}
    owner = {w: b.bogie_id for b in bogies for w in b.wheel_ids}
    good_w = [t for t in wheels if t.confirmed]
    good_c = [t for t in comps if t.confirmed]
    wheel_records = [track_record(t, snaps.get(t.track_id), owner.get(t.track_id), None) for t in good_w]
    comp_records = [track_record(t, snaps.get(t.track_id), links[t.track_id]["bogie_id"], links[t.track_id])
                    for t in good_c]
    status = Counter(b.status for b in bogies)
    inventory: dict[str, Counter] = {b.bogie_id: Counter() for b in bogies}
    for r in [*wheel_records, *comp_records]:
        if r["bogie_id"]:
            inventory[r["bogie_id"]][r["class_name"]] += 1
    wheel_frames = {o.frame for t in good_w for o in t.observations}
    processed = sum(r["status"].startswith("PROCESSED") for r in rows)
    seen = Counter(a.status for a in assoc)
    records = []
    for b in bogies:
        d = b.to_dict()
        d["inventory"] = dict(sorted(inventory[b.bogie_id].items()))
        d["component_ids"] = [r["track_id"] for r in comp_records if r["bogie_id"] == b.bogie_id]
        d["uncertain_component_ids"] = [a.track_id for a in assoc
                                        if a.status == UNCERTAIN and a.candidate_bogie_id == b.bogie_id]
        records.append(d)
    return {
        "train_id": cfg.train_id,
        "processed_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "status": None,  # filled in after the outputs have been checked
        "video": video,
        "segment": segment,
        "detector": detector,
        "totals": {
            "confirmed_bogies": status[CONFIRMED], "uncertain_bogies": status[UNCERTAIN],
            "incomplete_bogies": status[INCOMPLETE], "estimated_wagons": len(wagons),
            "components_by_class": dict(sorted(Counter(r["class_name"] for r in [*wheel_records, *comp_records]).items())),
            "components_assigned": seen[ASSIGNED], "components_uncertain": seen[UNCERTAIN],
            "components_unassigned": seen[UNASSIGNED],
            "objects_without_valid_snapshot": sum(s["status"] != "OK" for s in snaps.values()),
        },
        "tracking": {
            "wheel_tracks_confirmed": len(good_w), "wheel_tracks_rejected": len(wheels) - len(good_w),
            "component_tracks_confirmed": len(good_c), "component_tracks_rejected": len(comps) - len(good_c),
        },
        "wheel_coverage": {
            "processed_frames": processed, "frames_with_tracked_wheel": len(wheel_frames),
            "pct": round(100 * len(wheel_frames) / max(processed, 1), 2),
        },
        "frames": dict(Counter(r["status"] for r in rows)),
        "detection_stats": det_stats,
        "odometry": odo.summary(),
        "bogie_reconstruction": bogie_info,
        "warnings": warnings,
        "bogies": records,
        "wagons": wagons,
        "wheel_tracks": wheel_records,
        "component_tracks": comp_records,
        "rejected_tracks": [
            {"track_id": t.track_id, "class_name": t.class_name, "first_frame": t.first_frame,
             "last_frame": t.last_frame, "observation_count": len(t.observations), "flags": t.flags}
            for t in [*wheels, *comps] if not t.confirmed],
    }


def _write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    buf = io.StringIO(newline="")
    w = csv.DictWriter(buf, fields, lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    atomic_bytes(path, buf.getvalue().encode("utf-8"))


def write_csvs(summary: dict, out: Path, class_names: list[str]) -> None:
    extra = sorted({c for b in summary["bogies"] for c in b["inventory"]} - set(class_names))
    classes = [*class_names, *extra]
    rows = []
    for b in summary["bogies"]:
        rows.append({
            "sequence": b["sequence"], "bogie_id": b["bogie_id"], "status": b["status"],
            "confidence": b["confidence"], "wagon_id": b["wagon_id"] or "", "wagon_status": b["wagon_status"],
            "wheel_track_ids": " ".join(b["wheel_ids"]), "first_frame": b["first_frame"],
            "last_frame": b["last_frame"], "first_ts": round(b["first_ts"], 3), "last_ts": round(b["last_ts"], 3),
            **{f"count_{c}": b["inventory"].get(c, 0) for c in classes},
            "reasons": "; ".join(b["evidence"].get("reasons", [])),
        })
    _write_csv(out / "bogie_summary.csv", rows, [
        "sequence", "bogie_id", "status", "confidence", "wagon_id", "wagon_status", "wheel_track_ids",
        "first_frame", "last_frame", "first_ts", "last_ts", *[f"count_{c}" for c in classes], "reasons"])
    rows = []
    for r in [*summary["wheel_tracks"], *summary["component_tracks"]]:
        s, a = r["snapshot"] or {}, r["association"]
        rows.append({
            "track_id": r["track_id"], "class_name": r["class_name"], "bogie_id": r["bogie_id"] or "",
            "association_status": a["status"] if a else "WHEEL_MEMBER",
            "candidate_bogie_id": (a["candidate_bogie_id"] or "") if a else "",
            "association_confidence": a["confidence"] if a else "",
            "association_reason": a["evidence"].get("reason", "") if a else "part of the bogie's wheel grouping",
            "observations": r["observation_count"], "mean_confidence": r["mean_confidence"],
            "first_frame": r["first_frame"], "last_frame": r["last_frame"],
            "snapshot_status": s.get("status", ""), "snapshot_file": s.get("file") or "",
            "snapshot_frame": s.get("frame", ""), "snapshot_quality": s.get("quality_score", ""),
        })
    _write_csv(out / "component_inventory.csv", rows, [
        "track_id", "class_name", "bogie_id", "association_status", "candidate_bogie_id",
        "association_confidence", "association_reason", "observations", "mean_confidence", "first_frame",
        "last_frame", "snapshot_status", "snapshot_file", "snapshot_frame", "snapshot_quality"])
