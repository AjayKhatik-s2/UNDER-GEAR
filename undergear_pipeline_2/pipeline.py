"""Stage orchestration: cached, resumable, and checked at the end."""
from __future__ import annotations

import importlib.metadata
import shutil
import threading
import time
from pathlib import Path

from .association.engine import associate
from .bogie.reconstruction import reconstruct
from .config.schema import Config
from .detection.stage import run_detection, to_detections
from .input.video import probe
from .rendering.annotator import render
from .rendering.ffmpeg import find_ffmpeg
from .reporting.pdf_report import write_pdf
from .reporting.tables import build_summary, write_csvs
from .snapshot.selector import select_snapshots
from .storage.store import StageStore, digest, file_sha256, read_json, video_fingerprint, write_json
from .tracking.component_tracker import stride_risk, track_components
from .tracking.core import Scene
from .tracking.odometry import Odometry, build_odometry
from .tracking.wheel_tracker import merge_by_position, number_tracks, track_wheels
from .utils.geometry import reference_size
from .utils.logs import log, memory_text
from .utils.types import ASSIGNED, Association, Bogie, ComponentTrack, WheelTrack
from .validation.outputs import check_pdf, check_tables, check_video
from .wagon.estimation import estimate_wagons

STAGES = ["detect", "wheels", "bogies", "components", "association", "snapshots", "render"]
CODE_VERSION = 1  # raise when a stage's logic changes, so old caches are not reused


def make_detector(cfg: Config):
    if cfg.detector.backend == "replay":
        from .detection.replay import ReplayDetector

        return ReplayDetector(cfg.detector.replay_file)
    from .detection.rfdetr_detector import RFDETRDetector

    return RFDETRDetector(cfg.detector, cfg.checkpoint)


def validate_inputs(cfg: Config) -> None:
    if not cfg.video:
        raise ValueError("no input video given (--video)")
    if cfg.detector.backend == "rfdetr":
        if not cfg.checkpoint or not Path(cfg.checkpoint).is_file():
            raise FileNotFoundError(f"RF-DETR checkpoint not found: {cfg.checkpoint}")
        for pkg in ("rfdetr", "torch"):
            try:
                importlib.metadata.version(pkg)
            except importlib.metadata.PackageNotFoundError:
                raise RuntimeError(f"package '{pkg}' is not installed; see docs/GCP_SETUP.md") from None
    elif not Path(cfg.detector.replay_file).is_file():
        raise FileNotFoundError(f"replay file not found: {cfg.detector.replay_file}")
    find_ffmpeg(cfg.rendering.ffmpeg)


def run(cfg: Config, start: int = 0, max_frames: int | None = None, force_stage: str | None = None,
        overwrite: bool = False, stop_flag: threading.Event | None = None) -> dict:
    stop_flag = stop_flag or threading.Event()
    validate_inputs(cfg)
    out = Path(cfg.output_dir) / cfg.train_id
    out.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(out).free / 1e9
    if free < cfg.min_free_gb:
        raise RuntimeError(f"only {free:.1f} GB free at {out}; {cfg.min_free_gb} GB required (min_free_gb)")
    info = probe(Path(cfg.video))
    fp = video_fingerprint(Path(cfg.video))
    marker = out / "intermediate" / "run_info.json"
    if marker.exists() and read_json(marker)["video_fingerprint"] != fp and not overwrite:
        raise RuntimeError(f"{out} holds results of another video. Use another train_id, or --overwrite.")
    write_json(marker, {"video_fingerprint": fp, "video": info.path})
    stop = start + max_frames if max_frames else None
    if start < 0 or (info.frame_count and start >= info.frame_count):
        raise ValueError(f"start frame {start} is outside the video ({info.frame_count} frames)")
    log.info("video: %s", info.to_dict())
    timings: dict[str, float] = {}
    store = StageStore(out / "intermediate" / "stages")
    forced = STAGES[STAGES.index(force_stage):] if force_stage else []

    def stage(name: str, key: str, compute, usable=lambda r: True):
        t = time.time()
        cached = None if name in forced else store.load(name, key)
        if cached is not None and usable(cached):
            log.info("stage %s: reused", name)
            timings[name] = 0.0
            return cached
        log.info("stage %s: running", name)
        result = compute()
        store.save(name, key, result)
        timings[name] = round(time.time() - t, 2)
        log.info("stage %s: done in %.1f s %s", name, timings[name], memory_text())
        return result

    # --- detection -----------------------------------------------------------------------------
    d = cfg.detector
    if d.backend == "rfdetr":
        source = {"checkpoint": file_sha256(Path(cfg.checkpoint)), "rfdetr": importlib.metadata.version("rfdetr"),
                  "variant": d.variant, "resolution": d.resolution, "precision": d.precision, "antialias": d.antialias,
                  "floor": d.score_floor}
    else:
        source = {"replay": file_sha256(Path(d.replay_file))}
    k_det = digest([CODE_VERSION, fp, source, start, stop, cfg.video_processing.stride])
    det_dir = out / "intermediate" / "detections"
    if "detect" in forced and det_dir.exists():
        shutil.rmtree(det_dir)
    t0 = time.time()
    rows, det_info = run_detection(cfg, info, start, stop, det_dir, k_det, lambda: make_detector(cfg), stop_flag)
    timings["detect"] = round(time.time() - t0, 2)
    if not rows:
        raise RuntimeError("no frames could be read from the video")
    stop = rows[-1]["frame"] + 1
    dets, det_stats = to_detections(cfg, rows)
    log.info("detections kept by class: %s", det_stats["kept"])

    wheel = d.wheel_class
    wheel_dets = {f: [x for x in ds if x.class_name == wheel] for f, ds in dets.items()}
    comp_dets = {f: [x for x in ds if x.class_name != wheel] for f, ds in dets.items()}

    def group_of(name: str) -> str:
        return next((f"group{i}" for i, g in enumerate(cfg.swap_groups) if name in g), name)

    grouped: dict[str, list] = {}
    for ds in dets.values():
        for x in ds:
            grouped.setdefault(group_of(x.class_name), []).append(x)
    refs = {g: r for g, xs in grouped.items() if (r := reference_size(xs, info.width, cfg.edge_margin_px))}
    scene = Scene(info.width, info.height, info.fps, cfg.edge_margin_px, refs, group_of)

    # --- wheels, odometry, bogies: wheel data only ----------------------------------------------
    classes = {k: v.model_dump() for k, v in d.classes.items()}
    k_wheel = digest([k_det, classes, wheel, d.nms_iou, d.nms_containment, cfg.swap_groups, cfg.edge_margin_px,
                      cfg.wheel_tracking.model_dump(), cfg.odometry.model_dump()])

    def do_wheels():
        tracks = track_wheels(wheel_dets, cfg.wheel_tracking, scene)
        odo = build_odometry(tracks, cfg.odometry, scene, start, stop)
        tracks = number_tracks(merge_by_position(tracks, cfg.wheel_tracking, scene, odo), "WHEEL")
        return {"tracks": [t.to_dict() for t in tracks], "odometry": odo.to_dict()}

    r = stage("wheels", k_wheel, do_wheels)
    wheels = [WheelTrack.from_dict(x) for x in r["tracks"]]
    odo = Odometry.from_dict(r["odometry"])
    log.info("wheel tracks: %d confirmed, %d rejected; odometry %s",
             sum(t.confirmed for t in wheels), sum(not t.confirmed for t in wheels), odo.summary())

    k_bogie = digest([k_wheel, cfg.bogie.model_dump(), cfg.wagon.model_dump()])

    def do_bogies():
        bogies, details = reconstruct(wheels, cfg.bogie, scene, odo, wheel, cfg.wheel_tracking.min_hits)
        wagons = estimate_wagons(bogies, cfg.wagon)
        return {"bogies": [b.to_dict() for b in bogies], "info": details, "wagons": wagons}

    r = stage("bogies", k_bogie, do_bogies)
    bogies, bogie_info, wagons = [Bogie.from_dict(x) for x in r["bogies"]], r["info"], r["wagons"]
    log.info("bogies: %s, estimated wagons: %d", bogie_info["status_counts"], len(wagons))

    # --- components -----------------------------------------------------------------------------
    k_comp = digest([k_wheel, cfg.component_tracking.model_dump()])

    def do_components():
        tracks = track_components(comp_dets, cfg.component_tracking, scene, odo)
        risk = stride_risk(comp_dets, tracks, scene, cfg.video_processing.stride)
        return {"tracks": [t.to_dict() for t in number_tracks(tracks, "COMP")], "stride_risk": risk}

    r = stage("components", k_comp, do_components)
    comps, risk = [ComponentTrack.from_dict(x) for x in r["tracks"]], r["stride_risk"]
    log.info("component tracks: %d confirmed, %d rejected",
             sum(t.confirmed for t in comps), sum(not t.confirmed for t in comps))
    if risk["risky"] and cfg.video_processing.stride > 1 and not cfg.video_processing.allow_risky_stride:
        raise RuntimeError(f"stride {cfg.video_processing.stride} risks identity swaps: {risk}. "
                           "Lower video_processing.stride, or set allow_risky_stride: true.")

    k_assoc = digest([k_bogie, k_comp, cfg.association.model_dump()])
    r = stage("association", k_assoc, lambda: [a.to_dict() for a in associate(comps, bogies, cfg, scene, odo)])
    assoc = [Association(**x) for x in r]

    # --- snapshots, video -------------------------------------------------------------------------
    good = [t for t in [*wheels, *comps] if t.confirmed]
    bogie_of: dict[str, str | None] = {w: b.bogie_id for b in bogies for w in b.wheel_ids}
    bogie_of.update({a.track_id: a.bogie_id for a in assoc if a.status == ASSIGNED})
    snaps = stage(
        "snapshots", digest([k_assoc, cfg.snapshot.model_dump()]),
        lambda: select_snapshots(good, bogie_of, dets, info, stop, cfg.snapshot, scene, out / "snapshots",
                                 out / "intermediate" / "snapshot_candidates", stop_flag),
        usable=lambda s: all((out / x["file"]).is_file() for x in s.values() if x["file"]))
    video_path = out / "annotated_train.mp4"
    rendered = stage(
        "render", digest([k_assoc, cfg.rendering.model_dump(), cfg.train_id]),
        lambda: render(cfg, info, start, stop, good, [t for t in [*wheels, *comps] if not t.confirmed], dets,
                       bogies, wagons, assoc, odo, video_path, stop_flag),
        usable=lambda x: video_path.is_file() and video_path.stat().st_size == x["size"])

    # --- reports and checks -----------------------------------------------------------------------
    warnings = []
    failed = sum(x["status"] == "DECODE_FAILED" for x in rows)
    processed = sum(x["status"].startswith("PROCESSED") for x in rows)
    wheel_frames = len({o.frame for t in wheels if t.confirmed for o in t.observations})
    if failed:
        warnings.append(f"{failed} source frames could not be decoded. They are marked in the annotated video.")
    if wheel_frames < 0.25 * processed:
        warnings.append(
            f"Wheels were tracked in only {wheel_frames} of {processed} processed frames. Bogies are counted from "
            "wheels only, so the confirmed count may be lower than the real number of bogies.")
    if odo.summary()["frames_unavailable_pct"] > 20:
        warnings.append("Train motion is unavailable for more than 20% of the frames because too few wheels were tracked.")
    if det_stats["unmapped_class_ids"]:
        warnings.append(f"The model returned class IDs without a configured name: {det_stats['unmapped_class_ids']}.")
    if risk["risky"]:
        warnings.append(f"The train moves far between processed frames, so identity swaps are possible: {risk}.")
    if d.backend == "replay":
        warnings.append("Detections were replayed from a file; no model was run.")
    segment = {"start": start, "stop": stop, "complete": start == 0 and not max_frames}
    summary = build_summary(cfg, info.to_dict(), segment, det_info, det_stats, rows, wheels, comps, bogies, bogie_info,
                            wagons, assoc, snaps, odo, warnings)
    errors = check_video(video_path, len(rows), info.fps, info.width, info.height)
    # A render re-decodes the source; its frame count must agree with the detection pass.
    if rendered["frames"] != len(rows):
        errors.append(f"rendered {rendered['frames']} frames, analysed {len(rows)}")

    def publish(status: str) -> None:
        summary["status"] = status
        summary["output_errors"] = errors
        write_json(out / "train_summary.json", summary)
        write_csvs(summary, out, [c.name for c in d.classes.values()])
        write_pdf(summary, cfg, out)

    publish("FAILED" if errors else "PARTIAL" if failed else "SUCCESS")
    late = check_tables(out) + check_pdf(
        out / "train_inspection_report.pdf", [b["bogie_id"] for b in summary["bogies"] if b["status"] == "CONFIRMED"])
    if late:
        errors += late
        publish("FAILED")
    write_json(out / "processing_manifest.json", {
        "train_id": cfg.train_id, "status": summary["status"], "errors": errors, "warnings": warnings,
        "video": info.to_dict(), "video_fingerprint": fp, "segment": segment, "config": cfg.model_dump(),
        "detector": det_info, "stage_seconds": timings, "stage_reused_seconds_are_zero": True,
        "outputs": ["annotated_train.mp4", "train_inspection_report.pdf", "train_summary.json", "bogie_summary.csv",
                    "component_inventory.csv", "snapshots/"],
        "frames": [{"frame": x["frame"], "ts": x["ts"], "status": x["status"], "detections": len(x["dets"])}
                   for x in rows],
    })
    for e in errors:
        log.error("output check: %s", e)
    log.info("finished with status %s: %s", summary["status"], summary["totals"])
    return summary
