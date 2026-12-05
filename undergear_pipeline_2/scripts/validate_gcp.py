"""Gated GCP validation. Each stage needs the previous one to be PASS and records real results.

    python scripts/validate_gcp.py STAGE --video VIDEO [--config config/gcp_gpu.yaml]

STAGE, in order: env checkpoint classes benchmark short full outputs. `report` prints the table at any time.

classes, short and full end as NEEDS_REVIEW until a person has looked at the results:
    python scripts/validate_gcp.py classes --video VIDEO --approve "all five sheets show the right part"
    python scripts/validate_gcp.py full --video VIDEO --approve "watched video" --manual-bogies 24
Classes with no detections can only be approved by naming them, e.g. --accept-undetected 3,4; they stay unverified.
Use --reject "reason" if they are wrong. Results: $UNDERGEAR_DATA_ROOT/validation/
"""
from __future__ import annotations

import argparse
import os
import re
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from _common import ROOT, config, sample_frames

STAGES = ["env", "checkpoint", "classes", "benchmark", "short", "full", "outputs"]
REVIEWED = {"classes", "short", "full"}
EXPECTED_CLASSES = {1: "axel_box", 2: "big_spring", 3: "small_spring", 4: "occulated_spring", 5: "wheel"}
VARIANT = "RFDETRSmall"


class Fail(Exception):
    pass


def need(ok, message: str) -> None:
    if not ok:
        raise Fail(message)


# ------------------------------------------------------------------ state and gates
def on_gcp() -> bool:
    try:
        return "Google" in Path("/sys/class/dmi/id/product_name").read_text()
    except OSError:
        return False


def gate(state: dict, stage: str, identity: str) -> str | None:
    """Why this stage may not run yet, or None."""
    for s in STAGES[: STAGES.index(stage)]:
        r = state.get(s, {"status": "NOT_RUN"})
        if r["status"] != "PASS":
            return f"stage '{s}' is {r['status']}; it must be PASS first"
        if r["identity"] != identity:
            return f"stage '{s}' was validated with another video, checkpoint, class mapping or model setting; run it again"
    return None


def undetected_ids(result: dict) -> list[int]:
    """Raw class IDs the class check never saw; stored as entries like '3 (small_spring)'."""
    return sorted(int(str(x).split()[0]) for x in result.get("classes_never_detected") or [])


def review(state: dict, stage: str, identity: str, approve: str | None, reject: str | None, manual: int | None,
           mapping: dict | None = None, now: str | None = None, accept_undetected: list[int] | None = None) -> dict:
    """Record a person's verdict on a stage that is waiting for it. The stage's own results are kept unchanged."""
    need((approve is None) != (reject is None), "give exactly one of --approve or --reject")
    need(accept_undetected is None or (stage == "classes" and approve is not None),
         "--accept-undetected only goes with 'classes --approve'")
    verdict = (approve if reject is None else reject).strip()
    need(verdict, "--approve and --reject need a short description of what was checked")
    r = state.get(stage)
    if stage not in REVIEWED or not r or r["status"] != "NEEDS_REVIEW":
        raise Fail(f"stage '{stage}' is not waiting for review")
    need(r["identity"] == identity, "video, checkpoint, class mapping or model setting changed since this stage ran; run it again")
    extra = {}
    if stage == "classes" and approve is not None:
        need(mapping == EXPECTED_CLASSES, f"config class mapping is {mapping}, expected {EXPECTED_CLASSES}; not approved")
        res = r.get("result") or {}
        need(res.get("statistics"), "the class check holds no detection statistics; run the classes stage again")
        missing = undetected_ids(res)
        if missing:
            ids = ",".join(map(str, missing))
            need(accept_undetected is not None,
                 f"classes never detected, so their sheets cannot have been checked: {res['classes_never_detected']}. "
                 f"To approve the mapping anyway and keep them marked unverified, add --accept-undetected {ids}")
        need(sorted(set(accept_undetected or [])) == missing,
             f"--accept-undetected must name exactly the undetected class IDs {missing}, got {accept_undetected}")
        extra["approved_class_mapping"] = {str(k): v for k, v in sorted(mapping.items())}
        extra["unverified_classes"] = {str(k): mapping[k] for k in missing}
    if stage == "full" and approve is not None:
        need(manual is not None, "approving 'full' needs --manual-bogies N, counted by eye in the original video")
    return {**r, **extra, "status": "FAIL" if reject is not None else "PASS", "review": verdict,
            "reviewed_at": now or datetime.now(timezone.utc).isoformat(timespec="seconds"), "manual_bogies": manual}


# ------------------------------------------------------------------ stages
def installed_mismatches(requirements: str, version_of) -> list[str]:
    out = []
    for name, want in re.findall(r"^([A-Za-z0-9_.-]+)==(\S+)", requirements, re.M):
        have = version_of(name)
        if have != want:
            out.append(f"{name}: pinned {want}, installed {have}")
    return out


def do_env(a, cfg, work) -> dict:
    import importlib.metadata as md

    def version_of(name):
        try:
            return md.version(name)
        except md.PackageNotFoundError:
            return None

    need(cfg.detector.device.startswith("cuda") and not cfg.detector.allow_cpu_fallback,
         "config must use device cuda with allow_cpu_fallback: false")
    q = ["nvidia-smi", "--query-gpu=name,driver_version,memory.total,memory.free", "--format=csv,noheader"]
    smi = subprocess.run(q, capture_output=True, text=True)
    need(smi.returncode == 0, f"nvidia-smi failed: {smi.stderr or smi.stdout}")
    import torch

    need(torch.version.cuda, f"torch {torch.__version__} is a CPU build")
    need(torch.cuda.is_available(), "PyTorch sees no CUDA device")
    x = torch.randn(2048, 2048, device="cuda")
    need(bool(torch.isfinite((x @ x).sum())), "GPU computation is not finite")
    bad = installed_mismatches((ROOT / "requirements-gcp.txt").read_text(), version_of)
    need(not bad, "package versions differ: " + "; ".join(bad))
    free, total = torch.cuda.mem_get_info()
    from undergear_pipeline_2.rendering.ffmpeg import choose_encoder, find_ffmpeg

    return {"gpu": smi.stdout.strip(), "python": sys.version.split()[0], "torch": torch.__version__,
            "cuda_build": torch.version.cuda, "vram_free_gb": round(free / 1e9, 2), "vram_total_gb": round(total / 1e9, 2),
            "rfdetr": version_of("rfdetr"), "video_encoder": choose_encoder(find_ffmpeg(cfg.rendering.ffmpeg), "auto")}


def make(cfg, **kw):
    from undergear_pipeline_2.config.schema import DetectorCfg
    from undergear_pipeline_2.detection.rfdetr_detector import RFDETRDetector

    d = DetectorCfg(**{**cfg.detector.model_dump(), "variant": VARIANT, "allow_cpu_fallback": False, **kw})
    det = RFDETRDetector(d, cfg.checkpoint)  # compares every tensor with the file
    need(det.device.startswith("cuda"), f"model is on {det.device}, not on a GPU")
    return det


def do_checkpoint(a, cfg, work) -> dict:
    import numpy as np
    import torch

    from undergear_pipeline_2.detection import checkpoint as ck

    det = make(cfg, precision="fp32")
    net = det.predictor.model.model
    original = ck.state_dict_of(ck.load_raw(Path(cfg.checkpoint)))
    # Only an empty keypoint mask that the checkpoint predates may be supplied; any other gap still fails strictly.
    rebuilt = ck.schema_buffers(net, original)
    net.load_state_dict({**original, **rebuilt}, strict=True)  # raises on any missing or unexpected key or shape
    torch.cuda.reset_peak_memory_stats()
    det.predict([(0, np.full((720, 1280, 3), 114, np.uint8))])
    devices = {str(p.device) for p in net.parameters()}
    need(all(d.startswith("cuda") for d in devices), f"parameters are on {devices}")
    peak = torch.cuda.max_memory_allocated()
    need(peak > 0, "the forward pass used no GPU memory")
    return {"variant": det.variant, "tensors_strictly_loaded": len(original), "schema_buffers_rebuilt": sorted(rebuilt),
            "parameter_devices": sorted(devices),
            "peak_vram_gb": round(peak / 1e9, 2), "checkpoint": det.info.to_dict()}


def do_classes(a, cfg, work) -> dict:
    names = {k: c.name for k, c in cfg.detector.classes.items()}
    need(names == EXPECTED_CLASSES, f"config class mapping is {names}, expected {EXPECTED_CLASSES}")
    cmd = [sys.executable, str(ROOT / "scripts" / "verify_classes.py"), "--config", a.config, "--video", a.video,
           "--out", str(work / "class_check"), "--checkpoint", cfg.checkpoint]
    p = subprocess.run(cmd, capture_output=True, text=True)
    (work / "class_check.log").write_text(p.stdout + p.stderr)
    need(p.returncode == 0, f"verify_classes failed, see {work / 'class_check.log'}")
    lines = [x for x in p.stdout.splitlines() if x.startswith("raw ID")]
    need(lines, "no class statistics were produced")
    seen = {int(m[1]): int(m[2]) for x in lines if (m := re.match(r"raw ID (\d+) .*>= threshold:\s+(\d+)", x))}
    for x in lines:
        print(x)
    unseen = [f"{i} ({n})" for i, n in names.items() if not seen.get(i)]
    return {"statistics": lines, "look_at": str(work / "class_check"), "classes_never_detected": unseen,
            "review_question": "Does every contact sheet show the part in its title? A class without detections stays unproven."}


STABLE_SPREAD = 0.01   # detections may differ by at most 1 % between identical passes
SAME_OBJECT_IOU = 0.5  # fp16 and fp32 boxes of one class overlapping this much are the same detection
FP16_MAX_CONF_DIFF = 0.02
FP16_MIN_IOU = 0.9


def row_problem(r: dict) -> str | None:
    """Why a benchmark row cannot be used, or None."""
    if "batch" not in r:
        return f"failed: {str(r.get('error', ''))[:200]}"
    if r.get("reduced_by_out_of_memory_to"):
        return f"out of memory; batch reduced to {r['reduced_by_out_of_memory_to']}"
    c = r["detections_per_pass"]
    if max(c) - min(c) > STABLE_SPREAD * max(c):
        return f"detections changed between identical passes: {c}"
    return None


def select_fastest(results: list[dict], configured: str) -> dict:
    """Fastest usable row over all precisions, and separately at the configured precision. Ties go to the smaller batch."""
    usable = [r for r in results if row_problem(r) is None]
    key = lambda r: (r["frames_per_s"], -r["batch"])  # noqa: E731
    at = [r for r in usable if r["precision"] == configured]
    return {
        "configured_precision": configured,
        "fastest_overall": max(usable, key=key, default=None),
        "fastest_at_configured_precision": max(at, key=key, default=None),
        "excluded": [{"precision": r["precision"], "batch": r.get("batch"), "reason": row_problem(r)}
                     for r in results if row_problem(r)],
    }


def _iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def compare_precisions(ref: list[list], other: list[list], thresholds: dict[int, float],
                       ref_name: str = "fp32", other_name: str = "fp16") -> dict:
    """Detections of one model at two precisions on the same frames.

    Boxes of the same class are paired greedily by IoU (>= SAME_OBJECT_IOU). A difference counts as "used" if it changes
    what the pipeline keeps: a pair on opposite sides of its class threshold, or an unpaired box at or above it.
    """
    need(len(ref) == len(other), f"{len(ref)} frames at {ref_name} but {len(other)} at {other_name}")
    per_class: dict[int, dict] = {}
    conf_diffs, ious, examples = [], [], []
    used_diff = frames_diff = 0

    def cls(c):
        return per_class.setdefault(c, {ref_name: 0, other_name: 0, "paired": 0,
                                        f"only_{ref_name}": 0, f"only_{other_name}": 0, "threshold_crossings": 0})

    for f, (xs, ys) in enumerate(zip(ref, other)):
        for d in xs:
            cls(d.class_id)[ref_name] += 1
        for d in ys:
            cls(d.class_id)[other_name] += 1
        pairs = sorted(((_iou(x.bbox, y.bbox), i, j) for i, x in enumerate(xs) for j, y in enumerate(ys)
                        if x.class_id == y.class_id), reverse=True)
        si, sj, found = set(), set(), []
        for v, i, j in pairs:
            if v >= SAME_OBJECT_IOU and i not in si and j not in sj:
                si.add(i), sj.add(j)
                found.append((v, xs[i], ys[j]))
        changed = False
        for v, x, y in found:
            c = cls(x.class_id)
            c["paired"] += 1
            ious.append(v)
            conf_diffs.append(abs(x.conf - y.conf))
            thr = thresholds.get(x.class_id, 0.0)
            if (x.conf >= thr) != (y.conf >= thr):
                c["threshold_crossings"] += 1
                used_diff += 1
                changed = True
                examples.append({"frame": f, "class_id": x.class_id, ref_name: round(x.conf, 4),
                                 other_name: round(y.conf, 4), "threshold": thr, "iou": round(v, 3)})
            if abs(x.conf - y.conf) > FP16_MAX_CONF_DIFF or v < FP16_MIN_IOU:
                changed = True
        for name, ds, taken in ((ref_name, xs, si), (other_name, ys, sj)):
            for k, d in enumerate(ds):
                if k in taken:
                    continue
                changed = True
                cls(d.class_id)[f"only_{name}"] += 1
                if d.conf >= thresholds.get(d.class_id, 0.0):
                    used_diff += 1
                    examples.append({"frame": f, "class_id": d.class_id, "only_in": name, "conf": round(d.conf, 4),
                                     "threshold": thresholds.get(d.class_id, 0.0)})
        frames_diff += changed
    max_conf = round(max(conf_diffs), 4) if conf_diffs else 0.0
    min_iou = round(min(ious), 4) if ious else 1.0
    unpaired = sum(c[f"only_{ref_name}"] + c[f"only_{other_name}"] for c in per_class.values())
    consistent = used_diff == 0 and max_conf <= FP16_MAX_CONF_DIFF and min_iou >= FP16_MIN_IOU
    return {
        "frames": len(ref), "frames_with_differences": int(frames_diff),
        "differences_in_kept_detections": used_diff, "unpaired_detections": unpaired,
        "max_confidence_difference": max_conf,
        "mean_confidence_difference": round(sum(conf_diffs) / len(conf_diffs), 4) if conf_diffs else 0.0,
        "min_paired_iou": min_iou, "per_class": {str(k): v for k, v in sorted(per_class.items())},
        "examples": examples[:20],
        "tolerances": {"same_object_iou": SAME_OBJECT_IOU, "max_confidence_difference": FP16_MAX_CONF_DIFF,
                       "min_iou": FP16_MIN_IOU},
        "consistent": consistent,
        "verdict": (f"{other_name} matches {ref_name} within tolerances on these frames"
                    + (f"; {unpaired} detection(s) below their class threshold appear at only one precision"
                       if unpaired else "") if consistent else
                    f"{other_name} differs from {ref_name}: {used_diff} difference(s) in kept detections, "
                    f"max confidence difference {max_conf}, min paired IoU {min_iou}"),
    }


def recommend(sel: dict, comparison: dict | None) -> str:
    best, cur = sel["fastest_overall"], sel["fastest_at_configured_precision"]
    if best is None or cur is None:
        return "no recommendation: a usable configuration is missing"
    if best["precision"] == cur["precision"]:
        return (f"keep {cur['precision']}; use batch {cur['batch']} ({cur['frames_per_s']} frames/s)")
    gain = f"{best['precision']} batch {best['batch']} at {best['frames_per_s']} frames/s vs {cur['frames_per_s']}"
    if not comparison or not comparison.get("consistent"):
        return (f"stay on {cur['precision']} batch {cur['batch']}: {gain}, but {best['precision']} detections are not "
                "shown to match (see fp16_consistency)")
    return (f"{gain}; detections matched on the benchmark frames. This is inference only: before switching, set "
            f"detector.precision and batch_size in the config yourself and validate again from 'env', since the "
            f"precision is part of every stage's identity")


def do_benchmark(a, cfg, work) -> dict:
    import numpy as np
    import torch

    frames = list(sample_frames(a.video, 64))[:64]
    need(len(frames) >= 16, "too few frames for a benchmark")
    results, outputs = [], {}
    for precision in a.precisions:
        try:
            det = make(cfg, precision=precision)
        except (RuntimeError, ValueError) as e:
            results.append({"precision": precision, "error": str(e)})
            continue
        det.predict(frames[:2])
        det.batch_size = 1  # the same batch size for both precisions, so only the precision differs
        outputs[precision] = det.predict(frames)
        for b in a.batches:
            det.batch_size = b
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            times, counts = [], []
            for _ in range(4):  # repeated passes: speed must be steady and results identical
                t = time.perf_counter()
                found = 0
                for i in range(0, len(frames), b):
                    found += sum(len(r) for r in det.predict(frames[i : i + b]))
                times.append(time.perf_counter() - t)
                counts.append(found)
            fps = [len(frames) / t for t in times]
            row = {"precision": precision, "batch": b, "frames_per_s": round(float(np.mean(fps)), 1),
                   "spread_pct": round(100 * float(np.std(fps) / np.mean(fps)), 1),
                   "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
                   "reduced_by_out_of_memory_to": det.batch_size if det.batch_size != b else None,
                   "detections_per_pass": counts}
            results.append(row)
            print(row, flush=True)
            if det.batch_size != b:
                break
        del det
    configured = cfg.detector.precision
    mine = [r for r in results if r["precision"] == configured]
    unstable = [r for r in mine if "batch" in r and (p := row_problem(r)) and p.startswith("detections changed")]
    need(not unstable, f"detections changed between identical passes: {unstable}")
    sel = select_fastest(results, configured)
    need(sel["fastest_at_configured_precision"], f"no batch size ran without running out of memory at {configured}")
    thresholds = {k: c.threshold for k, c in cfg.detector.classes.items()}
    comparison = (compare_precisions(outputs["fp32"], outputs["fp16"], thresholds)
                  if {"fp32", "fp16"} <= set(outputs) else None)
    return {"frames": len(frames), "resolution": cfg.detector.resolution or "native", "results": results, **sel,
            "fp16_consistency": comparison or {"consistent": False, "verdict": "not compared: fp16 or fp32 did not run"},
            "recommendation": recommend(sel, comparison),
            "note": "Measured on sampled frames, inference only. The production config is not changed."}


def command(a, train_id: str, *extra: str) -> list[str]:
    cmd = [sys.executable, str(ROOT / "main.py"), "--config", a.config, "--video", a.video, "--train-id", train_id, *extra]
    return cmd + (["--checkpoint", a.checkpoint] if a.checkpoint else [])


def wheel_only_proof(cfg, out: Path) -> dict:
    """Repeat wheels -> bogies on the cached real detections with all other classes removed."""
    from undergear_pipeline_2.bogie.reconstruction import reconstruct
    from undergear_pipeline_2.detection.stage import to_detections
    from undergear_pipeline_2.storage.store import read_json
    from undergear_pipeline_2.tracking.core import Scene
    from undergear_pipeline_2.tracking.odometry import build_odometry
    from undergear_pipeline_2.tracking.wheel_tracker import merge_by_position, number_tracks, track_wheels
    from undergear_pipeline_2.utils.geometry import reference_size

    s = read_json(out / "train_summary.json")
    v, wheel = s["video"], cfg.detector.wheel_class
    rows = [r for p in sorted((out / "intermediate" / "detections").glob("chunk_*.json.gz")) for r in read_json(p)]
    wheel_ids = {k for k, c in cfg.detector.classes.items() if c.name == wheel}
    removed = sum(d[0] not in wheel_ids for r in rows for d in r["dets"])
    rows = [{**r, "dets": [d for d in r["dets"] if d[0] in wheel_ids]} for r in rows]
    dets, _ = to_detections(cfg, rows)
    ref = reference_size([d for ds in dets.values() for d in ds], v["width"], cfg.edge_margin_px)
    scene = Scene(v["width"], v["height"], v["fps"], cfg.edge_margin_px, {wheel: ref} if ref else {}, lambda n: n)
    tracks = track_wheels(dets, cfg.wheel_tracking, scene)
    odo = build_odometry(tracks, cfg.odometry, scene, rows[0]["frame"], rows[-1]["frame"] + 1)
    tracks = number_tracks(merge_by_position(tracks, cfg.wheel_tracking, scene, odo), "WHEEL")
    bogies, _ = reconstruct(tracks, cfg.bogie, scene, odo, wheel, cfg.wheel_tracking.min_hits)

    def key(b):
        return (b["bogie_id"], b["status"], tuple(b["wheel_ids"]), b["first_frame"], b["last_frame"])

    same = [key(b.to_dict()) for b in bogies] == [key(b) for b in s["bogies"]]
    need(same, "bogies change when non-wheel detections are removed: the wheel-only rule is broken")
    return {"non_wheel_detections_removed": removed, "bogies_compared": len(bogies), "identical": True}


def check_run(cfg, out: Path) -> dict:
    """Independent checks of a finished run, reading everything from disk."""
    from collections import Counter

    from undergear_pipeline_2.input.video import probe
    from undergear_pipeline_2.storage.store import read_json
    from undergear_pipeline_2.validation.outputs import check_pdf, check_tables, check_video

    s, m = read_json(out / "train_summary.json"), read_json(out / "processing_manifest.json")
    v, t = s["video"], s["totals"]
    need(s["detector"].get("backend") == "rfdetr" and str(s["detector"].get("device")).startswith("cuda"),
         f"results did not come from RF-DETR on a GPU: {s['detector']}")
    ids = [b["bogie_id"] for b in s["bogies"] if b["status"] == "CONFIRMED"]
    errors = (check_video(out / "annotated_train.mp4", len(m["frames"]), v["fps"], v["width"], v["height"])
              + check_tables(out) + check_pdf(out / "train_inspection_report.pdf", ids))
    numbers = [f["frame"] for f in m["frames"]]
    if numbers != list(range(s["segment"]["start"], s["segment"]["stop"])):
        errors.append("the manifest does not list every frame exactly once")
    if dict(Counter(f["status"] for f in m["frames"])) != s["frames"]:
        errors.append("frame statuses differ between manifest and summary")
    expected, made = len(numbers) / v["fps"], probe(out / "annotated_train.mp4").duration_s
    if abs(made - expected) > max(0.1, 2 / v["fps"]):
        errors.append(f"annotated video lasts {made:.3f} s, expected {expected:.3f} s")
    wheels = {w["track_id"]: w for w in s["wheel_tracks"]}
    if any(w not in wheels for b in s["bogies"] for w in b["wheel_ids"]):
        errors.append("a bogie refers to a wheel without a confirmed track")
    if any(not w["observations"] for w in wheels.values()):
        errors.append("a wheel track has no observations")
    if any(r["association"]["status"] != "ASSIGNED" and r["bogie_id"] for r in s["component_tracks"]):
        errors.append("a component without a certain association was assigned")
    if not (out / "logs" / "pipeline.log").stat().st_size:
        errors.append("the log is empty")
    need(not errors, "; ".join(errors))
    return {"run_status": s["status"], "frames": len(numbers), "frame_status": s["frames"], "fps": v["fps"],
            "duration_s": round(made, 3), "confirmed_bogies": t["confirmed_bogies"], "uncertain_bogies": t["uncertain_bogies"],
            "incomplete_bogies": t["incomplete_bogies"], "components_by_class": t["components_by_class"],
            "components_assigned_uncertain_unassigned":
                [t["components_assigned"], t["components_uncertain"], t["components_unassigned"]],
            "objects_without_valid_snapshot": t["objects_without_valid_snapshot"], "tracking": s["tracking"],
            "wheel_coverage": s["wheel_coverage"], "odometry": s["odometry"],
            "bogie_reconstruction": s["bogie_reconstruction"], "detection_stats": s["detection_stats"],
            "warnings": s["warnings"], "stage_seconds": m["stage_seconds"], "look_at": str(out)}


def execute(a, train_id: str, *extra: str) -> int:
    t = time.time()
    code = subprocess.run(command(a, train_id, *extra)).returncode
    print(f"exit code {code} after {time.time() - t:.0f} s", flush=True)
    return code


def do_short(a, cfg, work) -> dict:
    seg = ["--start", str(a.start), "--debug-seconds", str(a.seconds)]
    code = execute(a, cfg.train_id, *seg, "--debug-render")
    need(code in (0, 2), f"pipeline exit code {code}")
    out = Path(cfg.output_dir) / f"{cfg.train_id}_SEGMENT"
    return {**check_run(cfg, out), "wheel_only_proof": wheel_only_proof(cfg, out),
            "review_question": "Do boxes sit on parts, do WHEEL IDs stay on one wheel, do bogie brackets and the PDF make sense?"}


def do_full(a, cfg, work) -> dict:
    code = execute(a, cfg.train_id)
    need(code in (0, 2), f"pipeline exit code {code}")
    out = Path(cfg.output_dir) / cfg.train_id
    r = check_run(cfg, out)
    return {**r, "wheel_only_proof": wheel_only_proof(cfg, out),
            "review_question": "Count bogies in the original video, check every confirmed bogie, then approve with --manual-bogies."}


def do_outputs(a, cfg, work) -> dict:
    from undergear_pipeline_2.storage.store import read_json

    out = Path(cfg.output_dir) / cfg.train_id
    first = check_run(cfg, out)
    code = execute(a, cfg.train_id)  # second run: every stage must come from the cache
    need(code in (0, 2), f"second run: exit code {code}")
    again = read_json(out / "processing_manifest.json")["stage_seconds"]
    redone = [k for k, s in again.items() if k != "detect" and s]
    need(not redone, f"stages were computed again although nothing changed: {redone}")
    need("reusing all" in (out / "logs" / "pipeline.log").read_text().rsplit("video: ", 1)[-1], "detections were not reused")
    second = check_run(cfg, out)
    keep = ("confirmed_bogies", "uncertain_bogies", "incomplete_bogies", "components_by_class", "frames")
    need(all(first[k] == second[k] for k in keep), "results changed on the second run")

    # Interrupt a real run after its first saved chunk, then resume it.
    tid = f"{cfg.train_id}-RESUME"
    seg = ["--start", str(a.start), "--debug-seconds", str(a.seconds), "--force-stage", "detect"]
    rdir = Path(cfg.output_dir) / f"{tid}_SEGMENT"
    chunks = rdir / "intermediate" / "detections"
    for p in chunks.glob("*.json*"):
        p.unlink()  # leftovers of an earlier resume test only
    proc = subprocess.Popen(command(a, tid, *seg))
    while proc.poll() is None and not list(chunks.glob("chunk_*.json.gz")):
        time.sleep(0.05)
    if proc.poll() is None:
        proc.send_signal(signal.SIGTERM)
    code = proc.wait()
    need(code == 75, f"interrupted run ended with {code}, expected 75 (use a longer --seconds if it simply finished)")
    saved = sum(len(read_json(p)) for p in chunks.glob("chunk_*.json.gz"))
    need(saved, "nothing was saved before the interruption")
    code = execute(a, tid, *seg[:4])
    need(code in (0, 2), f"resumed run: exit code {code}")
    log = (rdir / "logs" / "pipeline.log").read_text()
    need("resuming after" in log or "reusing all" in log, "the resumed run did not use the saved detections")
    resumed = check_run(cfg, rdir)
    return {"second_run_reused_all_stages": True, "frames_saved_before_interruption": saved,
            "frames_after_resume": resumed["frames"], "failed_frames_recorded": first["frame_status"].get("DECODE_FAILED", 0),
            "uncertain_items_recorded": first["components_assigned_uncertain_unassigned"][1:],
            "rejected_tracks_recorded": len(read_json(out / "train_summary.json")["rejected_tracks"]), "files": first}


# ------------------------------------------------------------------ report
def report(state: dict, identity: str | None = None) -> str:
    """Only recorded results appear here; a stage that was not run says so."""
    lines = ["# GCP validation report", "", f"Written {datetime.now(timezone.utc).isoformat(timespec='seconds')}", "",
             "| Stage | Result | When (UTC) | Note |", "|---|---|---|---|"]
    blockers = []
    for s in STAGES:
        r = state.get(s, {"status": "NOT_RUN"})
        status = r["status"]
        if identity and status != "NOT_RUN" and r["identity"] != identity:
            status = "OUTDATED"
        note = str(r.get("error") or r.get("review") or "").replace("|", "/").replace("\n", " ")[:300]
        lines.append(f"| {s} | {status} | {r.get('time', '-')} | {note} |")
        if status != "PASS":
            blockers.append(f"{s}: {status}" + (f" ({note})" if note else ""))
    unverified = state.get("classes", {}).get("unverified_classes") or {}
    if unverified:
        lines += ["", "## Class IDs not verified", "",
                  *[f"- {k} {n}: no detections in the class check; mapping approved by a person, detection unverified"
                    for k, n in unverified.items()]]
    b = state.get("benchmark", {}).get("result")
    if b:
        lines += ["", "## GPU inference (measured)", "", "| Precision | Batch | Frames/s | Spread % | Peak VRAM GB |", "|---|---|---|---|---|"]
        lines += [f"| {r['precision']} | {r['batch']} | {r['frames_per_s']} | {r['spread_pct']} | {r['peak_vram_gb']} |"
                  if "batch" in r else f"| {r['precision']} | - | failed: {r['error'][:120]} | - | - |" for r in b["results"]]
        lines.append("")
        for label, key in (("Fastest overall", "fastest_overall"),
                           (f"Fastest at configured precision ({b.get('configured_precision', '?')})",
                            "fastest_at_configured_precision")):
            r = b.get(key)
            if r:
                lines.append(f"- {label}: {r['precision']} batch {r['batch']}, {r['frames_per_s']} frames/s")
        if "fp16_consistency" in b:
            lines.append(f"- fp16 vs fp32 detections: {b['fp16_consistency']['verdict']}")
        if "recommendation" in b:
            lines.append(f"- Recommendation: {b['recommendation']} (the config is not changed automatically)")
    f = state.get("full", {}).get("result")
    if f:
        manual = state["full"].get("manual_bogies")
        lines += ["", "## Full video", "", f"- Confirmed bogies: {f['confirmed_bogies']}",
                  f"- Uncertain / incomplete bogies: {f['uncertain_bogies']} / {f['incomplete_bogies']}",
                  f"- Counted by eye: {'not entered' if manual is None else manual}",
                  f"- Frames with a tracked wheel: {f['wheel_coverage']['pct']}%", f"- Frame status: {f['frame_status']}",
                  *[f"- Warning: {w}" for w in f["warnings"]]]
        if manual is not None and manual != f["confirmed_bogies"]:
            blockers.append(f"confirmed bogies ({f['confirmed_bogies']}) differ from the manual count ({manual})")
    lines += ["", "## Remaining blockers", "", *([f"- {x}" for x in blockers] or ["- none"]), "",
              "Validated on GCP: " + ("NO" if blockers else "YES" + (
                  f" (class IDs {', '.join(unverified)} never detected: unverified)" if unverified else ""))]
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=[*STAGES, "report"])
    ap.add_argument("--config", default=str(ROOT / "config" / "gcp_gpu.yaml"))
    ap.add_argument("--video")
    ap.add_argument("--checkpoint")
    ap.add_argument("--approve")
    ap.add_argument("--reject")
    ap.add_argument("--manual-bogies", type=int)
    ap.add_argument("--accept-undetected", type=lambda s: [int(x) for x in s.split(",") if x.strip()],
                    help="with 'classes --approve': comma-separated class IDs that had no detections; kept unverified")
    ap.add_argument("--start", type=float, default=5.0, help="start of the short segment, seconds")
    ap.add_argument("--seconds", type=float, default=15.0, help="length of the short segment")
    ap.add_argument("--batches", type=int, nargs="+", default=[1, 4, 8, 16, 32])
    ap.add_argument("--precisions", nargs="+", default=["fp32", "fp16"], choices=["fp32", "fp16"])
    a = ap.parse_args(argv)
    root = os.environ.get("UNDERGEAR_DATA_ROOT")
    if not root:
        print("ERROR: UNDERGEAR_DATA_ROOT is not set; run: source /mnt/undergear/env.sh", file=sys.stderr)
        return 1
    if a.stage != "report" and not on_gcp():
        print("ERROR: this is not a Google Compute Engine VM. Real validation runs only there.", file=sys.stderr)
        return 1
    from undergear_pipeline_2.storage.store import atomic_bytes, digest, file_sha256, read_json, video_fingerprint, write_json

    work = Path(root) / "validation"
    work.mkdir(parents=True, exist_ok=True)
    store = work / "validation_state.json"
    state = read_json(store) if store.exists() else {}

    def publish(identity=None) -> None:
        atomic_bytes(work / "validation_report.md", report(state, identity).encode())

    if a.stage == "report" and not a.video:
        publish()
        print((work / "validation_report.md").read_text())
        return 0
    if not a.video:
        ap.error("--video is required")
    a.video = str(Path(a.video).resolve())
    cfg = config(a)
    d = cfg.detector
    identity = digest([file_sha256(Path(cfg.checkpoint)), video_fingerprint(Path(a.video)), d.resolution, d.antialias,
                       d.precision, {k: c.name for k, c in d.classes.items()}])
    if a.stage == "report":
        publish(identity)
        print((work / "validation_report.md").read_text())
        return 0
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    try:
        blocked = gate(state, a.stage, identity)
        need(not blocked, blocked)
        if a.approve is not None or a.reject is not None:
            state[a.stage] = review(state, a.stage, identity, a.approve, a.reject, a.manual_bogies,
                                    {k: c.name for k, c in d.classes.items()}, now, a.accept_undetected)
            write_json(store, state)
            publish(identity)
            print(f"{a.stage}: {state[a.stage]['status']}")
            return 0 if state[a.stage]["status"] == "PASS" else 1
    except Fail as e:
        print(f"BLOCKED: {e}", file=sys.stderr)
        return 1
    try:
        result = globals()[f"do_{a.stage}"](a, cfg, work)
        entry = {"status": "NEEDS_REVIEW" if a.stage in REVIEWED else "PASS", "result": result}
    except Exception as e:  # any problem is a recorded FAIL, never a pass
        entry = {"status": "FAIL", "error": f"{type(e).__name__}: {e}"}
    state[a.stage] = {**entry, "identity": identity, "time": now}
    write_json(store, state)
    publish(identity)
    import json

    print(json.dumps(state[a.stage], indent=2, default=str)[:6000])
    print(f"\n{a.stage}: {entry['status']}")
    return 1 if entry["status"] == "FAIL" else 0


if __name__ == "__main__":
    sys.exit(main())
