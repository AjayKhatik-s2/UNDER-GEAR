"""Gates and report of scripts/validate_gcp.py. No GPU, model or real video is involved."""
import importlib
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).parent.parent / "scripts"


@pytest.fixture
def v(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    mod = importlib.import_module("validate_gcp")
    yield mod
    for m in ("validate_gcp", "_common"):
        sys.modules.pop(m, None)


def passed(*stages, identity="A"):
    return {s: {"status": "PASS", "identity": identity} for s in stages}


def test_a_stage_needs_every_earlier_stage(v):
    assert v.gate({}, "env", "A") is None
    assert "'env' is NOT_RUN" in v.gate({}, "checkpoint", "A")
    assert v.gate(passed("env", "checkpoint"), "classes", "A") is None
    for status in ("FAIL", "NEEDS_REVIEW"):
        state = passed("env", "checkpoint", "classes", "benchmark", "short")
        state["classes"]["status"] = status
        assert f"'classes' is {status}" in v.gate(state, "full", "A")
    assert "another video" in v.gate(passed("env", identity="B"), "checkpoint", "A")


def test_review_rules(v):
    waiting = {"full": {"status": "NEEDS_REVIEW", "identity": "A"}}
    with pytest.raises(v.Fail, match="manual-bogies"):
        v.review(waiting, "full", "A", "ok", None, None)
    assert v.review(waiting, "full", "A", "ok", None, 24)["status"] == "PASS"
    assert v.review(waiting, "full", "A", None, "wrong", None)["status"] == "FAIL"
    with pytest.raises(v.Fail, match="changed"):
        v.review(waiting, "full", "B", "ok", None, 24)
    for state in ({}, {"full": {"status": "FAIL", "identity": "A"}}):
        with pytest.raises(v.Fail, match="not waiting"):
            v.review(state, "full", "A", "ok", None, 24)


def test_report_never_claims_what_was_not_run(v):
    text = v.report({})
    assert text.count("NOT_RUN") >= 2 * len(v.STAGES) and "Validated on GCP: NO" in text
    state = passed(*v.STAGES)
    assert "Validated on GCP: YES" in v.report(state, "A")
    assert "OUTDATED" in v.report(state, "B") and "Validated on GCP: NO" in v.report(state, "B")
    state["full"].update(manual_bogies=24, result={
        "confirmed_bogies": 3, "uncertain_bogies": 1, "incomplete_bogies": 9, "wheel_coverage": {"pct": 4.8},
        "frame_status": {"PROCESSED": 10}, "warnings": []})
    text = v.report(state, "A")
    assert "differ from the manual count (24)" in text and "Validated on GCP: NO" in text


def test_version_check_and_refusal_outside_gcp(v, monkeypatch, tmp_path, capsys):
    req = "--extra-index-url x\ntorch==2.7.1+cu126\nnumpy==2.2.6\n"
    have = {"torch": "2.7.1", "numpy": "2.2.6"}
    assert v.installed_mismatches(req, have.get) == ["torch: pinned 2.7.1+cu126, installed 2.7.1"]
    monkeypatch.setenv("UNDERGEAR_DATA_ROOT", str(tmp_path))
    monkeypatch.setattr(v, "on_gcp", lambda: False)
    assert v.main(["env", "--video", "x.mp4"]) == 1
    assert "only there" in capsys.readouterr().err
    assert not list(tmp_path.iterdir())


# ------------------------------------------------------------------ class approval
STATS = ["raw ID 1 axel_box  >= threshold: 40", "raw ID 5 wheel  >= threshold: 12"]


def class_check(identity="A", **result):
    return {"env": {"status": "PASS", "identity": identity}, "checkpoint": {"status": "PASS", "identity": identity},
            "classes": {"status": "NEEDS_REVIEW", "identity": identity, "time": "2026-12-05T10:00:00+00:00",
                        "result": {"statistics": STATS, "classes_never_detected": [], **result}}}


def test_class_approval_keeps_the_statistics_and_records_mapping_and_time(v):
    state = class_check()
    r = v.review(state, "classes", "A", " all five sheets correct ", None, None, dict(v.EXPECTED_CLASSES), "T1")
    assert r["status"] == "PASS" and r["review"] == "all five sheets correct" and r["reviewed_at"] == "T1"
    assert r["result"] == state["classes"]["result"] and r["time"] == "2026-12-05T10:00:00+00:00"
    assert r["approved_class_mapping"] == {"1": "axel_box", "2": "big_spring", "3": "small_spring",
                                           "4": "occulated_spring", "5": "wheel"}
    state["classes"] = r
    assert v.gate(state, "benchmark", "A") is None


def test_class_approval_refuses_a_wrong_mapping(v):
    for wrong in ({**v.EXPECTED_CLASSES, 3: "occulated_spring", 4: "small_spring"},
                  {k - 1: n for k, n in v.EXPECTED_CLASSES.items()},  # the off-by-one a raw-ID mistake would give
                  {k: n for k, n in v.EXPECTED_CLASSES.items() if k != 5}, None):
        with pytest.raises(v.Fail, match="not approved"):
            v.review(class_check(), "classes", "A", "ok", None, None, wrong, "T")
    # rejecting needs no correct mapping, and records FAIL
    assert v.review(class_check(), "classes", "A", None, "ID 3 shows big springs", None, None, "T")["status"] == "FAIL"


def test_class_approval_needs_a_valid_waiting_class_check(v):
    good = dict(v.EXPECTED_CLASSES)
    no_run = {k: x for k, x in class_check().items() if k != "classes"}
    cases = [(no_run, "not waiting"),
             ({**class_check(), "classes": {**class_check()["classes"], "status": "FAIL"}}, "not waiting"),
             ({**class_check(), "classes": {**class_check()["classes"], "status": "PASS"}}, "not waiting"),
             (class_check(identity="B"), "changed"),
             (class_check(statistics=[]), "no detection statistics"),
             ({**class_check(), "classes": {k: x for k, x in class_check()["classes"].items() if k != "result"}},
              "no detection statistics"),
             (class_check(classes_never_detected=["4 (occulated_spring)"]), "--accept-undetected 4")]
    for state, why in cases:
        with pytest.raises(v.Fail, match=why):
            v.review(state, "classes", "A", "ok", None, None, good, "T")
    for approve, reject in (("ok", "bad"), ("  ", None), (None, ""), (None, None)):
        with pytest.raises(v.Fail, match="--approve"):
            v.review(class_check(), "classes", "A", approve, reject, None, good, "T")


def test_class_approval_from_the_command_line(v, monkeypatch, tmp_path, capsys):
    """The real CLI path: run the stage, approve it, then benchmark is no longer blocked. No model is run."""
    import json

    root = tmp_path / "data"
    video, ckpt = tmp_path / "train.mov", tmp_path / "w.pt"
    video.write_bytes(b"video bytes")
    ckpt.write_bytes(b"checkpoint bytes")
    monkeypatch.setenv("UNDERGEAR_DATA_ROOT", str(root))
    monkeypatch.setattr(v, "on_gcp", lambda: True)
    ran = []
    monkeypatch.setattr(v, "do_classes", lambda a, cfg, work: ran.append(1) or {
        "statistics": STATS, "classes_never_detected": [], "look_at": "x"})
    monkeypatch.setattr(v, "do_benchmark", lambda a, cfg, work: ran.append(2) or {"results": []})
    base = ["--video", str(video), "--checkpoint", str(ckpt), "--config", str(SCRIPTS.parent / "config" / "default.yaml")]
    store = root / "validation" / "validation_state.json"

    assert v.main(["classes", *base, "--approve", "too early"]) == 1  # earlier stages are not PASS
    assert "BLOCKED" in capsys.readouterr().err and not store.exists()

    monkeypatch.setattr(v, "do_env", lambda a, cfg, work: {"gpu": "fake"})
    monkeypatch.setattr(v, "do_checkpoint", lambda a, cfg, work: {"variant": "fake"})
    assert v.main(["env", *base]) == 0 and v.main(["checkpoint", *base]) == 0
    ran.clear()
    assert v.main(["classes", *base]) == 0 and ran == [1]
    assert v.main(["benchmark", *base]) == 1 and "'classes' is NEEDS_REVIEW" in capsys.readouterr().err
    assert v.main(["classes", *base, "--approve", ""]) == 1 and ran == [1]  # refused, and the check is not re-run
    assert v.main(["classes", *base, "--approve", "all five sheets correct"]) == 0
    c = json.loads(store.read_text())["classes"]
    assert c["status"] == "PASS" and c["result"]["statistics"] == STATS and c["reviewed_at"]
    assert c["approved_class_mapping"]["5"] == "wheel" and ran == [1]
    assert "all five sheets correct" in (root / "validation" / "validation_report.md").read_text()
    assert v.main(["classes", *base, "--approve", "again"]) == 1  # a PASS cannot be approved twice
    assert v.main(["benchmark", *base]) == 0 and ran == [1, 2]


UNDETECTED = ["3 (small_spring)", "4 (occulated_spring)"]  # what the GCP class check reported


def test_undetected_classes_can_be_approved_only_by_naming_them_and_stay_unverified(v):
    good = dict(v.EXPECTED_CLASSES)
    state = class_check(classes_never_detected=UNDETECTED)
    with pytest.raises(v.Fail, match="--accept-undetected 3,4"):  # never silently
        v.review(state, "classes", "A", "ok", None, None, good, "T")
    for wrong in ([3], [4], [3, 4, 5], [], [2, 3]):
        with pytest.raises(v.Fail, match=r"exactly the undetected class IDs \[3, 4\]"):
            v.review(state, "classes", "A", "ok", None, None, good, "T", wrong)
    r = v.review(state, "classes", "A", "sheets 1, 2, 5 correct; mapping confirmed", None, None, good, "T2", [4, 3])
    assert r["status"] == "PASS" and r["reviewed_at"] == "T2" and r["review"].startswith("sheets 1, 2, 5")
    assert r["unverified_classes"] == {"3": "small_spring", "4": "occulated_spring"}
    assert r["approved_class_mapping"]["3"] == "small_spring"
    assert r["result"] == state["classes"]["result"]  # statistics and the undetected list are untouched
    assert r["result"]["classes_never_detected"] == UNDETECTED


def test_the_override_keeps_every_other_class_check(v):
    good = dict(v.EXPECTED_CLASSES)
    swapped = {**good, 3: "occulated_spring", 4: "small_spring"}
    with pytest.raises(v.Fail, match="not approved"):
        v.review(class_check(classes_never_detected=UNDETECTED), "classes", "A", "ok", None, None, swapped, "T", [3, 4])
    with pytest.raises(v.Fail, match="changed"):
        v.review(class_check("B", classes_never_detected=UNDETECTED), "classes", "A", "ok", None, None, good, "T", [3, 4])
    with pytest.raises(v.Fail, match="no detection statistics"):
        v.review(class_check(statistics=[], classes_never_detected=UNDETECTED), "classes", "A", "ok", None, None, good,
                 "T", [3, 4])
    with pytest.raises(v.Fail, match="exactly"):  # nothing undetected, so nothing may be waived
        v.review(class_check(), "classes", "A", "ok", None, None, good, "T", [3])
    with pytest.raises(v.Fail, match="only goes with"):
        v.review(class_check(classes_never_detected=UNDETECTED), "classes", "A", None, "bad", None, good, "T", [3, 4])
    with pytest.raises(v.Fail, match="only goes with"):
        v.review({"full": {"status": "NEEDS_REVIEW", "identity": "A"}}, "full", "A", "ok", None, 3, good, "T", [3])
    assert v.review(class_check(), "classes", "A", "ok", None, None, good, "T")["unverified_classes"] == {}


def test_report_keeps_unverified_classes_visible(v):
    state = passed(*v.STAGES)
    state["classes"]["unverified_classes"] = {"3": "small_spring", "4": "occulated_spring"}
    text = v.report(state, "A")
    assert "## Class IDs not verified" in text and "- 3 small_spring: no detections" in text
    assert "Validated on GCP: YES (class IDs 3, 4 never detected: unverified)" in text


def test_undetected_class_approval_from_the_command_line(v, monkeypatch, tmp_path, capsys):
    import json

    root = tmp_path / "data"
    video, ckpt = tmp_path / "train.mov", tmp_path / "w.pt"
    video.write_bytes(b"video bytes")
    ckpt.write_bytes(b"checkpoint bytes")
    monkeypatch.setenv("UNDERGEAR_DATA_ROOT", str(root))
    monkeypatch.setattr(v, "on_gcp", lambda: True)
    monkeypatch.setattr(v, "do_env", lambda a, cfg, work: {"gpu": "fake"})
    monkeypatch.setattr(v, "do_checkpoint", lambda a, cfg, work: {"variant": "fake"})
    monkeypatch.setattr(v, "do_classes", lambda a, cfg, work: {
        "statistics": STATS, "classes_never_detected": UNDETECTED, "look_at": "x"})
    base = ["--video", str(video), "--checkpoint", str(ckpt), "--config", str(SCRIPTS.parent / "config" / "default.yaml")]
    for stage in ("env", "checkpoint", "classes"):
        assert v.main([stage, *base]) == 0
    capsys.readouterr()
    assert v.main(["classes", *base, "--approve", "mapping confirmed"]) == 1
    assert "--accept-undetected 3,4" in capsys.readouterr().err
    assert v.main(["classes", *base, "--approve", "mapping confirmed", "--accept-undetected", "3"]) == 1
    assert v.main(["classes", *base, "--approve", "mapping confirmed", "--accept-undetected", "3,4"]) == 0
    c = json.loads((root / "validation" / "validation_state.json").read_text())["classes"]
    assert c["status"] == "PASS" and c["unverified_classes"] == {"3": "small_spring", "4": "occulated_spring"}
    assert c["result"]["statistics"] == STATS and c["result"]["classes_never_detected"] == UNDETECTED
    assert c["reviewed_at"] and c["review"] == "mapping confirmed"
    assert "Class IDs not verified" in (root / "validation" / "validation_report.md").read_text()


# ------------------------------------------------------------------ benchmark selection and fp16/fp32 comparison
from undergear_pipeline_2.detection.base import RawDetection  # noqa: E402

T4 = [("fp32", 1, 34.7), ("fp32", 8, 45.9), ("fp16", 1, 51.1), ("fp16", 4, 107.2), ("fp16", 8, 125.4),
      ("fp16", 16, 125.1), ("fp16", 32, 122.3)]  # measured on the GCP Tesla T4


def bench_row(precision, batch, fps, counts=(100, 100, 100, 100), oom=None):
    return {"precision": precision, "batch": batch, "frames_per_s": fps, "spread_pct": 1.0, "peak_vram_gb": 1.0,
            "reduced_by_out_of_memory_to": oom, "detections_per_pass": list(counts)}


def test_fastest_is_chosen_across_all_precisions_and_separately_at_the_configured_one(v):
    sel = v.select_fastest([bench_row(*r) for r in T4], "fp32")
    assert (sel["fastest_overall"]["precision"], sel["fastest_overall"]["batch"]) == ("fp16", 8)
    assert (sel["fastest_at_configured_precision"]["precision"], sel["fastest_at_configured_precision"]["batch"]) == ("fp32", 8)
    assert sel["configured_precision"] == "fp32" and sel["excluded"] == []
    sel = v.select_fastest([bench_row(*r) for r in T4], "fp16")
    assert sel["fastest_overall"] is sel["fastest_at_configured_precision"]


def test_unusable_rows_are_excluded_with_a_reason(v):
    rows = [bench_row(*r) for r in T4] + [
        bench_row("fp16", 64, 300.0, counts=(100, 90, 100, 100)),  # fastest, but results changed between passes
        bench_row("fp16", 128, 400.0, oom=64),
        {"precision": "fp16", "error": "boom"},
    ]
    sel = v.select_fastest(rows, "fp32")
    assert sel["fastest_overall"]["batch"] == 8 and sel["fastest_overall"]["frames_per_s"] == 125.4
    reasons = {r["batch"]: r["reason"] for r in sel["excluded"]}
    assert "changed between identical passes" in reasons[64] and "out of memory" in reasons[128]
    assert reasons[None].startswith("failed")
    tie = v.select_fastest([bench_row("fp32", 16, 50.0), bench_row("fp32", 4, 50.0)], "fp32")
    assert tie["fastest_overall"]["batch"] == 4  # equal speed: the smaller batch
    assert v.select_fastest([bench_row("fp16", 8, 99.0)], "fp32")["fastest_at_configured_precision"] is None


def det(cid, conf, x=0.0, y=0.0, w=100.0):
    return RawDetection(cid, conf, (x, y, x + w, y + w))


THR = {1: 0.5, 5: 0.35}


def test_identical_and_near_identical_precisions_are_consistent(v):
    ref = [[det(5, 0.80), det(1, 0.60, x=300)], [det(5, 0.40, x=50)]]
    c = v.compare_precisions(ref, [list(f) for f in ref], THR)
    assert c["consistent"] and c["differences_in_kept_detections"] == 0 and c["frames_with_differences"] == 0
    assert c["per_class"]["5"] == {"fp32": 2, "fp16": 2, "paired": 2, "only_fp32": 0, "only_fp16": 0,
                                   "threshold_crossings": 0}
    near = [[det(5, 0.81, x=1), det(1, 0.595, x=300)], [det(5, 0.41, x=50)]]
    c = v.compare_precisions(ref, near, THR)
    assert c["consistent"] and c["max_confidence_difference"] == 0.01 and c["min_paired_iou"] >= 0.9
    # a low-confidence box seen at one precision only is reported but does not change what the pipeline keeps
    c = v.compare_precisions(ref, [[*near[0], det(5, 0.25, x=600)], near[1]], THR)
    assert c["consistent"] and c["unpaired_detections"] == 1 and "below their class threshold" in c["verdict"]


def test_meaningful_precision_differences_are_reported(v):
    ref = [[det(5, 0.36)], [det(1, 0.70)], [det(5, 0.90)], [det(5, 0.90)], [det(5, 0.90)]]
    other = [[det(5, 0.34)],                # crosses the wheel threshold: kept in fp32, dropped in fp16
             [],                            # an axle box lost in fp16
             [det(5, 0.90, x=12)],          # same wheel, box moved (IoU below 0.9)
             [det(5, 0.86)],                # confidence differs by 0.04
             [det(1, 0.90)]]                # same box, other class: two unpaired detections
    c = v.compare_precisions(ref, other, THR)
    assert not c["consistent"] and "differs" in c["verdict"]
    assert c["frames_with_differences"] == 5
    assert c["differences_in_kept_detections"] == 4  # crossing, lost axle box, and both sides of the class change
    assert c["per_class"]["5"]["threshold_crossings"] == 1 and c["per_class"]["1"]["only_fp32"] == 1
    assert c["min_paired_iou"] < 0.9 and c["max_confidence_difference"] == 0.04
    assert {"frame": 0, "class_id": 5, "fp32": 0.36, "fp16": 0.34, "threshold": 0.35, "iou": 1.0} in c["examples"]
    with pytest.raises(v.Fail, match="frames"):
        v.compare_precisions(ref, other[:2], THR)


def test_recommendation_never_switches_precision_by_itself(v):
    sel = v.select_fastest([bench_row(*r) for r in T4], "fp32")
    good, bad = {"consistent": True}, {"consistent": False}
    assert v.recommend(sel, bad).startswith("stay on fp32 batch 8") and "not shown to match" in v.recommend(sel, bad)
    assert v.recommend(sel, None).startswith("stay on fp32")
    text = v.recommend(sel, good)
    assert "fp16 batch 8 at 125.4 frames/s vs 45.9" in text and "validate again from 'env'" in text
    only32 = v.select_fastest([bench_row("fp32", 8, 45.9)], "fp32")
    assert v.recommend(only32, None) == "keep fp32; use batch 8 (45.9 frames/s)"


def test_benchmark_stage_with_a_simulated_gpu(v, monkeypatch, tmp_path):
    """do_benchmark end to end with a fake detector and clock: no GPU, model or video."""
    import types

    import torch

    from undergear_pipeline_2.config.schema import load_config

    clock = [0.0]
    monkeypatch.setattr(v.time, "perf_counter", lambda: clock[0])
    for name in ("empty_cache", "reset_peak_memory_stats"):
        monkeypatch.setattr(torch.cuda, name, lambda: None)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 2e9)
    frames = [(i, None) for i in range(20)]
    monkeypatch.setattr(v, "sample_frames", lambda video, n: iter(frames))

    class FakeDet:
        def __init__(self, precision):
            self.precision, self.batch_size = precision, 1

        def predict(self, fs):
            per_frame = 0.02 if self.precision == "fp32" else 0.006
            clock[0] += 0.01 + per_frame * len(fs)  # fixed cost per call: bigger batches are faster
            conf = 0.80 if self.precision == "fp32" else 0.79
            return [[det(5, conf, x=10 * i)] for i, _ in fs]

    built = []
    monkeypatch.setattr(v, "make", lambda cfg, precision: built.append(precision) or FakeDet(precision))
    monkeypatch.setenv("UNDERGEAR_DATA_ROOT", str(tmp_path))
    cfg = load_config(SCRIPTS.parent / "config" / "gcp_gpu.yaml", {"checkpoint": str(tmp_path / "w.pt")})
    assert cfg.detector.precision == "fp32"
    a = types.SimpleNamespace(video="x", precisions=["fp32", "fp16"], batches=[1, 4, 8])
    out = v.do_benchmark(a, cfg, tmp_path)
    assert built == ["fp32", "fp16"] and len(out["results"]) == 6
    assert (out["fastest_overall"]["precision"], out["fastest_overall"]["batch"]) == ("fp16", 8)
    assert (out["fastest_at_configured_precision"]["precision"], out["fastest_at_configured_precision"]["batch"]) == ("fp32", 8)
    assert out["fp16_consistency"]["consistent"] and out["fp16_consistency"]["frames"] == 20
    assert "validate again" in out["recommendation"] and "not changed" in out["note"]
    text = v.report({"benchmark": {"status": "PASS", "identity": "A", "result": out}}, "A")
    assert "Fastest overall: fp16 batch 8" in text and "Fastest at configured precision (fp32): fp32 batch 8" in text
    assert "fp16 vs fp32 detections: fp16 matches fp32" in text
