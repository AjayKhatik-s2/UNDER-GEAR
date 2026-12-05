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
             (class_check(classes_never_detected=["4 (occulated_spring)"]), "never detected")]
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
