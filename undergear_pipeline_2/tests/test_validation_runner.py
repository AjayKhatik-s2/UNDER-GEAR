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
