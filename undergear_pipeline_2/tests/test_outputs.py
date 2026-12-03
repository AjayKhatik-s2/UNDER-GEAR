"""Video reading, snapshots, storage, and complete runs through the real command (replayed detections)."""
import csv
import json
import threading
from collections import Counter

import cv2
import numpy as np
import pytest
from pypdf import PdfReader

from undergear_pipeline_2 import pipeline
from undergear_pipeline_2.detection.replay import ReplayDetector
from undergear_pipeline_2.input import video as vid
from undergear_pipeline_2.main import main
from undergear_pipeline_2.rendering import ffmpeg as ff
from undergear_pipeline_2.snapshot.selector import Candidates, score_observation
from undergear_pipeline_2.storage.store import DetectionCache, Interrupted, read_json, write_json
from undergear_pipeline_2.utils.types import Detection

from .synthetic import H, W, Part, Train, bogie_parts, bogie_starts, make_config, make_scene, make_train, replay_json


# ---------------------------------------------------------------- video input
class FakeCapture:
    """OpenCV capture that cannot read the given frames."""

    def __init__(self, n, bad):
        self.n, self.bad, self.i = n, bad, -1

    def isOpened(self):
        return True

    def grab(self):
        self.i += 1
        return self.i < self.n and self.i not in self.bad

    def retrieve(self):
        return True, np.full((4, 4, 3), 50, np.uint8)

    def get(self, _):
        return 100.0 * self.i

    def release(self):
        pass


def slots(monkeypatch, n, bad, stated, **kw):
    monkeypatch.setattr(vid.cv2, "VideoCapture", lambda _: FakeCapture(n, bad))
    info = vid.VideoInfo("x", 10.0, 4, 4, stated, stated / 10, "x", 0)
    return [(f.index, f.status) for f in vid.read_frames(info, **kw)]


def test_bad_frames_keep_their_slot(monkeypatch):
    got = slots(monkeypatch, 10, {3, 4}, 10)
    assert [i for i, _ in got] == list(range(10))
    assert [i for i, s in got if s == "DECODE_FAILED"] == [3, 4]


def test_truncated_file_is_reported_and_small_count_error_is_not(monkeypatch):
    got = slots(monkeypatch, 10, set(), 40, max_failures=5)
    assert len(got) == 40 and Counter(s for _, s in got)["DECODE_FAILED"] == 30
    assert len(slots(monkeypatch, 10, set(), 12)) == 10


def test_sampling_and_segment_keep_original_numbers(monkeypatch):
    got = slots(monkeypatch, 30, set(), 30, start=10, stop=20, want=lambda i: i % 2 == 0)
    assert [i for i, _ in got] == list(range(10, 20))
    assert [i for i, s in got if s == "OK"] == [10, 12, 14, 16, 18]


def test_missing_or_wrong_video(tmp_path):
    with pytest.raises(FileNotFoundError):
        vid.probe(tmp_path / "no.mp4")
    (tmp_path / "bad.mp4").write_bytes(b"not a video")
    with pytest.raises(ValueError):
        vid.probe(tmp_path / "bad.mp4")


def test_prefetch_passes_errors_on():
    def gen():
        yield 1
        raise RuntimeError("decoder broke")

    with pytest.raises(RuntimeError, match="decoder broke"):
        list(vid.prefetch(gen(), 2))


# ---------------------------------------------------------------- storage
def test_detection_cache_resumes_and_discards_damage(tmp_path):
    rows = [{"frame": i} for i in range(30)]
    c = DetectionCache(tmp_path / "d", "k")
    for i in (0, 10, 20):
        c.save(rows[i : i + 10])
    assert DetectionCache(tmp_path / "d", "k").load(0) == rows
    (tmp_path / "d" / "chunk_00000010.json.gz").write_bytes(b"broken")
    assert DetectionCache(tmp_path / "d", "k").load(0) == rows[:10]
    assert DetectionCache(tmp_path / "d", "other").load(0) == []


# ---------------------------------------------------------------- snapshots
def textured():
    return np.random.default_rng(0).integers(60, 190, (H, W, 3)).astype(np.uint8)


def score(img, box=(100, 50, 160, 120), conf=0.8, others=()):
    cfg = make_config()
    d = Detection(0, 0, 1, "axel_box", conf, box)
    scene = make_scene({0: [Detection(0, 0, 1, "axel_box", 0.9, (100, 50, 160, 120))]}, cfg)
    return score_observation(d, img, list(others), [], cfg.snapshot, scene)


def test_sharp_view_beats_blurred_view_with_higher_confidence():
    img = textured()
    blurred = cv2.GaussianBlur(img, (0, 0), 6)
    assert score(img, conf=0.75)[0] > score(blurred, conf=0.95)[0]


def test_dark_cut_and_covered_views_score_lower():
    img = textured()
    good = score(img)[0]
    assert score((img * 0.1).astype(np.uint8))[0] < good
    assert score(img, box=(100, 50, 145, 120))[0] < good
    assert score(img, others=[Detection(0, 0, 2, "big_spring", 0.9, (90, 40, 140, 130))])[0] < good
    assert score(img, box=(100, 50, 125, 120))[2] == "incomplete_object"
    assert score(img, box=(100, 50, 110, 60))[2] == "too_small"
    assert score(np.full((H, W, 3), 120, np.uint8))[2] == "blurred"


def test_better_snapshot_replaces_and_history_is_kept():
    c = Candidates(2)
    for f, s, why in [(1, 0.5, None), (2, 0.4, None), (3, 0.9, "blurred"), (4, 0.7, None), (5, 0.6, None)]:
        c.offer(s, {}, why, Detection(f, 0, 1, "axel_box", 0.9, (0, 0, 1, 1)), lambda: b"x")
    assert [i["obs"].frame for i in c.items] == [4, 5]
    assert [(h["frame"], h["replaced_score"]) for h in c.history] == [(1, None), (4, 0.5)]
    assert c.rejected == {"blurred": 1} and c.seen == 5


# ---------------------------------------------------------------- rendering
def test_encoder_falls_back_to_libx264(monkeypatch):
    monkeypatch.setattr(ff, "encoder_works", lambda _, e: e == "libx264")
    assert ff.choose_encoder("ffmpeg", "auto") == "libx264"
    with pytest.raises(RuntimeError):
        ff.choose_encoder("ffmpeg", "h264_nvenc")


# ---------------------------------------------------------------- complete runs
def workspace(tmp_path, train, name="train.avi", **over):
    train.write_video(tmp_path / name)
    write_json(tmp_path / "dets.json", replay_json(train.detections()))
    cfg = {"min_free_gb": 0, "output_dir": str(tmp_path / "out"), "rendering": {"encoder": "libx264"},
           "video_processing": {"chunk_frames": 100},
           "detector": {"backend": "replay", "replay_file": str(tmp_path / "dets.json")}, **over}
    (tmp_path / "cfg.yaml").write_text(json.dumps(cfg))  # JSON is valid YAML
    return ["--config", str(tmp_path / "cfg.yaml"), "--video", str(tmp_path / name)]


@pytest.fixture(scope="module")
def finished(tmp_path_factory):
    """One complete run: four full bogies, then one that lost a wheel."""
    tmp = tmp_path_factory.mktemp("e2e")
    t = make_train(5)
    t.parts = [p for p in t.parts if not (p.bogie == 4 and p.cls == "wheel" and p.s > bogie_starts(5)[4] + 1)]
    args = workspace(tmp, t)
    before = (tmp / "train.avi").read_bytes()
    assert main(args) == 0
    assert (tmp / "train.avi").read_bytes() == before  # input untouched
    return tmp, t, args, tmp / "out" / "TRAIN_001"


def test_e2e_results(finished):
    _, t, _, out = finished
    s = read_json(out / "train_summary.json")
    assert s["status"] == "SUCCESS" and s["output_errors"] == []
    tot = s["totals"]
    assert (tot["confirmed_bogies"], tot["uncertain_bogies"], tot["incomplete_bogies"]) == (4, 0, 1)
    assert tot["components_by_class"] == {"axel_box": 10, "big_spring": 10, "small_spring": 20, "wheel": 9}
    for b in s["bogies"][:4]:
        assert b["inventory"] == {"axel_box": 2, "big_spring": 2, "small_spring": 4, "wheel": 2}
    assert tot["components_assigned"] == 32 and tot["components_uncertain"] + tot["components_unassigned"] == 8
    assert s["segment"]["complete"] and len(read_json(out / "processing_manifest.json")["frames"]) == t.frames


def test_e2e_files_video_and_csv(finished):
    _, t, _, out = finished
    cap = cv2.VideoCapture(str(out / "annotated_train.mp4"))
    n = 0
    while cap.grab():
        n += 1
    assert n == t.frames and abs(cap.get(cv2.CAP_PROP_FPS) - 60) < 0.1
    assert int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) == W
    with open(out / "component_inventory.csv", newline="") as f:
        items = list(csv.DictReader(f))
    assert len(items) == 49 and all((out / i["snapshot_file"]).is_file() for i in items)
    for cls in ("wheel", "big_spring", "small_spring", "axel_box"):
        assert len(list((out / "snapshots" / "BOGIE_001" / cls).glob("BOGIE_001_*.jpg"))) >= 2
    with open(out / "bogie_summary.csv", newline="") as f:
        assert [r["status"] for r in csv.DictReader(f)] == ["CONFIRMED"] * 4 + ["INCOMPLETE"]


def test_e2e_pdf(finished):
    out = finished[3]
    pages = [p.extract_text() for p in PdfReader(str(out / "train_inspection_report.pdf")).pages]
    assert "TRAIN_001" in pages[0]
    for i in range(1, 5):
        assert sum(f"BOGIE_00{i}" in p.splitlines() for p in pages) == 1
    assert any("Appendix" in p and "INCOMPLETE_BOGIE_001" in p for p in pages)
    ids = [r["track_id"] for r in read_json(out / "train_summary.json")["component_tracks"]]
    text = "\n".join(pages)
    assert all(i in text for i in ids)
    assert "missing" not in text.lower()


def test_e2e_second_run_reuses_every_stage(finished, monkeypatch):
    _, _, args, out = finished

    def fail(*a, **k):
        raise AssertionError("stage ran again")

    for name in ("make_detector", "track_wheels", "track_components", "select_snapshots", "render"):
        monkeypatch.setattr(pipeline, name, fail)
    assert main(args) == 0
    assert read_json(out / "processing_manifest.json")["stage_seconds"]["render"] == 0


def test_e2e_refuses_to_mix_two_videos(finished):
    tmp, _, _, _ = finished
    Train(bogie_parts(0, 0)).write_video(tmp / "other.avi")
    assert main(["--config", str(tmp / "cfg.yaml"), "--video", str(tmp / "other.avi")]) == 1


def test_e2e_debug_segment_does_not_touch_the_full_run(finished):
    tmp, _, args, out = finished
    before = (out / "train_summary.json").read_bytes()
    assert main([*args, "--start", "1", "--debug-seconds", "2", "--debug-render"]) == 0
    s = read_json(tmp / "out" / "TRAIN_001_SEGMENT" / "train_summary.json")
    assert (s["segment"]["start"], s["segment"]["stop"], s["segment"]["complete"]) == (60, 180, False)
    assert (out / "train_summary.json").read_bytes() == before


def test_interrupted_run_resumes_without_repeating_frames(tmp_path, monkeypatch):
    t = make_train(3)
    args = workspace(tmp_path, t)
    stop = threading.Event()
    seen: list[int] = []

    class Counting(ReplayDetector):
        def predict(self, frames):
            seen.extend(i for i, _ in frames)
            if len(seen) > 250:
                stop.set()
            return super().predict(frames)

    monkeypatch.setattr(pipeline, "make_detector", lambda cfg: Counting(cfg.detector.replay_file))
    from undergear_pipeline_2.config.schema import load_config

    cfg = load_config(args[1], {"video": args[3]})
    with pytest.raises(Interrupted):
        pipeline.run(cfg, stop_flag=stop)
    first = len(seen)
    assert 250 < first < t.frames
    stop.clear()
    monkeypatch.setattr(pipeline, "make_detector", lambda cfg: Counting(cfg.detector.replay_file))
    seen_before = list(seen)
    seen.clear()
    monkeypatch.setattr(Counting, "predict", lambda self, fr: (seen.extend(i for i, _ in fr), ReplayDetector.predict(self, fr))[1])
    assert pipeline.run(cfg)["status"] == "SUCCESS"
    assert sorted(seen_before + seen) == list(range(t.frames))  # nothing lost, nothing twice


def test_no_wheels_gives_valid_report_with_zero_bogies(tmp_path):
    args = workspace(tmp_path, Train([p for p in bogie_parts(0, 0) if p.cls != "wheel"]))
    assert main(args) == 0
    s = read_json(tmp_path / "out" / "TRAIN_001" / "train_summary.json")
    assert s["bogies"] == [] and s["totals"]["components_unassigned"] == 8
    assert any("wheels only" in w for w in s["warnings"])


def test_no_detections_at_all(tmp_path):
    args = workspace(tmp_path, Train([Part("wheel", 0, 0)]))
    write_json(tmp_path / "dets.json", {})
    assert main(args) == 0


def test_unusable_snapshots_are_marked(tmp_path):
    args = workspace(tmp_path, make_train(1), snapshot={"min_score": 0.999})
    assert main(args) == 0
    out = tmp_path / "out" / "TRAIN_001"
    s = read_json(out / "train_summary.json")
    assert s["totals"]["objects_without_valid_snapshot"] == 10
    assert not list((out / "snapshots").rglob("*.jpg"))


def test_many_components_flow_onto_continuation_pages(tmp_path):
    t = make_train(3)
    s0 = bogie_starts(3)[1]
    t.parts += [Part("big_spring", s0 + 720 * u, 1, cy=cy) for u in (0.3, 0.45, 0.6, 0.72) for cy in (95, 190)]
    args = workspace(tmp_path, t)
    assert main(args) == 0
    out = tmp_path / "out" / "TRAIN_001"
    s = read_json(out / "train_summary.json")
    assert s["totals"]["confirmed_bogies"] == 3
    pages = [p.extract_text() for p in PdfReader(str(out / "train_inspection_report.pdf")).pages]
    first, following = (next(i for i, p in enumerate(pages) if b in p.splitlines()) for b in ("BOGIE_002", "BOGIE_003"))
    assert following - first >= 2  # the bogie continues on another page
    section = "\n".join(pages[first:following])
    b = s["bogies"][1]
    assert b["inventory"]["big_spring"] >= 8
    assert all(section.count(f"{i}\nconf") == 1 for i in b["component_ids"])  # each card whole, exactly once


def test_missing_checkpoint_is_a_clear_error(tmp_path, capsys):
    Train([Part("wheel", 0, 0)]).write_video(tmp_path / "v.avi")
    code = main(["--video", str(tmp_path / "v.avi"), "--output-dir", str(tmp_path / "o")])
    assert code == 1 and "checkpoint not found" in capsys.readouterr().err
