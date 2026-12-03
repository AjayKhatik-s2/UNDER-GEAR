"""Direct tests for safeguards that other layers could otherwise mask (found by mutation testing)."""
import cv2
import numpy as np
import pytest

from undergear_pipeline_2.association.engine import associate
from undergear_pipeline_2.storage.store import DetectionCache
from undergear_pipeline_2.tracking.component_tracker import track_components
from undergear_pipeline_2.tracking.core import merge_by_motion, track_objects
from undergear_pipeline_2.tracking.odometry import build_odometry
from undergear_pipeline_2.tracking.wheel_tracker import merge_by_position
from undergear_pipeline_2.utils.geometry import corrected_cx
from undergear_pipeline_2.utils.types import Detection, WheelTrack
from undergear_pipeline_2.validation.outputs import check_video

from .synthetic import FPS, analyse, make_config, make_scene, make_train


def fragments(speed, shown=12):
    """Wheels of two bogies; the third wheel is hidden in the middle of its passage."""
    t = make_train(2, components=False, speed=speed)
    vis = [f for f in range(t.frames) if t.box(t.parts[2], f)]
    t.skip[2] = set(vis[shown:-shown])
    cfg = make_config()
    dets = t.detections()
    scene = make_scene(dets, cfg)
    n = iter(range(10**6))
    tracks = track_objects(dets, cfg.wheel_tracking, scene, lambda: WheelTrack(f"w{next(n):06d}"))
    assert len(tracks) == 5  # four wheels, one of them in two pieces
    return t, cfg, scene, tracks, len(t.skip[2])


def test_motion_merge_alone_joins_fragments():
    _, cfg, scene, tracks, hidden = fragments(17.0, shown=7)
    assert 0.25 * FPS < hidden < cfg.wheel_tracking.merge_gap_s * FPS
    assert len(merge_by_motion(tracks, cfg.wheel_tracking, scene)) == 4


def test_position_merge_alone_joins_fragments_too_far_apart_for_motion():
    t, cfg, scene, tracks, hidden = fragments(8.0)
    assert hidden > cfg.wheel_tracking.merge_gap_s * FPS
    tracks = merge_by_motion(tracks, cfg.wheel_tracking, scene)
    assert len(tracks) == 5
    odo = build_odometry(tracks, cfg.odometry, scene, 0, t.frames)
    assert len(merge_by_position(tracks, cfg.wheel_tracking, scene, odo)) == 4


@pytest.mark.parametrize("box, expected", [
    ((0, 0, 60, 50), 10), ((420, 0, 480, 50), 470), ((200, 0, 300, 50), 250), ((0, 0, 480, 50), 240)])
def test_centre_of_a_cut_box_is_the_centre_of_the_whole_object(box, expected):
    assert corrected_cx(Detection(0, 0, 5, "wheel", 0.9, box), 100, 480, 6) == expected


def test_perfectly_placed_components_of_an_uncertain_bogie_are_not_assigned():
    t = make_train(1)
    cfg = make_config()
    dets = t.detections()
    scene, _, odo, bogies, _ = analyse(dets, cfg, t.frames)
    assert [b.status for b in bogies] == ["UNCERTAIN"] and len(bogies[0].axles) == 2
    comps = track_components({f: [d for d in ds if d.class_name != "wheel"] for f, ds in dets.items()},
                             cfg.component_tracking, scene, odo)
    links = associate(comps, bogies, cfg, scene, odo)
    assert max(a.confidence for a in links) > cfg.association.min_confidence  # geometry alone would accept them
    assert {a.status for a in links} == {"UNCERTAIN"} and all(a.bogie_id is None for a in links)


def test_detection_cache_never_bridges_a_lost_chunk(tmp_path):
    rows = [{"frame": i} for i in range(30)]
    c = DetectionCache(tmp_path / "d", "k")
    for i in (0, 10, 20):
        c.save(rows[i : i + 10])
    (tmp_path / "d" / "chunk_00000010.json.gz").unlink()
    assert c.load(0) == rows[:10]


def test_output_check_notices_a_wrong_video(tmp_path):
    wr = cv2.VideoWriter(str(tmp_path / "v.avi"), cv2.VideoWriter_fourcc(*"MJPG"), 30, (64, 48))
    for _ in range(10):
        wr.write(np.zeros((48, 64, 3), np.uint8))
    wr.release()
    assert check_video(tmp_path / "v.avi", 10, 30, 64, 48) == []
    assert "10 frames, expected 11" in check_video(tmp_path / "v.avi", 11, 30, 64, 48)[0]
    assert "fps" in check_video(tmp_path / "v.avi", 10, 60, 64, 48)[0]
    assert "expected (80, 48)" in check_video(tmp_path / "v.avi", 10, 30, 80, 48)[0]
    assert check_video(tmp_path / "none.mp4", 1, 30, 64, 48)
