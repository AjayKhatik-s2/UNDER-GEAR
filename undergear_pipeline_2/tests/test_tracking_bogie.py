"""Wheel tracking, odometry, bogies, wagons, components and association on synthetic trains."""
import numpy as np
import pytest

from undergear_pipeline_2.association.engine import associate
from undergear_pipeline_2.bogie.reconstruction import best_pairs, reconstruct
from undergear_pipeline_2.tracking.component_tracker import stride_risk, track_components
from undergear_pipeline_2.tracking.core import track_objects
from undergear_pipeline_2.tracking.odometry import build_odometry
from undergear_pipeline_2.utils.types import ComponentTrack, Detection, Track
from undergear_pipeline_2.wagon.estimation import estimate_wagons

from .synthetic import AXLE, CY, FPS, W, WHEEL_W, Part, Train, analyse, bogie_parts, bogie_starts, make_config, make_scene, make_train


def count(bogies, status):
    return sum(b.status == status for b in bogies)


def confirmed(tracks):
    return [t for t in tracks if t.confirmed]


# ---------------------------------------------------------------- wheels
def test_axles_of_one_bogie_are_never_in_view_together():
    t = make_train(3, components=False)
    wheels = {k: [p for p in t.parts if p.bogie == k] for k in range(3)}
    assert not any(all(t.box(p, f) for p in ps) for ps in wheels.values() for f in range(t.frames))


@pytest.mark.parametrize("direction", [1, -1])
@pytest.mark.parametrize("accel", [0.0, -0.006, 0.008])
def test_side_view_counts_every_bogie_once(direction, accel):
    t = make_train(6, components=False, direction=direction, accel=accel)
    _, tracks, odo, bogies, _ = analyse(t.detections(), make_config(), t.frames)
    assert len(confirmed(tracks)) == 12
    assert odo.direction == direction
    assert [b.status for b in bogies] == ["CONFIRMED"] * 6
    assert [b.bogie_id for b in bogies] == [f"BOGIE_{i:03d}" for i in range(1, 7)]
    assert [b.first_frame for b in bogies] == sorted(b.first_frame for b in bogies)
    assert all(len(b.wheel_ids) == 2 for b in bogies)


def test_four_visible_wheels_make_one_bogie():
    t = make_train(4, components=False, four_wheel=True)
    cfg = make_config(bogie={"view": "four_wheel"})
    _, tracks, _, bogies, _ = analyse(t.detections(), cfg, t.frames)
    assert len(confirmed(tracks)) == 16
    assert [b.status for b in bogies] == ["CONFIRMED"] * 4
    assert all(len(b.wheel_ids) == 4 for b in bogies)


def test_four_wheel_view_with_missing_wheel_is_incomplete():
    t = make_train(4, components=False, four_wheel=True)
    t.parts.pop(1)  # one far-side wheel of the first bogie
    cfg = make_config(bogie={"view": "four_wheel"})
    _, _, _, bogies, _ = analyse(t.detections(), cfg, t.frames)
    assert bogies[0].status == "INCOMPLETE" and count(bogies, "CONFIRMED") == 3


def test_missed_detections_and_occlusion_keep_one_identity():
    t = make_train(4, components=False)
    rng = np.random.default_rng(3)
    for i, p in enumerate(t.parts):
        vis = [f for f in range(t.frames) if t.box(p, f)]
        t.skip[i] = {f for f in vis if rng.random() < 0.25} | set(vis[len(vis) // 2 : len(vis) // 2 + 8])
    _, tracks, _, bogies, _ = analyse(t.detections(), make_config(), t.frames)
    assert len(confirmed(tracks)) == 8
    assert count(bogies, "CONFIRMED") == 4


def test_fragmented_track_is_recovered():
    t = make_train(4, components=False)
    vis = [f for f in range(t.frames) if t.box(t.parts[2], f)]
    t.skip[2] = set(vis[8:-8])  # longer than the tracker's memory
    assert len(t.skip[2]) > 0.25 * FPS
    _, tracks, _, bogies, _ = analyse(t.detections(), make_config(), t.frames)
    assert len(confirmed(tracks)) == 8 and any(x.merged_from for x in tracks)
    assert count(bogies, "CONFIRMED") == 4


def test_parallel_duplicate_tracks_are_merged():
    t = make_train(3, components=False)
    dets = t.detections()
    for f, ds in dets.items():
        dets[f] = ds + [Detection(d.frame, d.ts, d.class_id, d.class_name, d.conf - 0.2,
                                  (d.bbox[0], d.bbox[1] + 8, d.bbox[2], d.bbox[3] + 8)) for d in ds]
    _, tracks, _, bogies, _ = analyse(dets, make_config(), t.frames)
    assert len(confirmed(tracks)) == 6 and count(bogies, "CONFIRMED") == 3


def test_static_false_wheel_is_rejected():
    t = make_train(4, components=False)
    dets = t.detections()
    for f in range(100, 400):
        dets[f].append(Detection(f, f / FPS, 5, "wheel", 0.8, (150, 40, 350, 140)))
    _, tracks, _, bogies, _ = analyse(dets, make_config(), t.frames)
    bad = [x for x in tracks if "motion_inconsistent_with_train" in x.flags]
    assert len(bad) == 1 and not bad[0].confirmed
    assert count(bogies, "CONFIRMED") == 4


# ---------------------------------------------------------------- odometry
def test_odometry_matches_true_motion_and_reports_uncertainty():
    t = make_train(4, components=False, accel=-0.006)
    _, tracks, odo, _, _ = analyse(t.detections(), make_config(), t.frames)
    a, b = tracks[0].first_frame, tracks[-1].last_frame
    true = t.travel(b) - t.travel(a)
    got = odo.at(b)[0] - odo.at(a)[0]
    assert abs(got - true) < max(3 * odo.sigma(a, b), 0.02 * true)
    assert odo.sigma(a, b) > odo.sigma(a, a + 5) > 0


def test_long_gap_without_wheels_splits_segments():
    cfg = make_config(odometry={"max_interp_s": 1.0})
    t = Train(bogie_parts(0, 0, False) + bogie_parts(9000, 1, False))
    _, _, odo, bogies, _ = analyse(t.detections(), cfg, t.frames)
    assert odo.summary()["segments"] >= 2
    assert bogies[0].segment != bogies[-1].segment
    assert odo.sigma(bogies[0].first_frame, bogies[-1].last_frame) == float("inf")


def test_no_wheels_gives_no_motion_and_no_bogies():
    t = Train([p for p in bogie_parts(0, 0) if p.cls != "wheel"])
    _, tracks, odo, bogies, _ = analyse(t.detections(), make_config(), t.frames)
    assert not tracks and not bogies and odo.direction == 0
    assert odo.summary()["frames_unavailable_pct"] == 100


# ---------------------------------------------------------------- wheel-only rule
def test_bogies_do_not_depend_on_any_other_component():
    t = make_train(5)
    cfg = make_config()
    dets = t.detections()
    rng = np.random.default_rng(7)

    def moved(d):
        dx = float(rng.uniform(-90, 90))
        return Detection(d.frame, d.ts, d.class_id, d.class_name, d.conf, (d.bbox[0] + dx, d.bbox[1], d.bbox[2] + dx, d.bbox[3]))

    variants = [
        dets,
        {f: [d for d in ds if d.class_name == "wheel"] for f, ds in dets.items()},
        {f: [d if d.class_name == "wheel" else moved(d) for d in ds] for f, ds in dets.items()},
    ]
    results = [[b.to_dict() for b in analyse(v, cfg, t.frames)[3]] for v in variants]
    assert results[0] == results[1] == results[2]
    assert len(results[0]) == 5


def test_wheel_only_stages_refuse_other_tracks():
    cfg = make_config()
    t = make_train(1)
    dets = t.detections()
    scene = make_scene(dets, cfg)
    comp = [ComponentTrack("C", dets[60][:1] or [Detection(0, 0, 1, "axel_box", 0.9, (1, 1, 9, 9))])]
    with pytest.raises(TypeError):
        build_odometry(comp, cfg.odometry, scene, 0, 10)
    odo = build_odometry([], cfg.odometry, scene, 0, 10)
    with pytest.raises(TypeError):
        reconstruct(comp, cfg.bogie, scene, odo, "wheel", 3)


# ---------------------------------------------------------------- bogie decisions
def test_missing_wheel_gives_incomplete_bogie_not_an_invented_one():
    t = make_train(5, components=False)
    t.parts = [p for p in t.parts if not (p.bogie == 2 and p.s > bogie_starts(5)[2] + 1)]
    _, _, _, bogies, _ = analyse(t.detections(), make_config(), t.frames)
    assert [b.status for b in bogies] == ["CONFIRMED", "CONFIRMED", "INCOMPLETE", "CONFIRMED", "CONFIRMED"]
    assert len(bogies[2].wheel_ids) == 1


def test_sparse_wheels_are_not_confirmed():
    t = make_train(6, components=False)
    t.parts = [p for i, p in enumerate(t.parts) if i % 2 == 0]  # only the leading wheel of each bogie
    _, _, _, bogies, _ = analyse(t.detections(), make_config(), t.frames)
    assert len(bogies) == 6 and count(bogies, "CONFIRMED") == 0


def test_single_pair_without_reference_stays_uncertain_until_configured():
    t = make_train(1, components=False)
    assert [b.status for b in analyse(t.detections(), make_config(), t.frames)[3]] == ["UNCERTAIN"]
    cfg = make_config(bogie={"expected_spacing": AXLE / WHEEL_W})
    assert [b.status for b in analyse(t.detections(), cfg, t.frames)[3]] == ["CONFIRMED"]


def test_three_equally_spaced_axles_are_ambiguous():
    t = Train([Part("wheel", s, 0) for s in (0, AXLE, 2 * AXLE)])
    cfg = make_config(bogie={"expected_spacing": AXLE / WHEEL_W})
    _, _, _, bogies, _ = analyse(t.detections(), cfg, t.frames)
    assert count(bogies, "CONFIRMED") == 0


def test_impossible_spacing_is_not_a_bogie():
    t = Train([Part("wheel", s, 0) for s in (0, 1.2 * WHEEL_W)])
    cfg = make_config(bogie={"expected_spacing": AXLE / WHEEL_W})
    _, _, _, bogies, _ = analyse(t.detections(), cfg, t.frames)
    assert {b.status for b in bogies} == {"UNCERTAIN"} and len(bogies) == 2


def test_pair_optimiser():
    assert best_pairs(4, {0: 1.0, 1: 1.5, 2: 1.0}) == (2.0, [0, 2])
    assert best_pairs(3, {0: 1.0, 1: 1.5}) == (1.5, [1])
    assert best_pairs(3, {0: 1.0, 1: 1.5}, banned=1) == (1.0, [0])
    assert best_pairs(0, {}) == (0.0, [])


# ---------------------------------------------------------------- wagons
def test_wagons_need_a_clear_pattern():
    cfg = make_config()
    t = make_train(8, components=False)
    bogies = analyse(t.detections(), cfg, t.frames)[3]
    ids = [b.bogie_id for b in bogies]
    wagons = estimate_wagons(bogies, cfg.wagon)
    assert [w["bogie_ids"] for w in wagons] == [ids[0:2], ids[2:4], ids[4:6], ids[6:8]]
    t = make_train(3, components=False)
    bogies = analyse(t.detections(), cfg, t.frames)[3]
    assert estimate_wagons(bogies, cfg.wagon) == [] and {b.wagon_status for b in bogies} == {"UNKNOWN"}


# ---------------------------------------------------------------- components
def full(t, cfg=None, dets=None):
    cfg = cfg or make_config()
    dets = dets or t.detections()
    scene, wheels, odo, bogies, _ = analyse(dets, cfg, t.frames)
    cd = {f: [d for d in ds if d.class_name != "wheel"] for f, ds in dets.items()}
    comps = track_components(cd, cfg.component_tracking, scene, odo)
    return cfg, scene, odo, bogies, comps, cd


def test_each_component_is_counted_once_and_assigned_to_its_bogie():
    t = make_train(4)
    cfg, scene, odo, bogies, comps, _ = full(t)
    good = confirmed(comps)
    assert len(good) == 4 * 8
    links = associate(comps, bogies, cfg, scene, odo)
    assert {a.status for a in links} == {"ASSIGNED"}
    cls = {c.track_id: c.class_name for c in good}
    for b in bogies:
        names = [cls[a.track_id] for a in links if a.bogie_id == b.bogie_id]
        assert (names.count("small_spring"), names.count("big_spring"), names.count("axel_box")) == (4, 2, 2)


def test_component_tracking_works_without_any_wheel():
    t = Train([p for p in bogie_parts(0, 0) if p.cls != "wheel"])
    cfg, scene, odo, bogies, comps, _ = full(t)
    assert len(confirmed(comps)) == 8
    links = associate(comps, bogies, cfg, scene, odo)
    assert {a.status for a in links} == {"UNASSIGNED"} and all(a.bogie_id is None for a in links)


def test_component_between_bogies_is_unassigned_and_odd_position_is_uncertain():
    t = make_train(4)
    s = bogie_starts(4)
    t.parts += [Part("big_spring", s[1] - 1200, 9, cy=240), Part("big_spring", s[2] + 1.05 * AXLE, 9, cy=240)]
    cfg, scene, odo, bogies, comps, _ = full(t)
    links = {a.track_id: a for a in associate(comps, bogies, cfg, scene, odo)}
    odd = [links[c.track_id].status for c in confirmed(comps) if abs(np.median([o.cy for o in c.observations]) - 240) < 5]
    assert sorted(odd) == ["UNASSIGNED", "UNCERTAIN"]


def test_component_of_unconfirmed_bogie_is_never_assigned():
    t = make_train(5)
    cut = bogie_starts(5)[2] + 1
    t.parts = [p for p in t.parts if not (p.bogie == 2 and p.cls == "wheel" and p.s > cut)]
    cfg, scene, odo, bogies, comps, _ = full(t)
    links = associate(comps, bogies, cfg, scene, odo)
    assert bogies[2].status == "INCOMPLETE"
    assert all(a.bogie_id != bogies[2].bogie_id for a in links)
    assert len([a for a in links if a.status == "ASSIGNED"]) == 4 * 8


def test_spring_label_flips_stay_one_object():
    t = make_train(3)
    dets = t.detections()
    for ds in dets.values():
        for d in ds:
            if d.class_name == "small_spring" and d.frame % 5 == 0:
                d.class_name, d.class_id, d.conf = "occulated_spring", 4, 0.5
    comps = confirmed(full(t, dets=dets)[4])
    assert len(comps) == 3 * 8
    flipped = [c for c in comps if "class_label_varied" in c.flags]
    assert flipped and {c.class_name for c in flipped} == {"small_spring"}


def test_two_springs_seen_together_are_never_merged():
    t = make_train(2)
    comps = confirmed(full(t)[4])
    for c in comps:
        frames = [o.frame for o in c.observations]
        assert len(frames) == len(set(frames))


def test_stride_risk_flags_fast_motion():
    t = make_train(2)
    _, scene, _, _, comps, cd = full(t)
    assert not stride_risk(cd, comps, scene, 1)["risky"]
    assert stride_risk(cd, comps, scene, 4)["risky"]


def test_track_lifecycle_rejects_single_frame_noise():
    cfg = make_config()
    dets = {f: [] for f in range(60)}
    dets[10] = [Detection(10, 0, 5, "wheel", 0.9, (10, 10, 200, 110))]
    scene = make_scene(dets, cfg)
    tracks = track_objects(dets, cfg.wheel_tracking, scene, lambda: Track("x"))
    assert [t.state for t in tracks] == ["REJECTED"]
    assert CY["wheel"] and W  # constants used by the generator
