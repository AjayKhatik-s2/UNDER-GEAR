"""Checkpoint logic, mocked RF-DETR and GPU behaviour, thresholds, NMS, configuration."""
import sys
import types

import numpy as np
import pytest
import torch

from undergear_pipeline_2.config.schema import DetectorCfg, load_config
from undergear_pipeline_2.detection import checkpoint as ck
from undergear_pipeline_2.detection.rfdetr_detector import RFDETRDetector, choose_device
from undergear_pipeline_2.detection.stage import to_detections

from .synthetic import make_config

SPECS = {
    "RFDETRNano": dict(patch_size=16, position_grid=24, hidden_dim=256, dec_layers=2, embed_dim=384, num_windows=2),
    "RFDETRSmall": dict(patch_size=16, position_grid=32, hidden_dim=256, dec_layers=3, embed_dim=384, num_windows=2),
    "RFDETRMedium": dict(patch_size=16, position_grid=36, hidden_dim=256, dec_layers=4, embed_dim=384, num_windows=2),
    "RFDETRBase": dict(patch_size=14, position_grid=37, hidden_dim=256, dec_layers=3, embed_dim=384, num_windows=4),
}


def fake_state(grid=32, patch=16, layers=3, logits=6):
    sd = {
        "backbone.0.encoder.encoder.embeddings.patch_embeddings.projection.weight": torch.rand(384, 3, patch, patch),
        "backbone.0.encoder.encoder.embeddings.position_embeddings": torch.rand(1, grid * grid + 1, 384),
        "class_embed.weight": torch.rand(logits, 256), "class_embed.bias": torch.rand(logits),
        "query_feat.weight": torch.rand(3900, 256),
    }
    sd.update({f"transformer.decoder.layers.{i}.norm1.weight": torch.rand(256) for i in range(layers)})
    return sd


def save(tmp_path, sd, **extra):
    p = tmp_path / "w.pt"
    torch.save({"model": sd, "args": {"group_detr": 13, "class_names": None}, **extra}, p)
    return p


# ---------------------------------------------------------------- checkpoint
def test_inspect_and_identify_variant(tmp_path):
    info = ck.inspect(ck.load_raw(save(tmp_path, fake_state())))
    assert (info.num_classes, info.native_resolution, info.dec_layers, info.class_names) == (5, 512, 3, None)
    assert ck.match_variant(info, SPECS) == "RFDETRSmall"
    assert ck.match_variant(info, SPECS, "RFDETRSmall") == "RFDETRSmall"
    with pytest.raises(ck.CheckpointError, match="does not fit RFDETRBase"):
        ck.match_variant(info, SPECS, "RFDETRBase")
    with pytest.raises(ck.CheckpointError, match="not available"):
        ck.match_variant(info, SPECS, "RFDETRHuge")


def test_unknown_architecture_is_refused_not_guessed():
    info = ck.inspect({"model": fake_state(grid=30)})
    with pytest.raises(ck.CheckpointError, match="cannot identify"):
        ck.match_variant(info, SPECS)


def test_foreign_unsafe_and_missing_files_are_refused(tmp_path):
    with pytest.raises(ck.CheckpointError, match="not an RF-DETR"):
        ck.inspect({"model": object()})
    with pytest.raises(ck.CheckpointError, match="not found"):
        ck.load_raw(tmp_path / "none.pt")
    p = tmp_path / "evil.pt"
    torch.save({"model": types.SimpleNamespace(a=1)}, p)  # needs arbitrary unpickling
    with pytest.raises(ck.CheckpointError, match="safely"):
        ck.load_raw(p)


def test_resolution_rule():
    ck.check_resolution(640, SPECS["RFDETRSmall"])
    with pytest.raises(ck.CheckpointError, match="multiple of 32"):
        ck.check_resolution(600, SPECS["RFDETRSmall"])


def test_verify_loaded_catches_silent_skips():
    sd = fake_state()
    ck.verify_loaded({k: v.clone() for k, v in sd.items()}, sd)
    for change in ("missing", "unexpected", "differing"):
        other = {k: v.clone() for k, v in sd.items()}
        if change == "missing":
            other["new.weight"] = torch.zeros(1)
        elif change == "unexpected":
            del other["class_embed.bias"]
        else:
            other["class_embed.bias"] += 1
        with pytest.raises(ck.CheckpointError, match=change):
            ck.verify_loaded(other, sd)


def kp_mask(schema):
    """Copy of rfdetr 1.12.1 LWDETR._create_kp_active_mask."""
    if not schema:
        return torch.zeros(0, 0, dtype=torch.bool)
    m = torch.zeros(len(schema), max(schema), dtype=torch.bool)
    for i, n in enumerate(schema):
        m[i, :n] = True
    return m


class FakeNet(torch.nn.Module):
    """Like rfdetr 1.12.1 LWDETR: holds the file's tensors plus a mask buffer the constructor derives from the schema."""

    _create_kp_active_mask = staticmethod(kp_mask)

    def __init__(self, sd=None, schema=(), head=True):
        super().__init__()
        self.sd = dict(sd or {})
        self.num_keypoints_per_class = list(schema)
        self.head = torch.nn.Linear(2, 2) if head else None
        self.register_buffer("_kp_active_mask", kp_mask(self.num_keypoints_per_class))

    def state_dict(self, *a, **kw):
        return {**self.sd, **super().state_dict(*a, **kw)}


def legacy(net):
    """The model's weights as a checkpoint written before rfdetr had keypoint masks."""
    return {k: v.clone() for k, v in net.state_dict().items() if not k.endswith("_kp_active_mask")}


@pytest.mark.parametrize("wrap", [False, True])
def test_checkpoint_predating_the_keypoint_mask_still_loads_exactly(wrap):
    net = FakeNet()
    model = torch.nn.Sequential(net) if wrap else net
    key = "0._kp_active_mask" if wrap else "_kp_active_mask"
    original = legacy(model)
    assert key in model.state_dict() and key not in original
    rebuilt = ck.schema_buffers(model, original)
    assert list(rebuilt) == [key] and rebuilt[key].shape == (0, 0) and rebuilt[key].dtype == torch.bool
    assert ck.verify_loaded(model.state_dict(), original, rebuilt) == [key]
    with pytest.raises(ck.CheckpointError, match="missing"):  # nothing is exempt without the proof
        ck.verify_loaded(model.state_dict(), original)
    torch.nn.Module.load_state_dict(model, {**original, **rebuilt}, strict=True)  # what validate_gcp.py does
    with pytest.raises(RuntimeError, match="_kp_active_mask"):  # the reported GCP error, reproduced
        torch.nn.Module.load_state_dict(model, original, strict=True)


def test_a_missing_trainable_weight_still_fails_next_to_the_mask():
    net = FakeNet()
    original = legacy(net)
    del original["head.weight"]
    with pytest.raises(ck.CheckpointError, match=r"missing=\['head.weight'\] \(1\)"):
        ck.verify_loaded(net.state_dict(), original, ck.schema_buffers(net, original))
    with pytest.raises(RuntimeError, match="head.weight"):
        torch.nn.Module.load_state_dict(net, {**original, **ck.schema_buffers(net, original)}, strict=True)


def test_only_a_provably_empty_rebuilt_mask_is_accepted():
    # a keypoint model: its mask carries the schema, so a checkpoint without it is not accepted
    net = FakeNet(schema=[3, 1])
    original = legacy(net)
    assert ck.schema_buffers(net, original) == {}
    with pytest.raises(ck.CheckpointError, match="_kp_active_mask"):
        ck.verify_loaded(net.state_dict(), original, ck.schema_buffers(net, original))
    # a mask that differs from what the schema produces
    net = FakeNet()
    net._kp_active_mask = torch.zeros(1, 1, dtype=torch.bool)
    assert ck.schema_buffers(net, legacy(net)) == {}
    # a caller-supplied value that the model does not actually hold
    net = FakeNet()
    with pytest.raises(ck.CheckpointError, match="missing"):
        ck.verify_loaded(net.state_dict(), legacy(net), {"_kp_active_mask": torch.zeros(0, 0)})  # float, not bool
    # a trainable parameter that merely has the same name is not a schema buffer
    net = FakeNet()
    net.extra = torch.nn.Module()
    net.extra._kp_active_mask = torch.nn.Parameter(torch.zeros(0, 0))
    original = legacy(net)
    assert "extra._kp_active_mask" not in ck.schema_buffers(net, original)
    with pytest.raises(ck.CheckpointError, match="extra._kp_active_mask"):
        ck.verify_loaded(net.state_dict(), original, ck.schema_buffers(net, original))
    # a mask the checkpoint does contain is compared like any other tensor
    net = FakeNet()
    original = {**legacy(net), "_kp_active_mask": torch.ones(0, 0, dtype=torch.bool)}
    assert ck.schema_buffers(net, original) == {}
    ck.verify_loaded(net.state_dict(), original)


def test_adapter_refuses_a_keypoint_model_without_its_mask(adapter, monkeypatch):
    monkeypatch.setattr(FakeRFDETR, "kp_schema", [2])
    with pytest.raises(ck.CheckpointError, match="_kp_active_mask"):
        adapter()


# ---------------------------------------------------------------- device choice and adapter, all mocked
def fake_torch(gpus):
    return types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=lambda: gpus > 0, device_count=lambda: gpus))


def test_device_choice():
    assert choose_device("cuda", False, fake_torch(1)) == "cuda:0"
    assert choose_device("cuda:1", False, fake_torch(2)) == "cuda:1"
    assert choose_device("cpu", False, fake_torch(1)) == "cpu"
    assert choose_device("auto", False, fake_torch(0)) == "cpu"
    assert choose_device("cuda", True, fake_torch(0)) == "cpu"
    with pytest.raises(RuntimeError, match="fallback is off"):
        choose_device("cuda", False, fake_torch(0))
    with pytest.raises(RuntimeError, match="only 1"):
        choose_device("cuda:3", False, fake_torch(1))
    with pytest.raises(ValueError):
        choose_device("gpu", False, fake_torch(1))


class FakeRFDETR:
    """Stands in for rfdetr.RFDETRSmall; records calls and can simulate GPU memory limits."""

    max_batch = 99
    corrupt = False
    calls: list = []
    _model_config_class = types.SimpleNamespace(model_fields={k: types.SimpleNamespace(default=v) for k, v in dict(
        patch_size=16, positional_encoding_size=32, hidden_dim=256, dec_layers=3, encoder="dinov2_windowed_small",
        num_windows=2).items()})

    kp_schema: list = []

    def __init__(self, pretrain_weights, num_classes, device):
        sd = torch.load(pretrain_weights, weights_only=True)["model"]
        if self.corrupt:
            sd["class_embed.bias"] = sd["class_embed.bias"] + 1
        self.kw = (num_classes, device)
        self.model = types.SimpleNamespace(model=FakeNet(sd, self.kp_schema, head=False))

    def predict(self, images, **kw):
        type(self).calls.append((len(images), kw))
        if len(images) > self.max_batch:
            raise RuntimeError("CUDA out of memory. Tried to allocate ...")
        return [types.SimpleNamespace(
            xyxy=np.array([[-5.0, 10, 60, 50], [3, 3, 3.5, 9]]), confidence=np.array([0.9, 0.8]),
            class_id=np.array([int(im[0, 0, 0]), 1])) for im in images]


@pytest.fixture
def adapter(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "rfdetr", types.SimpleNamespace(RFDETRSmall=FakeRFDETR))
    monkeypatch.setattr(FakeRFDETR, "calls", [])
    path = save(tmp_path, fake_state())

    def make(**kw):
        base = make_config().detector.model_dump()
        return RFDETRDetector(DetectorCfg(**{**base, "device": "cpu", "batch_size": 8, **kw}), str(path))

    return make


def frames(n):
    out = []
    for i in range(n):
        im = np.zeros((60, 100, 3), np.uint8)
        im[..., 2] = i  # red in BGR: must arrive as channel 0 in RGB
        out.append((i, im))
    return out


def test_adapter_parses_clips_and_converts_colour(adapter):
    det = adapter()
    assert det.variant == "RFDETRSmall" and det.predictor.kw == (5, "cpu")
    res = det.predict(frames(5))
    assert [r[0].class_id for r in res] == [0, 1, 2, 3, 4]  # order kept, RGB input
    assert all(len(r) == 1 and r[0].bbox == (0.0, 10.0, 60.0, 50.0) for r in res)  # clipped; sliver dropped
    assert FakeRFDETR.calls[0][1]["threshold"] == 0.2 and "shape" not in FakeRFDETR.calls[0][1]


def test_adapter_halves_batch_on_out_of_memory(adapter, monkeypatch):
    monkeypatch.setattr(FakeRFDETR, "max_batch", 3)
    det = adapter()
    res = det.predict(frames(8))
    assert [r[0].class_id for r in res] == list(range(8))
    assert det.batch_size == 2
    monkeypatch.setattr(FakeRFDETR, "max_batch", 0)
    with pytest.raises(RuntimeError, match="out of memory"):
        det.predict(frames(2))


def test_adapter_custom_resolution_and_bad_weights(adapter, monkeypatch):
    det = adapter(resolution=640)
    det.predict(frames(1))
    assert FakeRFDETR.calls[-1][1]["shape"] == (640, 640)
    with pytest.raises(ck.CheckpointError):
        adapter(resolution=500)
    monkeypatch.setattr(FakeRFDETR, "corrupt", True)
    with pytest.raises(ck.CheckpointError, match="exactly"):
        adapter()


# ---------------------------------------------------------------- thresholds, NMS, config
def row(*dets):
    return {"frame": 0, "ts": 0.0, "status": "PROCESSED", "dets": [[*d, None] for d in dets]}


def test_class_thresholds_nms_and_unknown_classes():
    cfg = make_config()
    out, stats = to_detections(cfg, [row(
        (5, 0.40, 0, 0, 100, 100),  # wheel above its own threshold
        (1, 0.40, 200, 0, 260, 60),  # axel_box below its threshold
        (5, 0.90, 4, 2, 102, 101),  # duplicate wheel, better
        (1, 0.90, 0, 0, 100, 100),  # another class may overlap a wheel
        (3, 0.80, 300, 0, 340, 80), (4, 0.60, 301, 0, 341, 80),  # same spring under two labels
        (9, 0.95, 400, 0, 440, 40))])
    assert sorted((d.class_name, d.conf) for d in out[0]) == [
        ("axel_box", 0.9), ("class_9", 0.95), ("small_spring", 0.8), ("wheel", 0.9)]
    assert stats["duplicates"] == {"wheel": 1, "occulated_spring": 1}
    assert stats["below_threshold"] == {"axel_box": 1} and stats["unmapped_class_ids"] == [9]


@pytest.mark.parametrize("bad", [
    {"typo_key": 1}, {"detector": {"wheel_class": "tyre"}}, {"detector": {"score_floor": 0.9}},
    {"bogie": {"min_spacing": 5}}, {"train_id": "../x"}, {"swap_groups": [["wheel", "axel_box"]]},
    {"snapshot": {"weights": {"confidence": 1, "nonsense": 2}}}, {"output_dir": "${SURELY_NOT_SET_XYZ}/o"},
    {"bogie": {"axle_evidence": "both"}},
])
def test_bad_configuration_is_rejected(bad):
    with pytest.raises(ValueError):
        make_config(**bad)


def test_gcp_config_uses_the_data_root(monkeypatch):
    from pathlib import Path

    monkeypatch.setenv("UNDERGEAR_DATA_ROOT", "/mnt/data")
    cfg = load_config(Path(__file__).parent.parent / "config" / "gcp_gpu.yaml")
    assert cfg.output_dir == "/mnt/data/output" and cfg.detector.device == "cuda"
    assert not cfg.detector.allow_cpu_fallback and len(cfg.detector.classes) == 5
