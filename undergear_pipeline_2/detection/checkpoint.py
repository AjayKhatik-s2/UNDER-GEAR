"""Checkpoint inspection and architecture matching. Reads tensors only; builds no model."""
from __future__ import annotations

import argparse
import re
from dataclasses import asdict, dataclass
from pathlib import Path


class CheckpointError(ValueError):
    pass


@dataclass
class CheckpointInfo:
    patch_size: int
    position_grid: int
    embed_dim: int
    hidden_dim: int
    dec_layers: int
    num_logits: int  # includes the extra slot
    query_rows: int
    group_detr: int | None
    class_names: list[str] | None
    segmentation: bool

    @property
    def num_classes(self) -> int:
        return self.num_logits - 1

    @property
    def native_resolution(self) -> int:
        return self.patch_size * self.position_grid

    def to_dict(self) -> dict:
        return asdict(self)


def load_raw(path: Path) -> dict:
    """Load with weights_only=True; arbitrary pickled code is never executed."""
    import torch

    if not Path(path).is_file():
        raise CheckpointError(f"checkpoint not found: {path}")
    try:
        with torch.serialization.safe_globals([argparse.Namespace]):
            ckpt = torch.load(str(path), map_location="cpu", weights_only=True)
    except Exception as e:
        raise CheckpointError(f"cannot safely read checkpoint {path}: {e}") from e
    if not isinstance(ckpt, dict):
        raise CheckpointError("not an RF-DETR checkpoint: top level is not a dict")
    return ckpt


def state_dict_of(ckpt: dict) -> dict:
    if isinstance(ckpt.get("model"), dict):
        return ckpt["model"]
    if isinstance(ckpt.get("state_dict"), dict):  # Lightning layout
        out = {}
        for k, v in ckpt["state_dict"].items():
            if k.startswith("model."):
                out[k[6:].removeprefix("_orig_mod.")] = v
        if out:
            return out
    raise CheckpointError("not an RF-DETR checkpoint: no 'model' weights found (Ultralytics files are not supported)")


def inspect(ckpt: dict) -> CheckpointInfo:
    sd = state_dict_of(ckpt)

    def find(suffix: str):
        hits = [k for k in sd if k.endswith(suffix)]
        if len(hits) != 1:
            raise CheckpointError(f"not a recognised RF-DETR checkpoint: {len(hits)} tensors end with '{suffix}'")
        return sd[hits[0]]

    patch = find("embeddings.patch_embeddings.projection.weight")
    pos = find("embeddings.position_embeddings")
    if "class_embed.bias" not in sd:
        raise CheckpointError("not a recognised RF-DETR checkpoint: class_embed.bias missing")
    grid = round((pos.shape[1] - 1) ** 0.5)
    if grid * grid != pos.shape[1] - 1:
        raise CheckpointError(f"position embedding of length {pos.shape[1]} is not a square grid")
    layers = {int(m[1]) for k in sd if (m := re.match(r"transformer\.decoder\.layers\.(\d+)\.", k))}
    if not layers:
        raise CheckpointError("no transformer decoder layers found")
    args = ckpt.get("args") or {}
    args = args if isinstance(args, dict) else vars(args)
    names = args.get("class_names")
    return CheckpointInfo(
        patch_size=int(patch.shape[-1]),
        position_grid=grid,
        embed_dim=int(patch.shape[0]),
        hidden_dim=int(sd["class_embed.weight"].shape[1]),
        dec_layers=len(layers),
        num_logits=int(sd["class_embed.bias"].shape[0]),
        query_rows=int(sd["query_feat.weight"].shape[0]) if "query_feat.weight" in sd else 0,
        group_detr=args.get("group_detr"),
        class_names=list(names) if names else None,
        segmentation=any(k.startswith("segmentation_head") for k in sd),
    )


ENCODER_DIM = {"small": 384, "base": 768, "large": 1024}


def variant_specs(rfdetr_module) -> dict[str, dict]:
    """Architecture fields of every detection variant in the installed package."""
    specs = {}
    for name in ("RFDETRNano", "RFDETRSmall", "RFDETRMedium", "RFDETRBase", "RFDETRLarge"):
        cls = getattr(rfdetr_module, name, None)
        cfg = getattr(cls, "_model_config_class", None)
        if cfg is None:
            continue
        f = {k: v.default for k, v in cfg.model_fields.items()}
        specs[name] = {
            "patch_size": f["patch_size"],
            "position_grid": f["positional_encoding_size"],
            "hidden_dim": f["hidden_dim"],
            "dec_layers": f["dec_layers"],
            "embed_dim": ENCODER_DIM.get(str(f["encoder"]).rsplit("_", 1)[-1]),
            "num_windows": f["num_windows"],
        }
    if not specs:
        raise CheckpointError("the installed rfdetr package exposes no known detection variants")
    return specs


def match_variant(info: CheckpointInfo, specs: dict[str, dict], requested: str = "auto") -> str:
    if info.segmentation:
        raise CheckpointError("this is a segmentation checkpoint; a detection checkpoint is required")

    def diffs(spec: dict) -> dict:
        keys = ("patch_size", "position_grid", "hidden_dim", "dec_layers", "embed_dim")
        return {k: (getattr(info, k), spec[k]) for k in keys if spec[k] is not None and getattr(info, k) != spec[k]}

    table = {n: diffs(s) for n, s in specs.items()}
    if requested != "auto":
        if requested not in table:
            raise CheckpointError(f"variant {requested} is not available; installed: {sorted(table)}")
        if table[requested]:
            raise CheckpointError(f"checkpoint does not fit {requested} (checkpoint, variant): {table[requested]}")
        return requested
    fits = [n for n, d in table.items() if not d]
    if len(fits) != 1:
        raise CheckpointError(f"cannot identify the variant; matches={fits}; differences (checkpoint, variant)={table}")
    return fits[0]


def check_resolution(res: int, spec: dict) -> None:
    block = spec["patch_size"] * spec["num_windows"]
    if res <= 0 or res % block:
        raise CheckpointError(f"resolution {res} must be a positive multiple of {block} for this variant")


KP_MASK = "_kp_active_mask"


def schema_buffers(net, original: dict) -> dict:
    """Keypoint masks that the model rebuilt itself because the checkpoint predates them.

    rfdetr >= 1.12 registers `_kp_active_mask`, a persistent bool buffer computed only from `num_keypoints_per_class`.
    Detection checkpoints written before that have no such key. A mask is returned here only if all of these hold:
    the checkpoint lacks it, the model is detection-only (empty keypoint schema, so the mask is an empty tensor that
    holds nothing), and rfdetr's own constructor recreates exactly the model's buffer. Everything else stays a failure.
    """
    out = {}
    for name, module in getattr(net, "named_modules", lambda: [])():
        key = f"{name}.{KP_MASK}" if name else KP_MASK
        make = getattr(type(module), "_create_kp_active_mask", None)
        held = getattr(module, "_buffers", {}).get(KP_MASK)
        schema = list(getattr(module, "num_keypoints_per_class", None) or [])
        if key in original or make is None or held is None or schema:
            continue
        expected = make(schema)
        if expected.numel() == 0 and same_tensor(held, expected):
            out[key] = expected
    return out


def same_tensor(a, b) -> bool:
    import torch

    return a.dtype == b.dtype and a.shape == b.shape and torch.equal(a.detach().cpu(), b.detach().cpu())


def verify_loaded(loaded: dict, original: dict, rebuilt: dict | None = None) -> list[str]:
    """rfdetr loads with strict=False, so prove that every weight really arrived.

    `rebuilt` (from `schema_buffers`) lists the only keys the checkpoint may lack. Returns those that were used.
    """
    import torch

    rebuilt = {k: v for k, v in (rebuilt or {}).items() if k in loaded and same_tensor(loaded[k], v)}
    missing = sorted(set(loaded) - set(original) - set(rebuilt))
    unexpected = sorted(set(original) - set(loaded))
    differing = [
        k for k in set(loaded) & set(original)
        if loaded[k].shape != original[k].shape
        or not torch.equal(loaded[k].detach().cpu().float(), original[k].detach().cpu().float())
    ]
    if missing or unexpected or differing:
        raise CheckpointError(
            "the model does not hold exactly the checkpoint's weights: "
            f"missing={missing[:5]} ({len(missing)}), unexpected={unexpected[:5]} ({len(unexpected)}), "
            f"differing={sorted(differing)[:5]} ({len(differing)})"
        )
    return sorted(rebuilt)
