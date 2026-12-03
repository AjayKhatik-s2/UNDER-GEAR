"""Class check with real predictions: one contact sheet per RAW model class ID.

    python scripts/verify_classes.py --config config/gcp_gpu.yaml --video VIDEO --out /mnt/undergear/class_check

Look at each sheet. If a sheet does not show the part named in its title, correct `detector.classes`
in the config. Run once more with --antialias and compare the printed counts and scores.
"""
import argparse
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from _common import ROOT, config, sample_frames


def sheet(items, title, tag, cell=260, cols=5):
    rows = -(-len(items) // cols)
    img = np.full((rows * (cell + 26) + 44, cols * cell, 3), 255, np.uint8)
    cv2.putText(img, title, (8, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2, cv2.LINE_AA)
    for k, (conf, frame, crop) in enumerate(items):
        y, x = 44 + (k // cols) * (cell + 26), (k % cols) * cell
        s = min((cell - 8) / crop.shape[0], (cell - 8) / crop.shape[1])
        c = cv2.resize(crop, (max(1, int(crop.shape[1] * s)), max(1, int(crop.shape[0] * s))))
        img[y : y + c.shape[0], x : x + c.shape[1]] = c
        cv2.putText(img, f"{tag} {conf:.2f} f{frame}", (x, y + cell + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    return img


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(ROOT / "config" / "gcp_gpu.yaml"))
    ap.add_argument("--video", required=True)
    ap.add_argument("--checkpoint")
    ap.add_argument("--out", required=True)
    ap.add_argument("--frames", type=int, default=300)
    ap.add_argument("--antialias", action="store_true")
    a = ap.parse_args()
    from undergear_pipeline_2.detection.rfdetr_detector import RFDETRDetector

    cfg = config(a)
    cfg.detector.antialias = a.antialias or cfg.detector.antialias
    det = RFDETRDetector(cfg.detector, cfg.checkpoint)
    found = defaultdict(list)
    n = 0
    for idx, img in sample_frames(a.video, a.frames):
        n += 1
        for d in det.predict([(idx, img)])[0]:
            x1, y1, x2, y2 = (int(v) for v in d.bbox)
            found[d.class_id].append((d.conf, idx, img[y1:y2, x1:x2].copy()))
            if len(found[d.class_id]) > 4000:  # memory bound; keep the strongest
                found[d.class_id] = sorted(found[d.class_id], key=lambda t: -t[0])[:2000]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    print(f"\n{n} frames, antialias={cfg.detector.antialias}, model has {det.info.num_logits} output slots")
    for cid in range(max([det.info.num_logits - 1, *found]) + 1):
        items = sorted(found.get(cid, []), key=lambda t: -t[0])
        c = cfg.detector.classes.get(cid)
        name = c.name if c else "NOT IN CONFIG"
        above = [t for t in items if t[0] >= (c.threshold if c else 0.5)]
        frames = len({t[1] for t in above})
        print(f"raw ID {cid} -> {name:18s} detections >= threshold: {len(above):5d} in {frames:4d} frames, "
              f"median score {np.median([t[0] for t in above]) if above else 0:.2f}")
        if items:
            pick = [items[i] for i in np.unique(np.linspace(0, len(items) - 1, 20).astype(int))]
            cv2.imwrite(str(out / f"raw_id_{cid}_{name.replace(' ', '_')}.jpg"), sheet(pick, f"raw ID {cid} = {name} ?", f"ID{cid} {name}"))
            folder = out / "crops" / f"raw_id_{cid}_{name.replace(' ', '_')}"
            folder.mkdir(parents=True, exist_ok=True)
            for conf, frame, crop in pick:
                cv2.imwrite(str(folder / f"id{cid}_{name.replace(' ', '_')}_frame{frame}_conf{conf:.2f}.jpg"), crop)
    print(f"\nContact sheets: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
