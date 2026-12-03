"""Annotated video. Runs after the analysis, so every identity is final."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from ..config.schema import Config
from ..input.video import VideoInfo, prefetch, read_frames
from ..storage.store import Interrupted
from ..tracking.odometry import Odometry
from ..utils.logs import log
from ..utils.types import ASSIGNED, CONFIRMED, Association, Bogie, Detection, Track
from .ffmpeg import VideoWriter, choose_encoder, find_ffmpeg

FONT = cv2.FONT_HERSHEY_SIMPLEX


def label(img, text: str, x: float, y: float, color, scale: float, placed: list | None = None) -> None:
    """Text on a filled box, kept inside the frame. With `placed`, it moves up (then down) to a free spot."""
    th = max(1, round(scale * 2))
    (w, h), base = cv2.getTextSize(text, FONT, scale, th)
    if w + 6 > img.shape[1]:  # shrink rather than run out of the frame
        scale *= (img.shape[1] - 8) / (w + 6)
        (w, h), base = cv2.getTextSize(text, FONT, scale, th)
    x = int(min(max(0, x), max(0, img.shape[1] - w - 6)))
    y = int(min(max(h + 6, y), img.shape[0] - base - 2))
    if placed is not None:
        row = h + 6 + base + 1

        def free(yy: int) -> bool:
            return all(x >= q[2] or x + w + 6 <= q[0] or yy - h - 6 >= q[3] or yy + base <= q[1] for q in placed)

        options = [y - k * row for k in range(8)] + [y + k * row for k in range(1, 8)]
        y = next((o for o in options if h + 6 <= o <= img.shape[0] - base and free(o)), y)
        placed.append((x, y - h - 6, x + w + 6, y + base))
    cv2.rectangle(img, (x, y - h - 6), (x + w + 6, y + base), color, -1)
    dark = sum(color) > 330
    cv2.putText(img, text, (x + 3, y - 3), FONT, scale, (0, 0, 0) if dark else (255, 255, 255), th, cv2.LINE_AA)


def boxes_by_frame(tracks: list[Track], stride: int) -> dict[int, list[tuple[Track, tuple, float | None]]]:
    """Observed boxes, plus interpolated ones (confidence None) for frames that were not sampled."""
    out: dict[int, list] = {}
    for t in tracks:
        for a, b in zip(t.observations, [*t.observations[1:], None]):
            out.setdefault(a.frame, []).append((t, a.bbox, a.conf))
            if b is not None and 1 < b.frame - a.frame <= stride:
                for f in range(a.frame + 1, b.frame):
                    w = (f - a.frame) / (b.frame - a.frame)
                    box = tuple(p * (1 - w) + q * w for p, q in zip(a.bbox, b.bbox))
                    out.setdefault(f, []).append((t, box, None))
    return out


def short_id(track_id: str) -> str:
    kind, num = track_id.rsplit("_", 1)
    return ("W" if kind.startswith("WHEEL") else "C") + num


def render(cfg: Config, info: VideoInfo, start: int, stop: int, tracks: list[Track], rejected: list[Track],
           dets: dict[int, list[Detection]], bogies: list[Bogie], wagons: list[dict], assoc: list[Association],
           odo: Odometry, out_path: Path, stop_flag) -> dict:
    ffmpeg = find_ffmpeg(cfg.rendering.ffmpeg)
    encoder = choose_encoder(ffmpeg, cfg.rendering.encoder)
    W, H = info.width, info.height
    scale = max(0.4, H / 2000)
    line = max(1, round(H / 400))
    boxes = boxes_by_frame(tracks, cfg.video_processing.stride)
    links = {a.track_id: a for a in assoc}
    owner = {w: b for b in bogies for w in b.wheel_ids}
    confirmed = [b for b in bogies if b.status == CONFIRMED]
    by_id = {b.bogie_id: b for b in bogies}
    debug = cfg.rendering.debug
    tag = {b.bogie_id: f"B{b.bogie_id[-3:]}" for b in confirmed}
    writer = VideoWriter(out_path, W, H, info.fps, ffmpeg, encoder, cfg.rendering.quality, cfg.rendering.preset,
                         info.path if start == 0 and stop >= info.frame_count else None)
    last = np.zeros((H, W, 3), np.uint8)
    rejected_frames: dict[int, list] = {}
    if debug:
        for t in rejected:
            for o in t.observations:
                rejected_frames.setdefault(o.frame, []).append((t, o))

    def draw(img: np.ndarray, f: int, ts: float) -> None:
        in_view: list[str] = []
        placed: list[tuple] = []
        for b in bogies if debug else confirmed:
            xs = [odo.image_x(a.s, a.segment, f) for a in b.axles]
            if any(x is None for x in xs):
                continue
            lo, hi = min(xs), max(xs)
            if hi < 0 or lo >= W:
                continue
            color = (60, 200, 60) if b.status == CONFIRMED else (0, 165, 255)
            y = int(H * 0.11)
            cv2.line(img, (int(max(0, lo)), y), (int(min(W - 1, hi)), y), color, line * 2)
            for x in xs:
                if 0 <= x < W:
                    cv2.line(img, (int(x), y - 6 * line), (int(x), y + 6 * line), color, line * 2)
            mid = (max(0, lo) + min(W, hi)) / 2
            label(img, b.bogie_id + (f" [{b.status}]" if debug else ""), mid - 60 * scale, y - 4 * line, color, scale)
            in_view.append(b.bogie_id)
        for w in wagons:
            first, second = (by_id[i] for i in w["bogie_ids"])
            margin = 0.5 * (second.center - first.center) * 0.4
            for s, side in ((first.s0 - margin, "start"), (second.s1 + margin, "end")):
                x = odo.image_x(s, w["segment"], f)
                if x is not None and 0 <= x < W:
                    cv2.line(img, (int(x), 0), (int(x), H), (255, 255, 0), line)
                    label(img, f"{w['wagon_id']} {side} (est.)", x, H * 0.16, (255, 255, 0), scale * 0.8)
        placed.append((0, 0, W, int(H * 0.13)))
        for t, box, conf in boxes.get(f, []):
            cls = t.class_name
            color = tuple(cfg.class_cfg(cls).color)
            x1, y1, x2, y2 = (int(v) for v in box)
            cv2.rectangle(img, (x1, y1), (x2, y2), color, line if conf is not None else max(1, line // 2))
            b = owner.get(t.track_id)
            bogie_id = b.bogie_id if b and b.status == CONFIRMED else None
            a = links.get(t.track_id)
            if a and a.status == ASSIGNED:
                bogie_id = a.bogie_id
            text = f"{cls} {short_id(t.track_id)}" + (f" {conf:.2f}" if conf is not None else "")
            text += f" {tag[bogie_id]}" if bogie_id in tag else ""
            if debug and a and a.status != ASSIGNED:
                text += f" {a.status}"
            label(img, text, x1, y1, color, scale, placed)
            if debug:
                pts = [(int(o.cx), int(o.cy)) for o in t.observations if f - 12 <= o.frame <= f]
                for p, q in zip(pts, pts[1:]):
                    cv2.line(img, p, q, color, line)
        for _, o in rejected_frames.get(f, []):
            x1, y1, x2, y2 = (int(v) for v in o.bbox)
            cv2.rectangle(img, (x1, y1), (x2, y2), (130, 130, 130), 1)
            label(img, f"rejected {o.class_name}", x1, y2, (130, 130, 130), scale * 0.7)
        wagon_now = sorted({by_id[i].wagon_id for i in in_view if by_id[i].wagon_id})
        text = (f"{cfg.train_id} | frame {f} | {ts:8.3f}s | confirmed bogies: {len(confirmed)}"
                f" | in view: {', '.join(in_view) or '-'}" + (f" | {', '.join(wagon_now)}" if wagon_now else ""))
        label(img, text, 8, 30 * scale + 8, (40, 40, 40), scale)

    frames = prefetch(read_frames(info, start, stop, max_failures=cfg.video_processing.max_decode_failures), 8)
    try:
        for fr in frames:
            if stop_flag.is_set():
                raise Interrupted("stopped during rendering; the stage restarts on the next run")
            if fr.image is None:  # keep the slot so that length and timing match the input
                img = (last * 0.4).astype(np.uint8)
                label(img, f"FRAME {fr.index} UNREADABLE IN SOURCE", W * 0.3, H * 0.5, (0, 0, 255), scale * 1.5)
            else:
                last = fr.image
                img = fr.image.copy()
                draw(img, fr.index, fr.ts)
            writer.write(img)
            if writer.frames % 1000 == 0:
                log.info("render: %d frames", writer.frames)
        writer.close()
    except BaseException:
        writer.abort() if writer.proc.poll() is None else None
        raise
    finally:
        frames.close()
    log.info("render: wrote %d frames with %s", writer.frames, encoder)
    return {"frames": writer.frames, "encoder": encoder, "size": out_path.stat().st_size}
