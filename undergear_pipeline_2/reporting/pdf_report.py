"""Bogie-wise PDF report."""
from __future__ import annotations

import io
import os
from pathlib import Path
from xml.sax.saxutils import escape

from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4, LETTER
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from ..config.schema import Config
from ..utils.types import CONFIRMED

INK, ACCENT, RULE, SOFT = colors.HexColor("#1d2733"), colors.HexColor("#1f5a8a"), colors.HexColor("#c9d3dc"), colors.HexColor("#f1f5f8")
BASE = ParagraphStyle("base", fontName="Helvetica", fontSize=9, leading=12, textColor=INK)
SMALL = ParagraphStyle("small", parent=BASE, fontSize=7.2, leading=9)
H1 = ParagraphStyle("h1", parent=BASE, fontName="Helvetica-Bold", fontSize=18, leading=23, textColor=ACCENT, spaceAfter=4)
H2 = ParagraphStyle("h2", parent=BASE, fontName="Helvetica-Bold", fontSize=11, leading=14, spaceBefore=8,
                    spaceAfter=4, keepWithNext=1)
WARN = ParagraphStyle("warn", parent=BASE, backColor=colors.HexColor("#fff3d6"), borderPadding=5, spaceBefore=8, spaceAfter=6)

NOT_DETECTED_NOTE = ("Counts are objects the model detected and tracked. A lower count, or no entry, "
                     "does not mean that a part is absent from the train.")


def p(text, style=BASE) -> Paragraph:
    return Paragraph(escape(str(text)), style)


def kv_table(rows: list[tuple], width: float) -> Table:
    t = Table([[p(k), p(v)] for k, v in rows], colWidths=[width * 0.34, width * 0.66])
    t.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "TOP"), ("LINEBELOW", (0, 0), (-1, -1), 0.4, RULE),
        ("BACKGROUND", (0, 0), (0, -1), SOFT), ("TOPPADDING", (0, 0), (-1, -1), 2.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5)]))
    return t


def grid(header: list[str], rows: list[list], widths: list[float]) -> Table:
    t = Table([[p(h, SMALL) for h in header], *[[p(c, SMALL) for c in r] for r in rows]], colWidths=widths, repeatRows=1)
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), SOFT), ("LINEBELOW", (0, 0), (-1, -1), 0.4, RULE),
        ("VALIGN", (0, 0), (-1, -1), "TOP")]))
    return t


def picture(path: Path, max_w: float, max_h: float) -> Image:
    """Scaled to fit, with pixels limited so that long reports stay a shareable size."""
    with PILImage.open(path) as im:
        im = im.convert("RGB")
        im.thumbnail((700, 700))
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=85)
        w, h = im.size
    buf.seek(0)
    k = min(max_w / w, max_h / h)
    return Image(buf, width=w * k, height=h * k)


def card(r: dict, out: Path, width: float) -> Table:
    s = r["snapshot"] or {}
    lines = [f"<b>{escape(r['class_name'])}</b>", escape(r["track_id"])]
    if s.get("status") == "OK":
        body = picture(out / s["file"], width - 8, 42 * mm)
        lines += [f"conf {s['confidence']:.2f} | quality {s['quality_score']:.2f}", f"frame {s['frame']} | {s['ts']:.3f} s"]
    else:
        body = p("NO VALID SNAPSHOT", SMALL)
        lines += [f"mean conf {r['mean_confidence']:.2f}", f"frames {r['first_frame']}-{r['last_frame']}"]
    t = Table([[body], [Paragraph("<br/>".join(lines), SMALL)]], colWidths=[width - 4], rowHeights=[44 * mm, None])
    t.setStyle(TableStyle([
        ("BOX", (0, 0), (-1, -1), 0.5, RULE), ("ALIGN", (0, 0), (0, 0), "CENTER"), ("VALIGN", (0, 0), (0, 0), "MIDDLE"),
        ("BACKGROUND", (0, 1), (-1, 1), SOFT)]))
    return t


def gallery(records: list[dict], out: Path, width: float, per_row: int) -> list:
    """Cards grouped by class. Rows never split, so picture and caption stay together."""
    flow: list = []
    for cls in sorted({r["class_name"] for r in records}):
        items = [r for r in records if r["class_name"] == cls]
        flow.append(p(f"{cls} ({len(items)})", H2))
        w = width / per_row
        cells = [card(r, out, w) for r in items]
        cells += [""] * (-len(cells) % per_row)
        t = Table([cells[i : i + per_row] for i in range(0, len(cells), per_row)], colWidths=[w] * per_row, splitInRow=0)
        t.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 0),
                               ("RIGHTPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 5)]))
        flow.append(t)
    return flow


def summary_page(s: dict, cfg: Config, width: float) -> list:
    v, t, o, w = s["video"], s["totals"], s["odometry"], s["wheel_coverage"]
    seg = s["segment"]
    part = "complete video" if seg["complete"] else f"PART ONLY: frames {seg['start']} to {seg['stop'] - 1}"
    flow = [p(cfg.report.title, H1), kv_table([
        ("Train ID", s["train_id"]), ("Input video", Path(v["path"]).name), ("Processed (UTC)", s["processed_at"]),
        ("Processing status", s["status"]), ("Coverage", part),
        ("Duration / frame rate", f"{v['duration_s']:.2f} s / {v['fps']:.3f} fps"),
        ("Resolution", f"{v['width']} x {v['height']}"),
        ("Detector", f"{s['detector'].get('backend')} {s['detector'].get('variant', '')} {s['detector'].get('rfdetr_version', '')}"),
    ], width), p("Bogies (from tracked wheels only)", H2), kv_table([
        ("Confirmed bogies", t["confirmed_bogies"]), ("Uncertain bogies", t["uncertain_bogies"]),
        ("Incomplete bogies", t["incomplete_bogies"]),
        ("Estimated wagons", t["estimated_wagons"] or "not reliably identifiable"),
    ], width), p("Components and tracking", H2), kv_table([
        ("Tracked objects by class", ", ".join(f"{k}: {n}" for k, n in t["components_by_class"].items()) or "none"),
        ("Components assigned / uncertain / unassigned",
         f"{t['components_assigned']} / {t['components_uncertain']} / {t['components_unassigned']}"),
        ("Objects without a valid snapshot", t["objects_without_valid_snapshot"]),
        ("Wheel tracks confirmed / rejected",
         f"{s['tracking']['wheel_tracks_confirmed']} / {s['tracking']['wheel_tracks_rejected']}"),
        ("Component tracks confirmed / rejected",
         f"{s['tracking']['component_tracks_confirmed']} / {s['tracking']['component_tracks_rejected']}"),
        ("Frames with a tracked wheel", f"{w['frames_with_tracked_wheel']} of {w['processed_frames']} ({w['pct']}%)"),
        ("Train motion from wheels / interpolated / unavailable",
         f"{o['frames_from_wheels_pct']}% / {o['frames_interpolated_pct']}% / {o['frames_unavailable_pct']}% of frames"),
        ("Frames by status", ", ".join(f"{k}: {n}" for k, n in s["frames"].items())),
    ], width), Spacer(1, 6)]
    flow += [p(x, WARN) for x in s["warnings"]]
    flow.append(p(NOT_DETECTED_NOTE, SMALL))
    return flow


def write_pdf(summary: dict, cfg: Config, out: Path) -> Path:
    page = A4 if cfg.report.page_size == "A4" else LETTER
    target = out / "train_inspection_report.pdf"
    tmp = target.with_suffix(".pdf.tmp")
    doc = SimpleDocTemplate(str(tmp), pagesize=page, leftMargin=16 * mm, rightMargin=16 * mm, topMargin=18 * mm,
                            bottomMargin=16 * mm, title=f"{cfg.report.title} {summary['train_id']}",
                            author="UnderGear Pipeline 2")
    width = doc.width - 12
    wheels = {r["track_id"]: r for r in summary["wheel_tracks"]}
    comps = {r["track_id"]: r for r in summary["component_tracks"]}
    flow = summary_page(summary, cfg, width)
    for b in summary["bogies"]:
        if b["status"] != CONFIRMED:
            continue
        ev = b["evidence"]
        wagon = f"{b['wagon_id']} (estimated)" if b["wagon_id"] else b["wagon_status"]
        records = [wheels[i] for i in b["wheel_ids"]] + [comps[i] for i in b["component_ids"]]
        flow += [PageBreak(), p(b["bogie_id"], H1), kv_table([
            ("Sequence in train", b["sequence"]), ("Parent wagon", wagon),
            ("Grouping status / confidence", f"{b['status']} / {b['confidence']:.2f}"),
            ("Wheel tracks", ", ".join(f"{i} ({wheels[i]['observation_count']} observations)" for i in b["wheel_ids"])),
            ("First / last wheel observation", f"{b['first_ts']:.3f} s / {b['last_ts']:.3f} s"),
            ("Axle spacing", f"{ev['axle_spacing_wheel_widths']} wheel widths (reference {ev['reference_spacing']}, {ev['reference_origin']})"),
            ("Inventory", ", ".join(f"{k}: {n}" for k, n in b["inventory"].items())),
            ("Uncertain, possibly this bogie", ", ".join(b["uncertain_component_ids"]) or "none"),
            ("Configured classes not detected here",
             ", ".join(c.name for c in cfg.detector.classes.values() if c.name not in b["inventory"]) or "none"),
        ], width), *gallery(records, out, width, cfg.report.images_per_row), Spacer(1, 4), p(NOT_DETECTED_NOTE, SMALL)]
    others = [b for b in summary["bogies"] if b["status"] != CONFIRMED]
    loose = [r for r in comps.values() if not r["bogie_id"]]
    if others or loose:
        flow += [PageBreak(), p("Appendix: unresolved items", H1)]
    if others:
        flow += [p("Bogies that are not confirmed", H2), grid(
            ["Seq", "ID", "Wheel tracks", "Time (s)", "Why"],
            [[b["sequence"], b["bogie_id"], ", ".join(b["wheel_ids"]), f"{b['first_ts']:.2f}-{b['last_ts']:.2f}",
              "; ".join(b["evidence"]["reasons"])] for b in others],
            [width * x for x in (0.06, 0.26, 0.2, 0.13, 0.35)])]
    if loose:
        flow += [p("Components without a confirmed bogie", H2), grid(
            ["Track", "Class", "Status", "Possible bogie", "Frames", "Why"],
            [[r["track_id"], r["class_name"], r["association"]["status"], r["association"]["candidate_bogie_id"] or "-",
              f"{r['first_frame']}-{r['last_frame']}", r["association"]["evidence"]["reason"]] for r in loose],
            [width * x for x in (0.13, 0.15, 0.13, 0.22, 0.12, 0.25)])]

    def footer(canvas, d):
        canvas.saveState()
        canvas.setFont("Helvetica", 7.5)
        canvas.setFillColor(INK)
        canvas.drawString(16 * mm, 9 * mm, f"{summary['train_id']} | {Path(summary['video']['path']).name}")
        canvas.drawRightString(page[0] - 16 * mm, 9 * mm, f"Page {d.page}")
        canvas.restoreState()

    doc.build(flow, onFirstPage=footer, onLaterPages=footer)
    os.replace(tmp, target)
    return target
