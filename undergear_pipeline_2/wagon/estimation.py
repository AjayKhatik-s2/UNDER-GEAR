"""Wagon estimate from the rhythm of confirmed bogie spacings. Never changes a bogie's identity."""
from __future__ import annotations

from ..config.schema import WagonCfg
from ..utils.types import CONFIRMED, Bogie


def estimate_wagons(bogies: list[Bogie], cfg: WagonCfg) -> list[dict]:
    """Spacings must alternate between short (across a coupling) and long (within one wagon).

    Only a long gap whose neighbouring gaps are short gives a wagon. The rest stays UNKNOWN
    (no pattern in this train) or UNCERTAIN (pattern exists but not around this bogie).
    """
    for b in bogies:
        b.wagon_id, b.wagon_status = None, "UNKNOWN"
    if not cfg.enabled:
        return []
    # Runs of neighbouring confirmed bogies with nothing unresolved between them.
    runs: list[list[Bogie]] = [[]]
    for b in bogies:
        if b.status != CONFIRMED:
            runs.append([])
        elif runs[-1] and runs[-1][-1].segment != b.segment:
            runs.append([b])
        else:
            runs[-1].append(b)
    gaps = [[b.center - a.center for a, b in zip(r, r[1:])] for r in runs]
    vals = sorted(g for gs in gaps for g in gs)
    if len(vals) < cfg.min_gaps:
        return []
    k = max(range(1, len(vals)), key=lambda i: vals[i] / max(vals[i - 1], 1e-6))
    short, long = vals[:k], vals[k:]

    def tight(v: list[float]) -> bool:
        m = v[len(v) // 2]
        return all(abs(x / m - 1) <= cfg.tolerance for x in v)

    if long[0] / max(short[-1], 1e-6) < cfg.min_ratio or min(len(short), len(long)) < 2:
        return []
    if not (tight(short) and tight(long)):
        return []
    limit = (short[-1] + long[0]) / 2
    wagons: list[dict] = []
    for r, gs in zip(runs, gaps):
        for i, g in enumerate(gs):
            around = [gs[j] for j in (i - 1, i + 1) if 0 <= j < len(gs)]
            if g > limit and around and all(x <= limit for x in around):
                wid = f"WAGON_{len(wagons) + 1:03d}"
                for b in (r[i], r[i + 1]):
                    b.wagon_id, b.wagon_status = wid, "ESTIMATED"
                wagons.append({
                    "wagon_id": wid, "bogie_ids": [r[i].bogie_id, r[i + 1].bogie_id], "status": "ESTIMATED",
                    "segment": r[i].segment, "bogie_distance_px": round(g, 1),
                    "evidence": "long bogie spacing next to short coupling spacing",
                })
    for b in bogies:
        if b.status == CONFIRMED and b.wagon_id is None:
            b.wagon_status = "UNCERTAIN"
    return wagons
