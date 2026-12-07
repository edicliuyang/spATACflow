#!/usr/bin/env python3
"""
spatacflow.artifacts.channel_qc — microfluidic channel artifacts on a DBiT array.

Why
---
On a DBiT chip every array row is one microfluidic channel of one barcoding
flow and every column is one channel of the other flow.  A channel that
delivered its barcode poorly (clog, bubble, leak) leaves a whole row or column
of spots with too few fragments, whatever the tissue under it.  That stripe is
technical, and anything computed per spot (clusters, spatially variable peaks)
will pick it up unless it is found and accounted for first.

Model
-----
For unique fragments Y in spot (row r, column c):

    log(1 + Y[r][c]) = S[r][c] + a[r] + b[c] + noise

S is whatever varies smoothly across the array (tissue, background); a[r] and
b[c] are channel effects.  exp(a[r]) is the channel's relative efficiency:
1.0 = as expected from its neighbours, 0.5 = half the fragments.

A low row is not necessarily an artifact: the tissue may simply end there.  So
a channel effect is only called when the channel disagrees with BOTH sides:

  * each spot of row r is compared with the median of the spots in the
    `window` rows above it (same column ± `halfwidth`), and separately with
    the rows below it, after removing the current column effects and the
    current effects of those neighbouring rows (backfitting);
  * the row's "above" and "below" contrasts are the medians of those per-spot
    differences; the row effect is the smaller of the two in size when they
    have the same sign, and zero when they disagree (a tissue edge matches one
    side; a bad channel matches neither);
  * columns are treated the same way, and rows/columns alternate until the
    estimates stop changing.

Consequences worth knowing: up to 2·window − 1 adjacent bad channels are
resolved (each still has a good neighbour within reach on both sides after
backfitting); a wider low band is treated as structure and not flagged.  A
channel at the edge of the array, or of the region with enough signal, has
only one side to compare with and is reported as "unresolved" unless it is
plainly dead.

Only spots whose neighbourhood has at least `min_count` fragments are used, so
empty parts of the array do not vote.

Status per channel
------------------
  ok            efficiency within [low_eff, high_eff] or not significant
  low / high    efficiency beyond low_eff / high_eff with ~95% confidence,
                |z| ≥ min_z, both sides agree
  failed        efficiency below fail_eff (the channel is essentially missing)
  partial       one stretch of the channel is off, the rest is normal
  unresolved    looks low/high but only one side could be compared
  insufficient  fewer than min_spots usable spots: not assessed

Outputs (in --out-dir)
----------------------
  channel_qc.json       summary, parameters, flagged channels
  channel_qc.csv        one line per channel (the table behind the figure)
  channel_factors.csv   one line per spot: size_factor to use as an offset or
                        divisor (the efficiency of low/high channels whose two
                        sides agree, 1.0 elsewhere) and masked = 1 for spots
                        that should be treated as missing: dead channels, the
                        affected stretch of a partial channel, and low/high
                        channels whose two sides differ (usually a bad channel
                        on the tissue margin, where the efficiency is only a
                        bound).  Counts and fragment files are never rewritten.
  channel_qc.png        observed map, corrected map, efficiency per channel
                        (needs matplotlib; skipped without it)

The thresholds are starting values, not validated on real chips yet.

Usage
-----
  python -m spatacflow.artifacts.channel_qc --whitelist whitelist.csv --out-dir outs/ \\
      [--counts outs/barcode_counts.tsv | --fragments outs/fragments.tsv.gz] \\
      [--layout layout.csv] [--tissue-positions <tissue>/tissue_positions.csv]
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
from pathlib import Path


from spatacflow.spatial.barcode_layout import BarcodeLayout, load_layout, read_tissue_positions  # noqa: E402
from spatacflow.preprocessing.fragment_counts import load_barcode_counts  # noqa: E402

PARAMS = {
    "window":     2,      # neighbouring channels compared on each side
    "halfwidth":  1,      # spots either side along the channel pooled into a reference
    "min_count":  20,     # median fragments a spot's surroundings need for it to take part
    "signal_window": 3,   # half-size of the neighbourhood used for that test
    "min_spots":  8,      # usable spots a channel needs to be assessed
    "fail_eff":   0.10,   # efficiency below this → failed
    "low_eff":    0.67,   # efficiency below this → low
    "high_eff":   1.50,   # efficiency above this → high
    "min_z":      3.0,    # |effect| / SE required for low/high/failed
    "max_iter":   30,
    "tol":        1e-3,
}

FLAGGED = ("failed", "low", "high", "partial")
STATUSES = ("ok", "low", "high", "failed", "partial", "unresolved", "insufficient")


# ── small robust helpers ──────────────────────────────────────────────────────

def _median(values) -> float:
    return statistics.median(values)


def _se_of_median(values: list[float]) -> float:
    """Robust standard error of the median (MAD-based)."""
    n = len(values)
    if n < 2:
        return float("inf")
    med = _median(values)
    mad = _median([abs(v - med) for v in values])
    return 1.2533 * 1.4826 * mad / math.sqrt(n)


def _minmod(x: float, y: float) -> float:
    """Smaller of two same-signed numbers, 0 when their signs differ."""
    if x > 0 and y > 0:
        return min(x, y)
    if x < 0 and y < 0:
        return max(x, y)
    return 0.0


def _transpose(m: list[list]) -> list[list]:
    return [list(col) for col in zip(*m)]


# ── estimation ────────────────────────────────────────────────────────────────

def _signal_mask(L, use, p):
    """Spots whose surroundings carry enough signal to take part.

    Decided once, from the raw counts: the median of the (2s+1)×(2s+1)
    neighbourhood, leaving out the spot's own row and column (so a dead channel
    does not disqualify its own spots), must reach min_count.  The mask is wide
    and fixed on purpose: choosing spots by their immediate, noisy references
    would favour references that happen to be high and make every channel in a
    low-count region look weak.
    """
    n_r, n_c = len(L), len(L[0])
    s = p["signal_window"]
    threshold = math.log1p(p["min_count"])
    mask = [[False] * n_c for _ in range(n_r)]
    for r in range(n_r):
        rows = [q for q in range(max(0, r - s), min(n_r, r + s + 1)) if q != r]
        for c in range(n_c):
            if not use[r][c]:
                continue
            vals = [L[q][k] for q in rows
                    for k in range(max(0, c - s), min(n_c, c + s + 1))
                    if k != c and use[q][k]]
            if len(vals) >= 8 and _median(vals) >= threshold:
                mask[r][c] = True
    return mask


def _side_lines(r: int, n: int, w: int, step: int, skip: set[int]) -> list[int]:
    """The nearest w usable lines on one side of line r (searching up to 2w away)."""
    out = []
    q = r + step
    while 0 <= q < n and abs(q - r) <= 2 * w and len(out) < w:
        if q not in skip:
            out.append(q)
        q += step
    return out


def _contrasts(L, own, other, use, evaluable, own_failed, other_failed, p):
    """Per-spot contrasts of every line against the lines before and after it.

    L            log1p counts, oriented so the channels being estimated are rows
    own, other   effects currently attributed to those channels and to the
                 crossing channels (removed from the references)
    Returns [(before, after)] per line: {position along the line: contrast}.
    A line already known to be dead is still measured; it is only left out of
    other lines' references.
    """
    n_r, n_c = len(L), len(L[0])
    w, h = p["window"], p["halfwidth"]
    M = [[L[r][c] - own[r] - other[c] for c in range(n_c)] for r in range(n_r)]
    out = []
    for r in range(n_r):
        sides = (_side_lines(r, n_r, w, -1, own_failed),
                 _side_lines(r, n_r, w, +1, own_failed))
        found = ({}, {})
        for c in range(n_c):
            if not evaluable[r][c] or c in other_failed:
                continue
            x = L[r][c] - other[c]
            lo, hi = max(0, c - h), min(n_c, c + h + 1)
            for lines, store in zip(sides, found):
                if not lines:
                    continue
                ref = [M[q][k] for q in lines for k in range(lo, hi)
                       if use[q][k] and k not in other_failed]
                if len(ref) >= 3:
                    store[c] = x - _median(ref)
        out.append(found)
    return out


def _line_effect(before: dict, after: dict, min_spots: int) -> dict:
    """Combine the two one-sided contrasts of a line into its effect.

    Signs differ          → 0 (the line matches one side: structure, not a channel)
    Same sign, similar    → median of the per-spot average of the two contrasts
                            (sides = "agree": a measurement)
    Same sign, dissimilar → the smaller one; the larger includes structure
                            (sides = "differ": the channel is at least this far off)
    Only one side usable  → that side (sides = "one", one_sided)
    """
    b_vals, a_vals = list(before.values()), list(after.values())
    has_b, has_a = len(b_vals) >= min_spots, len(a_vals) >= min_spots
    med_b = _median(b_vals) if has_b else None
    med_a = _median(a_vals) if has_a else None
    res = {"contrast_before": med_b, "contrast_after": med_a,
           "n_before": len(b_vals), "n_after": len(a_vals),
           "effect": None, "se": None, "one_sided": False, "n_eval": 0,
           "sides": "none"}
    if not has_b and not has_a:
        return res
    if has_b and has_a:
        effect = _minmod(med_b, med_a)
        chosen = b_vals if abs(med_b) <= abs(med_a) else a_vals
        res["sides"] = "differ"         # estimate is a bound, not a measurement
        if effect and abs(med_b - med_a) <= 0.1 + 0.25 * abs(effect):
            both = [(before[c] + after[c]) / 2 for c in before if c in after]
            if len(both) >= min_spots:
                effect, chosen = _median(both), both
                res["sides"] = "agree"
    else:
        effect = med_b if has_b else med_a
        chosen = b_vals if has_b else a_vals
        res["one_sided"] = True
        res["sides"] = "one"
    res.update(effect=effect, se=_se_of_median(chosen), n_eval=len(chosen))
    return res


def _noise_level(con) -> float:
    """Typical spread of a single spot's contrast, pooled over all lines.

    Each line/side is centred on its own median first, so real channel effects
    do not inflate it.
    """
    pooled = []
    for sides in con:
        for side in sides:
            if len(side) >= 3:
                med = _median(side.values())
                pooled += [abs(v - med) for v in side.values()]
    return 1.4826 * _median(pooled) if pooled else 0.0


def _fit_axis(L, own, other, use, evaluable, own_failed, other_failed, p):
    con = _contrasts(L, own, other, use, evaluable, own_failed, other_failed, p)
    lines = [_line_effect(b, a, p["min_spots"]) for b, a in con]
    # A line with few usable spots can show a small spread by luck; never let
    # its standard error fall below what the array-wide noise implies.
    sigma = _noise_level(con)
    for ln in lines:
        if ln["effect"] is not None and ln["n_eval"]:
            ln["se"] = max(ln["se"], 1.2533 * sigma / math.sqrt(ln["n_eval"]))
    return lines, con


def _carried(lines: list[dict], p: dict) -> tuple[list[float], set[int]]:
    """Effects removed from the references in the next round, and dead lines.

    Only channels that are clearly off are carried (beyond half the low/high
    threshold on the log scale, significant, both sides agreeing).  Carrying
    every small estimate would let a slight bias shared by neighbouring
    channels add up from round to round.
    """
    lo, hi = math.log(p["low_eff"]) / 2, math.log(p["high_eff"]) / 2
    log_fail = math.log(p["fail_eff"])
    carried, dead = [], set()
    for i, ln in enumerate(lines):
        effect, keep = ln["effect"], 0.0
        if effect and abs(effect) / max(ln["se"], 1e-6) >= p["min_z"]:
            if effect < log_fail:
                dead.add(i)
                keep = effect
            elif not ln["one_sided"] and (effect < lo or effect > hi):
                keep = effect
        carried.append(keep)
    return carried, dead


def _find_partial(before: dict, after: dict, p: dict) -> dict | None:
    """Look for one stretch of a channel that is clearly off while the rest is normal.

    Every split point is tried, so the bar is set well above the whole-channel
    one: the stretch must be at least 8 spots (20% of the usable ones), its
    efficiency beyond 0.75×low_eff (or high_eff/0.75), the rest within half the
    low/high range, and the two parts separated by z ≥ 6.
    """
    pos = sorted(set(before) & set(after))
    vals = [_minmod(before[c], after[c]) for c in pos]
    n = len(vals)
    seg = max(8, math.ceil(0.20 * n))
    if n < 2 * seg:
        return None
    best = None
    for k in range(seg, n - seg + 1):
        m_left, m_right = _median(vals[:k]), _median(vals[k:])
        stat = abs(m_left - m_right) * math.sqrt(k * (n - k) / n)
        if best is None or stat > best[0]:
            best = (stat, k, m_left, m_right)
    _, k, m_left, m_right = best
    se = math.hypot(_se_of_median(vals[:k]), _se_of_median(vals[k:]))
    z = abs(m_left - m_right) / max(se, 1e-6)
    if z < max(p["min_z"], 6.0):
        return None
    log_low, log_high = math.log(0.75 * p["low_eff"]), math.log(p["high_eff"] / 0.75)
    normal = min(abs(math.log(p["low_eff"])), math.log(p["high_eff"])) / 2

    def off(m):
        return m < log_low or m > log_high

    if off(m_left) and abs(m_right) < normal:
        lo, hi, m = pos[0], pos[k - 1], m_left
    elif off(m_right) and abs(m_left) < normal:
        lo, hi, m = pos[k], pos[-1], m_right
    else:
        return None
    return {"start": lo, "end": hi, "efficiency": math.exp(m), "z": z}


def _classify(line: dict, p: dict) -> str:
    effect = line["effect"]
    if effect is None:
        return "insufficient"
    se = max(line["se"], 1e-6)
    z = abs(effect) / se if effect else 0.0
    line["z"] = z if effect >= 0 else -z
    if z < p["min_z"]:
        return "ok"
    if math.exp(effect) < p["fail_eff"]:
        return "failed"
    # Call low/high only when the efficiency is beyond the threshold with ~95%
    # one-sided confidence, not merely when the point estimate crosses it.
    margin = 1.645 * se
    low = effect + margin < math.log(p["low_eff"])
    high = effect - margin > math.log(p["high_eff"])
    if low or high:
        if line["one_sided"]:
            return "unresolved"
        return "low" if low else "high"
    return "ok"


def fit_channels(counts: list[list[int]], use: list[list[bool]] | None = None,
                 params: dict | None = None) -> dict:
    """Estimate row and column channel effects for an n_rows × n_cols count matrix.

    counts  unique fragments per spot
    use     optional mask of spots allowed to take part (default: all)
    Returns {"rows": [...], "cols": [...], "iterations", "converged", "params"};
    each channel is a dict with effect (log), efficiency, se, z, status, ...
    """
    p = dict(PARAMS)
    p.update(params or {})
    n_r, n_c = len(counts), len(counts[0])
    if use is None:
        use = [[True] * n_c for _ in range(n_r)]
    L = [[math.log1p(v) for v in row] for row in counts]
    evaluable = _signal_mask(L, use, p)
    LT, useT, evT = _transpose(L), _transpose(use), _transpose(evaluable)

    a, b = [0.0] * n_r, [0.0] * n_c          # effects carried into the references
    dead_r: set[int] = set()
    dead_c: set[int] = set()
    converged = False
    it = 0
    for it in range(1, p["max_iter"] + 1):
        row_lines, _ = _fit_axis(L, a, b, use, evaluable, dead_r, dead_c, p)
        new_a, new_dead_r = _carried(row_lines, p)
        col_lines, _ = _fit_axis(LT, b, new_a, useT, evT, dead_c, new_dead_r, p)
        new_b, new_dead_c = _carried(col_lines, p)
        delta = max([abs(x - y) for x, y in zip(new_a, a)]
                    + [abs(x - y) for x, y in zip(new_b, b)])
        stable = delta < p["tol"] and new_dead_r == dead_r and new_dead_c == dead_c
        a, b, dead_r, dead_c = new_a, new_b, new_dead_r, new_dead_c
        if stable:
            converged = True
            break
    # Final pass so rows and columns are both measured against the same state.
    row_lines, row_con = _fit_axis(L, a, b, use, evaluable, dead_r, dead_c, p)
    col_lines, col_con = _fit_axis(LT, b, a, useT, evT, dead_c, dead_r, p)

    def finish(lines, con, matrix):
        out = []
        for i, (ln, (before, after)) in enumerate(zip(lines, con)):
            ln["z"] = 0.0
            status = _classify(ln, p)
            partial = None
            if status != "insufficient" and not ln["one_sided"]:
                partial = _find_partial(before, after, p)
                if partial:
                    status = "partial"
            vals = matrix[i]
            ln.update(
                index=i, status=status, partial=partial,
                efficiency=math.exp(ln["effect"]) if ln["effect"] is not None else None,
                n_spots=len(vals), total_fragments=sum(vals),
                median_fragments=_median(vals),
            )
            out.append(ln)
        return out

    return {
        "rows": finish(row_lines, row_con, counts),
        "cols": finish(col_lines, col_con, _transpose(counts)),
        "iterations": it, "converged": converged, "params": p,
        "n_evaluable_spots": sum(sum(row) for row in evaluable),
    }


def _handling(ch: dict) -> str:
    """What channel_factors.csv does with a channel: corrected, masked or none."""
    if ch["status"] in ("low", "high"):
        return "corrected" if ch["sides"] == "agree" else "masked"
    if ch["status"] in ("failed", "partial"):
        return "masked"
    return "none"


def spot_factors(fit: dict) -> tuple[list[list[float]], list[list[bool]]]:
    """Per-spot size factor and mask.

    A low/high channel whose two sides agree gets its efficiency as a size
    factor.  Spots are masked instead when the channel is dead, when only a
    stretch of it is off (that stretch), or when it is low/high but its two
    sides differ (typically a bad channel on the tissue margin: its efficiency
    is only known to be at most the reported value, so it cannot be corrected).
    """
    rows, cols = fit["rows"], fit["cols"]
    n_r, n_c = len(rows), len(cols)
    factor = [[1.0] * n_c for _ in range(n_r)]
    masked = [[False] * n_c for _ in range(n_r)]

    def apply(ch, cells):
        cells = list(cells)
        how = _handling(ch)
        if how == "corrected":
            for r, c in cells:
                factor[r][c] *= ch["efficiency"]
        elif how == "masked":
            part = ch["partial"] if ch["status"] == "partial" else None
            for i, (r, c) in enumerate(cells):
                if part is None or part["start"] <= i <= part["end"]:
                    masked[r][c] = True

    for r, ch in enumerate(rows):
        apply(ch, ((r, c) for c in range(n_c)))
    for c, ch in enumerate(cols):
        apply(ch, ((r, c) for r in range(n_r)))
    return factor, masked


# ── inputs ────────────────────────────────────────────────────────────────────

def count_matrix(layout: BarcodeLayout, barcode_counts: dict) -> tuple[list[list[int]], dict]:
    """Arrange per-barcode unique-fragment counts on the array."""
    counts = [[0] * layout.n_cols for _ in range(layout.n_rows)]
    positions = layout.positions()
    on_array = off_array = 0
    for bc, (unique, _reads) in barcode_counts.items():
        pos = positions.get(bc)
        if pos is None:
            off_array += unique
            continue
        counts[pos[0]][pos[1]] = unique
        on_array += unique
    info = {
        "unique_fragments_on_array":     on_array,
        "unique_fragments_off_array":    off_array,
        "spots_with_fragments":          sum(1 for row in counts for v in row if v > 0),
    }
    return counts, info


# ── outputs ───────────────────────────────────────────────────────────────────

def _round(v, nd=4):
    return None if v is None else round(v, nd)


def _channel_rows(layout: BarcodeLayout, fit: dict) -> list[dict]:
    table = []
    for axis, key, barcodes, block in (
        ("row", "rows", layout.row_barcodes, layout.row_block),
        ("col", "cols", layout.col_barcodes, layout.col_block),
    ):
        for ch in fit[key]:
            part = ch["partial"] or {}
            table.append({
                "axis":             axis,
                "index":            ch["index"],
                "channel_barcode":  barcodes[ch["index"]],
                "barcode_block":    block or "",
                "status":           ch["status"],
                "efficiency":       _round(ch["efficiency"]),
                "effect_log":       _round(ch["effect"]),
                "se":               _round(ch["se"]) if ch["se"] not in (None, float("inf")) else None,
                "z":                _round(ch["z"], 2),
                "one_sided":        int(ch["one_sided"]),
                "sides":            ch["sides"],
                "handling":         _handling(ch),
                "contrast_before":  _round(ch["contrast_before"]),
                "contrast_after":   _round(ch["contrast_after"]),
                "n_spots":          ch["n_spots"],
                "n_evaluated":      ch["n_eval"],
                "median_fragments": ch["median_fragments"],
                "total_fragments":  ch["total_fragments"],
                "partial_start":    part.get("start"),
                "partial_end":      part.get("end"),
                "partial_efficiency": _round(part.get("efficiency")),
            })
    return table


def summarize(layout: BarcodeLayout, fit: dict, masked, in_tissue: set | None) -> dict:
    table = _channel_rows(layout, fit)
    by_axis = {}
    for axis in ("row", "col"):
        tally = {s: 0 for s in STATUSES}
        for rec in table:
            if rec["axis"] == axis:
                tally[rec["status"]] += 1
        by_axis[axis] = tally
    assessed = sum(1 for rec in table if rec["status"] != "insufficient")
    flagged = [rec for rec in table if rec["status"] in FLAGGED]
    failed = sum(1 for rec in table if rec["status"] == "failed")
    flagged_rows = {rec["index"] for rec in flagged if rec["axis"] == "row"}
    flagged_cols = {rec["index"] for rec in flagged if rec["axis"] == "col"}

    n_in_flagged = n_masked = tissue_in_flagged = tissue_masked = 0
    for r in range(layout.n_rows):
        for c in range(layout.n_cols):
            hit = r in flagged_rows or c in flagged_cols
            n_in_flagged += hit
            n_masked += masked[r][c]
            if in_tissue is not None and layout.barcode_at(r, c) in in_tissue:
                tissue_in_flagged += hit
                tissue_masked += masked[r][c]

    out = {
        "channels_total":        len(table),
        "channels_assessed":     assessed,
        "channels_flagged":      len(flagged),
        "channels_failed":       failed,
        "channels_flagged_frac": round(len(flagged) / assessed, 4) if assessed else None,
        "channels_unresolved":   sum(1 for rec in table if rec["status"] == "unresolved"),
        "by_axis":               by_axis,
        "spots_in_flagged_channels": n_in_flagged,
        "spots_masked":          n_masked,
        "flagged": [
            {k: rec[k] for k in ("axis", "index", "channel_barcode", "status",
                                 "efficiency", "z", "sides", "handling",
                                 "partial_start", "partial_end", "partial_efficiency")}
            for rec in flagged
        ],
    }
    if in_tissue is not None:
        out["tissue_spots"] = len(in_tissue)
        out["tissue_spots_in_flagged_channels"] = tissue_in_flagged
        out["tissue_spots_masked"] = tissue_masked
    return out


def write_outputs(out_dir: Path, layout: BarcodeLayout, fit: dict, counts,
                  in_tissue: set | None, extra: dict) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    factor, masked = spot_factors(fit)
    table = _channel_rows(layout, fit)

    with open(out_dir / "channel_qc.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(table[0].keys()), lineterminator="\n")
        w.writeheader()
        for rec in table:
            w.writerow({k: ("" if v is None else v) for k, v in rec.items()})

    rows, cols = fit["rows"], fit["cols"]
    with open(out_dir / "channel_factors.csv", "w", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["barcode", "array_row", "array_col", "unique_fragments",
                    "row_status", "col_status", "size_factor", "masked"])
        for r in range(layout.n_rows):
            for c in range(layout.n_cols):
                w.writerow([layout.barcode_at(r, c), r, c, counts[r][c],
                            rows[r]["status"], cols[c]["status"],
                            round(factor[r][c], 4), int(masked[r][c])])

    summary = summarize(layout, fit, masked, in_tissue)
    report = {
        "version": 1,
        "array": {
            "n_rows": layout.n_rows, "n_cols": layout.n_cols,
            "layout_source": layout.source,
            "rows_defined_by": layout.row_block, "cols_defined_by": layout.col_block,
        },
        "params":     fit["params"],
        "iterations": fit["iterations"],
        "converged":  fit["converged"],
        **extra,
        **summary,
        "note": ("Thresholds are starting values. 'unresolved' channels could only be "
                 "compared with one side. handling = corrected: size_factor in "
                 "channel_factors.csv is the channel efficiency, to use as an "
                 "offset/divisor. handling = masked: treat the spots as missing "
                 "(dead channel, affected stretch of a partial channel, or a low/high "
                 "channel whose two sides differ, where the efficiency is only a bound)."),
    }
    (out_dir / "channel_qc.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


# ── figure ────────────────────────────────────────────────────────────────────

_INK, _INK2, _GRID, _AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
_SEQ = ["#ffffff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
_MARK = {   # status → (colour, marker, label); shape carries the status as well as colour
    "ok":         ("#9c9c9c", "o", "ok"),
    "low":        ("#f18a59", "v", "low"),
    "high":       ("#f18a59", "^", "high"),
    "failed":     ("#dc3c3d", "X", "failed"),
    "partial":    ("#fbb315", "D", "partial"),
    "unresolved": ("#666666", "o", "unresolved (one side only)"),
}


def plot_channel_qc(out_path: Path, layout: BarcodeLayout, fit: dict, counts) -> bool:
    """Observed map, corrected map and per-channel efficiencies.  False if matplotlib is absent."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.colors import LinearSegmentedColormap
        from matplotlib.lines import Line2D
    except ImportError:
        return False

    p = fit["params"]
    factor, masked = spot_factors(fit)
    n_r, n_c = layout.shape
    observed = [[math.log10(1 + v) for v in row] for row in counts]
    corrected = [[float("nan") if masked[r][c]
                  else math.log10(1 + counts[r][c] / factor[r][c])
                  for c in range(n_c)] for r in range(n_r)]
    vmax = max(1.0, max(max(row) for row in observed))
    cmap = LinearSegmentedColormap.from_list("spatac_seq", _SEQ)
    cmap.set_bad("#d9d9d9")

    plt.rcParams.update({"font.family": "sans-serif", "font.size": 8,
                         "axes.edgecolor": _AXIS, "axes.labelcolor": _INK2,
                         "xtick.color": _INK2, "ytick.color": _INK2,
                         "text.color": _INK})
    fig, axes = plt.subplots(2, 2, figsize=(10, 8.6),
                             gridspec_kw={"height_ratios": [1.5, 1]})

    for ax, data, title in (
        (axes[0][0], observed, "Unique fragments per spot (observed)"),
        (axes[0][1], corrected, "After channel correction (grey = masked)"),
    ):
        im = ax.imshow(data, cmap=cmap, vmin=0, vmax=vmax, interpolation="nearest",
                       aspect="equal")
        ax.set_title(title, fontsize=9, fontweight="bold", loc="left")
        ax.set_xlabel("array column")
        ax.set_ylabel("array row")
        cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
        cb.set_label("log10(1 + unique fragments)", color=_INK2)
        cb.outline.set_edgecolor(_AXIS)

    floor = 0.01
    for ax, key, name in ((axes[1][0], "rows", "row"), (axes[1][1], "cols", "column")):
        chans = fit[key]
        ax.axhspan(p["low_eff"], p["high_eff"], color="#f3f3f3", zorder=0)
        ax.axhline(1.0, color=_AXIS, linewidth=1, zorder=1)
        labels = []
        for status, (color, marker, _label) in _MARK.items():
            xs = [ch["index"] for ch in chans if ch["status"] == status]
            ys = [max(floor, ch["efficiency"]) for ch in chans if ch["status"] == status]
            if not xs:
                continue
            hollow = status == "unresolved"
            ax.scatter(xs, ys, s=14 if status == "ok" else 46, marker=marker,
                       facecolors="none" if hollow else color,
                       edgecolors=color if hollow else "white",
                       linewidths=1.2 if hollow else 0.8, zorder=3)
            if status in FLAGGED:
                labels += [(x, y, status) for x, y in zip(xs, ys)]
        for x, y, status in labels[:8]:           # direct labels for the few that matter
            ax.annotate(f"{name} {x}: {status}", (x, y), xytext=(5, 6),
                        textcoords="offset points", fontsize=7, color=_INK)
        ax.set_yscale("log")
        ax.set_ylim(floor * 0.8, max(4.0, max((ch["efficiency"] or 1) for ch in chans) * 1.5))
        ax.set_yticks([0.01, 0.1, 0.5, 1, 2])
        ax.set_yticklabels(["≤0.01", "0.1", "0.5", "1", "2"])
        ax.minorticks_off()
        ax.set_xlim(-1, len(chans))
        ax.set_xlabel(f"array {name} (channel)")
        ax.set_ylabel("relative efficiency")
        ax.set_title(f"{name.capitalize()} channels", fontsize=9, fontweight="bold", loc="left")
        ax.grid(axis="y", color=_GRID, linewidth=0.6, zorder=0)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)

    present = {ch["status"] for key in ("rows", "cols") for ch in fit[key]}
    handles = [
        Line2D([], [], linestyle="none", marker=marker, markersize=6,
               markerfacecolor="none" if status == "unresolved" else color,
               markeredgecolor=color if status == "unresolved" else "white", label=label)
        for status, (color, marker, label) in _MARK.items() if status in present
    ]
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False,
               fontsize=8)
    fig.tight_layout(rect=(0, 0.035, 1, 1))
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return True


# ── entry point ───────────────────────────────────────────────────────────────

def run(whitelist: str | None, out_dir: Path, *, layout_path: str | None = None,
        counts_path: str | None = None, fragments: str | None = None,
        tissue_positions: str | None = None, in_tissue_only: bool = False,
        params: dict | None = None, plot: bool = True,
        bc2_len: int | None = None) -> dict:
    layout = load_layout(whitelist, layout_path, bc2_len)
    print(f"[channel_qc] layout: {layout.describe()}")

    barcode_counts, source = load_barcode_counts(out_dir, fragments, counts_path)
    if not barcode_counts:
        raise FileNotFoundError(
            "no barcode_counts.tsv or fragments.tsv.gz to count fragments from")
    counts, info = count_matrix(layout, barcode_counts)
    info["counts_source"] = source
    print(f"[channel_qc] {info['unique_fragments_on_array']:,} unique fragments on "
          f"{info['spots_with_fragments']:,} of {len(layout):,} spots (from {source})")
    if info["unique_fragments_on_array"] == 0:
        raise ValueError("no fragment barcode matches the layout: check the whitelist/layout")

    in_tissue = None
    if tissue_positions and Path(tissue_positions).exists():
        pos = read_tissue_positions(tissue_positions)
        in_tissue = {bc for bc, rec in pos.items() if rec["in_tissue"] in ("1", "true", "True")}
    use = None
    if in_tissue_only:
        if in_tissue is None:
            raise ValueError("--in-tissue-only needs --tissue-positions")
        use = [[layout.barcode_at(r, c) in in_tissue for c in range(layout.n_cols)]
               for r in range(layout.n_rows)]
    info["estimation_spots"] = "in_tissue" if in_tissue_only else "all"

    fit = fit_channels(counts, use, params)
    report = write_outputs(out_dir, layout, fit, counts, in_tissue, info)

    print(f"[channel_qc] {report['channels_assessed']} of {report['channels_total']} channels "
          f"assessed; flagged: {report['channels_flagged']} "
          f"(failed {report['channels_failed']}), unresolved {report['channels_unresolved']}"
          + ("" if fit["converged"] else "  [did not converge]"))
    for rec in report["flagged"]:
        extra = ""
        if rec["status"] == "partial":
            extra = (f", positions {rec['partial_start']}-{rec['partial_end']} "
                     f"at {rec['partial_efficiency']:.2f}")
        print(f"[channel_qc]   {rec['axis']} {rec['index']} "
              f"({rec['channel_barcode'] or 'no single barcode'}): {rec['status']}, "
              f"efficiency {rec['efficiency']:.3f}{extra} -> {rec['handling']}")
    print(f"[channel_qc] written: {out_dir / 'channel_qc.json'}, channel_qc.csv, "
          f"channel_factors.csv")

    if plot:
        if plot_channel_qc(out_dir / "channel_qc.png", layout, fit, counts):
            print(f"[channel_qc] figure: {out_dir / 'channel_qc.png'}")
        else:
            print("[channel_qc] matplotlib not available: figure skipped")
    return report


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--whitelist", default=None, help="Barcode whitelist (BC2+BC1 per line)")
    ap.add_argument("--layout", default=None, help="Explicit layout file (barcode,row,col)")
    ap.add_argument("--bc2-len", type=int, default=None,
                    help="Length of the first barcode block (default: half the barcode)")
    ap.add_argument("--out-dir", required=True, help="Output directory (the run's outs/)")
    ap.add_argument("--counts", default=None,
                    help="barcode_counts.tsv from step 3 (default: <out-dir>/barcode_counts.tsv)")
    ap.add_argument("--fragments", default=None,
                    help="fragments.tsv.gz, used when there is no counts table "
                         "(default: <out-dir>/fragments.tsv.gz)")
    ap.add_argument("--tissue-positions", default=None,
                    help="tissue_positions.csv: reports how many tissue spots are affected")
    ap.add_argument("--in-tissue-only", action="store_true",
                    help="Estimate from in-tissue spots only (default: all spots with signal)")
    ap.add_argument("--no-plot", action="store_true", help="Skip channel_qc.png")
    for name, value in PARAMS.items():
        ap.add_argument(f"--{name.replace('_', '-')}", type=type(value), default=value,
                        help=f"(default: {value})")
    args = ap.parse_args()
    if not args.whitelist and not args.layout:
        ap.error("give --whitelist and/or --layout")

    params = {name: getattr(args, name) for name in PARAMS}
    try:
        run(args.whitelist, Path(args.out_dir), layout_path=args.layout,
            counts_path=args.counts, fragments=args.fragments,
            tissue_positions=args.tissue_positions,
            in_tissue_only=args.in_tissue_only, params=params, plot=not args.no_plot,
            bc2_len=args.bc2_len)
    except (ValueError, OSError) as exc:
        print(f"[channel_qc] error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
