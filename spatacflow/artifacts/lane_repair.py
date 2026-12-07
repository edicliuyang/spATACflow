"""Lane repair: an extra fragment file in which failed and weak channels are filled.

Optional and off by default (`artifact.lane_repair`).  A failed microfluidic
channel leaves one array row or column without fragments, a weak one with too
few.  This module writes a second, *repaired* fragment file in which the spots
of such lanes carry fragments copied from the spots beside them.  The measured
files are never changed, every repaired spot is listed, and the pipeline's own
statistics (QC, peaks, matrices, domains, tests) keep using measured data.

Rule
----
  lanes        from artifacts/channel_qc.tsv, the conservative two-sided test:
                 failed    every spot of the lane is filled
                 low       every spot is topped up
                 partial   the spots of the depleted stretch (partial_start to
                           partial_end, both included): filled when the
                           stretch delivers under 10 %, else topped up
               `high`, `unresolved` and `insufficient` lanes and enriched
               stretches are left as measured.  `artifact.lane_repair_fill`
               selects the classes; [failed] is the rule of version 0.6.0.
  donor lanes  the nearest lane on each side with status `ok` and an
               efficiency estimate inside the low/high limits.  Both must
               exist, with at most `max_gap` lanes between them.
  donor spots  the spot at the same position in each donor lane.  An effect of
               the crossing lane is shared by donor and recipient, so that
               lane is not interpolated, unless it differs between the two
               (a recipient outside and a donor inside a repaired stretch):
               then both axes are interpolated.  Where two repaired lanes
               cross, the four corner spots are used, weights multiplied.
               With tissue calls, a donor on the other side of the tissue
               edge is left out and the others carry its weight.
  weights      linear by distance: w_left = d_right / (d_left + d_right)
  filled spot  purely imputed: every donor fragment is copied with probability
               w, and the spot's own few fragments are left out of the repaired
               file (they stay in the measured file).  A spot of a failed lane
               that still has real depth keeps its fragments instead
               (`kept_measured`).
  topped-up    the spot's own lines are written unchanged; every donor
               fragment is copied with probability w x share.  The share
               raises the spot to the smaller of two estimates of its full
               depth: its own depth divided by the efficiency of the lane,
               and the depth interpolated from its neighbours.  That is the
               missing part of the lane (1 - efficiency) where the two agree
               and less elsewhere; a spot as deep as its neighbours gets
               nothing.  A copy that falls on a fragment the spot already has
               is skipped.
  efficiency   of a weak lane: the estimate of the channel test, or the median
               over the lane's spots of measured / interpolated depth when
               that is smaller (the test reports the cautious one of two
               one-sided estimates).  A weak lane that delivers under 10 % of
               its donor lanes is filled like a failed one.
  drawing      a keyed hash of the seed, the fragment, the donor and the
               recipient: reproducible, independent of the file order and of
               the number of threads.

Every other line is written unchanged, so the repaired file is sorted like the
input and can be indexed.

What the repaired file is not
-----------------------------
Copied fragments are exact copies of fragments of neighbouring spots.  A filled
spot is not a measurement and resembles its neighbours by construction.  Use
the repaired file for maps and for a deliberate second run; never mix it into
the statistics of the measured run.

Outputs (in <outs>/lane_repair/)
--------------------------------
  fragments_repaired.tsv.gz          all fragments, lanes repaired (+ .tbi
                                     when bgzip and tabix are available)
  fragments_tissue_repaired.tsv.gz   the same, spots under tissue only (when
                                     there are tissue calls)
  lane_repair.tsv                    one line per spot of a selected lane
  lane_repair.json                   lanes, donors, totals, settings
  lane_repair.png                    measured map next to the repaired map

Outside the pipeline:

    python -m spatacflow.artifacts.lane_repair --outs-dir <run>/outs
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
import math
import os
import shutil
import statistics
import subprocess
import sys
from pathlib import Path

MODULE_VERSION = 3            # of the rule: part of the stage's settings

OUT_DIRNAME = "lane_repair"
FRAGMENTS_FILE = "fragments_repaired.tsv.gz"
TISSUE_FILE = "fragments_tissue_repaired.tsv.gz"
TABLE_FILE = "lane_repair.tsv"
REPORT_FILE = "lane_repair.json"
FIGURE_FILE = "lane_repair.png"

CHANNEL_TABLE = "channel_qc.tsv"            # written by the artifact module
SPOT_TABLE = "channel_efficiency.tsv"

FILL = ("failed", "low", "partial")         # lane classes that can be selected
MAX_GAP = 3                   # lanes between the two donor lanes, at most

# Limits of the channel test (artifacts/channel_qc.py PARAMS): a stretch under
# DEAD_BELOW is filled like a failed lane, and a donor's efficiency estimate
# has to lie inside LOW_EFF..HIGH_EFF.
DEAD_BELOW = 0.10
LOW_EFF, HIGH_EFF = 0.67, 1.50

# A weak lane is also measured against its donor lanes (median over its spots of
# measured / interpolated depth) when at least this many spots can be compared.
OBSERVED_MIN_SPOTS = 5

# A spot of a failed lane keeps its own fragments when it is plainly not dead:
LIVE_FRACTION = 0.10          # of the interpolated depth
LIVE_RESIDUE_FACTOR = 3.0     # times the median count of the failed lane or stretch
LIVE_MIN_COUNT = 20           # fragments

IMPUTED, TOPPED_UP, KEPT, NOT_REPAIRED = "imputed", "topped_up", "kept_measured", "not_repaired"

NOTE = ("Filled spots are imputed, not measured: their fragments are copies of fragments of "
        "neighbouring spots, and topped-up spots carry such copies next to their own "
        "fragments. Every statistic of this run (QC, peaks, matrices, domains, tests) uses "
        "measured data only. Use the repaired files for maps or for a deliberate second "
        "run, and say so where the results are shown.")


# ── inputs ────────────────────────────────────────────────────────────────────

def _number(text) -> float | None:
    if text is None or text == "" or text == "NA":
        return None
    try:
        value = float(text)
    except ValueError:
        return None
    return None if math.isnan(value) else value


def make_lane(index: int, status: str = "ok", efficiency: float | None = 1.0, *,
              start: int | None = None, end: int | None = None,
              stretch_efficiency: float | None = None) -> dict:
    """One channel as lane repair reads it from channel_qc.tsv."""
    return {"index": index, "status": status, "efficiency": efficiency, "start": start,
            "end": end, "stretch_efficiency": stretch_efficiency}


def read_spots(artifacts_dir: Path) -> dict:
    """Barcodes, counts and channel calls of the artifact module, laid out on the array."""
    artifacts_dir = Path(artifacts_dir)
    cells: dict = {}
    with open(artifacts_dir / SPOT_TABLE, newline="") as fh:
        for rec in csv.DictReader(fh, delimiter="\t"):
            r, c = int(float(rec["array_row"])), int(float(rec["array_col"]))
            cells[(r, c)] = (rec["barcode"], int(_number(rec.get("fragments")) or 0))
    if not cells:
        raise ValueError(f"{artifacts_dir / SPOT_TABLE} has no spots")
    n_rows = max(r for r, _ in cells) + 1
    n_cols = max(c for _, c in cells) + 1
    if len(cells) != n_rows * n_cols:
        raise ValueError(f"{artifacts_dir / SPOT_TABLE} lists {len(cells)} spots, not a full "
                         f"{n_rows}x{n_cols} array")
    lanes = {"row": [make_lane(i, "insufficient", None) for i in range(n_rows)],
             "col": [make_lane(i, "insufficient", None) for i in range(n_cols)]}
    with open(artifacts_dir / CHANNEL_TABLE, newline="") as fh:
        for rec in csv.DictReader(fh, delimiter="\t"):
            axis, index = rec["axis"], int(float(rec["index"]))
            if axis not in lanes or not 0 <= index < len(lanes[axis]):
                raise ValueError(f"{artifacts_dir / CHANNEL_TABLE} names {axis} {index}, which "
                                 f"is not on the {n_rows}x{n_cols} array")
            start, end = _number(rec.get("partial_start")), _number(rec.get("partial_end"))
            lanes[axis][index] = make_lane(
                index, rec["status"], _number(rec.get("efficiency")),
                start=None if start is None else int(start),
                end=None if end is None else int(end),
                stretch_efficiency=_number(rec.get("partial_efficiency")))
    return {
        "n_rows": n_rows, "n_cols": n_cols,
        "barcode": [[cells[(r, c)][0] for c in range(n_cols)] for r in range(n_rows)],
        "counts":  [[cells[(r, c)][1] for c in range(n_cols)] for r in range(n_rows)],
        "lanes": lanes,
    }


# ── the plan: which spots get fragments from which ────────────────────────────

def classify(lane: dict, fill=FILL) -> dict:
    """What lane repair does with one lane.

    need   None, "dead" (filled) or "weak" (topped up)
    eff    the share the lane (or its stretch) still delivers: 0 for dead
    start, end   the stretch a need applies to (None: the whole lane)
    donor  may the lane give fragments to its neighbours
    why    for a lane that is flagged but left alone, or ok but not a donor
    """
    status, e = lane["status"], lane.get("efficiency")
    out = {"need": None, "eff": None, "start": None, "end": None, "donor": False, "why": ""}
    if status == "ok":
        out["donor"] = e is None or LOW_EFF <= e <= HIGH_EFF
        if not out["donor"]:
            out["why"] = (f"status ok, but its efficiency estimate ({e:.2f}) is outside "
                          f"{LOW_EFF}-{HIGH_EFF}: not used as a donor")
    elif status == "failed":
        if "failed" in fill:
            out.update(need="dead", eff=0.0)
        else:
            out["why"] = "failed lanes are not selected (lane_repair_fill)"
    elif status == "low":
        if "low" not in fill:
            out["why"] = "low lanes are not selected (lane_repair_fill)"
        elif e is None or e >= 1.0:
            out["why"] = "no efficiency estimate below 1"
        elif e < DEAD_BELOW:
            out.update(need="dead", eff=0.0)
        else:
            out.update(need="weak", eff=e)
    elif status == "partial":
        pe, a, b = lane.get("stretch_efficiency"), lane.get("start"), lane.get("end")
        if "partial" not in fill:
            out["why"] = "partial lanes are not selected (lane_repair_fill)"
        elif pe is None or a is None or b is None:
            out["why"] = "no stretch recorded for this partial lane"
        elif pe >= 1.0:
            out["why"] = f"its flagged stretch is enriched ({pe:.2f}x), not depleted"
        elif pe < DEAD_BELOW:
            out.update(need="dead", eff=0.0, start=a, end=b)
        else:
            out.update(need="weak", eff=pe, start=a, end=b)
    else:
        out["why"] = f"status {status}: left as measured, not used as a donor"
    return out


def axis_weights(usable: list, i: int, max_gap: int = MAX_GAP):
    """Donor lanes and weights for lane i: ([(lane, weight), (lane, weight)], None),
    or (None, reason) when the lane cannot be repaired.  `usable` says per lane
    whether it may be a donor."""
    left = next((j for j in range(i - 1, -1, -1) if usable[j]), None)
    right = next((j for j in range(i + 1, len(usable)) if usable[j]), None)
    if left is None and right is None:
        return None, "no usable lane on either side"
    if left is None or right is None:
        return None, (f"a usable lane on one side only "
                      f"(none {'below' if left is None else 'above'} index {i})")
    between = right - left - 1
    if between > max_gap:
        return None, (f"the nearest usable lanes ({left} and {right}) have "
                      f"{between} lanes between them (more than {max_gap})")
    d_left, d_right = i - left, right - i
    return [(left, d_right / (d_left + d_right)), (right, d_left / (d_left + d_right))], None


def top_up_share(measured: float, expected: float, efficiency: float) -> float:
    """The part of the interpolated depth copied into a spot of a weak lane.

    Two estimates of the spot's full depth are at hand: its own depth divided
    by the efficiency of the lane, and the depth interpolated from its
    neighbours.  The spot is raised to the smaller one, so it gets the lane's
    missing share (1 - efficiency) when the two agree and less when they do
    not: nothing when it is as deep as its neighbours already, little when it
    has few fragments of its own.
    """
    if expected <= 0 or measured <= 0 or not 0 < efficiency < 1:
        return 0.0
    q = measured / expected
    return max(0.0, min(q * (1.0 - efficiency) / efficiency, 1.0 - q))


def plan_repair(spots: dict, *, fill=FILL, max_gap: int = MAX_GAP,
                tissue: set | None = None) -> dict:
    """Decide, for every spot of a selected lane, where its fragments come from.

    tissue   barcodes under tissue, when that is known: a donor spot on the
             other side of the tissue edge is then left out.

    Returns {"lanes": [...], "left": [...], "spots": [...]}.  A spot record holds
    barcode, row, col, lane (text), status, reason, donors [(barcode, weight)],
    share (the part of the interpolated depth that is copied: 1 for a filled
    spot), lane_share (1 - efficiency), measured and expected (interpolated)
    counts, in_tissue and tissue_edge (a donor across the edge was left out).
    """
    n_r, n_c = spots["n_rows"], spots["n_cols"]
    counts, barcode = spots["counts"], spots["barcode"]
    length = {"row": n_c, "col": n_r}                 # positions along a lane
    cls = {axis: [classify(lane, fill) for lane in spots["lanes"][axis]]
           for axis in ("row", "col")}
    usable = {axis: [c["donor"] for c in cls[axis]] for axis in cls}
    weights = {axis: {i: axis_weights(usable[axis], i, max_gap)
                      for i, c in enumerate(cls[axis]) if c["need"]} for axis in cls}

    def state(axis: str, i: int, pos: int):
        """What lane i of an axis needs at a position along it: None or (need, eff)."""
        c = cls[axis][i]
        if not c["need"]:
            return None
        if c["start"] is not None and not c["start"] <= pos <= c["end"]:
            return None
        return c["need"], c["eff"]

    def cell(axis: str, i: int, pos: int) -> int:
        return counts[i][pos] if axis == "row" else counts[pos][i]

    residue_cache: dict = {}

    def residue(axis: str, i: int) -> float:
        """Median count over the positions a lane is repaired at."""
        if (axis, i) not in residue_cache:
            c = cls[axis][i]
            lo = 0 if c["start"] is None else max(0, c["start"])
            hi = length[axis] - 1 if c["end"] is None else min(length[axis] - 1, c["end"])
            vals = [cell(axis, i, p) for p in range(lo, hi + 1)]
            residue_cache[(axis, i)] = statistics.median(vals) if vals else 0.0
        return residue_cache[(axis, i)]

    # 1. where each spot's fragments would come from
    records, pending = [], []
    for r in range(n_r):
        for c in range(n_c):
            s_row, s_col = state("row", r, c), state("col", c, r)
            if s_row is None and s_col is None:
                continue
            names = ([f"row {r}"] if s_row else []) + ([f"col {c}"] if s_col else [])
            here = None if tissue is None else barcode[r][c] in tissue
            rec = {"barcode": barcode[r][c], "row": r, "col": c, "lane": " + ".join(names),
                   "status": NOT_REPAIRED, "reason": "", "donors": [], "share": 0.0,
                   "lane_share": 0.0, "measured": counts[r][c], "expected": 0.0,
                   "in_tissue": here, "tissue_edge": None if tissue is None else False}
            records.append(rec)
            row_w, row_why = weights["row"].get(r, (None, ""))
            col_w, col_why = weights["col"].get(c, (None, ""))
            use_row, use_col = s_row is not None, s_col is not None
            notes, fail = [], None

            # a lane that needs repair here but has no donors: a failed one leaves
            # the spot as it is, a weak one is left alone and the other axis repaired
            for name, st, w, why in ((f"row {r}", s_row, row_w, row_why),
                                     (f"col {c}", s_col, col_w, col_why)):
                if st is not None and w is None:
                    if st[0] == "dead":
                        fail = fail or f"{name}: {why}"
                    else:
                        notes.append(f"{name} not topped up: {why}")
                        if name.startswith("row"):
                            use_row = False
                        else:
                            use_col = False
            if fail is None and not (use_row or use_col):
                fail = "; ".join(notes)

            # an axis that is not interpolated must be in the same state at the
            # donor spots as here; otherwise it is interpolated as well
            if fail is None and use_col and not use_row \
                    and any(state("row", r, cc) != s_row for cc, _ in col_w):
                if row_w is None:
                    fail = (f"a donor spot lies in the repaired part of row {r}, which has "
                            f"no donors itself")
                else:
                    use_row = True
            if fail is None and use_row and not use_col \
                    and any(state("col", c, rr) != s_col for rr, _ in row_w):
                if col_w is None:
                    fail = (f"a donor spot lies in the repaired part of col {c}, which has "
                            f"no donors itself")
                else:
                    use_col = True
            if fail is not None:
                rec["reason"] = fail
                continue

            needs = [(axis, i, pos) for axis, i, pos, st, used in
                     (("row", r, c, s_row, use_row), ("col", c, r, s_col, use_col))
                     if used and st is not None]
            donors = [(rr, cc, wr * wc)
                      for rr, wr in (row_w if use_row else [(r, 1.0)])
                      for cc, wc in (col_w if use_col else [(c, 1.0)])]
            if tissue is not None:
                # a donor on the other side of the tissue edge says nothing about
                # this spot: the donors on its own side carry the whole weight
                same = [d for d in donors if (barcode[d[0]][d[1]] in tissue) == here]
                rec["tissue_edge"] = len(same) < len(donors)
                if not same:
                    rec["reason"] = "no donor spot on the same side of the tissue edge"
                    continue
                total = sum(w for _, _, w in same)
                donors = [(rr, cc, w / total) for rr, cc, w in same]
            rec["expected"] = sum(w * counts[rr][cc] for rr, cc, w in donors)
            pending.append((rec, needs, [(barcode[rr][cc], w) for rr, cc, w in donors], notes))

    # 2. a weak lane is measured against its own donor lanes as well: the median
    # over its spots of measured / interpolated depth.  The channel test reports
    # the cautious one of two one-sided estimates, so a lane can deliver less than
    # the test says.  The smaller number is used, and a lane under DEAD_BELOW is
    # filled like a failed one.
    ratios: dict = {}
    for rec, needs, _, _ in pending:
        if len(needs) == 1 and rec["expected"] > 0 and cls[needs[0][0]][needs[0][1]]["need"] == "weak":
            ratios.setdefault(needs[0][:2], []).append(
                (rec["measured"] / rec["expected"], rec["in_tissue"]))
    for (axis, i), values in ratios.items():
        under = [q for q, on_tissue in values if on_tissue]
        chosen = under if len(under) >= OBSERVED_MIN_SPOTS else [q for q, _ in values]
        if len(chosen) < OBSERVED_MIN_SPOTS:
            continue
        c = cls[axis][i]
        c["observed"] = statistics.median(chosen)
        if c["observed"] < DEAD_BELOW:
            c.update(need="dead", eff=0.0)
        elif c["observed"] < c["eff"]:
            c["eff"] = c["observed"]

    lanes, left = [], []
    for axis in ("row", "col"):
        for i, c in enumerate(cls[axis]):
            lane = spots["lanes"][axis][i]
            if c["need"]:
                donors, reason = weights[axis][i]
                tested = (lane.get("stretch_efficiency") if c["start"] is not None
                          else lane.get("efficiency"))
                seen = c.get("observed")
                note = ""
                if seen is not None and lane["status"] != "failed" and seen < min(tested, 1.0):
                    note = (f"channel test {tested:.2f}, {seen:.2f} of its donor lanes: "
                            + ("filled like a failed lane" if c["need"] == "dead"
                               else "the smaller number is used"))
                lanes.append({
                    "axis": axis, "index": i, "status": lane["status"], "need": c["need"],
                    "efficiency": tested,
                    "observed_efficiency": None if seen is None else round(seen, 4),
                    "efficiency_used": round(c["eff"], 4),
                    "start": c["start"], "end": c["end"], "filled": donors is not None,
                    "donors": [{"index": j, "weight": round(w, 6)} for j, w in donors or []],
                    "reason": reason, "note": note,
                })
            elif c["why"]:
                left.append({"axis": axis, "index": i, "status": lane["status"],
                             "efficiency": lane.get("efficiency"), "why": c["why"]})

    # 3. how much each spot gets
    for rec, needs, names_of, notes in pending:
        states = [(axis, i, state(axis, i, pos)) for axis, i, pos in needs]
        if any(st[0] == "dead" for _, _, st in states):
            floor = max([LIVE_MIN_COUNT] + [LIVE_RESIDUE_FACTOR * residue(axis, i)
                                            for axis, i, st in states if st[0] == "dead"])
            if rec["measured"] >= floor and rec["measured"] >= LIVE_FRACTION * rec["expected"]:
                rec["status"] = KEPT
                notes.append("still has fragments of its own")
            else:
                rec.update(status=IMPUTED, donors=names_of, share=1.0, lane_share=1.0)
        else:
            e = 1.0
            for _, _, st in states:
                e *= st[1]
            rec["lane_share"] = 1.0 - e
            share = top_up_share(rec["measured"], rec["expected"], e)
            if share > 0.0:
                rec.update(status=TOPPED_UP, donors=names_of, share=share)
            else:
                rec["status"] = KEPT
                notes.append("its donor spots have no fragments" if rec["expected"] <= 0
                             else "no fragments of its own to scale up" if rec["measured"] <= 0
                             else "already at the depth of its neighbours")
        rec["reason"] = "; ".join(notes)
    return {"lanes": lanes, "left": left, "spots": records}


def copy_plan(plan: dict) -> tuple[dict, set]:
    """({donor: [(recipient, probability), ...]}, barcodes whose own lines are left out)."""
    copies_from: dict = {}
    for s in plan["spots"]:
        if s["status"] in (IMPUTED, TOPPED_UP):
            for donor, weight in s["donors"]:
                copies_from.setdefault(donor, []).append((s["barcode"], weight * s["share"]))
    drop = {s["barcode"] for s in plan["spots"] if s["status"] == IMPUTED}
    return copies_from, drop


# ── the pass over the fragment file ───────────────────────────────────────────

def keep_fragment(seed_key: bytes, chrom: bytes, start: bytes, end: bytes,
                  donor: bytes, recipient: bytes, threshold: int) -> bool:
    """Deterministic draw: True with probability threshold / 2**64."""
    if threshold >= 1 << 64:
        return True
    digest = hashlib.blake2b(b"\t".join((chrom, start, end, donor, recipient)),
                             digest_size=8, key=seed_key).digest()
    return int.from_bytes(digest, "big") < threshold


def repair_stream(lines, copies_from: dict, drop: set, write, *, seed: int = 0,
                  tissue: set | None = None, write_tissue=None) -> dict:
    """Stream fragment lines (bytes), writing the repaired file through `write`.

    copies_from   {donor barcode: [(recipient barcode, probability), ...]}
    drop          barcodes whose own lines are left out (the filled spots)
    tissue        barcodes also written through `write_tissue`

    Lines with the same chrom and start form a group.  Copies join the group of
    their source line; a group that received copies is written sorted by end
    and barcode, every other group as it was read, so a sorted input gives a
    sorted output.  Two copies with the same coordinates and barcode are merged
    (their read counts added); a copy that falls on a line the recipient already
    has is skipped.  A "-1" style suffix of the barcodes is kept.
    """
    seed_key = str(seed).encode()
    full = 1 << 64
    targets: dict = {}
    counted = {bc.encode() for bc in drop}
    for donor, pairs in copies_from.items():
        counted.add(donor.encode())
        items = []
        for rcp, p in pairs:
            counted.add(rcp.encode())
            threshold = min(full, max(0, int(p * full)))
            if threshold > 0:
                items.append((rcp.encode(), threshold))
        if items:
            targets[donor.encode()] = items
    drop_b = {bc.encode() for bc in drop}
    tissue_b = {bc.encode() for bc in tissue} if tissue is not None else None
    if write_tissue is None:
        tissue_b = None

    stats = {"lines_in": 0, "lines_out": 0, "left_out": 0, "copied": 0, "merged": 0,
             "skipped": 0, "tissue_lines_out": 0}
    copied: dict = {}
    skipped: dict = {}
    seen: dict = {}            # lines read per barcode named in the plan (consistency check)

    def emit(base: bytes, line: bytes) -> None:
        write(line)
        stats["lines_out"] += 1
        if tissue_b is not None and base in tissue_b:
            write_tissue(line)
            stats["tissue_lines_out"] += 1

    key = None
    group: list = []           # (end, barcode as written, barcode, line) of the current group
    copies: dict = {}          # (end, barcode as written) -> [read count, barcode]

    def flush() -> None:
        if copies:
            have = {(end, name) for end, name, _, _ in group}
            chrom, start = key
            for (end, name), (n, base) in copies.items():
                if (end, name) in have:
                    skipped[base] = skipped.get(base, 0) + 1
                    stats["skipped"] += 1
                    continue
                line = b"\t".join((chrom, start, end, name, str(n).encode())) + b"\n"
                group.append((end, name, base, line))
                copied[base] = copied.get(base, 0) + 1
                stats["copied"] += 1
            group.sort(key=lambda item: (len(item[0]), item[0], item[1]))
            copies.clear()
        for _, _, base, line in group:
            emit(base, line)
        group.clear()

    for line in lines:
        if line[:1] == b"#" or not line.strip():
            flush()
            key = None
            write(line)
            if tissue_b is not None:
                write_tissue(line)
            continue
        if line[-1:] != b"\n":
            line += b"\n"
        parts = line.split(b"\t", 4)
        if len(parts) < 4:
            raise ValueError(f"not a fragment line: {line[:80]!r}")
        stats["lines_in"] += 1
        here = (parts[0], parts[1])
        if here != key:
            flush()
            key = here
        end = parts[2]
        name = parts[3].rstrip(b"\r\n")
        bc, suffix = name, b""
        if b"-" in name:
            head, _, tail = name.rpartition(b"-")
            if tail.isdigit():
                bc, suffix = head, b"-" + tail
        if bc in counted:
            seen[bc] = seen.get(bc, 0) + 1
        if bc in drop_b:
            stats["left_out"] += 1
        else:
            group.append((end, name, bc, line))
        pairs = targets.get(bc)
        if pairs:
            try:
                n_reads = int(parts[4].split(b"\t", 1)[0]) if len(parts) > 4 else 1
            except ValueError:
                n_reads = 1
            for rcp, threshold in pairs:
                if keep_fragment(seed_key, parts[0], parts[1], end, bc, rcp, threshold):
                    slot = copies.get((end, rcp + suffix))
                    if slot is None:
                        copies[(end, rcp + suffix)] = [n_reads, rcp]
                    else:
                        slot[0] += n_reads
                        stats["merged"] += 1
    flush()

    stats["copied_per_barcode"] = {bc.decode(): n for bc, n in copied.items()}
    stats["skipped_per_barcode"] = {bc.decode(): n for bc, n in skipped.items()}
    stats["seen"] = {bc.decode(): n for bc, n in seen.items()}
    return stats


def open_fragment_lines(path: Path):
    """Binary line iterator over a plain, gzip or bgzip fragment file."""
    with open(path, "rb") as fh:
        magic = fh.read(2)
    return gzip.open(path, "rb") if magic == b"\x1f\x8b" else open(path, "rb")


class CompressedWriter:
    """Write <path> through bgzip when it is installed (so tabix can index it),
    otherwise through Python's gzip.  The data goes to a temporary name until
    commit(), so an interrupted run leaves no file that looks complete."""

    def __init__(self, path: Path, threads: int = 1):
        self.path = Path(path)
        self.tmp = self.path.with_name(self.path.name + ".tmp")
        self.bgzip = shutil.which("bgzip")
        self._raw = open(self.tmp, "wb")
        if self.bgzip:
            self._proc = subprocess.Popen(
                [self.bgzip, "-c", "-@", str(max(1, int(threads)))],
                stdin=subprocess.PIPE, stdout=self._raw)
            self._fh = self._proc.stdin
        else:
            self._proc = None
            self._gz = gzip.GzipFile(filename="", fileobj=self._raw, mode="wb",
                                     compresslevel=6, mtime=0)
            self._fh = io.BufferedWriter(self._gz, buffer_size=1 << 20)
        self.write = self._fh.write

    def close(self) -> None:
        code = 0
        try:
            self._fh.close()
        finally:
            if self._proc is not None:
                code = self._proc.wait()
            else:
                self._gz.close()
            self._raw.close()
        if code != 0:
            raise RuntimeError(f"bgzip exited with code {code} writing {self.path.name}")

    def abort(self) -> None:
        try:
            self.close()
        except Exception:                                 # noqa: BLE001 - already failing
            pass
        self.tmp.unlink(missing_ok=True)

    def commit(self) -> None:
        os.replace(self.tmp, self.path)

    def index(self) -> bool:
        """tabix index, as the fragment step makes for fragments.tsv.gz.  False when not possible."""
        tbi = self.path.with_name(self.path.name + ".tbi")
        tbi.unlink(missing_ok=True)
        if not (self.bgzip and shutil.which("tabix")):
            return False
        subprocess.run(["tabix", "-f", "-p", "bed", str(self.path)], check=True)
        return tbi.exists()


# ── outputs ───────────────────────────────────────────────────────────────────

def clear_outputs(out_dir: Path) -> None:
    """Remove this module's own files from out_dir (nothing else)."""
    names = [FRAGMENTS_FILE, TISSUE_FILE, TABLE_FILE, REPORT_FILE, FIGURE_FILE]
    names += [n + ".tbi" for n in (FRAGMENTS_FILE, TISSUE_FILE)]
    names += [n + ".tmp" for n in (FRAGMENTS_FILE, TISSUE_FILE, REPORT_FILE)]
    for name in names:
        (Path(out_dir) / name).unlink(missing_ok=True)


def _flag(value) -> str:
    return "NA" if value is None else str(int(bool(value)))


def repaired_depth(s: dict) -> int:
    """Fragments of a spot in the repaired file."""
    if s["status"] == IMPUTED:
        return int(s.get("copied", 0))
    return int(s["measured"]) + int(s.get("copied", 0))


TABLE_COLUMNS = ["barcode", "array_row", "array_col", "lane", "status", "reason", "donors",
                 "fill_fraction", "lane_fill_fraction", "in_tissue", "donor_across_tissue_edge",
                 "measured_fragments", "expected_fragments", "copied_fragments",
                 "skipped_copies", "repaired_fragments"]


def write_table(path: Path, plan: dict) -> None:
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh, delimiter="\t", lineterminator="\n")
        w.writerow(TABLE_COLUMNS)
        for s in plan["spots"]:
            w.writerow([
                s["barcode"], s["row"], s["col"], s["lane"], s["status"], s["reason"],
                ";".join(f"{bc}:{weight:.4f}" for bc, weight in s["donors"]),
                f"{s['share']:.4f}", f"{s['lane_share']:.4f}",
                _flag(s.get("in_tissue")), _flag(s.get("tissue_edge")),
                s["measured"], round(s["expected"], 1), s.get("copied", 0),
                s.get("skipped", 0), repaired_depth(s),
            ])


def _lane_name(lane: dict) -> str:
    return f"{lane['axis']} {lane['index']}"


def summarize(plan: dict, tissue: set | None) -> dict:
    """Totals per lane and overall (fragment counts are added after the pass)."""
    def in_lane(s, lane):
        if s[lane["axis"]] != lane["index"]:
            return False
        if lane["start"] is None:
            return True
        return lane["start"] <= s["col" if lane["axis"] == "row" else "row"] <= lane["end"]

    for lane in plan["lanes"]:
        mine = [s for s in plan["spots"] if in_lane(s, lane)]
        lane["spots"] = len(mine)
        for key, status in (("spots_imputed", IMPUTED), ("spots_topped_up", TOPPED_UP),
                            ("spots_kept_measured", KEPT), ("spots_not_repaired", NOT_REPAIRED)):
            lane[key] = sum(s["status"] == status for s in mine)
        lane["fragments_measured"] = sum(s["measured"] for s in mine)
        lane["fragments_copied"] = sum(s.get("copied", 0) for s in mine)

    spots = plan["spots"]
    repaired = [s for s in spots if s["status"] in (IMPUTED, TOPPED_UP)]

    def count(status):
        return sum(s["status"] == status for s in spots)

    return {
        "lanes_selected":     len(plan["lanes"]),
        "lanes_failed":       sum(lane["need"] == "dead" for lane in plan["lanes"]),
        "lanes_weak":         sum(lane["need"] == "weak" for lane in plan["lanes"]),
        "lanes_repaired":     sum(lane["filled"] for lane in plan["lanes"]),
        "lanes_not_repaired": sum(not lane["filled"] for lane in plan["lanes"]),
        "spots_imputed":      count(IMPUTED),
        "spots_topped_up":    count(TOPPED_UP),
        "spots_kept_measured": count(KEPT),
        "spots_not_repaired":  count(NOT_REPAIRED),
        "spots_repaired_in_tissue": (sum(bool(s["in_tissue"]) for s in repaired)
                                     if tissue is not None else None),
        "spots_tissue_edge": (sum(bool(s["tissue_edge"]) for s in repaired)
                              if tissue is not None else None),
        "lanes_left_as_measured": plan["left"],
    }


def compose_message(report: dict) -> str:
    status = report["status"]
    if status == "no_channel_calls":
        return ("no channel calls (artifacts/channel_qc.tsv): nothing was repaired. Lane "
                "repair needs artifact.detect_channels.")
    if status == "nothing_to_repair":
        return "no failed or weak lanes among the selected classes: nothing to repair."
    lanes = report["lanes"]
    not_done = "; ".join(f"{_lane_name(lane)}, {lane['reason']}"
                         for lane in lanes if not lane["filled"])
    if status == "not_repaired":
        return (f"{len(lanes)} selected lane(s), none repaired: {not_done or 'no spot needed it'}. "
                f"No repaired file was written.")
    names = ", ".join(_lane_name(lane) for lane in lanes if lane["filled"])
    on_tissue = report.get("spots_repaired_in_tissue")
    share = report.get("copied_fraction")
    text = (f"{report['lanes_repaired']} of {report['lanes_selected']} selected lanes repaired "
            f"from the neighbouring lanes ({names}): {report['spots_imputed']:,} spots filled, "
            f"{report['spots_topped_up']:,} topped up"
            + (f" ({on_tissue:,} of them on tissue)" if on_tissue is not None else "")
            + f"; {report['fragments_copied']:,} fragments copied"
            + (f" ({100 * share:.1f}% of the repaired file)." if share is not None else "."))
    if not_done:
        text += f" Not repaired: {not_done}."
    if report.get("spots_kept_measured"):
        text += f" {report['spots_kept_measured']} spot(s) kept as measured."
    return text


# ── figure ────────────────────────────────────────────────────────────────────

def plot_lane_repair(out_path: Path, spots: dict, plan: dict) -> bool:
    """Measured map next to the repaired map.  False if matplotlib is absent."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.colors import LinearSegmentedColormap
        from matplotlib.lines import Line2D
    except ImportError:
        return False
    from spatacflow.artifacts.channel_qc import _AXIS, _INK, _INK2, _SEQ   # ramp of the channel map

    n_r, n_c = spots["n_rows"], spots["n_cols"]
    measured = [[math.log10(1 + v) for v in row] for row in spots["counts"]]
    repaired = [row[:] for row in measured]
    for s in plan["spots"]:
        repaired[s["row"]][s["col"]] = math.log10(1 + repaired_depth(s))
    vmax = max(1.0, max(max(row) for row in measured), max(max(row) for row in repaired))
    cmap = LinearSegmentedColormap.from_list("spatac_seq", _SEQ)

    plt.rcParams.update({"font.family": "sans-serif", "font.size": 8,
                         "axes.edgecolor": _AXIS, "axes.labelcolor": _INK2,
                         "xtick.color": _INK2, "ytick.color": _INK2, "text.color": _INK})
    fig, axes = plt.subplots(1, 2, figsize=(10, 5.4))
    # shape carries the class as well as colour
    marks = {"dead": ("v", "<", _INK, "failed lane, filled"),
             "weak": ("^", ">", "#2370cd", "weak lane, topped up"),
             "none": ("X", "X", "#dc3c3d", "selected lane, not repaired")}
    for ax, data, title in (
        (axes[0], measured, "Unique fragments per spot (measured)"),
        (axes[1], repaired, "After lane repair (repaired spots carry copied fragments)"),
    ):
        im = ax.imshow(data, cmap=cmap, vmin=0, vmax=vmax, interpolation="nearest",
                       aspect="equal")
        ax.set_title(title, fontsize=9, fontweight="bold", loc="left", pad=14)
        ax.set_xlabel("array column")
        ax.set_ylabel("array row")
        ax.set_xlim(-0.5, n_c - 0.5)
        ax.set_ylim(n_r - 0.5, -0.5)
        # lane markers sit just outside the map (above a column, right of a
        # row) so they hide no spot: one coordinate in data units, the other
        # as a fraction of the axes
        for lane in plan["lanes"]:
            col_mark, row_mark, color, _ = marks[lane["need"] if lane["filled"] else "none"]
            if lane["axis"] == "col":
                x, y, marker, frame = lane["index"], 1.016, col_mark, ax.get_xaxis_transform()
            else:
                x, y, marker, frame = 1.016, lane["index"], row_mark, ax.get_yaxis_transform()
            ax.plot([x], [y], marker=marker, markersize=5, color=color, transform=frame,
                    markeredgecolor="white", markeredgewidth=0.5, clip_on=False,
                    linestyle="none", zorder=5)
        cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.05)
        cb.set_label("log10(1 + unique fragments)", color=_INK2)
        cb.outline.set_edgecolor(_AXIS)

    present = {lane["need"] if lane["filled"] else "none" for lane in plan["lanes"]}
    handles = [Line2D([], [], linestyle="none", marker=marks[k][0], markersize=6,
                      markerfacecolor=marks[k][2], markeredgecolor="white", label=marks[k][3])
               for k in ("dead", "weak", "none") if k in present]
    if handles:
        fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False,
                   fontsize=8)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return True


# ── entry points ──────────────────────────────────────────────────────────────

def _file_id(path: Path) -> dict | None:
    try:
        st = Path(path).stat()
    except OSError:
        return None
    return {"path": str(path), "size": st.st_size, "mtime_ns": st.st_mtime_ns}


def _digest(path: Path) -> str | None:
    """Content hash of a small table (None when it cannot be read)."""
    try:
        return hashlib.blake2b(Path(path).read_bytes(), digest_size=16).hexdigest()
    except OSError:
        return None


def _table_digests(artifacts_dir: Path) -> dict:
    return {name: _digest(Path(artifacts_dir) / name) for name in (CHANNEL_TABLE, SPOT_TABLE)}


def _write_report(out_dir: Path, report: dict) -> dict:
    report["message"] = compose_message(report)
    tmp = out_dir / (REPORT_FILE + ".tmp")
    tmp.write_text(json.dumps(report, indent=2) + "\n")
    os.replace(tmp, out_dir / REPORT_FILE)
    return report


def load_report(outs_dir: Path) -> dict | None:
    """lane_repair.json of a run with `current` added: False when the channel
    tables it was made from have changed since.

    The tables are compared by content, so a run folder that was copied or
    moved is still current.  The per-spot table holds the fragment count of
    every barcode: a different fragment file gives different tables."""
    path = Path(outs_dir) / OUT_DIRNAME / REPORT_FILE
    try:
        report = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    made_from = (report.get("source") or {}).get("tables")
    report["current"] = (isinstance(made_from, dict)
                         and made_from == _table_digests(Path(outs_dir) / "artifacts"))
    return report


def run(artifacts_dir: Path, fragments: Path, out_dir: Path | None = None, *,
        tissue: set | None = None, fill=FILL, max_gap: int = MAX_GAP, seed: int = 0,
        threads: int = 1, plot: bool = True, log=print) -> dict:
    """Plan the repair from the channel calls in artifacts_dir and write the
    repaired files to out_dir (default: next to artifacts_dir).  Returns the
    report that is also written to lane_repair.json."""
    artifacts_dir, fragments = Path(artifacts_dir), Path(fragments)
    out_dir = Path(out_dir) if out_dir else artifacts_dir.parent / OUT_DIRNAME
    fill = tuple(fill)
    unknown = [f for f in fill if f not in FILL]
    if unknown:
        raise ValueError(f"lane_repair_fill: unknown class {unknown[0]!r}; one of {', '.join(FILL)}")
    out_dir.mkdir(parents=True, exist_ok=True)
    base = {"version": MODULE_VERSION,
            "params": {"fill": list(fill), "max_gap": max_gap, "seed": seed,
                       "dead_below": DEAD_BELOW, "donor_efficiency": [LOW_EFF, HIGH_EFF],
                       "observed_min_spots": OBSERVED_MIN_SPOTS,
                       "live_fraction": LIVE_FRACTION,
                       "live_residue_factor": LIVE_RESIDUE_FACTOR,
                       "live_min_count": LIVE_MIN_COUNT},
            "source": {"fragments": _file_id(fragments),
                       "tables": _table_digests(artifacts_dir)},
            "note": NOTE}

    if not ((artifacts_dir / CHANNEL_TABLE).exists() and (artifacts_dir / SPOT_TABLE).exists()):
        clear_outputs(out_dir)
        report = _write_report(out_dir, {**base, "status": "no_channel_calls", "lanes": [],
                                         "outputs": {}})
        log(report["message"])
        return report

    spots = read_spots(artifacts_dir)
    plan = plan_repair(spots, fill=fill, max_gap=max_gap, tissue=tissue)
    base["array"] = {"n_rows": spots["n_rows"], "n_cols": spots["n_cols"]}

    if not plan["lanes"]:
        clear_outputs(out_dir)
        report = _write_report(out_dir, {**base, "status": "nothing_to_repair", "lanes": [],
                                         **summarize(plan, tissue), "outputs": {}})
        log(report["message"])
        return report

    for lane in plan["lanes"]:
        what = "filled" if lane["need"] == "dead" else "topped up"
        where = "" if lane["start"] is None else f" (positions {lane['start']}-{lane['end']})"
        if lane["filled"]:
            donors = ", ".join(f"{lane['axis']} {d['index']} (weight {d['weight']:.2f})"
                               for d in lane["donors"])
            log(f"{_lane_name(lane)}{where}: {what} from {donors}"
                + (f" ({lane['note']})" if lane.get("note") else ""))
        else:
            log(f"{_lane_name(lane)}{where}: not repaired, {lane['reason']}")

    copies_from, drop = copy_plan(plan)
    if not copies_from:
        clear_outputs(out_dir)
        write_table(out_dir / TABLE_FILE, plan)
        report = _write_report(out_dir, {
            **base, "status": "not_repaired", "lanes": plan["lanes"],
            **summarize(plan, tissue),
            "outputs": {TABLE_FILE: (out_dir / TABLE_FILE).stat().st_size}})
        log(report["message"])
        return report

    if not fragments.exists():
        raise FileNotFoundError(f"{fragments} not found")
    # From here the folder is being rebuilt: the report goes first and comes
    # back last, so an interrupted run is never taken for a finished one.
    clear_outputs(out_dir)
    writer = CompressedWriter(out_dir / FRAGMENTS_FILE, threads)
    tissue_writer = CompressedWriter(out_dir / TISSUE_FILE, threads) if tissue is not None else None
    try:
        with open_fragment_lines(fragments) as fh:
            stats = repair_stream(
                fh, copies_from, drop, writer.write, seed=seed, tissue=tissue,
                write_tissue=tissue_writer.write if tissue_writer else None)
        writer.close()
        if tissue_writer:
            tissue_writer.close()
    except BaseException:
        writer.abort()
        if tissue_writer:
            tissue_writer.abort()
        raise

    # The plan must describe this fragment file: every donor and every repaired
    # spot has to show the count the artifact module saw.
    count_of = {spots["barcode"][r][c]: spots["counts"][r][c]
                for r in range(spots["n_rows"]) for c in range(spots["n_cols"])}
    planned = set(copies_from) | drop | {rcp for pairs in copies_from.values() for rcp, _ in pairs}
    wrong = sorted(bc for bc in planned if stats["seen"].get(bc, 0) != count_of[bc])
    if wrong:
        writer.tmp.unlink(missing_ok=True)
        if tissue_writer:
            tissue_writer.tmp.unlink(missing_ok=True)
        raise ValueError(
            f"{SPOT_TABLE} does not describe {fragments.name}: {len(wrong)} barcodes have other "
            f"fragment counts (e.g. {wrong[0]}: {stats['seen'].get(wrong[0], 0)} in the file, "
            f"{count_of[wrong[0]]} in the table). Run the artifact module on this fragment "
            f"file again, then lane repair.")

    writer.commit()
    indexed = writer.index()
    if tissue_writer:
        tissue_writer.commit()
        tissue_writer.index()

    for s in plan["spots"]:
        s["copied"] = stats["copied_per_barcode"].get(s["barcode"], 0)
        s["skipped"] = stats["skipped_per_barcode"].get(s["barcode"], 0)
    write_table(out_dir / TABLE_FILE, plan)

    if plot:
        try:
            if not plot_lane_repair(out_dir / FIGURE_FILE, spots, plan):
                log("matplotlib not available, figure skipped")
        except Exception as exc:                          # noqa: BLE001 - a picture only
            log(f"figure skipped ({exc})")

    outputs = {}
    for name in (FRAGMENTS_FILE, FRAGMENTS_FILE + ".tbi", TISSUE_FILE, TISSUE_FILE + ".tbi",
                 TABLE_FILE, FIGURE_FILE):
        if (out_dir / name).exists():
            outputs[name] = (out_dir / name).stat().st_size
    report = _write_report(out_dir, {
        **base, "status": "repaired",
        "lanes": plan["lanes"],
        **summarize(plan, tissue),
        "fragments_in":      stats["lines_in"],
        "fragments_out":     stats["lines_out"],
        "fragments_copied":  stats["copied"],
        "copied_fraction":   round(stats["copied"] / max(stats["lines_out"], 1), 6),
        "copies_merged":     stats["merged"],
        "copies_skipped":    stats["skipped"],
        "measured_fragments_left_out": stats["left_out"],
        "tissue": ({"barcodes": len(tissue), "fragments_out": stats["tissue_lines_out"]}
                   if tissue is not None else None),
        "compression": "bgzip" if writer.bgzip else "gzip",
        "indexed": indexed,
        "outputs": outputs,
    })
    log(report["message"])
    log(f"{stats['lines_in']:,} fragments read, {stats['lines_out']:,} written "
        f"({stats['left_out']:,} measured fragments of filled spots left out, "
        f"{stats['merged']:,} duplicate copies merged, {stats['skipped']:,} copies skipped "
        f"because the spot has that fragment)")
    if not indexed:
        log("bgzip/tabix not found: written with gzip and without an index")
    return report


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="Write a repaired fragment file from the channel calls of a run "
                    "(see the module text for the rule).")
    ap.add_argument("--outs-dir", required=True,
                    help="The run's outs/ (artifacts/channel_qc.tsv, fragments.tsv.gz)")
    ap.add_argument("--fragments", default=None,
                    help="Fragment file (default: <outs-dir>/fragments.tsv.gz)")
    ap.add_argument("--out-dir", default=None,
                    help=f"Output directory (default: <outs-dir>/{OUT_DIRNAME})")
    ap.add_argument("--fill", nargs="+", default=list(FILL), choices=FILL,
                    help="Lane classes to repair (default: all)")
    ap.add_argument("--max-gap", type=int, default=MAX_GAP,
                    help=f"Most lanes between the two donor lanes (default: {MAX_GAP})")
    ap.add_argument("--seed", type=int, default=0, help="Seed of the draw (default: 0)")
    ap.add_argument("--threads", type=int, default=1, help="Threads for bgzip (default: 1)")
    ap.add_argument("--no-plot", action="store_true", help=f"Skip {FIGURE_FILE}")
    args = ap.parse_args(argv)
    outs = Path(args.outs_dir)
    tissue = None
    listed = outs / "spatial" / "tissue_barcodes.txt"
    if listed.exists():
        tissue = {line.strip() for line in listed.read_text().splitlines() if line.strip()}
    try:
        run(outs / "artifacts", Path(args.fragments) if args.fragments
            else outs / "fragments.tsv.gz",
            Path(args.out_dir) if args.out_dir else outs / OUT_DIRNAME, tissue=tissue,
            fill=args.fill, max_gap=args.max_gap, seed=args.seed, threads=args.threads,
            plot=not args.no_plot, log=lambda message: print(f"lane repair: {message}"))
    except (ValueError, OSError, RuntimeError, subprocess.CalledProcessError) as exc:
        print(f"lane repair: error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
