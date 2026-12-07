#!/usr/bin/env python3
"""Sequencing saturation and library complexity from the fragment file.

Column 5 of the fragment file is the number of read pairs behind each unique
fragment, which is all that is needed to say what a shallower run would have
found: if every read pair is kept independently with probability f, a fragment
seen k times survives with probability 1 - (1 - f)^k.  So the expected number
of unique fragments at a fraction f of the depth is

    U(f) = sum_k  N_k * (1 - (1 - f)^k)          N_k = fragments seen k times

computed exactly, without drawing random subsamples.  The same sum per barcode
gives the median number of unique fragments per spot at each depth.

    saturation(f) = 1 - U(f) / (f * read pairs)

is the share of read pairs that only repeat a fragment already seen (the
definition Cell Ranger uses).  Depths beyond the actual one (fraction > 1) are
extrapolated with the Lander-Waterman model U = C * (1 - exp(-N / C)), where C,
the library size, is solved from the observed read pairs and unique fragments.
That model assumes equally likely fragments, so it is a lower bound of the
library size and the extrapolated rows are marked.

Read pairs here are those that passed the alignment filters and carry a valid
barcode, not raw reads.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

FRACTIONS = (0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)
EXTRAPOLATED = (1.5, 2.0, 3.0, 5.0)
MAX_K = 256                       # multiplicities above this are treated as MAX_K
MAX_SPOTS_FOR_MEDIAN = 20_000     # barcodes used for the per-spot curve


def estimate_library_size(read_pairs: float, unique: float) -> float | None:
    """Solve unique = C * (1 - exp(-read_pairs / C)) for C (Lander-Waterman)."""
    if unique <= 0 or read_pairs <= 0:
        return None
    if unique >= read_pairs:
        return math.inf                      # no duplicates seen: not estimable
    f = lambda c: c * (1.0 - math.exp(-read_pairs / c)) - unique      # noqa: E731
    lo, hi = unique, unique
    while f(hi) < 0:
        hi *= 2.0
        if hi > unique * 1e9:
            return math.inf
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if f(mid) < 0:
            lo = mid
        else:
            hi = mid
        if hi - lo <= 1e-6 * hi:
            break
    return 0.5 * (lo + hi)


def expected_unique(hist: np.ndarray, fraction: float) -> float:
    """Expected unique fragments when read pairs are kept with probability `fraction`.

    hist[k] = number of fragments seen k times (index 0 unused).
    """
    k = np.arange(len(hist), dtype=np.float64)
    return float(np.sum(hist * (1.0 - np.power(1.0 - fraction, k))))


def saturation_curve(count: np.ndarray, barcode: np.ndarray | None = None,
                     n_barcodes: int | None = None, spot_mask: np.ndarray | None = None,
                     fractions=FRACTIONS, extrapolate=EXTRAPOLATED) -> tuple[list[dict], dict]:
    """Rows of the saturation table and a summary.

    count      read pairs per unique fragment (column 5)
    barcode    integer barcode code per fragment (optional, for the per-spot curve)
    spot_mask  barcodes (by code) that count as spots for the per-spot median;
               default: every barcode with at least one fragment
    """
    count = np.asarray(count)
    k = np.minimum(count, MAX_K).astype(np.int64)
    hist = np.bincount(k, minlength=MAX_K + 1).astype(np.float64)
    total_pairs = float(count.sum())
    unique = float(len(count))

    per_spot = None
    if barcode is not None and len(count):
        n_barcodes = int(n_barcodes if n_barcodes is not None else barcode.max() + 1)
        frag_per_bc = np.bincount(barcode, minlength=n_barcodes)
        chosen = np.flatnonzero(frag_per_bc > 0) if spot_mask is None \
            else np.flatnonzero(np.asarray(spot_mask, dtype=bool))
        if len(chosen) > MAX_SPOTS_FOR_MEDIAN:
            chosen = chosen[np.argsort(frag_per_bc[chosen])[::-1][:MAX_SPOTS_FOR_MEDIAN]]
        if len(chosen):
            remap = np.full(n_barcodes, -1, dtype=np.int64)
            remap[chosen] = np.arange(len(chosen))
            code = remap[barcode]
            ok = code >= 0
            flat = np.bincount(code[ok] * (MAX_K + 1) + k[ok],
                               minlength=len(chosen) * (MAX_K + 1))
            per_spot = flat.reshape(len(chosen), MAX_K + 1).astype(np.float64)
            pairs_per_spot = np.bincount(code[ok], weights=count[ok].astype(np.float64),
                                         minlength=len(chosen))

    library = estimate_library_size(total_pairs, unique)
    ks = np.arange(MAX_K + 1, dtype=np.float64)
    rows = []
    for f in fractions:
        u = expected_unique(hist, f)
        pairs = f * total_pairs
        row = {"fraction": f, "read_pairs": pairs, "unique_fragments": u,
               "saturation": 1.0 - u / pairs if pairs else float("nan"),
               "extrapolated": 0}
        if per_spot is not None:
            spot_u = per_spot @ (1.0 - np.power(1.0 - f, ks))
            row["median_unique_per_spot"] = float(np.median(spot_u))
            row["mean_read_pairs_per_spot"] = float(f * pairs_per_spot.mean())
        rows.append(row)
    if library and math.isfinite(library):
        for f in extrapolate:
            pairs = f * total_pairs
            u = library * (1.0 - math.exp(-pairs / library))
            row = {"fraction": f, "read_pairs": pairs, "unique_fragments": u,
                   "saturation": 1.0 - u / pairs, "extrapolated": 1}
            if per_spot is not None:
                # Each spot is scaled by the library-wide gain: a rough guide only.
                base = float(np.median(per_spot.sum(axis=1)))
                row["median_unique_per_spot"] = base * u / unique if unique else float("nan")
                row["mean_read_pairs_per_spot"] = float(f * pairs_per_spot.mean())
            rows.append(row)

    summary = {
        "read_pairs": int(total_pairs),
        "unique_fragments": int(unique),
        "sequencing_saturation": round(1.0 - unique / total_pairs, 6) if total_pairs else None,
        "duplicate_rate": round(1.0 - unique / total_pairs, 6) if total_pairs else None,
        "mean_read_pairs_per_fragment": round(total_pairs / unique, 4) if unique else None,
        "estimated_library_size": (None if library is None or not math.isfinite(library)
                                   else int(round(library))),
        "library_fraction_sequenced": (None if not library or not math.isfinite(library)
                                       else round(unique / library, 6)),
        "singleton_fraction": round(float(hist[1]) / unique, 6) if unique else None,
        "spots_in_per_spot_curve": 0 if per_spot is None else int(per_spot.shape[0]),
    }
    if library and math.isfinite(library) and total_pairs:
        # Read pairs needed to reach a given saturation under the same model:
        # saturation s  <=>  1 - (C/N)(1 - exp(-N/C)) = s, solved for N.
        def pairs_for(s):
            lo, hi = 1e-9, 1e4
            for _ in range(200):
                mid = 0.5 * (lo + hi)
                if 1.0 - (1.0 - math.exp(-mid)) / mid < s:
                    lo = mid
                else:
                    hi = mid
            return 0.5 * (lo + hi) * library
        summary["read_pairs_for_saturation"] = {
            f"{int(s * 100)}%": int(round(pairs_for(s))) for s in (0.5, 0.7, 0.9)}
    return rows, summary


def write_saturation(path: str | Path, rows: list[dict]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = ["fraction", "read_pairs", "unique_fragments", "saturation",
            "median_unique_per_spot", "mean_read_pairs_per_spot", "extrapolated"]
    with open(path, "wt", newline="\n") as fh:
        fh.write("\t".join(cols) + "\n")
        for r in rows:
            out = []
            for c in cols:
                v = r.get(c)
                if v is None or (isinstance(v, float) and not math.isfinite(v)):
                    out.append("NA")
                elif c in ("read_pairs", "unique_fragments", "median_unique_per_spot",
                           "mean_read_pairs_per_spot"):
                    out.append(f"{v:.1f}")
                elif c == "extrapolated":
                    out.append(str(int(v)))
                else:
                    out.append(f"{v:.6g}")
            fh.write("\t".join(out) + "\n")


def read_barcode_multiplicity(fragments: str | Path, strip_suffix: bool = True):
    """Columns 4 and 5 of a fragment file as (barcode codes, counts, barcode names)."""
    import pandas as pd

    names: list[str] = []
    index: dict[str, int] = {}
    codes, counts = [], []
    reader = pd.read_csv(fragments, sep="\t", header=None, comment="#", usecols=[3, 4],
                         names=["barcode", "count"], dtype={"barcode": "category"},
                         chunksize=5_000_000, engine="c")
    try:
        chunks = list(reader)
    except (ValueError, pd.errors.ParserError):
        # four-column fragment file: every fragment stands for one read pair
        chunks = list(pd.read_csv(fragments, sep="\t", header=None, comment="#", usecols=[3],
                                  names=["barcode"], dtype={"barcode": "category"},
                                  chunksize=5_000_000, engine="c"))
    for chunk in chunks:
        cats = [str(c) for c in chunk["barcode"].cat.categories]
        if strip_suffix:
            cats = [c.rsplit("-", 1)[0] if "-" in c else c for c in cats]
        lut = np.empty(len(cats), dtype=np.int64)
        for i, c in enumerate(cats):
            j = index.get(c)
            if j is None:
                j = index[c] = len(names)
                names.append(c)
            lut[i] = j
        codes.append(lut[chunk["barcode"].cat.codes.to_numpy()])
        if "count" in chunk:
            c = pd.to_numeric(chunk["count"], errors="coerce").fillna(1).to_numpy()
            counts.append(np.maximum(c, 1).astype(np.int64))
        else:
            counts.append(np.ones(len(chunk), dtype=np.int64))
    if not codes:
        return np.zeros(0, np.int64), np.zeros(0, np.int64), names
    return np.concatenate(codes), np.concatenate(counts), names


def run(fragments, out_tsv, out_json=None, spot_barcodes=None) -> dict:
    """Compute and write the saturation table for a fragment file."""
    codes, counts, names = read_barcode_multiplicity(fragments)
    mask = None
    spot_source = "barcodes with fragments"
    if spot_barcodes is not None:
        wanted = set(spot_barcodes)
        mask = np.array([n in wanted for n in names], dtype=bool)
        spot_source = "spots under tissue"
        if not mask.any():
            mask = None
            spot_source = "barcodes with fragments"
    rows, summary = saturation_curve(counts, codes, len(names), mask)
    summary["per_spot_curve_over"] = spot_source
    summary["has_multiplicity_column"] = bool(len(counts) and counts.max() > 1)
    if not summary["has_multiplicity_column"]:
        summary["note"] = ("the fragment file has no read-pair multiplicities (column 5 is "
                           "absent or all 1): saturation cannot be estimated from it")
    write_saturation(out_tsv, rows)
    if out_json:
        Path(out_json).write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fragments", required=True)
    ap.add_argument("--out", required=True, help="saturation.tsv")
    ap.add_argument("--out-json", default=None)
    ap.add_argument("--spot-barcodes", default=None,
                    help="file with one barcode per line (spots under tissue)")
    args = ap.parse_args(argv)
    spots = None
    if args.spot_barcodes and Path(args.spot_barcodes).exists():
        spots = [ln.strip().split("-")[0] for ln in open(args.spot_barcodes) if ln.strip()]
    summary = run(args.fragments, args.out, args.out_json, spots)
    sat = summary.get("sequencing_saturation")
    print(f"[saturation] {summary['unique_fragments']:,} unique fragments from "
          f"{summary['read_pairs']:,} read pairs; saturation "
          f"{'NA' if sat is None else format(sat, '.1%')}; estimated library size "
          f"{summary.get('estimated_library_size')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
