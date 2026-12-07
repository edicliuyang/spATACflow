#!/usr/bin/env python3
"""Compare a fragment file with the fragments that were simulated.

    python benchmarks/compare_fragments.py --truth sim/fragments.tsv.gz \
        --observed sim/results/outs/fragments.tsv.gz [--out comparison.json]

A fragment is identified by (contig, start, end, barcode).  Observed fragments
that are not in the truth are matched once more on one end only, which shows
where an error comes from: the R1 end (start or end, depending on strand) is
set by read 1, the other end by the genomic tail of read 2.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

COLS = ["chrom", "start", "end", "barcode", "count"]


def read(path) -> pd.DataFrame:
    df = pd.read_csv(path, sep="\t", header=None, comment="#", names=COLS,
                     dtype={"chrom": str, "barcode": str})
    df["count"] = df["count"].fillna(1).astype(int)
    df["barcode"] = df["barcode"].str.replace(r"-\d+$", "", regex=True)
    return df


def compare(truth: pd.DataFrame, obs: pd.DataFrame) -> dict:
    key = ["chrom", "start", "end", "barcode"]
    both = truth.merge(obs, on=key, how="outer", suffixes=("_truth", "_obs"), indicator=True)
    exact = both[both["_merge"] == "both"]
    missing = both[both["_merge"] == "left_only"]
    extra = both[both["_merge"] == "right_only"]
    out = {
        "truth_fragments": int(len(truth)), "observed_fragments": int(len(obs)),
        "truth_read_pairs": int(truth["count"].sum()),
        "observed_read_pairs": int(obs["count"].sum()),
        "exact": int(len(exact)),
        "recall": len(exact) / max(len(truth), 1),
        "precision": len(exact) / max(len(obs), 1),
        "exact_with_same_read_pairs": int((exact["count_truth"] == exact["count_obs"]).sum()),
        "read_pairs_recovered_in_exact": int(exact["count_obs"].sum()),
        "missing": int(len(missing)), "extra": int(len(extra)),
    }
    # extra fragments: same barcode with one end right and the other shifted?
    if len(extra) and len(missing):
        e = extra[key]
        m = missing[key]
        for side, other in (("start", "end"), ("end", "start")):
            j = e.merge(m, on=["chrom", side, "barcode"], suffixes=("_obs", "_truth"))
            shift = (j[f"{other}_obs"] - j[f"{other}_truth"]).to_numpy()
            near = shift[np.abs(shift) <= 40]
            values, counts = np.unique(near, return_counts=True)
            top = sorted(zip(counts.tolist(), values.tolist()), reverse=True)[:12]
            out[f"extra_with_same_{side}"] = int(len(near))
            out[f"shift_of_{other}_when_{side}_is_right"] = {str(v): c for c, v in top}
        wrong_bc = e.merge(m, on=["chrom", "start", "end"], suffixes=("_obs", "_truth"))
        out["extra_with_another_barcode"] = int(len(wrong_bc))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--truth", required=True)
    ap.add_argument("--observed", required=True)
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    res = compare(read(args.truth), read(args.observed))
    text = json.dumps(res, indent=2)
    print(text)
    if args.out:
        Path(args.out).write_text(text + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
