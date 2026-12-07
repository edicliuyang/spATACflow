#!/usr/bin/env python
"""Detection and correction of injected artifacts over a grid of severities (Module 4).

Artifacts with known truth are injected into fragments and the artifact module
is run on the result, exactly as in a pipeline run.  The fragments are either

  synthetic   an array with known domains (default), or
  real        a fragment file with its spot table, e.g. of a good sample:
              --fragments outs/fragments.tsv.gz --spots outs/qc/spot_qc.tsv
              (columns barcode, array_row, array_col, in_tissue).

Grid (one artifact type at a time, `--repeats` random placements each)

  clean        nothing injected: every flagged channel is a false call
  depletion    2 channels keep 80 ... 5 % of their fragments
  enrichment   2 channels are 1.5 ... 5 times deeper than the rest
  partial      2 channels lose 80 % over 25 ... 75 % of their length
  leakage      1 ... 20 % of the fragments are copied along a row or column
  dropout      1 ... 20 % of the spots lose nearly all fragments

Per cell of the grid: channels flagged by the efficiency test (4.1), by the
stripe test (4.2) and acted on by the correction model (4.4), scored against the
injected channels; the error of the estimated efficiency; and for leakage the
excess of exactly shared fragments and its enrichment along rows and columns.

    python benchmarks/artifact_grid.py --out artifact_grid.tsv [--size 40] [--repeats 3]
"""
from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from spatacflow.artifacts import simulation as sim  # noqa: E402
from spatacflow.artifacts.run import run_artifacts  # noqa: E402

GRID = (
    [("clean", None)]
    + [("depletion", d) for d in (0.2, 0.35, 0.5, 0.7, 0.95)]
    + [("enrichment", e) for e in (1.5, 2.0, 3.0, 5.0)]
    + [("partial", f) for f in (0.25, 0.5, 0.75)]
    + [("leakage", v) for v in (0.01, 0.05, 0.1, 0.2)]
    + [("dropout", v) for v in (0.01, 0.05, 0.2)]
)


def spec_for(kind: str, level, n_rows: int, n_cols: int, seed: int) -> sim.ArtifactSpec:
    kw = dict(seed=seed)
    if kind == "depletion":
        kw.update(n_depleted=2, depletion=level)
    elif kind == "enrichment":
        kw.update(n_enriched=2, enrichment=level)
    elif kind == "partial":
        kw.update(n_partial=2, partial_depletion=0.8, partial_fraction=level)
    elif kind == "leakage":
        kw.update(leakage=level)
    elif kind == "dropout":
        kw.update(dropout=level)
    return sim.random_spec(n_rows, n_cols, **kw)


def called(records, extra=()) -> pd.DataFrame:
    cols = ["axis", "index", *extra]
    return pd.DataFrame([{c: r.get(c) for c in cols} for r in records], columns=cols)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fragments", type=Path, help="real fragment file to inject into")
    ap.add_argument("--spots", type=Path, help="spot table of the real fragments")
    ap.add_argument("--size", type=int, default=40, help="rows = columns of the synthetic array")
    ap.add_argument("--domains", type=int, default=4)
    ap.add_argument("--mean-fragments", type=float, default=2500.0)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--method", default="nb", choices=["nb", "robust"])
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", type=Path, help="write the per-run table")
    args = ap.parse_args()

    if args.fragments:
        if not args.spots:
            ap.error("--fragments needs --spots")
        from spatacflow.utils.io import read_fragments

        spots = pd.read_csv(args.spots, sep=None, engine="python", dtype={"barcode": str})
        spots = spots.sort_values(["array_row", "array_col"], kind="stable").reset_index(drop=True)
        spots = spots.drop(columns=[c for c in ("fragments",) if c in spots.columns])
        frags = read_fragments(args.fragments, barcodes=list(spots["barcode"]))
        source = f"{args.fragments} ({len(frags):,} fragments)"
    else:
        frags, spots, _ = sim.synthetic_dataset(args.size, args.size, n_domains=args.domains,
                                                mean_fragments=args.mean_fragments, seed=args.seed)
        source = f"synthetic {args.size} x {args.size} array ({len(frags):,} fragments)"
    n_rows, n_cols = int(spots["array_row"].max()) + 1, int(spots["array_col"].max()) + 1
    print(f"{source}; {int((spots['in_tissue'] > 0).sum()):,} tissue spots; "
          f"correction method: {args.method}")

    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        for kind, level in GRID:
            for rep in range(1 if kind == "clean" else args.repeats):
                spec = spec_for(kind, level, n_rows, n_cols, seed=args.seed * 1000 + rep)
                f2, truth_ch, truth_sp = sim.inject(frags, spots, spec)
                res = run_artifacts(None, spots.copy(), Path(tmp) / "run", frags=f2, plot=False,
                                    method=args.method, log=lambda *a, **k: None)
                s = res["summary"]
                model = pd.read_csv(Path(tmp) / "run" / "channel_model.tsv", sep="\t")
                calls = {
                    "efficiency": called(s["channels"]["flagged"], ("efficiency",)),
                    "stripes": called(s["stripes"]["flagged"]),
                    "model": model.loc[model["action"] != "none", ["axis", "index", "efficiency"]],
                }
                calls["any"] = pd.concat([c[["axis", "index"]] for c in calls.values()]
                                         ).drop_duplicates()
                row = {"artifact": kind, "level": level, "repeat": rep,
                       "injected": len(truth_ch)}
                for name, table in calls.items():
                    sc = sim.score_channel_calls(truth_ch, table, n_rows, n_cols)
                    row[f"{name}_found"] = sc["true_positives"]
                    row[f"{name}_false"] = sc["false_positives"]
                    if name == "model" and "efficiency_log_error_median" in sc:
                        row["efficiency_log_error"] = round(sc["efficiency_log_error_median"], 3)
                leak = s.get("leakage") or {}
                enr = leak.get("enrichment") or {}
                row.update(excess_shared=leak.get("excess_fraction_of_fragments"),
                           sharing_same_row=enr.get("same_row"), sharing_same_col=enr.get("same_col"))
                if kind == "dropout":
                    spot = res["spots"].merge(truth_sp[["barcode", "dropped"]], on="barcode")
                    tissue = spots.set_index("barcode")["in_tissue"].reindex(spot["barcode"]).to_numpy() > 0
                    hit = (spot["dropped"].to_numpy() > 0) & tissue
                    if "depth_residual_z" in spot.columns and hit.any():
                        row["dropped_spots_found"] = round(
                            float((spot["depth_residual_z"].to_numpy()[hit] < -4).mean()), 3)
                rows.append(row)

    table = pd.DataFrame(rows)
    num = [c for c in table.columns if c not in ("artifact", "level", "repeat")]
    summary = table.groupby(["artifact", "level"], sort=False, dropna=False)[num].mean(numeric_only=True)
    with pd.option_context("display.width", 250, "display.max_columns", 30,
                           "display.float_format", "{:.3g}".format):
        print("\nmeans over repeats (found / false: channels per run)")
        print(summary.dropna(axis=1, how="all").to_string())
    if args.out:
        table.to_csv(args.out, sep="\t", index=False)
        print(f"\nwritten: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
