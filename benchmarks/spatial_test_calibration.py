#!/usr/bin/env python
"""Calibration and power of the spatial test (Moran's I) on sparse counts.

An array of spots with unequal depth gets two kinds of features: many without
any spatial structure, at the detection rates of real peaks (a peak is seen in
well under 1% to 15% of the spots), and a few that are several times as
accessible inside one square patch.  The script reports

  calibration   null features called at FDR 0.05, and the share of null
                features with p < 0.01 and p < 0.001 by number of spots with
                signal, for the normal approximation (0 permutations) and for
                the pooled permutation null the pipeline uses;
  power         planted features found, by neighbourhood radius.

    python benchmarks/spatial_test_calibration.py [--rows 30 --cols 30] [--radii 1 2 3 4]

Use it to choose `analysis.spatial_radius` for an array: a radius that covers a
few spot pitches gains power on sparse features as long as structures are
larger than the neighbourhood.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from spatacflow.analysis import spatial_peaks as sp  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rows", type=int, default=30)
    ap.add_argument("--cols", type=int, default=30)
    ap.add_argument("--null", type=int, default=20000, help="features without structure")
    ap.add_argument("--planted", type=int, default=300, help="features with a patch")
    ap.add_argument("--patch", type=float, default=1 / 3, help="patch side as a share of the array")
    ap.add_argument("--fold", type=float, default=4.0, help="accessibility inside the patch")
    ap.add_argument("--radii", type=int, nargs="+", default=[1, 2, 3, 4])
    ap.add_argument("--permutations", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    n = args.rows * args.cols
    spots = pd.DataFrame({"array_row": np.repeat(np.arange(args.rows), args.cols),
                          "array_col": np.tile(np.arange(args.cols), args.rows)})
    mask = np.ones(n, dtype=bool)
    rate = rng.choice([0.004, 0.008, 0.02, 0.05, 0.15], size=args.null, p=[0.3, 0.3, 0.2, 0.15, 0.05])
    depth = rng.lognormal(0, 0.4, n)
    null = sparse.csc_matrix(rng.poisson(np.outer(depth, rate)))
    patch = ((spots["array_row"] < args.rows * args.patch)
             & (spots["array_col"] < args.cols * args.patch)).to_numpy()
    levels = [0.01, 0.03, 0.08]
    rate_t = rng.choice(levels, size=args.planted)
    planted = sparse.csc_matrix(rng.poisson(np.outer(depth * np.where(patch, args.fold, 1.0), rate_t)))
    M = sparse.hstack([null, planted]).tocsr()
    keep = np.asarray((M > 0).sum(axis=0)).ravel() >= 5
    M = M[:, keep]
    truth = np.concatenate([np.zeros(args.null, bool), np.ones(args.planted, bool)])[keep]
    level = np.concatenate([np.zeros(args.null), rate_t])[keep]
    detected = np.asarray((M > 0).sum(axis=0)).ravel()
    print(f"{args.rows} x {args.cols} spots; {M.shape[1]:,} features tested, {truth.sum()} with a "
          f"{int(patch.sum())}-spot patch at {args.fold:g}x")

    def run(permutations, radius):
        table, _ = sp.spatial_features(M, spots, mask, depth=depth, artifact_aware=False,
                                       permutations=permutations, radius=radius, seed=args.seed)
        return table["spatially_variable"].to_numpy(), table["pvalue"].to_numpy()

    print("\ncalibration (radius 2)")
    for permutations in (0, args.permutations):
        sv, pv = run(permutations, 2)
        false = int((sv & ~truth).sum())
        name = "normal approximation" if permutations == 0 else f"{permutations} pooled permutations"
        print(f"  {name}: {sv.sum():,} called, {false:,} of them null "
              f"({false / max(sv.sum(), 1):.1%}); planted found {int((sv & truth).sum())}/{truth.sum()}")
        for lo, hi in ((5, 8), (9, 20), (21, 60), (61, n)):
            m = (detected >= lo) & (detected <= hi) & ~truth
            if m.any():
                print(f"      null features seen in {lo}-{hi} spots ({m.sum():,}): "
                      f"p<0.01 in {np.mean(pv[m] < 0.01):.4f}, p<0.001 in {np.mean(pv[m] < 0.001):.5f}")

    print(f"\npower by neighbourhood radius ({args.permutations} pooled permutations)")
    for radius in args.radii:
        sv, _ = run(args.permutations, radius)
        by = ", ".join(f"{int((sv & truth & np.isclose(level, v)).sum())}/"
                       f"{int((truth & np.isclose(level, v)).sum())} at rate {v:g}" for v in levels)
        print(f"  radius {radius}: {int((sv & truth).sum())}/{truth.sum()} planted found ({by}); "
              f"{int((sv & ~truth).sum())} null features called")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
