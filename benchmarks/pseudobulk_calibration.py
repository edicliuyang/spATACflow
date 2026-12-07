#!/usr/bin/env python
"""Calibration and power of the replicate-level condition comparison.

Pseudobulk counts are drawn from a negative binomial whose dispersion differs
between features (replicates of one condition are not identical), with unequal
library sizes.  Under the null no feature differs; in the power runs a share of
the features changes by a given fold.  The table compares the fixed prior of
earlier versions (4 degrees of freedom at the median variance) with the
empirical-Bayes prior that `pseudobulk_test` now estimates.

    python benchmarks/pseudobulk_calibration.py [--features 4000] [--repeats 20]

Columns: share of null features with p < 0.05 (should be 0.05), share of the
features called at FDR 0.05 that are null (false discoveries, pooled over the
repeats; should stay near 0.05), recall of the changed features, and the prior
degrees of freedom that were used.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from spatacflow.analysis import differential  # noqa: E402


def draw(rng, n_features, n_per_group, *, fold, share, dispersion, spread):
    base = np.exp(rng.normal(np.log(60), 1.0, size=n_features))          # mean count per replicate
    phi = dispersion * np.exp(rng.normal(0.0, spread, size=n_features))  # feature dispersion
    depth = np.exp(rng.normal(0.0, 0.3, size=2 * n_per_group))
    changed = np.zeros(n_features, dtype=bool)
    changed[: int(round(share * n_features))] = True
    effect = np.where(changed, fold, 1.0)
    cond = np.array(["a"] * n_per_group + ["b"] * n_per_group)
    mean = np.outer(depth, base) * np.where(cond[:, None] == "b", effect, 1.0)
    size = 1.0 / phi
    return rng.negative_binomial(size, size / (size + mean)), cond, changed


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--features", type=int, default=4000)
    ap.add_argument("--repeats", type=int, default=20)
    ap.add_argument("--fold", type=float, default=3.0)
    ap.add_argument("--share", type=float, default=0.04, help="share of features that change")
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()

    print(f"{'replicates':<11}{'dispersion':<12}{'spread':<8}{'prior':<11}{'null p<0.05':<13}"
          f"{'false disc.':<13}{'recall':<9}{'prior df':<9}")
    for n_per_group in (2, 3, 4):
        for dispersion, spread in ((0.01, 0.0), (0.02, 0.5), (0.05, 1.0)):
            for label, prior_df in (("fixed 4", 4.0), ("estimated", None)):
                rng = np.random.default_rng(args.seed)
                null_rate, recall, prior, called, wrong = [], [], [], 0, 0
                for _ in range(args.repeats):
                    counts, cond, _ = draw(rng, args.features, n_per_group, fold=1.0, share=0.0,
                                           dispersion=dispersion, spread=spread)
                    t = differential.pseudobulk_test(counts, cond, reference="a", prior_df=prior_df)
                    null_rate.append(float((t["pvalue"] < 0.05).mean()))
                    counts, cond, changed = draw(rng, args.features, n_per_group, fold=args.fold,
                                                 share=args.share, dispersion=dispersion,
                                                 spread=spread)
                    t = differential.pseudobulk_test(counts, cond, reference="a", prior_df=prior_df)
                    sig = (t["padj"] <= 0.05).to_numpy()
                    called += int(sig.sum())
                    wrong += int((sig & ~changed).sum())
                    recall.append(float((sig & changed).sum() / changed.sum()))
                    prior.append(t.attrs["prior_df"])
                df = np.median(prior)
                false = f"{wrong / called:.3f}" if called >= 20 else "-"
                print(f"{n_per_group} vs {n_per_group:<6}{dispersion:<12}{spread:<8}{label:<11}"
                      f"{np.mean(null_rate):<13.3f}{false:<13}{np.mean(recall):<9.2f}"
                      f"{'inf' if not np.isfinite(df) else format(df, '.1f'):<9}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
