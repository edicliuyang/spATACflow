#!/usr/bin/env python
"""How to weight LSI components before clustering: unit variance or singular values.

Signac and ArchR bring every kept LSI component to unit variance.  An array with
a handful of domains has only a few components that carry structure; the rest
are noise, and with unit variance the noise components outnumber them in the
neighbour graph.  This script measures both choices on the peak matrix of a
finished run, against known domains when a truth table is given.

    # finished runs (truth optional: a table with barcode and domain)
    python benchmarks/embedding_scaling.py --run results/s1 [--truth sim/truth/spots.tsv]

    # simulate arrays, run them up to the matrices, and compare
    python benchmarks/embedding_scaling.py --simulate work/embedding --seeds 1 2 3

For every sample it prints the singular values next to those of a matrix whose
peaks were shuffled over the spots (the noise level), the number of components
above that level, and the clusters each weighting gives (adjusted Rand index
against the truth).  `--out table.tsv` writes the comparison as a table.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from spatacflow.analysis import clustering  # noqa: E402
from spatacflow.analysis.run import choose_spots  # noqa: E402


def noise_level(T, n_components: int, rng, repeats: int = 3) -> np.ndarray:
    """Singular values after shuffling every feature over the spots."""
    values = []
    for rep in range(repeats):
        Tc = T.tocsc(copy=True)
        for j in range(Tc.shape[1]):
            lo, hi = Tc.indptr[j], Tc.indptr[j + 1]
            Tc.indices[lo:hi] = rng.choice(Tc.shape[0], size=hi - lo, replace=False)
        Tc.sort_indices()
        values.append(clustering.lsi(Tc.tocsr(), n_components, seed=rep)[2])
    return np.max(values, axis=0)


def compare(run: Path, truth: Path | None, *, n_components: int, k: int, resolution: float,
            seed: int) -> list[dict]:
    import anndata as ad

    a = ad.read_h5ad(run / "outs" / "features" / "peak_matrix.h5ad")
    X = sparse.csr_matrix(a.X)
    mask, rule = choose_spots(a.obs, np.asarray(X.sum(axis=1)).ravel())
    X, names = X[mask], a.obs_names[mask]
    depth = np.asarray(X.sum(axis=1)).ravel()
    feats = clustering.select_features(X, min_spots=5, n_top=50000)
    T = clustering.tfidf(X[:, feats])
    emb, _, S = clustering.lsi(T, n_components, seed=seed)
    drop, _ = clustering.depth_components(emb, depth)
    keep = [j for j in range(emb.shape[1]) if j not in drop]
    null = noise_level(T, n_components, np.random.default_rng(seed))
    edge = null[1] if len(null) > 1 else null[0]         # the first follows depth in both
    informative = [j for j in keep if S[j] > 1.05 * edge]
    print(f"\n{run}: {X.shape[0]:,} spots ({rule}) x {len(feats):,} peaks, "
          f"median {np.median(depth):,.0f} counts in peaks")
    print("  singular values :", " ".join(f"{v:.1f}" for v in S[:10]))
    print("  shuffled peaks  :", " ".join(f"{v:.1f}" for v in null[:10]))
    print(f"  components above the noise level ({edge:.1f}): "
          f"{[j + 1 for j in informative] or 'none'}; following depth: {[j + 1 for j in drop]}")

    labels = None
    if truth is not None:
        t = pd.read_csv(truth, sep=None, engine="python", dtype={"barcode": str})
        t = t.drop_duplicates("barcode").set_index("barcode")
        labels = t["domain"].reindex(names).to_numpy()

    rows = []
    for name, E in (("unit variance", clustering.scale_components(emb[:, keep])),
                    ("singular values", clustering.centre_components(emb[:, keep]))):
        nn, _ = clustering.neighbours(E, k)
        cl, _ = clustering.cluster_graph(clustering.snn_graph(nn), E, method="leiden",
                                         resolution=resolution, seed=seed)
        row = {"run": str(run), "spots": X.shape[0], "informative_components": len(informative),
               "weighting": name, "clusters": int(len(np.unique(cl)))}
        if labels is not None:
            known = pd.notna(labels)
            row["domains_true"] = int(len(np.unique(labels[known])))
            row["ari"] = round(clustering.adjusted_rand_index(cl[known], labels[known]), 3)
        rows.append(row)
        print(f"  {name:<16} {row['clusters']} clusters"
              + (f", ARI {row['ari']:.3f} against {row['domains_true']} domains"
                 if labels is not None else ""))
    return rows


def simulate_runs(base: Path, seeds, *, size: int, domains: int, fragments: int):
    from spatacflow.simulate import simulate

    pairs = []
    for seed in seeds:
        d = base / f"seed{seed}"
        if not (d / "results" / "outs" / "features" / "peak_matrix.h5ad").is_file():
            simulate(d, rows=size, cols=size, domains=domains, mean_fragments=fragments, seed=seed,
                     log=lambda *a, **k: None)
            subprocess.run([sys.executable, "-m", "spatacflow", "run", "--config",
                            str(d / "config.yaml"), "--until", "matrices",
                            "--set", "analysis.peak_caller=builtin"],
                           check=True, cwd=REPO, stdout=subprocess.DEVNULL)
        pairs.append((d / "results", d / "truth" / "spots.tsv"))
    return pairs


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", action="append", default=[], type=Path, help="run directory (repeatable)")
    ap.add_argument("--truth", action="append", default=[], type=Path,
                    help="truth table of the run in the same position (barcode, domain)")
    ap.add_argument("--simulate", type=Path, help="directory for simulated samples")
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--size", type=int, default=24, help="rows = columns of a simulated array")
    ap.add_argument("--domains", type=int, default=4)
    ap.add_argument("--fragments", type=int, default=2500, help="mean fragments per tissue spot")
    ap.add_argument("--components", type=int, default=30)
    ap.add_argument("--neighbors", type=int, default=15)
    ap.add_argument("--resolution", type=float, default=0.8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, help="write the comparison as a table")
    args = ap.parse_args()

    pairs = [(r, args.truth[i] if i < len(args.truth) else None) for i, r in enumerate(args.run)]
    if args.simulate:
        pairs += simulate_runs(args.simulate, args.seeds, size=args.size, domains=args.domains,
                               fragments=args.fragments)
    if not pairs:
        ap.error("give --run or --simulate")
    rows = []
    for run, truth in pairs:
        rows += compare(run, truth, n_components=args.components, k=args.neighbors,
                        resolution=args.resolution, seed=args.seed)
    table = pd.DataFrame(rows)
    if "ari" in table.columns:
        print("\nmean adjusted Rand index:",
              ", ".join(f"{w} {v:.3f}" for w, v in table.groupby("weighting")["ari"].mean().items()))
    if args.out:
        table.to_csv(args.out, sep="\t", index=False)
        print(f"written: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
