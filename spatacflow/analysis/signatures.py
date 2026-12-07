"""Reference signature scoring on gene activity (optional).

A signature is a named gene set, optionally with weights, e.g. marker genes of
cell types from a single-cell reference.  The score of a spot is the mean
log-normalised gene activity of the signature's genes minus the mean of control
genes drawn from the same activity bins (the module-score construction), so a
spot does not score high merely because it is deep or generally open.

Signature file (CSV or TSV, with a header):  signature, gene[, weight]

Scores describe the accessibility of marker loci; they suggest which cell types
a domain may contain and are not cell-type proportions.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse


def read_signatures(path: str | Path) -> dict[str, pd.DataFrame]:
    """{signature: DataFrame(gene, weight)} from a table."""
    path = Path(path)
    sep = "\t" if path.suffix.lower() in (".tsv", ".txt") else ","
    df = pd.read_csv(path, sep=sep)
    df.columns = [c.strip().lower() for c in df.columns]
    name_col = next((c for c in ("signature", "name", "cell_type", "set") if c in df.columns), None)
    gene_col = next((c for c in ("gene", "gene_name", "symbol") if c in df.columns), None)
    if name_col is None or gene_col is None:
        raise ValueError(f"{path}: expected columns 'signature' and 'gene' "
                         f"(found {list(df.columns)})")
    df["weight"] = pd.to_numeric(df["weight"], errors="coerce").fillna(1.0) \
        if "weight" in df.columns else 1.0
    out = {}
    for name, part in df.groupby(name_col, sort=False):
        out[str(name)] = pd.DataFrame({"gene": part[gene_col].astype(str).str.strip(),
                                       "weight": part["weight"].to_numpy(dtype=float)})
    return out


def score_signatures(G, gene_names, signatures: dict, *, n_bins: int = 25,
                     n_control: int = 50, min_genes: int = 3,
                     seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Score every signature in every spot.

    G           spots × genes, log-normalised gene activity.
    Returns (scores: spots × signatures DataFrame, info: per-signature table).
    """
    rng = np.random.default_rng(seed)
    G = sparse.csc_matrix(G)
    names = pd.Index([str(g) for g in gene_names])
    upper = pd.Index(names.str.upper())
    mean = np.asarray(G.mean(axis=0)).ravel()
    expressed = np.flatnonzero(mean > 0)
    if len(expressed) < 10:
        return pd.DataFrame(), pd.DataFrame()
    ranks = np.argsort(np.argsort(mean[expressed]))
    bins = np.full(len(names), -1)
    bins[expressed] = (ranks * n_bins // len(expressed)).astype(int)
    by_bin = {b: np.flatnonzero(bins == b) for b in range(n_bins)}

    scores, info = {}, []
    for sig, table in signatures.items():
        idx = upper.get_indexer(table["gene"].str.upper())
        found = idx >= 0
        genes = idx[found]
        weights = table["weight"].to_numpy()[found]
        usable = bins[genes] >= 0
        genes, weights = genes[usable], weights[usable]
        row = {"signature": sig, "genes_listed": int(len(table)), "genes_found": int(found.sum()),
               "genes_used": int(len(genes))}
        if len(genes) < min_genes or weights.sum() <= 0:
            row["scored"] = False
            info.append(row)
            continue
        target = np.asarray(G[:, genes] @ weights).ravel() / weights.sum()
        control = []
        chosen = set(genes.tolist())
        for g in genes:
            pool = by_bin[int(bins[g])]
            pool = pool[~np.isin(pool, list(chosen))]
            if len(pool):
                control.append(rng.choice(pool, size=min(n_control, len(pool)), replace=False))
        if control:
            ctrl = np.unique(np.concatenate(control))
            background = np.asarray(G[:, ctrl].mean(axis=1)).ravel()
        else:
            background = np.zeros(G.shape[0])
        scores[sig] = target - background
        row["scored"] = True
        info.append(row)
    return pd.DataFrame(scores), pd.DataFrame(info)
