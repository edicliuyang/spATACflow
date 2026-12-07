"""Consensus peak set of several samples.

Every sample's peaks are brought to the same fixed width around their summits,
pooled, and overlaps are resolved by keeping the stronger peak, repeatedly.
Strength is the peak's rank within its own sample (not its raw significance), so
that the deepest sample does not win every overlap.  Each consensus peak records
how many samples have a peak overlapping it; `min_samples` keeps the
reproducible ones.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from spatacflow.features.peaks import PEAK_COLUMNS, resolve_overlaps
from spatacflow.utils.io import is_primary_contig


def standardise(peaks: pd.DataFrame, width: int | None) -> pd.DataFrame:
    """chrom, start, end, strength: fixed width around the summit (or the midpoint)."""
    df = peaks[["chrom", "start", "end"]].copy()
    centre = ((df["start"] + df["end"]) // 2).to_numpy(dtype=np.int64)
    if "summit" in peaks.columns:
        summit = pd.to_numeric(peaks["summit"], errors="coerce")
        ok = (summit.notna() & (summit >= 0)).to_numpy()
        centre = np.where(ok, df["start"].to_numpy() + summit.fillna(0).to_numpy(), centre)
    centre = np.asarray(centre, dtype=np.int64)
    if width:
        df["start"] = centre - width // 2
        df["end"] = df["start"] + width
    strength = None
    for col in ("qvalue", "signal", "score"):
        if col in peaks.columns:
            v = pd.to_numeric(peaks[col], errors="coerce")
            if v.notna().any() and v.nunique() > 1:
                strength = v.fillna(v.min())
                break
    df["strength"] = strength.rank(pct=True).to_numpy() if strength is not None else 0.5
    primary = np.array([is_primary_contig(c) for c in df["chrom"]], dtype=bool)
    return df[(df["start"].to_numpy() >= 0) & primary].reset_index(drop=True)


def consensus_peaks(peak_tables: dict, *, width: int | None = 501, min_samples: int = 1,
                    chrom_sizes: dict | None = None,
                    blacklist: dict | None = None) -> tuple[pd.DataFrame, dict]:
    """Consensus of {sample: peak table}; returns (peaks, info)."""
    parts = []
    for sample, table in peak_tables.items():
        std = standardise(table, width)
        std["sample"] = sample
        parts.append(std)
    if not parts or sum(len(p) for p in parts) == 0:
        return pd.DataFrame(columns=PEAK_COLUMNS + ["n_samples"]), {"samples": len(parts),
                                                                     "peaks": 0}
    pool = pd.concat(parts, ignore_index=True)
    if chrom_sizes:
        size = pool["chrom"].map(chrom_sizes)
        pool = pool[size.isna() | (pool["end"] <= size.fillna(0))].reset_index(drop=True)
    if blacklist:
        hit = np.zeros(len(pool), dtype=bool)
        for c in pool["chrom"].unique():
            if c in blacklist:
                bs, be = blacklist[c]
                m = (pool["chrom"] == c).to_numpy()
                s, e = pool.loc[m, "start"].to_numpy(), pool.loc[m, "end"].to_numpy()
                hit[m] = np.searchsorted(bs, e, side="left") > np.searchsorted(be, s, side="right")
        pool = pool[~hit].reset_index(drop=True)
    keep = resolve_overlaps(pool["chrom"].to_numpy(), pool["start"].to_numpy(),
                            pool["end"].to_numpy(), pool["strength"].to_numpy())
    cons = pool.iloc[keep].sort_values(["chrom", "start"], kind="stable").reset_index(drop=True)

    # support: samples with a peak overlapping the consensus peak
    support = np.zeros(len(cons), dtype=np.int64)
    for sample, part in pool.groupby("sample", sort=False):
        for c, sub in part.groupby("chrom", sort=False):
            m = np.flatnonzero((cons["chrom"] == c).to_numpy())
            if len(m) == 0:
                continue
            s = np.sort(sub["start"].to_numpy())
            e = np.sort(sub["end"].to_numpy())
            cs, ce = cons["start"].to_numpy()[m], cons["end"].to_numpy()[m]
            n_over = np.searchsorted(s, ce, side="left") - np.searchsorted(e, cs, side="right")
            support[m] += (n_over > 0).astype(np.int64)
    cons["n_samples"] = support
    before = len(cons)
    cons = cons[cons["n_samples"] >= min_samples].reset_index(drop=True)
    out = pd.DataFrame({
        "chrom": cons["chrom"], "start": cons["start"], "end": cons["end"],
        "name": [f"peak_{i + 1}" for i in range(len(cons))],
        "score": np.round(cons["strength"] * 1000).astype(int), "strand": ".",
        "signal": cons["strength"], "pvalue": -1.0, "qvalue": -1.0,
        "summit": (cons["end"] - cons["start"]) // 2, "n_samples": cons["n_samples"],
        "origin": cons["sample"],
    })
    info = {"samples": len(peak_tables), "pooled_peaks": int(len(pool)),
            "non_overlapping": int(before), "min_samples": int(min_samples),
            "peaks": int(len(out)),
            "peaks_per_sample": {str(k): int(len(v)) for k, v in peak_tables.items()},
            "support_histogram": {str(int(k)): int(v) for k, v in
                                  pd.Series(support).value_counts().sort_index().items()}}
    return out, info
