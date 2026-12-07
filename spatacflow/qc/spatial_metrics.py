"""Spatial and morphological QC: is the signal where the tissue is?

Spatial level (needs spot positions; tissue calls when an image was used)

  local_depth_z     how far a spot's depth is from its neighbourhood: log10
                    fragments minus the median over the up to 8 touching spots
                    under tissue, divided by a robust spread (1.4826 x MAD of
                    that difference over the tissue).  Single spots far below or
                    above their surroundings are local artifacts (bubbles,
                    debris, clogged crossings), not biology at 8-neighbour scale.
  tissue_edge       the spot is under tissue and touches a spot that is not
  n_neighbors       touching spots under tissue
  Moran's I         of depth (and TSS enrichment, FRiP) over the tissue, with the
                    8-neighbour graph; a permutation p-value says whether the
                    map is smoother than chance
  tissue contrast   median depth under tissue / off tissue, share of fragments
                    under tissue, and the share of off-tissue spots as deep as a
                    typical tissue spot

Morphological level (needs nuclei_counts.tsv from spatial/nuclei_detection.py)

  nuclei, nuclei_area_fraction, fragments_per_nucleus, and the rank correlation
  between nuclei and depth across tissue spots.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from spatacflow.utils.spots import adjacency, has_tissue_calls, tissue_mask


def robust_scale(x: np.ndarray) -> float:
    """1.4826 x MAD (0 when not defined)."""
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return 0.0
    return float(1.4826 * np.median(np.abs(x - np.median(x))))


def neighbour_median(values: np.ndarray, A) -> np.ndarray:
    """Median of each spot's neighbours' values (NaN without valid neighbours)."""
    A = A.tocsr()
    out = np.full(len(values), np.nan)
    indptr, indices = A.indptr, A.indices
    for i in range(len(values)):
        nb = indices[indptr[i]:indptr[i + 1]]
        if len(nb):
            v = values[nb]
            v = v[np.isfinite(v)]
            if len(v):
                out[i] = np.median(v)
    return out


def morans_i(values: np.ndarray, A, *, permutations: int = 199, seed: int = 0) -> dict:
    """Moran's I of `values` on the graph A (rows are spots, NaN spots are left out).

    I = (n / W) * sum_ij w_ij z_i z_j / sum_i z_i^2 with binary weights; the
    p-value is one-sided (I larger than under random relabelling of the spots).
    """
    ok = np.isfinite(values)
    if ok.sum() < 10:
        return {"I": None, "p_value": None, "n": int(ok.sum())}
    A = A.tocsr()[ok][:, ok]
    z = values[ok] - values[ok].mean()
    denom = float((z ** 2).sum())
    W = float(A.sum())
    if denom <= 0 or W <= 0:
        return {"I": None, "p_value": None, "n": int(ok.sum())}
    n = len(z)
    stat = lambda v: float(n / W * (v @ (A @ v)) / denom)        # noqa: E731
    observed = stat(z)
    rng = np.random.default_rng(seed)
    null = np.array([stat(rng.permutation(z)) for _ in range(permutations)]) \
        if permutations else np.zeros(0)
    p = float((1 + (null >= observed).sum()) / (1 + len(null))) if permutations else None
    return {"I": observed, "p_value": p, "n": int(n),
            "expected": -1.0 / (n - 1),
            "z_score": float((observed - null.mean()) / null.std()) if len(null) and null.std() > 0
            else None}


def add_spatial_metrics(spots: pd.DataFrame, *, depth_col: str = "fragments",
                        seed: int = 0) -> tuple[pd.DataFrame, dict]:
    """Add local_depth_z, tissue_edge and n_neighbors to a spot table; return a summary.

    `spots` is the spot table (utils/spots.py) with the per-spot metrics joined.
    """
    spots = spots.copy()
    tissue = tissue_mask(spots)
    have_tissue = has_tissue_calls(spots)
    depth = spots[depth_col].fillna(0).to_numpy(dtype=float)
    logd = np.log10(depth + 1.0)

    A_all = adjacency(spots, diagonal=True)
    A_tis = adjacency(spots, diagonal=True, mask=tissue)
    spots["n_neighbors"] = np.asarray(A_tis.sum(axis=1)).ravel().astype(int)
    off = (~tissue).astype(float)
    spots["tissue_edge"] = (tissue & (np.asarray(A_all @ off).ravel() > 0)).astype(int) \
        if have_tissue else 0

    values = np.where(tissue, logd, np.nan)
    nb_med = neighbour_median(values, A_tis)
    resid = values - nb_med
    scale = robust_scale(resid[tissue])
    spots["neighbor_median_fragments"] = np.where(np.isfinite(nb_med), 10 ** nb_med - 1, np.nan)
    spots["local_depth_z"] = resid / scale if scale > 0 else np.nan

    summary: dict = {"tissue_calls": bool(have_tissue), "spots": int(len(spots)),
                     "spots_under_tissue": int(tissue.sum()) if have_tissue else None,
                     "local_depth_scale_log10": scale}
    summary["morans_i_depth"] = morans_i(values, A_tis, seed=seed)
    for col in ("tss_enrichment", "frip"):
        if col in spots.columns and spots[col].notna().sum() >= 10:
            v = np.where(tissue, spots[col].to_numpy(dtype=float), np.nan)
            summary[f"morans_i_{col}"] = morans_i(v, A_tis, seed=seed)

    total = float(depth.sum())
    if have_tissue and total > 0:
        d_in, d_out = depth[tissue], depth[~tissue]
        med_in = float(np.median(d_in)) if len(d_in) else 0.0
        med_out = float(np.median(d_out)) if len(d_out) else 0.0
        summary.update(
            fraction_fragments_under_tissue=float(d_in.sum() / total),
            median_fragments_under_tissue=med_in,
            median_fragments_off_tissue=med_out,
            tissue_to_background_ratio=(med_in / med_out) if med_out > 0 else None,
            off_tissue_spots_above_tissue_median=int((d_out >= med_in).sum()) if med_in > 0 else 0,
            spot_coverage=float((d_in > 0).mean()) if len(d_in) else None,
        )
    else:
        nz = depth[depth > 0]
        summary["median_fragments_per_spot"] = float(np.median(nz)) if len(nz) else 0.0
    return spots, summary


def add_nuclei(spots: pd.DataFrame, nuclei_counts: str | Path | None) -> tuple[pd.DataFrame, dict]:
    """Join nuclei per spot and relate them to depth (morphological QC)."""
    if not nuclei_counts or not Path(nuclei_counts).exists():
        return spots, {"available": False}
    nuc = pd.read_csv(nuclei_counts, sep="\t")
    if "barcode" not in nuc.columns or "nuclei" not in nuc.columns:
        return spots, {"available": False}
    spots = spots.copy()
    nuc = nuc.drop_duplicates("barcode").set_index("barcode")
    spots["nuclei"] = spots["barcode"].map(nuc["nuclei"])
    if "nuclei_area_fraction" in nuc.columns:
        spots["nuclei_area_fraction"] = spots["barcode"].map(nuc["nuclei_area_fraction"])
    with np.errstate(invalid="ignore", divide="ignore"):
        n = spots["nuclei"].to_numpy(dtype=float)
        spots["fragments_per_nucleus"] = np.where(n > 0, spots["fragments"] / np.where(n > 0, n, 1),
                                                  np.nan)
    tissue = tissue_mask(spots)
    sel = tissue & spots["nuclei"].notna().to_numpy()
    summary = {"available": True, "spots_with_nuclei": int((spots["nuclei"].fillna(0) > 0).sum())}
    if sel.sum() >= 10:
        from scipy.stats import spearmanr
        rho, p = spearmanr(spots.loc[sel, "nuclei"], spots.loc[sel, "fragments"])
        summary.update(
            spearman_nuclei_vs_fragments=None if np.isnan(rho) else float(rho),
            spearman_p_value=None if np.isnan(p) else float(p),
            median_nuclei_per_tissue_spot=float(spots.loc[sel, "nuclei"].median()),
            tissue_spots_without_nuclei=int((spots.loc[sel, "nuclei"] == 0).sum()),
            median_fragments_per_nucleus=float(np.nanmedian(spots.loc[sel, "fragments_per_nucleus"]))
            if spots.loc[sel, "fragments_per_nucleus"].notna().any() else None,
        )
    return spots, summary
