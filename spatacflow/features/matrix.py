"""Count matrices: spots × peaks and spots × genomic bins.

Counting
    cutsites    every fragment contributes its two Tn5 insertion sites; a site is
                counted in the region that contains it (default: an insertion is
                the event the assay measures, and a long fragment does not count
                for a peak it merely spans).
    fragments   a fragment is counted once in every region it overlaps.

A fragment counts once however many read pairs stand behind it (column 5 is
PCR multiplicity, not signal).  Matrices hold integer counts; anything derived
from them (normalised or artifact-adjusted values) is stored in a separate
layer or column and never replaces the counts.

Files
    <name>.h5ad   AnnData: X = CSR counts (spots × features), obs = spot table,
                  var = feature coordinates.
    <name>.h5     the same counts in the 10x feature-barcode HDF5 layout
                  (matrix/{data,indices,indptr,shape,barcodes,features/...}),
                  readable by Seurat/Signac (Read10X_h5) and Scanpy (read_10x_h5).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

from spatacflow.utils.io import Fragments, is_primary_contig


# ── counting ──────────────────────────────────────────────────────────────────

def _by_chrom(frags: Fragments):
    """Yield (chrom name, fragment indices) for each contig present."""
    if len(frags) == 0:
        return
    order = np.argsort(frags.chrom, kind="stable")
    codes = frags.chrom[order]
    bounds = np.flatnonzero(np.diff(codes)) + 1
    lo = np.concatenate([[0], bounds])
    hi = np.concatenate([bounds, [len(codes)]])
    for a, b in zip(lo, hi):
        yield frags.chroms[int(codes[a])], order[a:b]


def _coo(rows, cols, shape) -> sparse.csr_matrix:
    if not rows:
        return sparse.csr_matrix(shape, dtype=np.int32)
    r = np.concatenate(rows)
    c = np.concatenate(cols)
    m = sparse.coo_matrix((np.ones(len(r), dtype=np.int32), (r, c)), shape=shape)
    out = m.tocsr()
    out.sum_duplicates()
    return out


def disjoint_segments(starts: np.ndarray, ends: np.ndarray):
    """Elementary intervals of a set of (possibly overlapping) regions.

    Returns (seg_start, seg_end, seg_index, region_index): the two index arrays
    list every (segment, region) pair in which the segment lies inside the region.
    """
    edges = np.unique(np.concatenate([starts, ends]))
    seg_start, seg_end = edges[:-1], edges[1:]
    first = np.searchsorted(edges, starts, side="left")
    last = np.searchsorted(edges, ends, side="left")          # exclusive
    n = last - first
    region_index = np.repeat(np.arange(len(starts)), n)
    seg_index = np.concatenate([np.arange(a, b) for a, b in zip(first, last)]) \
        if len(starts) else np.zeros(0, dtype=np.int64)
    return seg_start, seg_end, seg_index.astype(np.int64), region_index.astype(np.int64)


def count_regions(frags: Fragments, regions: pd.DataFrame, *, mode: str = "cutsites",
                  n_barcodes: int | None = None) -> sparse.csr_matrix:
    """Counts of every barcode (rows, in `frags.barcodes` order) in every region.

    Regions may overlap (gene bodies do): a cut site is then counted in each
    region that contains it.
    """
    n_bc = frags.n_barcodes if n_barcodes is None else n_barcodes
    n_reg = len(regions)
    if n_reg == 0 or len(frags) == 0:
        return sparse.csr_matrix((n_bc, n_reg), dtype=np.int32)
    reg_chrom = regions["chrom"].to_numpy()
    reg_start = regions["start"].to_numpy(dtype=np.int64)
    reg_end = regions["end"].to_numpy(dtype=np.int64)
    reg_by_chrom = {c: np.flatnonzero(reg_chrom == c) for c in pd.unique(reg_chrom)}

    rows, cols = [], []
    for chrom, idx in _by_chrom(frags):
        ridx = reg_by_chrom.get(chrom)
        if ridx is None or len(ridx) == 0:
            continue
        order = np.argsort(reg_start[ridx], kind="stable")
        ridx = ridx[order]
        s, e = reg_start[ridx], reg_end[ridx]
        bc = frags.barcode[idx]
        fs = frags.start[idx].astype(np.int64)
        fe = frags.end[idx].astype(np.int64)
        if mode == "fragments":
            # candidates: regions starting before the fragment ends and no further
            # upstream than the longest region; then keep true overlaps
            longest = int((e - s).max())
            lo = np.searchsorted(s, fs - longest, side="right")
            hi = np.searchsorted(s, fe, side="left")
            n = np.maximum(hi - lo, 0)
            if n.sum() == 0:
                continue
            frag_rep = np.repeat(np.arange(len(fs)), n)
            offsets = np.arange(int(n.sum())) - np.repeat(np.cumsum(n) - n, n)
            cand = np.repeat(lo, n) + offsets
            ok = e[cand] > fs[frag_rep]
            rows.append(bc[frag_rep[ok]].astype(np.int64))
            cols.append(ridx[cand[ok]].astype(np.int64))
            continue
        cuts = np.concatenate([fs, fe - 1])
        cut_bc = np.concatenate([bc, bc]).astype(np.int64)
        disjoint = len(s) < 2 or bool(np.all(s[1:] >= e[:-1]))
        if disjoint:
            k = np.searchsorted(s, cuts, side="right") - 1
            ok = (k >= 0) & (cuts < e[np.maximum(k, 0)])
            rows.append(cut_bc[ok])
            cols.append(ridx[k[ok]].astype(np.int64))
        else:
            seg_s, seg_e, seg_i, reg_i = disjoint_segments(s, e)
            k = np.searchsorted(seg_s, cuts, side="right") - 1
            ok = (k >= 0) & (k < len(seg_s))
            ok &= cuts < seg_e[np.clip(k, 0, len(seg_s) - 1)]
            if not ok.any():
                continue
            seg_counts = sparse.coo_matrix(
                (np.ones(int(ok.sum()), dtype=np.int32), (cut_bc[ok], k[ok])),
                shape=(n_bc, len(seg_s))).tocsr()
            incidence = sparse.coo_matrix(
                (np.ones(len(seg_i), dtype=np.int32), (seg_i, reg_i)),
                shape=(len(seg_s), len(ridx))).tocsr()
            part = (seg_counts @ incidence).tocoo()
            rows.append(np.repeat(part.row.astype(np.int64), part.data.astype(np.int64)))
            cols.append(np.repeat(ridx[part.col].astype(np.int64), part.data.astype(np.int64)))
    return _coo(rows, cols, (n_bc, n_reg))


def count_bins(frags: Fragments, chrom_sizes: dict, *, bin_size: int = 5000,
               mode: str = "cutsites", primary_only: bool = True,
               drop_empty: bool = True) -> tuple[sparse.csr_matrix, pd.DataFrame]:
    """Genome-wide bin counts; returns (matrix, bins table chrom/start/end)."""
    chroms = [c for c in chrom_sizes if (is_primary_contig(c) or not primary_only)]
    n_bins = {c: int(-(-int(chrom_sizes[c]) // bin_size)) for c in chroms}
    offset, total = {}, 0
    for c in chroms:
        offset[c] = total
        total += n_bins[c]
    rows, cols = [], []
    for chrom, idx in _by_chrom(frags):
        if chrom not in offset:
            continue
        bc = frags.barcode[idx].astype(np.int64)
        b1 = frags.start[idx].astype(np.int64) // bin_size
        b2 = (frags.end[idx].astype(np.int64) - 1) // bin_size
        top = n_bins[chrom] - 1
        b1 = np.minimum(b1, top)
        b2 = np.minimum(b2, top)
        if mode == "fragments":
            rows.append(bc)
            cols.append(b1 + offset[chrom])
            span = b2 - b1
            for k in range(1, int(span.max()) + 1 if len(span) else 1):
                more = span >= k
                rows.append(bc[more])
                cols.append(b1[more] + k + offset[chrom])
        else:
            rows.extend([bc, bc])
            cols.extend([b1 + offset[chrom], b2 + offset[chrom]])
    X = _coo(rows, cols, (frags.n_barcodes, total))
    bins = pd.DataFrame({
        "chrom": np.repeat(chroms, [n_bins[c] for c in chroms]),
        "start": np.concatenate([np.arange(n_bins[c], dtype=np.int64) * bin_size
                                 for c in chroms]) if chroms else np.zeros(0, dtype=np.int64),
    })
    sizes = np.repeat([int(chrom_sizes[c]) for c in chroms], [n_bins[c] for c in chroms])
    bins["end"] = np.minimum(bins["start"] + bin_size, sizes)
    if drop_empty and total:
        keep = np.flatnonzero(np.asarray(X.sum(axis=0)).ravel() > 0)
        X = X[:, keep]
        bins = bins.iloc[keep].reset_index(drop=True)
    bins.index = [f"{c}:{s}-{e}" for c, s, e in zip(bins["chrom"], bins["start"], bins["end"])]
    return X.tocsr(), bins


# ── containers ────────────────────────────────────────────────────────────────

def region_names(regions: pd.DataFrame) -> list[str]:
    return [f"{c}:{s}-{e}" for c, s, e in zip(regions["chrom"], regions["start"],
                                              regions["end"])]


def make_obs(spots: pd.DataFrame | None, barcodes: list[str]) -> pd.DataFrame:
    """Spot annotation in matrix row order."""
    if spots is None:
        return pd.DataFrame(index=pd.Index(barcodes, name="barcode"))
    obs = spots.set_index("barcode").reindex(barcodes)
    obs.index.name = "barcode"
    for col in obs.columns:
        if obs[col].dtype == object:
            obs[col] = obs[col].astype(str)
    return obs


def make_anndata(X, obs: pd.DataFrame, var: pd.DataFrame, *, uns: dict | None = None,
                 layers: dict | None = None, obsm: dict | None = None):
    import anndata as ad

    var = var.copy()
    var.index = var.index.astype(str)
    obs = obs.copy()
    obs.index = obs.index.astype(str)
    adata = ad.AnnData(X=sparse.csr_matrix(X), obs=obs, var=var)
    if {"x_um", "y_um"} <= set(obs.columns):
        adata.obsm["spatial"] = obs[["x_um", "y_um"]].to_numpy(dtype=float)
    for key, value in (layers or {}).items():
        adata.layers[key] = value
    for key, value in (obsm or {}).items():
        adata.obsm[key] = value
    adata.uns.update(uns or {})
    return adata


def write_h5ad(path: str | Path, adata) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    adata.write_h5ad(path, compression="gzip")


def read_h5ad(path: str | Path):
    import anndata as ad

    return ad.read_h5ad(path)


def write_10x_h5(path: str | Path, X, barcodes: list[str], features: pd.DataFrame, *,
                 feature_type: str = "Peaks", genome: str = "") -> None:
    """Counts in the 10x feature-barcode HDF5 layout (features × barcodes, CSC)."""
    import h5py

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    csc = sparse.csc_matrix(sparse.csr_matrix(X).T)            # features × barcodes
    names = [str(v) for v in features.index]
    ids = [str(v) for v in features["id"]] if "id" in features.columns else names
    with h5py.File(path, "w") as h5:
        g = h5.create_group("matrix")
        g.create_dataset("data", data=csc.data.astype(np.int32), compression="gzip")
        g.create_dataset("indices", data=csc.indices.astype(np.int64), compression="gzip")
        g.create_dataset("indptr", data=csc.indptr.astype(np.int64), compression="gzip")
        g.create_dataset("shape", data=np.array(csc.shape, dtype=np.int32))
        g.create_dataset("barcodes", data=np.array(barcodes, dtype="S"), compression="gzip")
        f = g.create_group("features")
        f.create_dataset("id", data=np.array(ids, dtype="S"), compression="gzip")
        f.create_dataset("name", data=np.array(names, dtype="S"), compression="gzip")
        f.create_dataset("feature_type", data=np.array([feature_type] * len(names), dtype="S"),
                         compression="gzip")
        f.create_dataset("genome", data=np.array([genome] * len(names), dtype="S"),
                         compression="gzip")
        f.create_dataset("_all_tag_keys", data=np.array(["genome"], dtype="S"))
        h5.attrs["software_version"] = "spatacflow"
        h5.attrs["filetype"] = "matrix"


def peak_matrix(frags: Fragments, peaks: pd.DataFrame, spots: pd.DataFrame | None = None, *,
                mode: str = "cutsites", uns: dict | None = None):
    """AnnData of spots × peaks (rows in `frags.barcodes` order)."""
    X = count_regions(frags, peaks, mode=mode)
    var = peaks.copy()
    keep = [c for c in ("chrom", "start", "end", "name", "signal", "qvalue", "domain")
            if c in var.columns]
    var = var[keep]
    var.index = region_names(peaks)
    info = {"count_mode": mode, "feature_type": "peaks"}
    info.update(uns or {})
    return make_anndata(X, make_obs(spots, frags.barcodes), var, uns={"spatacflow": info})


def bin_matrix(frags: Fragments, chrom_sizes: dict, spots: pd.DataFrame | None = None, *,
               bin_size: int = 5000, mode: str = "cutsites", uns: dict | None = None):
    X, bins = count_bins(frags, chrom_sizes, bin_size=bin_size, mode=mode)
    info = {"count_mode": mode, "feature_type": "bins", "bin_size": int(bin_size)}
    info.update(uns or {})
    return make_anndata(X, make_obs(spots, frags.barcodes), bins, uns={"spatacflow": info})


def add_adjusted_layer(adata, size_factor: np.ndarray, *, name: str = "adjusted") -> None:
    """Store counts divided by the per-spot artifact size factor as a layer.

    X keeps the integer counts; spots without a usable factor (masked, NaN or
    non-positive) get NaN-free zeros in the layer and are marked in obs.
    """
    f = np.asarray(size_factor, dtype=float)
    ok = np.isfinite(f) & (f > 0)
    scale = np.where(ok, 1.0 / np.where(ok, f, 1.0), 0.0)
    adata.layers[name] = sparse.diags(scale).dot(adata.X.astype(np.float32)).tocsr()
    adata.obs["artifact_size_factor"] = np.where(ok, f, np.nan)
    adata.obs["artifact_masked"] = ~ok
