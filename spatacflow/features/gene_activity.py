"""Gene activity: Tn5 insertions over each gene body plus its promoter.

The region of a gene is its body extended `upstream` bp (default 2 kb) on the 5'
side, strand-aware.  Counts are insertions (both ends of each fragment) inside
that region.  Gene activity is an accessibility summary of a locus, not a
measurement of expression; it is used for marker genes, for labelling domains
and for scoring reference signatures.

Gene table (made by `spatacflow mkref`): BED with
    chrom  start  end  gene_name  score  strand  [gene_id  [gene_type]]
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from spatacflow.features.matrix import count_regions, make_anndata, make_obs
from spatacflow.utils.io import Fragments, is_primary_contig, read_bed


def read_genes(path: str | Path, *, gene_types: set | None = None) -> pd.DataFrame:
    """Gene BED -> DataFrame(chrom, start, end, gene_name, strand, gene_id, gene_type)."""
    df = read_bed(path, min_cols=4)
    out = pd.DataFrame({"chrom": df["chrom"], "start": df["start"], "end": df["end"]})
    out["gene_name"] = df["col4"].astype(str) if "col4" in df.columns else ""
    out["strand"] = df["col6"].astype(str) if "col6" in df.columns else "+"
    out.loc[~out["strand"].isin(["+", "-"]), "strand"] = "+"
    out["gene_id"] = df["col7"].astype(str) if "col7" in df.columns else out["gene_name"]
    out["gene_type"] = df["col8"].astype(str) if "col8" in df.columns else ""
    out = out[[is_primary_contig(c) for c in out["chrom"]]]
    if gene_types and (out["gene_type"] != "").any():
        out = out[out["gene_type"].isin(gene_types)]
    out = out[out["gene_name"].str.len() > 0]
    return out.reset_index(drop=True)


def gene_regions(genes: pd.DataFrame, *, upstream: int = 2000, downstream: int = 0,
                 chrom_sizes: dict | None = None) -> pd.DataFrame:
    """Gene body extended upstream of the TSS (and optionally past the TES)."""
    plus = (genes["strand"] == "+").to_numpy()
    start = np.where(plus, genes["start"] - upstream, genes["start"] - downstream)
    end = np.where(plus, genes["end"] + downstream, genes["end"] + upstream)
    start = np.maximum(start, 0)
    if chrom_sizes:
        size = genes["chrom"].map(chrom_sizes).to_numpy(dtype=float)
        end = np.where(np.isfinite(size), np.minimum(end, size), end)
    out = genes.copy()
    out["region_start"] = start.astype(np.int64)
    out["region_end"] = end.astype(np.int64)
    return out


def gene_activity(frags: Fragments, genes: pd.DataFrame, spots: pd.DataFrame | None = None, *,
                  upstream: int = 2000, chrom_sizes: dict | None = None):
    """AnnData of spots × genes with insertion counts."""
    reg = gene_regions(genes, upstream=upstream, chrom_sizes=chrom_sizes)
    regions = pd.DataFrame({"chrom": reg["chrom"], "start": reg["region_start"],
                            "end": reg["region_end"]})
    X = count_regions(frags, regions, mode="cutsites")
    var = reg[["gene_id", "chrom", "start", "end", "strand", "gene_type",
               "region_start", "region_end"]].copy()
    # gene names can repeat (paralogues on X/Y, readthrough models): keep them unique
    names = reg["gene_name"].astype(str)
    dup = names.duplicated(keep=False)
    names = np.where(dup, names + "_" + reg["gene_id"].astype(str), names)
    var.index = pd.Index(names).astype(str)
    if var.index.has_duplicates:
        var.index = [f"{n}.{i}" if d else n
                     for i, (n, d) in enumerate(zip(var.index, var.index.duplicated(keep=False)))]
    var["region_length"] = (var["region_end"] - var["region_start"]).astype(np.int64)
    uns = {"spatacflow": {"feature_type": "gene_activity", "count_mode": "cutsites",
                          "upstream": int(upstream)}}
    return make_anndata(X, make_obs(spots, frags.barcodes), var, uns=uns)


def log_normalise(X, *, scale: float = 1e4, size: np.ndarray | None = None):
    """log1p(counts / per-spot total × scale) as CSR float32 (zero rows stay zero)."""
    from scipy import sparse

    X = sparse.csr_matrix(X, dtype=np.float32)
    total = np.asarray(X.sum(axis=1)).ravel() if size is None else np.asarray(size, dtype=float)
    f = np.where(total > 0, scale / np.where(total > 0, total, 1.0), 0.0)
    out = sparse.diags(f.astype(np.float32)).dot(X).tocsr()
    out.data = np.log1p(out.data)
    return out
