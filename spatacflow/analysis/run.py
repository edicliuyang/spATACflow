"""Module 6 driver: from the peak matrix to domains, markers and motif activity.

    python -m spatacflow.analysis.run --peaks-h5ad features/peak_matrix.h5ad \\
        [--genes-h5ad features/gene_activity.h5ad] --out-dir analysis

Spots analysed
    Those with keep = 1 in the QC table carried in the matrix (qc.exclude_flags);
    without a QC table, the spots under tissue (all spots when there are no
    tissue calls) that have counts.

Outputs (analysis/)
    spots.tsv               every spot: position, cluster, domain[, domain_refined],
                            UMAP coordinates, analysed (0/1)
    analysis.h5ad           analysed spots × peaks, with obsm X_lsi / X_umap /
                            spatial and the labels in obs
    marker_peaks.tsv        enriched peaks of every domain (against the other spots)
    marker_genes.tsv        the same on gene activity
    spatial_peaks.tsv       Moran's I of every tested peak, with the artifact screen
    spatial_genes.tsv       the same on gene activity
    motif_enrichment.tsv    motifs enriched in the marker peaks of every domain
    motif_activity.h5ad     spots × motifs deviation z-scores (chromVAR-style)
    motif_variability.tsv   motifs ranked by variability across spots
    signature_scores.tsv    reference signature scores (when signatures are given)
    analysis_summary.json
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

from spatacflow.analysis import clustering, differential, spatial_domains, spatial_peaks
from spatacflow.features.gene_activity import log_normalise
from spatacflow.qc.filtering import write_json, write_table

DEFAULTS = {
    "n_components": 30, "n_neighbors": 15, "resolution": 0.8, "clustering": "leiden",
    "min_spots_per_peak": 5, "n_top_features": 50000, "spatial_weight": 0.3,
    "spatial_refine": False, "scale_components": False, "motif_activity": True,
    "max_motif_peaks": 50000,
    "spatial_permutations": 50, "spatial_radius": 2, "artifact_aware": True, "seed": 0,
    "marker_max_padj": 0.05, "marker_min_log2fc": 0.5, "markers_per_domain": 2000,
    "motif_foreground": 1000, "motif_background_iterations": 50,
}
MIN_MARKER_PEAKS = 10       # a domain with fewer marker peaks does not count as supported


def choose_spots(obs: pd.DataFrame, counts: np.ndarray, *, min_spots: int = 20):
    """Boolean mask of the spots to analyse, and how it was chosen."""
    has = counts > 0
    if "keep" in obs.columns and obs["keep"].notna().any():
        mask = (pd.to_numeric(obs["keep"], errors="coerce").fillna(0).to_numpy() > 0) & has
        rule = "spots kept by QC"
    elif "in_tissue" in obs.columns and pd.to_numeric(obs["in_tissue"],
                                                      errors="coerce").notna().any():
        mask = (pd.to_numeric(obs["in_tissue"], errors="coerce").fillna(0).to_numpy() > 0) & has
        rule = "in tissue (no QC table)"
    else:
        mask = has
        rule = "all spots with counts (no QC table, no tissue calls)"
    if int(mask.sum()) < min_spots:
        raise ValueError(f"only {int(mask.sum())} spots are available for analysis ({rule}); "
                         f"at least {min_spots} are needed. Check the QC thresholds "
                         "(qc.min_fragments, qc.min_tss, qc.min_frip) in qc/qc_summary.json")
    return mask, rule


def _labels(values) -> np.ndarray:
    return np.array([str(int(v)) for v in values], dtype=object)


def _marker_table(X, labels, names, size, prm, extra: pd.DataFrame | None = None):
    table = differential.rank_features(X, labels, size=size, names=names, min_fraction=0.01)
    top = differential.top_markers(table, n=prm["markers_per_domain"],
                                   max_padj=prm["marker_max_padj"],
                                   min_log2fc=prm["marker_min_log2fc"])
    counts = differential.marker_summary(table, max_padj=prm["marker_max_padj"],
                                         min_log2fc=prm["marker_min_log2fc"])
    if extra is not None and len(top):
        top = top.merge(extra, left_on="feature", right_index=True, how="left")
    return table, top, counts


def _domain_support(n_markers: dict, clustering_summary: dict, log) -> dict:
    """Are the domains distinguishable by accessibility, or only patches of the array?"""
    weak = [str(k) for k, v in n_markers.items() if v < MIN_MARKER_PEAKS]
    enr = (clustering_summary.get("domain_chromatin_support") or {}).get("enrichment")
    out = {"domains": len(n_markers), "min_marker_peaks": MIN_MARKER_PEAKS,
           "domains_with_markers": len(n_markers) - len(weak), "domains_without_markers": weak,
           "fraction_with_markers": (len(n_markers) - len(weak)) / max(len(n_markers), 1),
           "chromatin_enrichment": enr}
    if weak and len(n_markers) > 1:
        log(f"domain(s) {', '.join(weak)} have fewer than {MIN_MARKER_PEAKS} marker peaks: "
            "no accessibility difference separates them from the other spots")
    return out


def run_analysis(peaks_h5ad: str | Path, out_dir: str | Path, *,
                 genes_h5ad: str | Path | None = None, params: dict | None = None,
                 fasta: str | Path | None = None, motif_file: str | Path | None = None,
                 signatures: str | Path | None = None, log=print) -> dict:
    import anndata as ad

    prm = dict(DEFAULTS)
    prm.update({k: v for k, v in (params or {}).items() if v is not None})
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    seed = int(prm["seed"])

    full = ad.read_h5ad(peaks_h5ad)
    X_full = sparse.csr_matrix(full.X)
    counts_full = np.asarray(X_full.sum(axis=1)).ravel()
    obs_full = full.obs.copy()
    obs_full.insert(0, "barcode", full.obs_names.astype(str))
    mask, rule = choose_spots(obs_full, counts_full)
    idx = np.flatnonzero(mask)
    adata = full[idx].copy()
    X = sparse.csr_matrix(adata.X)
    depth = counts_full[idx]
    log(f"analysing {len(idx):,} of {len(mask):,} spots ({rule}); "
        f"{X.shape[1]:,} peaks, median {int(np.median(depth)):,} counts in peaks per spot")
    summary = {"spots_total": int(len(mask)), "spots_analysed": int(len(idx)),
               "spot_selection": rule, "peaks": int(X.shape[1]),
               "median_counts_in_peaks": float(np.median(depth)), "parameters": prm}

    # ── reduction and clustering ────────────────────────────────────────────
    red = clustering.reduce(X, depth, n_components=prm["n_components"],
                            min_spots=prm["min_spots_per_peak"], n_top=prm["n_top_features"],
                            scale=bool(prm["scale_components"]), seed=seed)
    emb = red["embedding"]
    summary["reduction"] = {
        "features_used": int(len(red["features"])),
        "components": int(red["embedding_all"].shape[1]),
        "component_weights": "unit variance" if red["scaled"] else "singular values",
        "singular_values": [float(s) for s in red["singular_values"]],
        "dropped_components": [int(j) + 1 for j in red["dropped_components"]],
        "depth_correlation": [float(c) for c in red["depth_correlation"]],
    }
    log(f"LSI: {len(red['features']):,} peaks, {red['embedding_all'].shape[1]} components, "
        f"dropped for following depth: {summary['reduction']['dropped_components'] or 'none'}")

    spots_like = pd.DataFrame({
        "barcode": obs_full["barcode"].to_numpy(),
        "array_row": pd.to_numeric(obs_full.get("array_row"), errors="coerce"),
        "array_col": pd.to_numeric(obs_full.get("array_col"), errors="coerce"),
    }) if {"array_row", "array_col"} <= set(obs_full.columns) else None
    has_array = spots_like is not None and spots_like["array_row"].notna().all()
    if has_array:
        spots_like["array_row"] = spots_like["array_row"].astype(int)
        spots_like["array_col"] = spots_like["array_col"].astype(int)
        dom = spatial_domains.find_domains(
            emb, spots_like, mask, n_neighbors=prm["n_neighbors"], resolution=prm["resolution"],
            spatial_weight=prm["spatial_weight"], method=prm["clustering"],
            do_refine=bool(prm["spatial_refine"]), seed=seed)
    else:                                       # no array (10x): clusters only
        nn, _ = clustering.neighbours(emb, prm["n_neighbors"])
        graph = clustering.snn_graph(nn)
        cl, used = clustering.cluster_graph(graph, emb, method=prm["clustering"],
                                            resolution=prm["resolution"], seed=seed)
        dom = {"cluster": cl, "domain": cl.copy(), "domain_refined": None,
               "summary": {"method": used, "n_clusters": int(len(np.unique(cl))),
                           "n_domains": int(len(np.unique(cl))),
                           "domain_method": "same as cluster (no array)"}}
    summary["clustering"] = dom["summary"]
    label_name = "domain_refined" if dom["domain_refined"] is not None else "domain"
    labels = _labels(dom[label_name])
    summary["marker_labels"] = label_name
    log(f"clusters: {dom['summary']['n_clusters']} ({dom['summary']['method']}); "
        f"domains: {dom['summary']['n_domains']} ({dom['summary']['domain_method']})")

    umap, umap_method = clustering.umap_embedding(emb, n_neighbors=prm["n_neighbors"], seed=seed)
    summary["embedding_method"] = umap_method

    adata.obs["cluster"] = pd.Categorical(_labels(dom["cluster"]))
    adata.obs["domain"] = pd.Categorical(_labels(dom["domain"]))
    if dom["domain_refined"] is not None:
        adata.obs["domain_refined"] = pd.Categorical(_labels(dom["domain_refined"]))
    adata.obs["counts_in_peaks"] = depth
    adata.obsm["X_lsi"] = emb.astype(np.float32)
    adata.obsm["X_lsi_all"] = red["embedding_all"].astype(np.float32)
    adata.obsm["X_umap"] = umap
    selected = np.zeros(X.shape[1], dtype=bool)
    selected[red["features"]] = True
    adata.var["selected"] = selected

    # ── marker peaks ────────────────────────────────────────────────────────
    peak_names = adata.var_names.to_numpy()
    tested = np.flatnonzero(np.asarray((X > 0).sum(axis=0)).ravel() >= prm["min_spots_per_peak"])
    _, top_peaks, n_markers = _marker_table(X[:, tested], labels, peak_names[tested], depth, prm)
    write_table(out_dir / "marker_peaks.tsv", top_peaks)
    summary["marker_peaks"] = n_markers
    log("marker peaks per domain: " + ", ".join(f"{k}: {v:,}" for k, v in n_markers.items()))
    summary["domain_support"] = _domain_support(n_markers, dom["summary"], log)

    # ── spatially variable peaks ────────────────────────────────────────────
    flagged = log_factor = None
    if has_array:
        if "channel_artifact" in adata.obs.columns:
            flagged = pd.to_numeric(adata.obs["channel_artifact"], errors="coerce") \
                .fillna(0).to_numpy() > 0
        if "size_factor" in adata.obs.columns:
            f = pd.to_numeric(adata.obs["size_factor"], errors="coerce").to_numpy(dtype=float)
            log_factor = np.where(np.isfinite(f) & (f > 0), np.log(np.where(f > 0, f, 1.0)), np.nan)
        sv_table, sv_summary = spatial_peaks.spatial_features(
            X[:, tested], spots_like, mask, depth=depth, names=peak_names[tested],
            flagged=flagged, log_factor=log_factor, artifact_aware=bool(prm["artifact_aware"]),
            permutations=int(prm["spatial_permutations"]), radius=int(prm["spatial_radius"]),
            seed=seed)
        sv_table = sv_table.sort_values("morans_i", ascending=False, kind="stable")
        write_table(out_dir / "spatial_peaks.tsv", sv_table)
        summary["spatial_peaks"] = sv_summary
        for col in ("morans_i", "padj", "screen"):
            values = pd.Series(sv_table[col].to_numpy(), index=sv_table["feature"].to_numpy())
            adata.var[f"spatial_{col}" if col != "morans_i" else col] = \
                values.reindex(adata.var_names).to_numpy()
        log(f"spatially variable peaks: {sv_summary['spatially_variable']:,} of "
            f"{sv_summary['features']:,}"
            + (f"; {sv_summary['screened_out']:,} marked by the artifact screen"
               if "screened_out" in sv_summary else ""))
    else:
        summary["spatial_peaks"] = {"skipped": "no array coordinates"}

    # ── gene activity ───────────────────────────────────────────────────────
    summary["gene_activity"] = {"available": False}
    if genes_h5ad and Path(genes_h5ad).exists():
        genes = ad.read_h5ad(genes_h5ad)
        genes = genes[adata.obs_names].copy()
        G = sparse.csr_matrix(genes.X)
        gene_names = genes.var_names.to_numpy()
        g_tested = np.flatnonzero(np.asarray((G > 0).sum(axis=0)).ravel()
                                  >= prm["min_spots_per_peak"])
        g_size = np.asarray(G.sum(axis=1)).ravel()
        _, top_genes, n_gene_markers = _marker_table(G[:, g_tested], labels, gene_names[g_tested],
                                                     g_size, prm)
        write_table(out_dir / "marker_genes.tsv", top_genes)
        summary["gene_activity"] = {"available": True, "genes": int(G.shape[1]),
                                    "genes_tested": int(len(g_tested)),
                                    "marker_genes": n_gene_markers}
        if has_array:
            sg_table, sg_summary = spatial_peaks.spatial_features(
                G[:, g_tested], spots_like, mask, depth=g_size, names=gene_names[g_tested],
                flagged=flagged, log_factor=log_factor,
                artifact_aware=bool(prm["artifact_aware"]),
                permutations=int(prm["spatial_permutations"]),
                radius=int(prm["spatial_radius"]), seed=seed)
            write_table(out_dir / "spatial_genes.tsv",
                        sg_table.sort_values("morans_i", ascending=False, kind="stable"))
            summary["gene_activity"]["spatial_genes"] = sg_summary
        if signatures and not Path(signatures).is_file():
            raise FileNotFoundError(f"signature file not found: {signatures}")
        if signatures:
            from spatacflow.analysis.signatures import read_signatures, score_signatures

            scores, info = score_signatures(log_normalise(G), gene_names,
                                            read_signatures(signatures), seed=seed)
            if len(scores):
                scores.insert(0, "barcode", adata.obs_names.to_numpy())
                write_table(out_dir / "signature_scores.tsv", scores)
            summary["signatures"] = info.to_dict(orient="records") if len(info) else []
        log(f"gene activity: {len(g_tested):,} genes tested")
    elif signatures:
        log("signatures were given but there is no gene-activity matrix "
            "(analysis.gene_activity, reference.genes): they are not scored")
        summary["signatures"] = []

    # ── motifs ──────────────────────────────────────────────────────────────
    summary["motifs"] = _run_motifs(adata, X, labels, top_peaks, out_dir, prm, fasta,
                                    motif_file, log)

    # ── tables ──────────────────────────────────────────────────────────────
    spot_cols = [c for c in ("array_row", "array_col", "x_um", "y_um", "in_tissue", "fragments",
                             "flags", "keep") if c in obs_full.columns]
    spots_out = obs_full[["barcode"] + spot_cols].copy()
    spots_out["analysed"] = mask.astype(int)
    for name in ("cluster", "domain", "domain_refined"):
        if name in adata.obs.columns:
            col = np.full(len(mask), "", dtype=object)
            col[idx] = adata.obs[name].astype(str).to_numpy()
            spots_out[name] = col
    for j, name in enumerate(("umap_1", "umap_2")):
        col = np.full(len(mask), np.nan)
        col[idx] = umap[:, j]
        spots_out[name] = col
    counts_col = np.zeros(len(mask), dtype=np.int64)
    counts_col[:] = counts_full
    spots_out["counts_in_peaks"] = counts_col
    spots_out.to_csv(out_dir / "spots.tsv", sep="\t", index=False, na_rep="NA",
                     float_format="%.6g", lineterminator="\n")
    adata.uns["spatacflow_analysis"] = {"spot_selection": rule, "marker_labels": label_name,
                                        "embedding_method": umap_method}
    for col in adata.obs.columns:                       # h5ad cannot hold mixed object columns
        if adata.obs[col].dtype == object:
            adata.obs[col] = adata.obs[col].astype(str)
    adata.write_h5ad(out_dir / "analysis.h5ad", compression="gzip")
    sizes = pd.Series(labels).value_counts()
    summary["domain_sizes"] = {str(k): int(v) for k, v in sizes.items()}
    write_json(out_dir / "analysis_summary.json", summary)
    return summary


def _run_motifs(adata, X, labels, top_peaks, out_dir: Path, prm: dict, fasta, motif_file,
                log) -> dict:
    if not prm["motif_activity"]:
        return {"run": False, "reason": "analysis.motif_activity is off"}
    missing = [name for name, p in (("reference.fasta", fasta), ("reference.motifs", motif_file))
               if not p or not Path(p).exists()]
    if missing:
        return {"run": False, "reason": "not given: " + ", ".join(missing)}
    from spatacflow.analysis import motifs as mt

    motif_list = mt.read_motifs(motif_file)
    if not motif_list:
        return {"run": False, "reason": f"no motifs could be read from {motif_file}"}
    total = np.asarray(X.sum(axis=0)).ravel()
    use = np.flatnonzero(total > 0)
    if len(use) > prm["max_motif_peaks"]:
        use = np.sort(use[np.argsort(-total[use], kind="stable")[:prm["max_motif_peaks"]]])
    peaks = adata.var.iloc[use][["chrom", "start", "end"]]
    codes, offsets = mt.peak_sequences(fasta, peaks)
    gc = mt.gc_content(codes, offsets)
    log(f"scanning {len(motif_list)} motifs in {len(use):,} peaks")
    M = mt.scan_motifs(codes, offsets, motif_list, log=log)
    info = {"run": True, "motifs": len(motif_list), "peaks_scanned": int(len(use)),
            "median_peaks_per_motif": float(np.median(np.asarray(M.sum(axis=0)).ravel()))}

    # enrichment in the strongest marker peaks of every domain
    position = pd.Series(np.arange(len(use)), index=adata.var_names[use])
    parts = []
    if len(top_peaks):
        for group, part in top_peaks.groupby("group", sort=False):
            fg = position.reindex(part["feature"].head(prm["motif_foreground"])).dropna()
            fg = fg.to_numpy(dtype=np.int64)
            if len(fg) < 20:
                continue
            bg = mt.matched_background(fg, gc, seed=int(prm["seed"]))
            res = mt.enrichment(M, fg, motif_list, background=bg)
            res.insert(0, "group", group)
            parts.append(res)
    if parts:
        write_table(out_dir / "motif_enrichment.tsv", pd.concat(parts, ignore_index=True))
    info["enrichment_groups"] = len(parts)

    result = mt.deviations(X[:, use], M, gc, iterations=int(prm["motif_background_iterations"]),
                           seed=int(prm["seed"]), log=log)
    table = mt.motif_table(motif_list, result)
    write_table(out_dir / "motif_variability.tsv", table)
    import anndata as ad

    var = pd.DataFrame({"motif": [m.name for m in motif_list],
                        "peaks_with_motif": result["n_peaks"],
                        "variability": result["variability"]},
                       index=pd.Index([m.id for m in motif_list]).astype(str))
    if var.index.has_duplicates:
        var.index = [f"{i}_{k}" for k, i in enumerate(var.index)]
    act = ad.AnnData(X=result["z"], obs=adata.obs[[c for c in ("cluster", "domain",
                                                                "domain_refined")
                                                   if c in adata.obs.columns]].copy(), var=var)
    act.layers["deviation"] = result["deviation"]
    if "spatial" in adata.obsm:
        act.obsm["spatial"] = adata.obsm["spatial"]
    act.write_h5ad(out_dir / "motif_activity.h5ad", compression="gzip")
    info["most_variable"] = table.head(10)[["motif", "variability"]].to_dict(orient="records")
    return info


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--peaks-h5ad", required=True)
    ap.add_argument("--genes-h5ad")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--fasta")
    ap.add_argument("--motifs")
    ap.add_argument("--signatures")
    ap.add_argument("--params", help="JSON object overriding the analysis defaults")
    args = ap.parse_args(argv)
    import json

    params = json.loads(args.params) if args.params else None
    run_analysis(args.peaks_h5ad, args.out_dir, genes_h5ad=args.genes_h5ad, params=params,
                 fasta=args.fasta, motif_file=args.motifs, signatures=args.signatures)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
