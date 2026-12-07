"""Module 7: several samples on one peak set, one embedding, one comparison.

    spatacflow aggregate --samples samples.csv --reference hg38 --outdir integrated

Sample sheet (CSV; one row per sample)
    sample      unique name                                              required
    outdir      a spatacflow run directory; fragments, the QC table and peaks
                are taken from it                                        or:
    fragments   fragment file
    positions   spot table (barcode,array_row,array_col,...) or QC table
    peaks       peak BED (otherwise peaks are called for the sample)
    ...         any further columns are sample annotation (donor, condition, ...)

What is done
    1. consensus peaks (integration.consensus_peaks)
    2. one spots × consensus-peaks matrix per sample (kept spots), concatenated
    3. joint TF-IDF / LSI / clusters / UMAP
    4. optionally Harmony on the LSI embedding; the uncorrected embedding and
       clusters are kept, and batch mixing is reported for both
    5. pseudobulk per replicate (integration.replicate_key, default: donor, else
       sample) and, when integration.condition_key names a two-level column, a
       replicate-level comparison of conditions, overall and per cluster

Outputs (outdir/)
    consensus_peaks.bed, matrices/<sample>.h5ad, integrated.h5ad, spots.tsv,
    pseudobulk_counts.tsv.gz, pseudobulk_samples.tsv, differential_peaks.tsv,
    differential_peaks_by_cluster.tsv, integration_summary.json
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

from spatacflow.analysis import clustering, differential
from spatacflow.features import matrix as mx
from spatacflow.features import peaks as pk
from spatacflow.integration import batch_correction as bc
from spatacflow.integration.consensus_peaks import consensus_peaks
from spatacflow.qc.filtering import write_json, write_table
from spatacflow.utils import io as sio
from spatacflow.utils.spots import read_spot_table

RESERVED = ("sample", "outdir", "fragments", "positions", "peaks")


def read_sample_sheet(path: str | Path) -> pd.DataFrame:
    """The sample sheet with resolved paths (relative paths: from the sheet's folder)."""
    path = Path(path)
    sep = "\t" if path.suffix.lower() in (".tsv", ".txt") else ","
    df = pd.read_csv(path, sep=sep, dtype=str, keep_default_na=False)
    df.columns = [c.strip() for c in df.columns]
    if "sample" not in df.columns:
        raise ValueError(f"{path}: the sample sheet needs a 'sample' column")
    if df["sample"].duplicated().any():
        raise ValueError(f"{path}: sample names must be unique")
    base = path.resolve().parent

    def resolve(value: str) -> str:
        if not value:
            return ""
        p = Path(value).expanduser()
        return str(p if p.is_absolute() else (base / p).resolve())

    for col in ("outdir", "fragments", "positions", "peaks"):
        if col not in df.columns:
            df[col] = ""
        df[col] = df[col].map(resolve)
    for i, row in df.iterrows():
        if row["outdir"]:
            outs = Path(row["outdir"]) / "outs"
            outs = outs if outs.exists() else Path(row["outdir"])
            # a run that started from an existing fragment file keeps no copy of it: take
            # the file its configuration names, else the fragments of its kept spots
            given = _configured_fragments(Path(row["outdir"]))
            candidates = {
                "fragments": [outs / "fragments.tsv.gz"] + ([given] if given else [])
                + [outs / "fragments_filtered.tsv.gz", outs / "fragments_tissue.tsv.gz"],
                "positions": [outs / "qc" / "spot_qc.tsv", outs / "barcode_layout.csv",
                              outs / "spatial" / "tissue_positions.csv"],
                "peaks": [outs / "features" / "peaks.bed"],
            }
            for col, paths in candidates.items():
                if not row[col]:
                    found = next((str(p) for p in paths if p.exists()), "")
                    df.at[i, col] = found
        if not df.at[i, "fragments"] or not Path(df.at[i, "fragments"]).exists():
            raise FileNotFoundError(f"sample {row['sample']}: no fragment file "
                                    f"({df.at[i, 'fragments'] or 'give fragments or outdir'})")
    return df


def _configured_fragments(run_dir: Path) -> Path | None:
    """input.fragments of the configuration a run directory was last run with."""
    resolved = run_dir / "config.resolved.yaml"
    if not resolved.exists():
        return None
    import yaml

    try:
        value = ((yaml.safe_load(resolved.read_text()) or {}).get("input") or {}).get("fragments")
    except (OSError, ValueError, yaml.YAMLError):
        return None
    return Path(value) if value else None


def _sample_spots(row) -> tuple[pd.DataFrame | None, list[str] | None]:
    """(spot table or None, barcodes to use or None for all)."""
    if not row["positions"] or not Path(row["positions"]).exists():
        return None, None
    path = Path(row["positions"])
    if path.name.endswith(".tsv"):
        table = pd.read_csv(path, sep="\t", na_values=["NA"], dtype={"barcode": str})
    else:
        table = read_spot_table(path)
    if "keep" in table.columns:
        use = table.loc[table["keep"] > 0, "barcode"].astype(str).tolist()
    elif "in_tissue" in table.columns and table["in_tissue"].notna().any():
        use = table.loc[table["in_tissue"] > 0, "barcode"].astype(str).tolist()
    else:
        use = table["barcode"].astype(str).tolist()
    return table, use


def aggregate(sheet: pd.DataFrame, out_dir: str | Path, *, chrom_sizes: dict | None = None,
              blacklist: dict | None = None, genome_size=None, peak_caller: str = "macs3",
              peak_width: int | None = 501, peak_qvalue: float = 0.01,
              count_mode: str = "cutsites", min_samples_per_peak: int = 1,
              batch_correction: str = "none", batch_key: str = "sample",
              condition_key: str | None = None, replicate_key: str = "donor",
              n_components: int = 30, n_neighbors: int = 15, resolution: float = 0.8,
              clustering_method: str = "leiden", min_spots_per_peak: int = 5,
              n_top_features: int = 50000, scale_components: bool = False,
              min_spots_per_pseudobulk: int = 20, seed: int = 0, log=print) -> dict:
    import anndata as ad

    out_dir = Path(out_dir)
    (out_dir / "matrices").mkdir(parents=True, exist_ok=True)
    annotation = [c for c in sheet.columns if c not in RESERVED]
    summary: dict = {"samples": sheet["sample"].tolist(), "annotation": annotation}

    # ── per-sample fragments and peaks ──────────────────────────────────────
    loaded, peak_tables = {}, {}
    sizes = dict(chrom_sizes or {})
    for _, row in sheet.iterrows():
        name = row["sample"]
        spots, use = _sample_spots(row)
        frags = sio.read_fragments(row["fragments"], barcodes=use)
        if use is None:
            use = list(frags.barcodes)
        loaded[name] = (frags, spots)
        if not chrom_sizes:
            for c, s in sio.chrom_sizes_from_fragments(frags).items():
                sizes[c] = max(sizes.get(c, 0), s)
        if row["peaks"] and Path(row["peaks"]).exists():
            peak_tables[name] = pk.read_peaks(row["peaks"])
            source = row["peaks"]
        else:
            peaks, info = pk.call_peaks(row["fragments"], out_dir / "peaks" / name,
                                        caller=peak_caller, barcodes=use, frags=frags,
                                        chrom_sizes=sizes, genome_size=genome_size,
                                        qvalue=peak_qvalue, width=peak_width,
                                        blacklist=blacklist, name=name, log=log)
            peak_tables[name] = peaks
            source = f"called ({info['caller']})"
        log(f"{name}: {len(frags):,} fragments in {frags.n_barcodes:,} spots, "
            f"{len(peak_tables[name]):,} peaks ({source})")

    cons, cinfo = consensus_peaks(peak_tables, width=peak_width, min_samples=min_samples_per_peak,
                                  chrom_sizes=chrom_sizes, blacklist=blacklist)
    if len(cons) == 0:
        raise RuntimeError("no consensus peaks: check the per-sample peak sets")
    pk.write_peaks(out_dir / "consensus_peaks.bed", cons[pk.PEAK_COLUMNS])
    write_table(out_dir / "consensus_peaks.tsv", cons)
    summary["consensus"] = cinfo
    log(f"consensus: {len(cons):,} peaks from {cinfo['pooled_peaks']:,} pooled")

    # ── matrices ────────────────────────────────────────────────────────────
    parts = []
    for _, row in sheet.iterrows():
        name = row["sample"]
        frags, spots = loaded[name]
        a = mx.peak_matrix(frags, cons, spots, mode=count_mode)
        a.obs["barcode"] = a.obs_names.to_numpy()
        a.obs["sample"] = name
        for col in annotation:
            a.obs[col] = row[col]
        a.obs_names = [f"{name}:{b}" for b in a.obs_names]
        for col in a.obs.columns:
            if a.obs[col].dtype == object:
                a.obs[col] = a.obs[col].astype(str)
        mx.write_h5ad(out_dir / "matrices" / f"{name}.h5ad", a)
        parts.append(a)
    loaded.clear()
    adata = ad.concat(parts, join="outer", merge="same", uns_merge="first")
    adata.var = parts[0].var.copy()
    X = sparse.csr_matrix(adata.X)
    depth = np.asarray(X.sum(axis=1)).ravel()
    has = depth > 0
    if not has.all():
        adata, X, depth = adata[has].copy(), X[has], depth[has]
    adata.obs["counts_in_peaks"] = depth
    summary["spots"] = {str(k): int(v) for k, v in adata.obs["sample"].value_counts().items()}

    # ── joint reduction ─────────────────────────────────────────────────────
    red = clustering.reduce(X, depth, n_components=n_components, min_spots=min_spots_per_peak,
                            n_top=n_top_features, scale=scale_components, seed=seed)
    emb = red["embedding"]
    batches = adata.obs[batch_key].astype(str).to_numpy() if batch_key in adata.obs.columns \
        else adata.obs["sample"].astype(str).to_numpy()

    def cluster(e):
        nn, _ = clustering.neighbours(e, n_neighbors)
        return clustering.cluster_graph(clustering.snn_graph(nn), e, method=clustering_method,
                                        resolution=resolution, seed=seed)

    labels, method = cluster(emb)
    umap, umap_method = clustering.umap_embedding(emb, n_neighbors=n_neighbors, seed=seed)
    adata.obsm["X_lsi"] = emb.astype(np.float32)
    adata.obsm["X_umap"] = umap
    adata.obs["cluster"] = pd.Categorical([str(v) for v in labels])
    summary["reduction"] = {"features_used": int(len(red["features"])),
                            "dropped_components": [int(j) + 1 for j in red["dropped_components"]],
                            "clustering": method, "embedding": umap_method,
                            "n_clusters": int(len(np.unique(labels)))}
    summary["batch"] = {"key": batch_key, "correction": "none",
                        "mixing_uncorrected": bc.mixing(emb, batches)}
    final = "cluster"
    if batch_correction == "harmony":
        if not bc.have_harmony():
            summary["batch"]["note"] = "harmonypy is not installed: no correction was applied"
            log(summary["batch"]["note"])
        elif len(np.unique(batches)) < 2:
            summary["batch"]["note"] = "one batch only: nothing to correct"
        else:
            corrected = bc.harmony(emb, batches, seed=seed)
            lab_h, _ = cluster(corrected)
            umap_h, _ = clustering.umap_embedding(corrected, n_neighbors=n_neighbors, seed=seed)
            adata.obsm["X_lsi_harmony"] = corrected
            adata.obsm["X_umap_harmony"] = umap_h
            adata.obs["cluster_harmony"] = pd.Categorical([str(v) for v in lab_h])
            summary["batch"].update(
                correction="harmony", mixing_corrected=bc.mixing(corrected, batches),
                n_clusters_corrected=int(len(np.unique(lab_h))),
                cluster_agreement_ari=clustering.adjusted_rand_index(labels, lab_h))
            final = "cluster_harmony"
            log(f"harmony: batch mixing {summary['batch']['mixing_uncorrected']['score']:.2f} -> "
                f"{summary['batch']['mixing_corrected']['score']:.2f}")
    summary["cluster_labels"] = final

    # ── replicate-level pseudobulk ──────────────────────────────────────────
    rep_key = replicate_key if replicate_key in adata.obs.columns else "sample"
    reps = adata.obs[rep_key].astype(str).to_numpy()
    counts, rep_names = differential.pseudobulk(X, reps)
    peak_names = adata.var_names.to_numpy()
    pb = pd.DataFrame(counts.T.astype(np.int64), index=peak_names, columns=rep_names)
    pb.index.name = "peak"
    pb.to_csv(out_dir / "pseudobulk_counts.tsv.gz", sep="\t", compression="gzip")
    meta = adata.obs.groupby(rep_key, observed=True).agg(
        spots=("sample", "size"), counts=("counts_in_peaks", "sum")).reset_index()
    for col in annotation + ["sample"]:
        if col != rep_key and col in adata.obs.columns:
            first = adata.obs.groupby(rep_key, observed=True)[col].agg(
                lambda v: ";".join(sorted(set(map(str, v)))))
            meta[col] = meta[rep_key].map(first).to_numpy()
    write_table(out_dir / "pseudobulk_samples.tsv", meta)
    summary["pseudobulk"] = {"replicate_key": rep_key, "replicates": len(rep_names)}

    if condition_key and condition_key in adata.obs.columns:
        cond_of = adata.obs.groupby(rep_key, observed=True)[condition_key].agg(
            lambda v: sorted(set(map(str, v))))
        mixed = [r for r, v in cond_of.items() if len(v) != 1]
        levels = sorted({v[0] for v in cond_of if len(v) == 1})
        comp = {"condition_key": condition_key, "levels": levels}
        if mixed:
            comp["skipped"] = f"replicates with more than one condition: {mixed}"
        elif len(levels) != 2:
            comp["skipped"] = "the comparison needs exactly two conditions"
        else:
            cond = np.array([cond_of[r][0] for r in rep_names])
            res = differential.pseudobulk_test(counts, cond, names=peak_names)
            write_table(out_dir / "differential_peaks.tsv",
                        res.sort_values("pvalue", kind="stable"))
            comp.update(reference=res.attrs.get("reference"), other=res.attrs.get("other"),
                        replicates={lv: int((cond == lv).sum()) for lv in levels},
                        significant=int((res["padj"] <= 0.05).sum()),
                        tested=int(res["pvalue"].notna().sum()))
            prior = res.attrs.get("prior_df")
            if prior is not None:           # JSON has no infinity
                comp["prior_df"] = round(prior, 1) if np.isfinite(prior) else "infinite"
            if not res["pvalue"].notna().any():
                comp["note"] = ("fewer than two replicates in a condition: fold changes only, "
                                "no p-values")
            # the same comparison within every cluster
            cl = adata.obs[final].astype(str).to_numpy()
            rows = []
            for c in sorted(set(cl), key=lambda v: (len(v), v)):
                m = cl == c
                cc, names_c = differential.pseudobulk(X[m], reps[m])
                n_spots = pd.Series(reps[m]).value_counts()
                ok = np.array([n_spots.get(r, 0) >= min_spots_per_pseudobulk for r in names_c])
                if ok.sum() < 2:
                    continue
                cond_c = np.array([cond_of[r][0] for r in np.array(names_c)[ok]])
                if len(set(cond_c)) != 2:
                    continue
                r_c = differential.pseudobulk_test(cc[ok], cond_c, names=peak_names,
                                                   reference=res.attrs.get("reference"))
                r_c.insert(0, "cluster", c)
                rows.append(r_c[(r_c["padj"] <= 0.05) | r_c["pvalue"].isna()]
                            .sort_values("pvalue", kind="stable").head(5000))
            if rows:
                write_table(out_dir / "differential_peaks_by_cluster.tsv",
                            pd.concat(rows, ignore_index=True))
            comp["clusters_compared"] = len(rows)
            log(f"{condition_key}: {comp['other']} vs {comp['reference']}, "
                f"{comp['significant']:,} peaks at FDR 0.05")
        summary["comparison"] = comp

    # ── write ───────────────────────────────────────────────────────────────
    spots_out = adata.obs.copy()
    spots_out.insert(0, "spot", adata.obs_names.to_numpy())
    spots_out["umap_1"], spots_out["umap_2"] = umap[:, 0], umap[:, 1]
    if "X_umap_harmony" in adata.obsm:
        spots_out["umap_harmony_1"] = adata.obsm["X_umap_harmony"][:, 0]
        spots_out["umap_harmony_2"] = adata.obsm["X_umap_harmony"][:, 1]
    keep_cols = [c for c in spots_out.columns if c in (
        "spot", "sample", "barcode", "array_row", "array_col", "x_um", "y_um", "cluster",
        "cluster_harmony", "counts_in_peaks", "umap_1", "umap_2", "umap_harmony_1",
        "umap_harmony_2") or c in annotation]
    spots_out[keep_cols].to_csv(out_dir / "spots.tsv", sep="\t", index=False, na_rep="NA",
                                float_format="%.6g", lineterminator="\n")
    for col in adata.obs.columns:
        if adata.obs[col].dtype == object:
            adata.obs[col] = adata.obs[col].astype(str)
    adata.write_h5ad(out_dir / "integrated.h5ad", compression="gzip")
    comp_table = pd.crosstab(adata.obs[final].astype(str), adata.obs["sample"].astype(str))
    comp_table.to_csv(out_dir / "cluster_composition.tsv", sep="\t")
    summary["cluster_composition"] = {str(c): {str(s): int(v) for s, v in r.items()}
                                      for c, r in comp_table.iterrows()}
    write_json(out_dir / "integration_summary.json", summary)
    return summary


def make_stage(cfg, samples: str | Path):
    """`spatacflow aggregate` as one stage of the workflow engine.

    Results go to <outdir>/outs/; the stage is redone when the sample sheet, a
    sample's fragments, spot table or peaks, or the settings change.
    """
    from spatacflow.workflow import Stage, StageError

    sheet = read_sample_sheet(samples)
    paths = cfg.paths()
    an, integ, ref = cfg.analysis, cfg.integration, cfg.reference
    files = [Path(samples)]
    for col in ("fragments", "positions", "peaks"):
        files += [Path(p) for p in sheet[col] if p]

    def run(ctx) -> None:
        sizes = None
        if ref.chrom_sizes and Path(ref.chrom_sizes).exists():
            sizes = sio.read_chrom_sizes(ref.chrom_sizes)
        blacklist = None
        if ref.blacklist and Path(ref.blacklist).exists():
            from spatacflow.qc.atac_metrics import read_intervals
            blacklist = read_intervals(ref.blacklist)
        try:
            s = aggregate(
                sheet, paths.outs, chrom_sizes=sizes, blacklist=blacklist,
                genome_size=ref.genome_size, peak_caller=an.peak_caller,
                peak_width=an.peak_width, peak_qvalue=an.peak_qvalue, count_mode=an.count_mode,
                min_samples_per_peak=integ.min_samples_per_peak,
                batch_correction=integ.batch_correction, batch_key=integ.batch_key,
                condition_key=integ.condition_key, replicate_key=integ.replicate_key,
                n_components=an.n_components, n_neighbors=an.n_neighbors,
                resolution=an.resolution, clustering_method=an.clustering,
                min_spots_per_peak=an.min_spots_per_peak, n_top_features=an.n_top_features,
                scale_components=an.scale_components, seed=an.seed, log=ctx.info)
        except (ValueError, FileNotFoundError) as exc:
            raise StageError(str(exc)) from exc
        ctx.info(f"{len(s.get('samples', []))} samples integrated")

    keys = ("peak_caller", "peak_width", "peak_qvalue", "count_mode", "n_components",
            "n_neighbors", "resolution", "clustering", "min_spots_per_peak", "n_top_features",
            "scale_components", "seed")
    return Stage("aggregate", "multi-sample integration", run, inputs=files,
                 optional_inputs=[Path(p) for p in (ref.chrom_sizes, ref.blacklist) if p],
                 outputs=[paths.outs / "integrated.h5ad", paths.outs / "consensus_peaks.bed",
                          paths.outs / "integration_summary.json"],
                 params={"analysis": {k: getattr(an, k) for k in keys},
                         "integration": integ.model_dump(mode="json"),
                         "genome_size": ref.genome_size}, group="integration")
