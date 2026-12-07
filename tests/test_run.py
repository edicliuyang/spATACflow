"""A simulated sample through the whole workflow, checked against the simulated truth.

Everything here goes through the command line (`python -m spatacflow ...`).
"""
from __future__ import annotations

import gzip
import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from conftest import FAST, spatacflow, stage_states

pytestmark = pytest.mark.slow


def md5(path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def table(path, **kw) -> pd.DataFrame:
    return pd.read_csv(path, sep="\t", dtype={"barcode": str}, **kw)


def test_outputs_of_a_complete_run(run_dir):
    outs = run_dir / "outs"
    expected = [
        "fragments_tissue.tsv.gz", "fragments_filtered.tsv.gz", "barcode_layout.csv",
        "saturation.tsv", "saturation.json",
        "qc/spot_metrics.tsv", "qc/spot_qc.tsv", "qc/qc_metrics.json", "qc/qc_summary.json",
        "qc/tss_profile.tsv", "qc/fragment_lengths.tsv",
        "artifacts/artifact_summary.json", "artifacts/channel_qc.tsv",
        "artifacts/spot_artifacts.tsv", "artifacts/correction_factors.tsv",
        "artifacts/fragment_sharing_classes.tsv",
        "features/peaks.bed", "features/peak_matrix.h5ad", "features/peak_matrix.h5",
        "features/bin_matrix_5kb.h5ad", "features/gene_activity.h5ad",
        "analysis/analysis.h5ad", "analysis/spots.tsv", "analysis/marker_peaks.tsv",
        "analysis/spatial_peaks.tsv", "analysis/analysis_summary.json",
        "summary_metrics.json", "alarms.json", "run_info.json", "web_summary.html",
    ]
    missing = [f for f in expected if not (outs / f).is_file() or (outs / f).stat().st_size == 0]
    assert not missing
    assert (run_dir / "config.resolved.yaml").is_file() and (run_dir / "logs" / "pipeline.log").is_file()
    status = spatacflow("status", "--outdir", run_dir).stdout
    assert "failed" not in status and status.count("complete") >= 10


def test_input_fragment_file_is_never_changed(sim, run_dir):
    """Module 4 stores factors next to the counts; no stage rewrites the fragments."""
    assert md5(sim / "fragments.tsv.gz") == (sim / "fragments.md5").read_text()   # before the run
    factors = table(run_dir / "outs" / "artifacts" / "correction_factors.tsv")
    assert "size_factor" in factors.columns and (factors["size_factor"] > 0).all()


def test_filtered_fragments_are_the_kept_spots(sim, run_dir):
    qc = table(run_dir / "outs" / "qc" / "spot_qc.tsv")
    kept = set(qc.loc[qc["keep"] == 1, "barcode"])
    with gzip.open(run_dir / "outs" / "fragments_filtered.tsv.gz", "rt") as fh:
        seen = {line.split("\t")[3] for line in fh}
    assert seen and seen <= kept
    truth = table(sim / "truth" / "spots.tsv")
    tissue = set(truth.loc[truth["domain"] > 0, "barcode"])
    assert kept <= tissue and len(kept) > 0.8 * len(tissue)
    off = qc[~qc["barcode"].isin(tissue)]
    assert off["flags"].str.contains("OFF_TISSUE").all()


def test_qc_metrics_are_plausible(run_dir):
    lib = json.loads((run_dir / "outs" / "qc" / "qc_metrics.json").read_text())
    assert lib["tss_enrichment_score"] > 5 and 0.2 < lib["frip"] < 0.6
    summary = json.loads((run_dir / "outs" / "qc" / "qc_summary.json").read_text())
    assert summary["frip_source"] == "final"                 # recomputed with the final peaks
    sat = json.loads((run_dir / "outs" / "saturation.json").read_text())
    assert 0.1 < sat["sequencing_saturation"] < 0.6
    metrics = json.loads((run_dir / "outs" / "summary_metrics.json").read_text())
    assert metrics["tissue_to_background_ratio"] > 5
    alarms = json.loads((run_dir / "outs" / "alarms.json").read_text())
    assert not [k for k, a in alarms.items() if a["level"] == "ERROR"]


def test_domains_follow_the_simulated_domains(sim, run_dir):
    from spatacflow.analysis.clustering import adjusted_rand_index

    spots = table(run_dir / "outs" / "analysis" / "spots.tsv")
    truth = table(sim / "truth" / "spots.tsv")
    m = spots[spots["analysed"] > 0].merge(truth[["barcode", "domain"]], on="barcode",
                                           suffixes=("", "_true"))
    assert len(m) > 200
    assert adjusted_rand_index(m["domain"].to_numpy(), m["domain_true"].to_numpy()) > 0.8
    summary = json.loads((run_dir / "outs" / "analysis" / "analysis_summary.json").read_text())
    support = summary["domain_support"]
    assert support["domains_with_markers"] == support["domains"] >= 3
    assert summary["spatial_peaks"]["spatially_variable"] > 50
    markers = table(run_dir / "outs" / "analysis" / "marker_peaks.tsv")
    assert (markers["padj"] <= 0.05).all() and markers["group"].nunique() == support["domains"]


def test_marker_peaks_are_simulated_domain_peaks(sim, run_dir):
    markers = table(run_dir / "outs" / "analysis" / "marker_peaks.tsv")
    truth = pd.read_csv(sim / "truth" / "peaks.tsv", sep="\t")
    specific = truth[truth["marker_of_domain"] > 0]
    loc = markers["feature"].str.extract(r"(?P<chrom>[^:]+):(?P<start>\d+)-(?P<end>\d+)")
    mid = (loc["start"].astype(int) + loc["end"].astype(int)) // 2
    hit = np.zeros(len(markers), dtype=bool)
    for chrom, part in specific.groupby("chrom"):
        on = (loc["chrom"] == chrom).to_numpy()
        starts = np.sort(part["start"].to_numpy())
        ends = part["end"].to_numpy()[np.argsort(part["start"].to_numpy())]
        j = np.clip(np.searchsorted(starts, mid[on], side="right") - 1, 0, len(starts) - 1)
        hit[on] = (mid[on] >= starts[j]) & (mid[on] <= ends[j])
    assert hit.mean() > 0.9


def test_depleted_channel_is_flagged(sim, run_dir):
    ch = pd.read_csv(sim / "truth" / "channels.tsv", sep="\t")
    hit = ch[ch["artifact"] == "depletion"].iloc[0]
    qc = table(run_dir / "outs" / "qc" / "spot_qc.tsv")
    axis = "array_row" if hit["axis"] == "row" else "array_col"
    on = qc[(qc[axis] == hit["index"]) & (qc["in_tissue"] > 0)]
    off = qc[(qc[axis] != hit["index"]) & (qc["in_tissue"] > 0)]
    assert len(on) >= 5
    assert on["flags"].str.contains("CHANNEL_ARTIFACT").mean() > 0.8
    assert off["flags"].str.contains("CHANNEL_ARTIFACT").mean() < 0.1
    sharing = json.loads((run_dir / "outs" / "artifacts" / "artifact_summary.json").read_text())
    enrichment = sharing["leakage"]["enrichment"]
    assert enrichment["same_row"] > 3 and enrichment["same_col"] > 3   # 2% leakage was injected


def test_report_is_one_self_contained_file(run_dir):
    html = (run_dir / "outs" / "web_summary.html").read_text(encoding="utf-8")
    assert len(html) > 1_000_000 and "<script src=" not in html        # plotly.js is inline
    for tab in ("Overview", "Spatial QC", "Artifacts", "Analysis"):
        assert f">{tab}</button>" in html
    start = html.index('<script id="payload" type="application/json">') + 45
    data = json.loads(html[start:html.index("</script>", start)].replace("<\\/", "</"))
    assert data["meta"]["array"] is True and data["meta"]["unit"] == "spot"
    assert data["spatial"]["available"] and data["artifacts"]["available"]
    assert data["analysis"]["available"] and data["analysis"]["n_domains"] >= 3
    assert len(data["overview"]["saturation"]["read_pairs"]) > 5
    for name in ("qc_overview.png", "spatial_qc.png", "artifacts.png", "domains.png"):
        assert (run_dir / "outs" / "plots" / name).stat().st_size > 10_000


def test_resume_reuses_finished_stages(run_dir):
    states = stage_states(spatacflow("run", "--outdir", run_dir, "--dry-run").stdout)
    for stage in ("layout", "qc_metrics", "artifact", "peaks", "qc_flags", "matrices", "analysis"):
        assert states[stage] == "up to date", stage


def test_a_threshold_only_redoes_the_flags(run_dir):
    out = spatacflow("qc", "--outdir", run_dir, "--min-fragments", "450", "--dry-run").stdout
    states = stage_states(out)
    assert states["qc_metrics"] == "up to date" and states["qc_flags"] == "run"
    out = spatacflow("run", "--outdir", run_dir, "--set", "analysis.resolution=1.1",
                     "--dry-run").stdout
    states = stage_states(out)
    assert states["qc_flags"] == states["matrices"] == "up to date" and states["analysis"] == "run"


def test_preflight_stops_a_run_with_a_missing_input(sim, tmp_path):
    proc = spatacflow("run", "--config", sim / "config.yaml", "--outdir", tmp_path / "x", *FAST,
                      "--set", f"analysis.signatures={tmp_path / 'none.csv'}", check=False)
    assert proc.returncode == 2
    assert "analysis.signatures: file not found" in proc.stdout
    assert "nothing was started" in proc.stderr and not (tmp_path / "x" / ".state").exists()


def test_10x_mode_runs_without_array_stages(sim, tmp_path):
    ref = sim / "reference"
    out = tmp_path / "tenx"
    proc = spatacflow(
        "run", "--chemistry", "10x_atac", "--sample-id", "tenx",
        "--fragments", sim / "fragments.tsv.gz", "--outdir", out, *FAST,
        "--set", f"reference.chrom_sizes={ref / 'chrom.sizes'}",
        "--set", f"reference.tss={ref / 'tss.bed'}", "--set", f"reference.genes={ref / 'genes.bed'}",
        "--set", "reference.genome=simulated")
    assert "[layout]" not in proc.stdout and "[artifact]" not in proc.stdout
    outs = out / "outs"
    assert not (outs / "artifacts").exists() and not (outs / "spatial").exists()
    metrics = json.loads((outs / "summary_metrics.json").read_text())
    assert metrics["array"] is False
    levels = pd.Series({k: a["level"] for k, a in
                        json.loads((outs / "alarms.json").read_text()).items()})
    assert (levels == "NA").sum() >= 10 and not levels.isin(["WARN", "ERROR"]).any()
    spots = table(outs / "analysis" / "spots.tsv")
    assert spots["analysed"].sum() > 200
    truth = table(sim / "truth" / "spots.tsv").rename(columns={"domain": "truth"})
    m = spots[spots["analysed"] > 0].merge(truth[["barcode", "truth"]], on="barcode")
    from spatacflow.analysis.clustering import adjusted_rand_index
    # no array graph to lean on: the clusters come from chromatin alone
    assert adjusted_rand_index(m["cluster"].to_numpy(), m["truth"].to_numpy()) > 0.8
    html = (outs / "web_summary.html").read_text(encoding="utf-8")
    assert '"array":false' in html and '"unit":"barcode"' in html
    assert "Median unique fragments per kept barcode" in html
