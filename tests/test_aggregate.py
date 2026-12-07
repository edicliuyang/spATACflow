"""Module 7 on four simulated samples: two controls and two treated sections of one experiment."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from conftest import spatacflow

pytestmark = pytest.mark.slow

QUICK = ["--set", "analysis.peak_caller=builtin", "--set", "analysis.tracks=false",
         "--set", "analysis.spatial_permutations=0", "--set", "analysis.motif_activity=false",
         "--set", "qc.min_fragments=300"]


@pytest.fixture(scope="module")
def experiment(tmp_path_factory):
    from spatacflow.simulate import simulate

    base = tmp_path_factory.mktemp("experiment")
    rows = []
    for i, (donor, condition, fold) in enumerate(
            [("d1", "control", 1.0), ("d2", "control", 1.0),
             ("d3", "treated", 3.0), ("d4", "treated", 3.0)], start=1):
        name = f"s{i}"
        simulate(base / name, rows=16, cols=16, domains=3, mean_fragments=2500, seed=21,
                 sample_seed=i, condition_fold=fold, log=lambda *a, **k: None)
        spatacflow("run", "--config", base / name / "config.yaml", "--sample-id", name, *QUICK)
        rows.append({"sample": name, "outdir": f"{name}/results", "donor": donor,
                     "condition": condition})
    pd.DataFrame(rows).to_csv(base / "samples.csv", index=False)
    spatacflow("aggregate", "--samples", base / "samples.csv", "--outdir", base / "joint",
               "--condition-key", "condition", "--replicate-key", "donor",
               "--set", f"reference.chrom_sizes={base / 's1' / 'reference' / 'chrom.sizes'}")
    return base


def test_outputs(experiment):
    outs = experiment / "joint" / "outs"
    for name in ("consensus_peaks.bed", "consensus_peaks.tsv", "integrated.h5ad", "spots.tsv",
                 "pseudobulk_counts.tsv.gz", "pseudobulk_samples.tsv", "differential_peaks.tsv",
                 "cluster_composition.tsv", "integration_summary.json"):
        assert (outs / name).is_file() and (outs / name).stat().st_size > 0, name
    assert len(list((outs / "matrices").iterdir())) >= 4       # one matrix per sample


def test_consensus_peaks_are_shared_by_the_samples(experiment):
    outs = experiment / "joint" / "outs"
    cons = pd.read_csv(outs / "consensus_peaks.tsv", sep="\t")
    truth = pd.read_csv(experiment / "s1" / "truth" / "peaks.tsv", sep="\t")
    assert 0.6 * len(truth) < len(cons) < 1.2 * len(truth)
    assert (cons["n_samples"] == 4).mean() > 0.5
    summary = json.loads((outs / "integration_summary.json").read_text())
    assert summary["consensus"]["samples"] == 4


def test_joint_clusters_follow_the_domains_not_the_samples(experiment):
    from spatacflow.analysis.clustering import adjusted_rand_index

    spots = pd.read_csv(experiment / "joint" / "outs" / "spots.tsv", sep="\t",
                        dtype={"barcode": str})
    truth = pd.concat([pd.read_csv(experiment / s / "truth" / "spots.tsv", sep="\t",
                                   dtype={"barcode": str}).assign(sample=s)
                       for s in ("s1", "s2", "s3", "s4")])
    m = spots.merge(truth[["sample", "barcode", "domain"]].rename(columns={"domain": "domain_true"}),
                    on=["sample", "barcode"])
    assert len(m) == len(spots) > 400
    assert adjusted_rand_index(m["cluster"].to_numpy(), m["domain_true"].to_numpy()) > 0.7
    assert adjusted_rand_index(m["cluster"].to_numpy(), m["sample"].to_numpy()) < 0.1
    comp = pd.read_csv(experiment / "joint" / "outs" / "cluster_composition.tsv", sep="\t",
                       index_col=0)
    assert comp.shape[0] >= 3 and (comp.to_numpy() > 0).mean() > 0.9   # every sample in every cluster


def test_condition_comparison_finds_the_responsive_peaks(experiment):
    outs = experiment / "joint" / "outs"
    d = pd.read_csv(outs / "differential_peaks.tsv", sep="\t")
    truth = pd.read_csv(experiment / "s1" / "truth" / "peaks.tsv", sep="\t")
    resp = truth[truth["condition_responsive"] == 1]
    loc = d["feature"].str.extract(r"(?P<chrom>[^:]+):(?P<start>\d+)-(?P<end>\d+)")
    mid = ((loc["start"].astype(int) + loc["end"].astype(int)) // 2).to_numpy()
    is_resp = np.zeros(len(d), dtype=bool)
    for chrom, part in resp.groupby("chrom"):
        on = (loc["chrom"] == chrom).to_numpy()
        order = np.argsort(part["start"].to_numpy())
        starts, ends = part["start"].to_numpy()[order], part["end"].to_numpy()[order]
        j = np.clip(np.searchsorted(starts, mid[on], side="right") - 1, 0, len(starts) - 1)
        is_resp[on] = (mid[on] >= starts[j]) & (mid[on] <= ends[j])
    sig = (d["padj"] <= 0.05).to_numpy()
    assert sig.sum() >= 10
    assert (sig & is_resp).sum() / sig.sum() > 0.9             # precision
    assert (sig & is_resp).sum() / max(is_resp.sum(), 1) > 0.3  # recall with two replicates each
    assert d.loc[sig & is_resp, "log2fc"].median() > 1.0       # simulated fold: 3
    samples = pd.read_csv(outs / "pseudobulk_samples.tsv", sep="\t")
    assert len(samples) == 4                                   # replicates, not spots, are tested


def test_resume_and_missing_runs(experiment, tmp_path):
    again = spatacflow("aggregate", "--samples", experiment / "samples.csv",
                       "--outdir", experiment / "joint", "--condition-key", "condition",
                       "--replicate-key", "donor", "--set",
                       f"reference.chrom_sizes={experiment / 's1' / 'reference' / 'chrom.sizes'}")
    assert "up to date, skipped" in again.stdout
    bad = tmp_path / "samples.csv"
    bad.write_text("sample,outdir\nx,/no/such/run\n")
    proc = spatacflow("aggregate", "--samples", bad, "--outdir", tmp_path / "j", check=False)
    assert proc.returncode != 0 and "x" in (proc.stdout + proc.stderr)
