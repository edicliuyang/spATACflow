"""The statistics behind the calls: spatial test, flags, alerts, saturation, tests between samples."""
from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from spatacflow.analysis import differential, spatial_peaks
from spatacflow.integration.consensus_peaks import consensus_peaks
from spatacflow.preprocessing.saturation import estimate_library_size
from spatacflow.qc import metric_eval
from spatacflow.qc.filtering import Thresholds, flag_spots
from spatacflow.reporting.web_summary import fmt_compact


# ── spatially variable features ───────────────────────────────────────────────

def grid(n=24):
    r, c = np.divmod(np.arange(n * n), n)
    return pd.DataFrame({"barcode": [f"b{i}" for i in range(n * n)], "array_row": r,
                         "array_col": c})


def sparse_noise(rng, n_spots, n_features):
    """Features of every sparsity, none of them with any spatial structure."""
    rates = 10 ** rng.uniform(-2.3, -0.3, size=n_features)        # 0.5% to 50% of the spots
    return sparse.csc_matrix(rng.poisson(rates, size=(n_spots, n_features)).astype(float))


def test_null_features_are_not_called_spatially_variable():
    rng = np.random.default_rng(0)
    spots = grid()
    X = sparse_noise(rng, len(spots), 6000)
    table, summary = spatial_peaks.spatial_features(
        X, spots, np.ones(len(spots), dtype=bool), permutations=20, artifact_aware=False, seed=1)
    tested = table["pvalue"].notna()
    assert tested.sum() > 4000
    assert summary["spatially_variable"] <= 3                 # FDR 0.05 on pure noise
    # calibrated p-values: about 1% below 0.01 (the normal approximation gives several times that)
    assert 0.003 < (table.loc[tested, "pvalue"] < 0.01).mean() < 0.02
    assert "permutation" in summary["pvalues"]


def test_normal_approximation_overcalls_sparse_features():
    """Why permutations are the default: with 0 permutations sparse noise is called."""
    rng = np.random.default_rng(0)
    spots = grid()
    X = sparse_noise(rng, len(spots), 6000)
    _, normal = spatial_peaks.spatial_features(
        X, spots, np.ones(len(spots), dtype=bool), permutations=0, artifact_aware=False)
    _, pooled = spatial_peaks.spatial_features(
        X, spots, np.ones(len(spots), dtype=bool), permutations=20, artifact_aware=False, seed=1)
    assert normal["spatially_variable"] > 10 * max(pooled["spatially_variable"], 1)


def test_planted_patterns_are_found():
    rng = np.random.default_rng(2)
    spots = grid()
    n = len(spots)
    X = sparse_noise(rng, n, 4000).tolil()
    block = ((spots["array_row"] < 12) & (spots["array_col"] < 12)).to_numpy()
    planted = np.arange(40)
    for j in planted:                                         # open in one quarter of the array
        X[:, j] = rng.poisson(np.where(block, 1.2, 0.05))[:, None]
    table, summary = spatial_peaks.spatial_features(
        X.tocsc(), spots, np.ones(n, dtype=bool), permutations=20, artifact_aware=False, seed=3)
    called = set(np.flatnonzero(table["spatially_variable"].to_numpy()))
    assert len(called & set(planted)) >= 36
    assert len(called - set(planted)) <= 3
    assert table.loc[planted, "morans_i"].median() > 0.2 > table.loc[100:, "morans_i"].abs().median()


def test_wider_neighbourhood_has_more_power_for_sparse_patterns():
    rng = np.random.default_rng(5)
    spots = grid()
    n = len(spots)
    X = sparse_noise(rng, n, 4000).tolil()
    block = ((spots["array_row"] >= 8) & (spots["array_row"] < 18) &
             (spots["array_col"] >= 8) & (spots["array_col"] < 18)).to_numpy()
    planted = np.arange(150)
    for j in planted:                                         # weak: seen in ~8% of the block
        X[:, j] = rng.poisson(np.where(block, 0.08, 0.004))[:, None]
    found = {}
    for radius in (1, 3):
        table, _ = spatial_peaks.spatial_features(
            X.tocsc(), spots, np.ones(n, dtype=bool), permutations=20, radius=radius,
            artifact_aware=False, seed=3)
        sv = table["spatially_variable"].to_numpy()
        found[radius] = int(sv[planted].sum())
        assert int(sv[len(planted):].sum()) <= 3
    assert found[3] > found[1]


def test_morans_i_of_a_gradient_and_of_a_checkerboard():
    spots = grid(12)
    mask = np.ones(len(spots), dtype=bool)
    W, _, _ = spatial_peaks.directional_graphs(spots, mask, radius=1)
    gradient = spots["array_row"].to_numpy(dtype=float)
    checker = ((spots["array_row"] + spots["array_col"]) % 2).to_numpy(dtype=float)
    I, z, _ = spatial_peaks.morans_i_features(sparse.csc_matrix(np.c_[gradient, checker]), W)
    assert I[0] > 0.6 and z[0] > 5
    assert I[1] < 0                       # neighbours differ (diagonals keep it above -1)


def test_strata_hold_enough_features():
    n = np.r_[np.full(900, 3), np.full(1500, 4), np.full(2600, 5), np.full(300, 60)]
    strata = spatial_peaks.strata_by_detection(n, min_size=2000)
    sizes = np.bincount(strata)
    assert (sizes >= 2000).all()                              # the short tail joined a stratum
    assert strata[0] == strata[1000] != strata[-301]          # 3 and 4 pooled, 5 on its own
    assert strata[-1] == strata[-301]


def test_tail_fit_gives_p_values_below_the_permutation_floor():
    rng = np.random.default_rng(1)
    null = np.sort(rng.standard_normal(20000))
    p = spatial_peaks.empirical_pvalues(np.array([0.0, 2.0, 4.5, 7.0]), null)
    assert abs(p[0] - 0.5) < 0.02 and abs(p[1] - 0.0228) < 0.006
    assert p[2] < 1.0 / 20001 and p[3] < p[2]                 # beyond the null sample
    assert p[2] > 1e-9                                        # but not absurdly small
    assert (np.diff(p) < 0).all()


# ── QC flags ──────────────────────────────────────────────────────────────────

def spot_table():
    return pd.DataFrame({
        "barcode": list("abcdefg"),
        "fragments": [5000, 400, 0, 6000, 7000, 8000, 300],
        "tss_enrichment": [8.0, 6.0, np.nan, 1.0, 9.0, 7.0, 0.5],
        "frip": [0.30, 0.25, np.nan, 0.20, 0.01, 0.30, 0.02],
        "in_tissue": [1, 1, 1, 1, 1, 0, 0],
    })


def test_flags_are_not_exclusive_and_pass_means_no_flag():
    t, not_evaluated = flag_spots(spot_table(), Thresholds(min_fragments=1000))
    flags = dict(zip(t["barcode"], t["flags"]))
    assert flags == {"a": "PASS", "b": "LOW_DEPTH", "c": "MISSING", "d": "LOW_TSS",
                     "e": "LOW_FRIP", "f": "OFF_TISSUE",
                     "g": "LOW_DEPTH,LOW_TSS,LOW_FRIP,OFF_TISSUE"}
    assert t["pass"].tolist() == [1, 0, 0, 0, 0, 0, 0] and t["keep"].tolist() == t["pass"].tolist()
    assert t["flag_low_depth"].tolist() == [0, 1, 0, 0, 0, 0, 1]
    assert any("CHANNEL_ARTIFACT" in n for n in not_evaluated) and "CONTAMINATION" in not_evaluated


def test_thresholds_change_the_flags_without_new_metrics():
    table = spot_table()
    strict, _ = flag_spots(table, Thresholds(min_fragments=5500, min_tss=7.5))
    loose, _ = flag_spots(table, Thresholds(min_fragments=100, min_tss=0.1, min_frip=0.0))
    assert strict["keep"].sum() == 0
    assert loose["keep"].tolist() == [1, 1, 0, 1, 1, 0, 0]    # only MISSING and OFF_TISSUE left


def test_artifact_flags_are_reported_but_keep_the_spot_by_default():
    art = pd.DataFrame({"barcode": ["a", "d", "e"], "channel_artifact": [1, 0, 0],
                        "contamination_score": [0.02, 0.5, 0.0], "local_depth_z": [0.1, 0.2, 9.0]})
    thr = Thresholds(min_fragments=1000, min_tss=0.0, min_frip=0.0)
    t, not_evaluated = flag_spots(spot_table(), thr, art)
    flags = dict(zip(t["barcode"], t["flags"]))
    assert flags["a"] == "CHANNEL_ARTIFACT" and flags["d"] == "CONTAMINATION"
    assert flags["e"] == "CHANNEL_ARTIFACT"                   # local depth outlier
    keep = dict(zip(t["barcode"], t["keep"]))
    assert keep["a"] == keep["d"] == keep["e"] == 1 and not not_evaluated
    assert dict(zip(t["barcode"], t["pass"]))["a"] == 0
    excl = Thresholds(min_fragments=1000, min_tss=0.0, min_frip=0.0,
                      exclude_flags=("MISSING", "OFF_TISSUE", "CHANNEL_ARTIFACT", "CONTAMINATION"))
    t2, _ = flag_spots(spot_table(), excl, art)
    assert dict(zip(t2["barcode"], t2["keep"])) == {"a": 0, "b": 1, "c": 0, "d": 0, "e": 0,
                                                    "f": 0, "g": 0}


def test_flags_that_cannot_be_evaluated_are_named():
    table = spot_table().drop(columns=["tss_enrichment", "in_tissue"])
    t, not_evaluated = flag_spots(table, Thresholds())
    assert {"OFF_TISSUE", "LOW_TSS"} <= set(not_evaluated)
    assert "LOW_TSS" not in ",".join(t["flags"]) and "OFF_TISSUE" not in ",".join(t["flags"])


# ── run metrics and alerts ────────────────────────────────────────────────────

def test_registry_is_complete_and_evaluates():
    registry = metric_eval.load_registry()
    keys = [r["key"] for r in registry]
    assert len(keys) == len(set(keys)) > 20
    for row in registry:
        assert row["eval_type"] in ("low_is_bad", "high_is_bad", "range", "info", ""), row["key"]
        assert row["display_name"] and row["category"]
    alarms = metric_eval.evaluate({"tss_enrichment_score": 0.5, "frip": 0.9,
                                   "tissue_to_background_ratio": 0.8}, registry)
    assert alarms["tss_enrichment_score"]["level"] in ("WARN", "ERROR")
    assert alarms["frip"]["level"] == "OK" and alarms["frip"]["formatted"] == "90.0%"
    assert alarms["tissue_to_background_ratio"]["level"] == "ERROR"
    assert "0.8×" in alarms["tissue_to_background_ratio"]["message"]
    assert alarms["mapping_rate"]["level"] == "MISSING"


def test_array_metrics_do_not_apply_without_an_array():
    registry = metric_eval.load_registry()
    alarms = metric_eval.evaluate({"array": False, "tss_enrichment_score": 9.0,
                                   "tissue_to_background_ratio": 0.1}, registry)
    levels = {k: v["level"] for k, v in alarms.items()}
    assert levels["tissue_to_background_ratio"] == "NA"       # not an error for a 10x library
    assert levels["channels_failed"] == "NA" and levels["registration_rmse_px"] == "NA"
    assert levels["tss_enrichment_score"] == "OK" and levels["mapping_rate"] == "MISSING"
    assert not [k for k, v in levels.items() if v in ("WARN", "ERROR")]


def test_channel_barcode_metrics_do_not_apply_to_cell_barcodes(tmp_path):
    registry = metric_eval.load_registry()
    # a chip: six channel barcodes without a read are a failure
    chip = metric_eval.evaluate({"silent_whitelist_blocks": 6, "me_found_fraction": 0.4,
                                 "suspected_missing_whitelist_blocks": 3}, registry)
    assert {chip[k]["level"] for k in metric_eval.ARRAY_KEYS} == {"ERROR"}
    # a 10x library: most of the 737,000 barcodes of the list are unused by design
    (tmp_path / "barcode_metrics.json").write_text(json.dumps({
        "platform": "10x", "total_reads": 1000, "valid_barcode_fraction": 0.95,
        "corrected_fraction": 0.02, "me": None, "silent_bc2_blocks": [],
        "silent_bc1_blocks": [], "suspected_missing_whitelist_blocks": []}))
    metrics = metric_eval.collect_metrics(tmp_path)
    assert metrics["array"] is False and metrics["valid_barcode_rate"] == 0.95
    alarms = metric_eval.evaluate(metrics, registry)
    for key in metric_eval.ARRAY_KEYS:
        assert alarms[key]["level"] == "NA" and alarms[key]["value"] is None
    assert alarms["valid_barcode_rate"]["level"] == "OK"
    assert not [k for k, v in alarms.items() if v["level"] in ("WARN", "ERROR")]


@pytest.mark.parametrize("value, text", [(52452, "52.5K"), (9999, "9,999"), (7121266, "7.12M"),
                                         (2.5e9, "2.5B"), (812, "812"), (10000, "10K")])
def test_compact_numbers(value, text):
    assert fmt_compact(value) == text


# ── saturation ────────────────────────────────────────────────────────────────

def test_library_size_solves_the_lander_waterman_equation():
    for size, reads in ((1e6, 5e5), (1e6, 3e6), (4e7, 1e7)):
        unique = size * (1 - math.exp(-reads / size))
        assert estimate_library_size(reads, unique) == pytest.approx(size, rel=1e-3)
    assert estimate_library_size(100, 100) == math.inf        # no duplicate seen
    assert estimate_library_size(0, 0) is None


# ── comparisons between samples ───────────────────────────────────────────────

def test_bh_adjust():
    p = np.array([0.01, 0.04, 0.03, np.nan, 0.5])
    adj = differential.bh_adjust(p)
    assert np.allclose(adj[[0, 1, 2, 4]], [0.04, 0.04 * 4 / 3, 0.04 * 4 / 3, 0.5])
    assert np.isnan(adj[3])
    assert (differential.bh_adjust(np.array([0.2, 0.9])) <= 1).all()


def test_pseudobulk_test_uses_replicates_as_observations():
    rng = np.random.default_rng(3)
    base = rng.uniform(50, 500, size=600)
    fold = np.ones(600)
    fold[:30] = 3.0
    depth = np.array([1.0, 1.4, 0.8, 1.1, 0.9, 1.3, 1.2, 0.7])
    cond = ["control"] * 4 + ["treated"] * 4
    mean = np.outer(depth, base) * np.where(np.array(cond)[:, None] == "treated", fold, 1.0)
    counts = rng.negative_binomial(50, 50 / (50 + mean))      # replicates differ by ~14%
    t = differential.pseudobulk_test(counts, cond, reference="control",
                                     names=[f"p{i}" for i in range(600)])
    sig = t[t["padj"] <= 0.05]
    hits = set(sig["feature"])
    planted = {f"p{i}" for i in range(30)}
    assert len(hits & planted) >= 25 and len(hits - planted) <= 3
    assert sig[sig["feature"].isin(planted)]["log2fc"].median() == pytest.approx(math.log2(3), abs=0.35)
    # one replicate per condition: effect sizes, no p-values
    single = differential.pseudobulk_test(counts[[0, 4]], ["control", "treated"],
                                          reference="control")
    assert single["pvalue"].isna().all() and single["log2fc"].notna().any()


def test_pseudobulk_test_with_two_replicates_per_condition():
    """Two against two: the estimated prior finds the changes and keeps to its error rates."""
    rng = np.random.default_rng(8)
    n = 3000
    base = np.exp(rng.normal(np.log(60), 1.0, size=n))
    phi = 0.02 * np.exp(rng.normal(0.0, 0.5, size=n))             # dispersion differs by feature
    depth = np.array([1.0, 1.5, 0.7, 1.2])
    cond = ["control", "control", "treated", "treated"]
    treated = (np.array(cond) == "treated")[:, None]

    def draw(fold):
        mean = np.outer(depth, base) * np.where(treated, fold, 1.0)
        return rng.negative_binomial(1 / phi, 1 / (1 + phi * mean))

    null = differential.pseudobulk_test(draw(np.ones(n)), cond, reference="control")
    assert 0.03 < (null["pvalue"] < 0.05).mean() < 0.07
    assert (null["padj"] <= 0.05).sum() <= 2
    assert null.attrs["prior_df"] > 4                              # estimated, not the fixed 4

    fold = np.ones(n)
    fold[:150] = 3.0                                               # 5% of the features, all up
    counts = draw(fold)
    t = differential.pseudobulk_test(counts, cond, reference="control")
    sig = (t["padj"] <= 0.05).to_numpy()
    assert sig[:150].mean() > 0.8 and sig[150:].sum() <= 0.1 * sig.sum()
    fixed = differential.pseudobulk_test(counts, cond, reference="control", prior_df=4.0)
    assert (fixed["padj"] <= 0.05)[:150].mean() < sig[:150].mean()
    # the unchanged features are not pushed down by the 150 that went up
    assert abs(t["log2fc"].to_numpy()[150:].mean()) < 0.03
    totals = differential.log_cpm(counts)
    assert (totals[2:].mean(axis=0) - totals[:2].mean(axis=0))[150:].mean() < -0.05


def test_squeeze_variances_recovers_the_prior():
    rng = np.random.default_rng(5)
    d0, s0, df = 12.0, 0.04, 4
    true = d0 * s0 / rng.chisquare(d0, size=20000)                 # scaled inverse chi-square
    s2 = true * rng.chisquare(df, size=20000) / df
    post, est, prior = differential.squeeze_variances(s2, df)
    assert est == pytest.approx(d0, rel=0.2) and prior[0] == pytest.approx(s0, rel=0.1)
    assert np.abs(np.log(post / true)).mean() < np.abs(np.log(s2 / true)).mean()
    # one common variance: nothing to estimate per feature
    same = 0.04 * rng.chisquare(df, size=20000) / df
    post, est, _ = differential.squeeze_variances(same, df)
    assert est > 200 and post.std() / post.mean() < 0.05


def test_consensus_peaks_merge_overlaps_and_count_support():
    def peaks(rows):
        return pd.DataFrame(rows, columns=["chrom", "start", "end", "qvalue"])

    tables = {
        "s1": peaks([("chr1", 1000, 1501, 50.0), ("chr1", 9000, 9501, 5.0), ("chr2", 300, 801, 9.0)]),
        "s2": peaks([("chr1", 1100, 1601, 20.0), ("chr2", 5000, 5501, 8.0)]),
        "s3": peaks([("chr1", 1050, 1551, 30.0), ("chr2", 350, 851, 12.0),
                     ("chrUn_KI270742v1", 10, 511, 99.0)]),
    }
    cons, info = consensus_peaks(tables, width=501)
    assert info["samples"] == 3 and info["pooled_peaks"] == 7     # the unplaced contig is dropped
    assert len(cons) == 4 and (cons["end"] - cons["start"] == 501).all()
    by = {(r.chrom, r.start // 1000): r.n_samples for r in cons.itertuples()}
    assert by[("chr1", 1)] == 3 and by[("chr1", 9)] == 1 and by[("chr2", 0)] == 2
    # no two consensus peaks overlap
    for _, part in cons.groupby("chrom"):
        s = part.sort_values("start")
        assert (s["start"].to_numpy()[1:] >= s["end"].to_numpy()[:-1]).all()
    shared, _ = consensus_peaks(tables, width=501, min_samples=2)
    assert len(shared) == 2 and (shared["n_samples"] >= 2).all()
