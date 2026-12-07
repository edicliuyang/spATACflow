"""The simulator: what it writes, and what the seeds mean."""
from __future__ import annotations

import gzip
import json

import numpy as np
import pandas as pd
import pytest

from spatacflow.config import load_config
from spatacflow.simulate import simulate

QUIET = {"log": lambda *a, **k: None}


def fragments(path):
    with gzip.open(path, "rt") as fh:
        return pd.read_csv(fh, sep="\t", header=None,
                           names=["chrom", "start", "end", "barcode", "count"])


@pytest.fixture(scope="module")
def small(tmp_path_factory):
    out = tmp_path_factory.mktemp("small")
    summary = simulate(out, rows=10, cols=12, domains=3, mean_fragments=600, seed=4, **QUIET)
    return out, summary


def test_files_and_configuration(small):
    out, summary = small
    for name in ("fragments.tsv.gz", "positions.csv", "whitelist.csv", "config.yaml",
                 "reference/chrom.sizes", "reference/tss.bed", "reference/genes.bed",
                 "truth/spots.tsv", "truth/peaks.tsv", "truth/channels.tsv",
                 "truth/simulation.json"):
        assert (out / name).is_file(), name
    cfg = load_config(out / "config.yaml")
    assert cfg.input.fragments == str(out / "fragments.tsv.gz")
    assert cfg.input.positions == str(out / "positions.csv")
    assert (cfg.geometry.rows, cfg.geometry.columns) == (10, 12)
    assert json.loads((out / "truth" / "simulation.json").read_text())["fragments"] \
        == summary["fragments"]


def test_fragment_file_is_a_sorted_five_column_table(small):
    out, summary = small
    f = fragments(out / "fragments.tsv.gz")
    assert len(f) == summary["fragments"] > 0
    assert (f["end"] > f["start"]).all() and (f["count"] >= 1).all()
    assert f["count"].sum() == summary["read_pairs"] > len(f)       # column 5: read pairs
    order = f.groupby("chrom", sort=False)["start"].apply(lambda s: s.is_monotonic_increasing)
    assert order.all()
    spots = pd.read_csv(out / "truth" / "spots.tsv", sep="\t", dtype={"barcode": str})
    assert set(f["barcode"]) <= set(spots["barcode"]) and len(spots) == 120


def test_tissue_spots_are_deeper_and_carry_the_domains(small):
    out, _ = small
    spots = pd.read_csv(out / "truth" / "spots.tsv", sep="\t", dtype={"barcode": str})
    depth = fragments(out / "fragments.tsv.gz")["barcode"].value_counts()
    spots["n"] = spots["barcode"].map(depth).fillna(0)
    tissue = spots["domain"] > 0
    assert set(spots.loc[tissue, "domain"]) == {1, 2, 3}
    assert spots.loc[tissue, "n"].median() > 5 * spots.loc[~tissue, "n"].median()
    pos = pd.read_csv(out / "positions.csv", dtype={"barcode": str})
    merged = pos.merge(spots[["barcode", "domain"]], on="barcode")
    assert ((merged["in_tissue"] > 0) == (merged["domain"] > 0)).all()


def test_same_seed_same_data(tmp_path):
    a = simulate(tmp_path / "a", rows=8, cols=8, mean_fragments=300, seed=2, **QUIET)
    b = simulate(tmp_path / "b", rows=8, cols=8, mean_fragments=300, seed=2, **QUIET)
    c = simulate(tmp_path / "c", rows=8, cols=8, mean_fragments=300, seed=3, **QUIET)
    fa, fb, fc = (fragments(tmp_path / d / "fragments.tsv.gz") for d in "abc")
    assert a["fragments"] == b["fragments"] and fa.equals(fb)
    assert not fa.equals(fc)
    assert c["fragments"] != a["fragments"] or not fa["start"].equals(fc["start"])


def test_samples_of_one_experiment_share_peaks_not_spots(tmp_path):
    kw = dict(rows=10, cols=10, mean_fragments=400, seed=5, **QUIET)
    simulate(tmp_path / "s1", sample_seed=1, **kw)
    simulate(tmp_path / "s2", sample_seed=2, **kw)
    simulate(tmp_path / "t1", sample_seed=3, condition_fold=3.0, **kw)
    peaks = {d: pd.read_csv(tmp_path / d / "truth" / "peaks.tsv", sep="\t")
             for d in ("s1", "s2", "t1")}
    cols = ["chrom", "start", "end"]
    assert peaks["s1"][cols].equals(peaks["s2"][cols]) and peaks["s1"][cols].equals(peaks["t1"][cols])
    # the responsive peaks are a property of the experiment, the same in every sample
    resp = peaks["s1"]["condition_responsive"]
    assert resp.equals(peaks["t1"]["condition_responsive"])
    assert 0.02 < resp.mean() < 0.10
    spots = {d: pd.read_csv(tmp_path / d / "truth" / "spots.tsv", sep="\t") for d in ("s1", "s2")}
    assert not spots["s1"]["domain"].equals(spots["s2"]["domain"])      # another section
    assert (tmp_path / "s1" / "whitelist.csv").read_text() \
        == (tmp_path / "s2" / "whitelist.csv").read_text()


def test_injected_channel_artifacts_are_in_the_truth_and_the_data(tmp_path):
    out = tmp_path / "art"
    simulate(out, rows=16, cols=16, mean_fragments=800, depleted=2, depletion=0.8, seed=6, **QUIET)
    ch = pd.read_csv(out / "truth" / "channels.tsv", sep="\t")
    hit = ch[ch["artifact"] == "depletion"]
    assert len(hit) == 2 and np.allclose(hit["efficiency"], 0.2)
    spots = pd.read_csv(out / "truth" / "spots.tsv", sep="\t", dtype={"barcode": str})
    depth = fragments(out / "fragments.tsv.gz")["barcode"].value_counts()
    spots["n"] = spots["barcode"].map(depth).fillna(0)
    tissue = spots[spots["domain"] > 0]
    row_col = {"row": "array_row" if "array_row" in spots.columns else "row",
               "col": "array_col" if "array_col" in spots.columns else "col"}
    for _, r in hit.iterrows():
        on = tissue[row_col[r["axis"]]] == r["index"]
        if on.sum() >= 4:
            assert tissue.loc[on, "n"].median() < 0.5 * tissue.loc[~on, "n"].median()


def test_synthetic_image_and_landmarks(tmp_path):
    pytest.importorskip("cv2")
    out = tmp_path / "img"
    simulate(out, rows=10, cols=10, mean_fragments=300, seed=7, image=True, image_margin=0.2,
             image_rotation=5.0, **QUIET)
    assert (out / "image.png").is_file() and (out / "truth" / "nuclei.tsv").is_file()
    marks = pd.read_csv(out / "landmarks.csv")
    assert len(marks) == 4 and {"row", "col", "x_px", "y_px"} <= set(marks.columns)
    cfg = load_config(out / "config.yaml")
    assert cfg.input.image == str(out / "image.png") and cfg.input.positions is None
    assert cfg.spatial.registration.mode == "landmarks"
    # cropped to the array: no landmarks are needed
    simulate(tmp_path / "crop", rows=10, cols=10, mean_fragments=300, seed=7, image=True, **QUIET)
    assert load_config(tmp_path / "crop" / "config.yaml").spatial.registration.mode == "cropped"
