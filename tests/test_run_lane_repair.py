"""Lane repair as a stage of the workflow, on a simulated sample with failed lanes.

Everything goes through the command line.  The sample and its output directory
belong to this module, so the run shared by the other slow tests is not touched.
"""
from __future__ import annotations

import gzip
import hashlib
import json
from collections import Counter

import numpy as np
import pandas as pd
import pytest

from conftest import spatacflow, stage_states

pytestmark = pytest.mark.slow

FILES = ("fragments_repaired.tsv.gz", "lane_repair.tsv", "lane_repair.json", "lane_repair.png")


def md5(path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def table(path) -> pd.DataFrame:
    return pd.read_csv(path, sep="\t", dtype={"barcode": str})


def lines(path) -> list:
    with gzip.open(path, "rt") as fh:
        return [line for line in fh if not line.startswith("#")]


@pytest.fixture(scope="module")
def sample(tmp_path_factory):
    """A 24 x 24 array: two rows that deliver 3 % and one row with a weak stretch."""
    from spatacflow.simulate import simulate

    out = tmp_path_factory.mktemp("lane_repair_sim")
    simulate(out, rows=24, cols=24, domains=3, mean_fragments=1500, depleted=2, depletion=0.97,
             partial=1, seed=5, log=lambda *a, **k: None)
    (out / "fragments.md5").write_text(md5(out / "fragments.tsv.gz"))
    return out


@pytest.fixture(scope="module")
def repaired(sample):
    """`spatacflow artifact --lane-repair` on the sample: (run directory, what it printed)."""
    run = sample / "repaired"
    proc = spatacflow("artifact", "--config", sample / "config.yaml", "--outdir", run,
                      "--lane-repair")
    return run, proc.stdout


def artifact(sample, run, *extra):
    return spatacflow("artifact", "--config", sample / "config.yaml", "--outdir", run, *extra)


def test_the_step_runs_after_the_channel_calls(sample, repaired):
    run, printed = repaired
    assert printed.index("[artifact]") < printed.index("[lane_repair]")
    out = run / "outs" / "lane_repair"
    assert not [name for name in FILES if not (out / name).is_file()]
    report = json.loads((out / "lane_repair.json").read_text())
    assert report["status"] == "repaired" and report["params"]["fill"] == ["failed", "low", "partial"]
    assert report["lanes_repaired"] >= 2 and report["spots_imputed"] > 20
    assert report["spots_topped_up"] > 0                    # the weak stretch
    assert report["fragments_out"] == (report["fragments_in"] + report["fragments_copied"]
                                       - report["measured_fragments_left_out"])
    assert "imputed, not measured" in report["note"]


def test_the_measured_file_is_not_changed(sample, repaired):
    assert md5(sample / "fragments.tsv.gz") == (sample / "fragments.md5").read_text()


def test_only_the_listed_spots_differ_from_the_measured_file(sample, repaired):
    run, _ = repaired
    out = run / "outs" / "lane_repair"
    spots = table(out / "lane_repair.tsv")
    changed = set(spots.loc[spots["status"].isin(["imputed", "topped_up"]), "barcode"])
    assert changed
    before = lines(sample / "fragments.tsv.gz")
    after = lines(out / "fragments_repaired.tsv.gz")
    other = lambda rows: Counter(r for r in rows if r.split("\t")[3] not in changed)   # noqa: E731
    assert other(before) == other(after)
    depth = Counter(r.split("\t")[3] for r in after)
    for row in spots.itertuples():
        measured_or_repaired = (row.repaired_fragments if row.barcode in changed
                                else row.measured_fragments)
        assert depth[row.barcode] == measured_or_repaired, row.barcode
    # sorted like the input, and no spot has a fragment twice
    order = {c: i for i, c in enumerate(dict.fromkeys(r.split("\t")[0] for r in before))}
    keys = [(order[p[0]], int(p[1])) for p in (r.split("\t") for r in after)]
    assert keys == sorted(keys)
    assert len({tuple(r.split("\t")[:4]) for r in after}) == len(after)


def test_repaired_depth_is_closer_to_the_simulated_depth(sample, repaired):
    run, _ = repaired
    spots = table(run / "outs" / "lane_repair" / "lane_repair.tsv")
    truth = table(sample / "truth" / "spots.tsv")[["barcode", "domain", "expected_fragments"]]
    m = spots.merge(truth.rename(columns={"expected_fragments": "truth"}), on="barcode")
    m = m[(m["domain"] > 0) & (m["truth"] > 0)]

    def error(column, part):
        return float(np.median(np.abs(np.log((part[column] + 1) / part["truth"]))))

    filled = m[m["status"] == "imputed"]
    assert len(filled) > 15
    assert error("repaired_fragments", filled) < 0.35 < error("measured_fragments", filled)
    assert 0.8 < (filled["repaired_fragments"] / filled["truth"]).median() < 1.2
    topped = m[m["status"] == "topped_up"]
    assert len(topped) > 3
    assert error("repaired_fragments", topped) < error("measured_fragments", topped)
    # a top-up adds what is missing and no more
    assert (topped["repaired_fragments"] / topped["truth"]).median() < 1.15


def test_a_second_call_has_nothing_to_do(sample, repaired):
    run, _ = repaired
    states = stage_states(artifact(sample, run, "--lane-repair", "--dry-run").stdout)
    assert states == {"layout": "up to date", "artifact": "up to date",
                      "lane_repair": "up to date"}


def test_a_repair_setting_redoes_the_repair_and_nothing_else(sample, repaired):
    run, _ = repaired
    for setting in ("artifact.lane_repair_seed=1", "artifact.lane_repair_fill=[failed]",
                    "artifact.lane_repair_max_gap=1"):
        states = stage_states(artifact(sample, run, "--lane-repair", "--set", setting,
                                       "--dry-run").stdout)
        assert states["artifact"] == "up to date" and states["lane_repair"] == "run", setting


def test_without_the_switch_the_stage_is_not_there(sample, repaired):
    run, _ = repaired
    states = stage_states(artifact(sample, run, "--no-lane-repair", "--dry-run").stdout)
    assert states == {"layout": "up to date", "artifact": "up to date"}


def test_the_report_and_the_metrics_show_the_repair(sample, repaired):
    run, _ = repaired
    spatacflow("report", "--config", sample / "config.yaml", "--outdir", run)
    metrics = json.loads((run / "outs" / "summary_metrics.json").read_text())
    report = json.loads((run / "outs" / "lane_repair" / "lane_repair.json").read_text())
    assert metrics["lane_repair_lanes_repaired"] == report["lanes_repaired"]
    assert metrics["lane_repair_spots_filled"] == report["spots_imputed"]
    assert 0 < metrics["lane_repair_copied_fraction"] < 0.5
    alarms = json.loads((run / "outs" / "alarms.json").read_text())
    assert not [key for key in alarms if key.startswith("lane_repair")]     # numbers, no alerts
    html = (run / "outs" / "web_summary.html").read_text(encoding="utf-8")
    start = html.index('<script id="payload" type="application/json">') + 45
    data = json.loads(html[start:html.index("</script>", start)].replace("<\\/", "</"))
    card = data["artifacts"]["lane_repair"]
    assert card["status"] == "repaired" and card["current"] is True
    assert [m["key"] for m in card["maps"]] == ["measured", "repaired"]
    assert card["maps"][0]["zmin"] == card["maps"][1]["zmin"]            # one colour scale
    assert card["maps"][0]["zmax"] == card["maps"][1]["zmax"]
    assert len(card["lanes"]) == report["lanes_selected"] == len(card["outlines"])
    assert "Lanes repaired" in [t["label"] for t in data["artifacts"]["tiles"]]
    measured, after = (np.array(m["raw"], dtype=float) for m in card["maps"])
    assert np.nansum(after) - np.nansum(measured) == pytest.approx(
        report["fragments_copied"] - report["measured_fragments_left_out"])


def test_a_deleted_repaired_file_is_made_again(sample, repaired):
    """Last: it rewrites the folder (the same draw, so the same content)."""
    run, _ = repaired
    target = run / "outs" / "lane_repair" / "fragments_repaired.tsv.gz"
    before = lines(target)
    target.unlink()
    states = stage_states(artifact(sample, run, "--lane-repair", "--dry-run").stdout)
    assert states["artifact"] == "up to date" and states["lane_repair"] == "run"
    printed = artifact(sample, run, "--lane-repair").stdout
    assert "[lane_repair]" in printed
    assert lines(target) == before
