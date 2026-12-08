"""Stage lists: which stages a command runs for a configuration."""
from __future__ import annotations

import pytest

from spatacflow import pipeline
from spatacflow.config import build_config
from spatacflow.workflow import StageError


def ids(cfg, command="run"):
    return [s.id for s in pipeline.build(cfg, command)]


def cfg_for(tmp_path, **sections):
    sections.setdefault("execution", {})["outdir"] = str(tmp_path / "run")
    return build_config(sections)


def test_reads_with_an_image_run_every_module(tmp_path):
    cfg = cfg_for(tmp_path, input={"r1": "R1.fq.gz", "r2": "R2.fq.gz", "image": "t.tif"},
                  spatial={"nuclei": "classical"}, analysis={"domain_peaks": True},
                  artifact={"lane_repair": True})
    assert ids(cfg) == pipeline.STAGE_ORDER
    assert ids(cfg, "count") == ["barcodes", "align", "fragments", "saturation"]
    assert ids(cfg, "spatial") == ["layout", "tissue", "nuclei", "tissue_fragments"]
    assert ids(cfg, "report") == ["metrics", "report"]


def test_defaults_leave_out_optional_stages(tmp_path):
    cfg = cfg_for(tmp_path, input={"r1": "R1.fq.gz", "r2": "R2.fq.gz", "image": "t.tif"})
    got = ids(cfg)
    assert "nuclei" not in got and "domain_peaks" not in got and "lane_repair" not in got
    assert "tracks" in got
    assert "tracks" not in ids(cfg_for(tmp_path, input={"fragments": "f.tsv.gz"},
                                       analysis={"tracks": False}))


def test_an_existing_fragment_file_skips_module_1(tmp_path):
    cfg = cfg_for(tmp_path, input={"fragments": "f.tsv.gz", "r1": "R1.fq.gz", "r2": "R2.fq.gz"})
    got = ids(cfg)
    assert not {"barcodes", "align", "fragments"} & set(got)
    assert got[0] == "layout" and "saturation" in got


def test_no_image_no_tissue_stage(tmp_path):
    got = ids(cfg_for(tmp_path, input={"fragments": "f.tsv.gz"}))
    assert "tissue" not in got and "nuclei" not in got
    assert {"layout", "qc_metrics", "artifact", "qc_flags", "analysis"} <= set(got)


def test_10x_has_no_array_stages(tmp_path):
    cfg = cfg_for(tmp_path, chemistry="10x_atac", input={"fragments": "f.tsv.gz"})
    got = ids(cfg)
    assert not {"layout", "tissue", "nuclei", "tissue_fragments", "artifact"} & set(got)
    assert got == ["saturation", "qc_metrics", "peaks", "qc_flags", "matrices", "analysis",
                   "tracks", "metrics", "report"]


def test_the_barcode_stage_depends_on_every_lane(tmp_path):
    lanes = {"r1": ["L1_R1.fq.gz", "L2_R1.fq.gz"], "r2": ["L1_R2.fq.gz", "L2_R2.fq.gz"],
             "r3": ["L1_R3.fq.gz", "L2_R3.fq.gz"], "whitelist": "wl.txt.gz"}
    cfg = cfg_for(tmp_path, chemistry="10x_atac", input=lanes)
    assert ids(cfg)[:3] == ["barcodes", "align", "fragments"]
    stage = {s.id: s for s in pipeline.build(cfg)}["barcodes"]
    assert [p.name for p in stage.inputs] == lanes["r1"] + lanes["r2"] + lanes["r3"] + ["wl.txt.gz"]
    # one lane reads the same whether it is written as a file or as a list of one
    single = {k: v[:1] if isinstance(v, list) else v for k, v in lanes.items()}
    plain = {k: v[0] if isinstance(v, list) else v for k, v in lanes.items()}
    a, b = (cfg_for(tmp_path, chemistry="10x_atac", input=i) for i in (single, plain))
    assert {s.id: s for s in pipeline.build(a)}["barcodes"].inputs == \
        {s.id: s for s in pipeline.build(b)}["barcodes"].inputs


def test_barcode_orientation_is_a_setting_of_10x_runs_only(tmp_path):
    reads = {"r1": "R1.fq.gz", "r2": "R2.fq.gz"}

    def params(**sections):
        cfg = cfg_for(tmp_path, **sections)
        return {s.id: s for s in pipeline.build(cfg)}["barcodes"].params

    # A DBiT run: exactly the settings its record held before the orientation
    # setting existed, so a finished run is not started again from the reads.
    dbit = params(input=reads)
    assert dbit == {"chemistry": "dbit_atac", "barcode": {
        "bc1_start": 70, "bc1_end": 78, "bc2_start": 32, "bc2_end": 40, "genomic_start": "auto",
        "max_mismatch": 1, "min_posterior": 0.9, "me_sequence": "AGATGTGTATAAGAGACAG",
        "me_search_window": 6, "me_max_mismatch": 2, "me_expected_start": None,
        "on_missing_me": "fixed", "min_genomic_length": 20, "trim_adapter_3p": False}}
    assert params(input=reads, barcode={"orientation": "forward"}) == dbit
    # a 10x run reads its barcodes again when the orientation is changed
    tenx = dict(reads, r3="R3.fq.gz", whitelist="wl.txt")
    auto = params(chemistry="10x_atac", input=tenx)
    assert auto["barcode"]["orientation"] == "auto"
    assert params(chemistry="10x_atac", input=tenx,
                  barcode={"orientation": "reverse_complement"}) != auto


def test_artifact_stage_follows_its_switches(tmp_path):
    off = {"detect_channels": False, "detect_stripes": False, "detect_leakage": False}
    cfg = cfg_for(tmp_path, input={"fragments": "f.tsv.gz"}, artifact=off)
    assert "artifact" not in ids(cfg)
    with pytest.raises(StageError, match="artifact module"):
        pipeline.check_command(cfg, "artifact", pipeline.build(cfg, "artifact"))


def test_lane_repair_is_a_stage_of_its_own(tmp_path):
    on = cfg_for(tmp_path, input={"fragments": "f.tsv.gz"}, artifact={"lane_repair": True})
    assert ids(on, "artifact") == ["layout", "artifact", "lane_repair"]
    got = ids(on)
    # nothing reads the repaired file, so it comes last before the report: starting
    # again from it repeats neither peaks nor analysis
    assert got.index("lane_repair") == got.index("metrics") - 1
    by_id = {s.id: s for s in pipeline.build(on)}
    assert by_id["lane_repair"].optional and by_id["lane_repair"].needs == ["artifact"]
    assert by_id["lane_repair"].params["fill"] == ["failed", "low", "partial"]

    # its settings are not settings of the artifact stage: switching repair on or
    # changing its seed must not make detection and everything after it stale
    off = cfg_for(tmp_path, input={"fragments": "f.tsv.gz"})
    other = cfg_for(tmp_path, input={"fragments": "f.tsv.gz"},
                    artifact={"lane_repair": True, "lane_repair_seed": 7,
                              "lane_repair_fill": ["failed"]})
    art = [{s.id: s for s in pipeline.build(c)}["artifact"].params for c in (off, on, other)]
    assert art[0] == art[1] == art[2]
    assert not any(k.startswith("lane_repair") for k in art[0]["artifact"])
    assert {s.id: s for s in pipeline.build(other)}["lane_repair"].params != \
        by_id["lane_repair"].params

    # it repairs what the channel test found: without that test there is no stage
    for bad in ({"detect_channels": False, "lane_repair": True},):
        cfg = cfg_for(tmp_path, input={"fragments": "f.tsv.gz"}, artifact=bad)
        assert "lane_repair" not in ids(cfg)
        with pytest.raises(StageError, match="lane_repair needs"):
            pipeline.check_command(cfg, "artifact", pipeline.build(cfg, "artifact"))
    tenx = cfg_for(tmp_path, chemistry="10x_atac", input={"fragments": "f.tsv.gz"},
                   artifact={"lane_repair": True})
    assert "lane_repair" not in ids(tenx)


def test_order_and_dependencies(tmp_path):
    cfg = cfg_for(tmp_path, input={"fragments": "f.tsv.gz"})
    stages = pipeline.build(cfg)
    order = {s.id: i for i, s in enumerate(stages)}
    for s in stages:
        for dep in s.needs:
            assert order[dep] < order[s.id], f"{s.id} runs before {dep}"
    by_id = {s.id: s for s in stages}
    # QC flags wait for the artifact calls and the final peaks; thresholds are theirs alone
    assert {"qc_metrics", "artifact", "peaks"} <= set(by_id["qc_flags"].needs)
    assert "qc" in by_id["qc_flags"].params and "qc" not in by_id["qc_metrics"].params


def test_requests_that_cannot_work_are_refused_before_anything_runs(tmp_path):
    with pytest.raises(ValueError, match="unknown command"):
        pipeline.build(cfg_for(tmp_path), "frobnicate")
    cfg = cfg_for(tmp_path)                                  # no inputs at all
    with pytest.raises(StageError, match="no fragment file"):
        pipeline.check_command(cfg, "run", pipeline.build(cfg))
    with pytest.raises(StageError, match="starts from reads"):
        pipeline.check_command(cfg, "count", pipeline.build(cfg, "count"))
    tenx = cfg_for(tmp_path, chemistry="10x_atac", input={"fragments": "f.tsv.gz"})
    with pytest.raises(StageError, match="no array"):
        pipeline.check_command(tenx, "spatial", pipeline.build(tenx, "spatial"))
    no_image = cfg_for(tmp_path, input={"fragments": "f.tsv.gz"})
    with pytest.raises(StageError, match="tissue image"):
        pipeline.check_command(no_image, "spatial", pipeline.build(no_image, "spatial"))
