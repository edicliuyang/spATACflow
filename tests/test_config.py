"""Run configuration: presets, layering, validation, the example files."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from spatacflow.config import (CHEMISTRY_PRESETS, Config, build_config, load_config, prune,
                               read_files, resolve_reference)

REPO = Path(__file__).resolve().parents[1]


def test_defaults_are_the_dbit_preset():
    cfg = build_config()
    assert cfg.chemistry == "dbit_atac" and cfg.is_spatial
    assert (cfg.barcode.bc2_start, cfg.barcode.bc2_end) == (32, 40)
    assert (cfg.barcode.bc1_start, cfg.barcode.bc1_end) == (70, 78)
    assert cfg.barcode.genomic_start == "auto"          # 117 in 0.6.0; see benchmarks/
    assert cfg.alignment.tn5_shift and cfg.alignment.retain_duplicate_counts
    assert Path(cfg.whitelist).name == "dbit_50x50.csv" and Path(cfg.whitelist).is_file()
    assert cfg.analysis.spatial_permutations == 50 and cfg.analysis.spatial_radius == 2


def test_10x_preset_has_no_array_modules():
    cfg = build_config({"chemistry": "10x_atac"})
    assert not cfg.is_spatial and cfg.platform == "10x"
    assert cfg.barcode.bc1_start is None and cfg.barcode.bc1_len == 0
    assert (cfg.barcode.bc2_start, cfg.barcode.bc2_end, cfg.barcode.genomic_start) == (0, 16, 0)
    a = cfg.artifact
    assert not (a.detect_channels or a.detect_stripes or a.detect_leakage or a.correction)
    assert cfg.whitelist is None                        # the 10x whitelist is not bundled


def test_lane_repair_is_off_unless_asked_for():
    a = build_config().artifact
    assert a.lane_repair is False
    assert a.lane_repair_fill == ["failed", "low", "partial"]
    assert (a.lane_repair_max_gap, a.lane_repair_seed) == (3, 0)
    a = build_config({"artifact": {"lane_repair": True, "lane_repair_fill": ["failed"]}}).artifact
    assert a.lane_repair and a.lane_repair_fill == ["failed"]       # the 0.6.0 selection


def test_layers_preset_then_file_then_overrides():
    data = {"chemistry": "10x_atac", "qc": {"min_fragments": 700, "min_tss": 3.0}}
    cfg = build_config(data, {"qc": {"min_fragments": 250}})
    assert cfg.qc.min_fragments == 250                  # the override wins
    assert cfg.qc.min_tss == 3.0                        # the file is kept where not overridden
    assert cfg.barcode.bc2_end == 16                    # the preset is kept where the file is silent
    # a file may still override the preset
    assert build_config({"chemistry": "10x_atac",
                         "artifact": {"detect_channels": True}}).artifact.detect_channels


def test_geometry_pitch_and_fill():
    g = build_config({"geometry": {"spot_width_um": 10}}).geometry
    assert g.pitch == 20 and g.fill == 0.5
    g = build_config({"geometry": {"spot_width_um": 25, "pitch_um": 100}}).geometry
    assert g.pitch == 100 and g.fill == 0.25


@pytest.mark.parametrize("data, where", [
    ({"qc": {"min_fragmnts": 5}}, "min_fragmnts"),                     # unknown key
    ({"analysis": {"resolution": -1}}, "resolution"),
    ({"analysis": {"spatial_radius": 0}}, "spatial_radius"),
    ({"barcode": {"bc2_start": 40, "bc2_end": 32}}, "bc2_end"),
    ({"barcode": {"bc1_start": 70, "bc1_end": None}}, "bc1"),
    ({"geometry": {"spot_width_um": 50, "pitch_um": 20}}, "spot_width_um"),
    ({"spatial": {"orientation": "upside_down"}}, "orientation"),
    ({"artifact": {"method": "magic"}}, "method"),
    ({"artifact": {"lane_repair_fill": ["dead"]}}, "lane_repair_fill"),
    ({"artifact": {"lane_repair_max_gap": 0}}, "lane_repair_max_gap"),
])
def test_invalid_settings_are_rejected(data, where):
    with pytest.raises(Exception) as err:
        build_config(data)
    assert where in str(err.value)


def test_unknown_chemistry():
    with pytest.raises(ValueError, match="unknown chemistry"):
        build_config({"chemistry": "visium"})


def test_paths_are_made_absolute(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cfg = build_config({"input": {"fragments": "f.tsv.gz"}, "execution": {"outdir": "out"}})
    assert cfg.input.fragments == str((tmp_path / "f.tsv.gz").resolve())
    paths = cfg.paths()
    assert paths.root == (tmp_path / "out").resolve()
    assert paths.fragments == paths.root / "outs" / "fragments.tsv.gz"
    assert paths.spot_qc == paths.root / "outs" / "qc" / "spot_qc.tsv"


def test_a_read_is_one_file_or_one_file_per_lane(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    one = build_config({"input": {"r1": "a_R1.fq.gz", "r2": "a_R2.fq.gz"}}).input
    assert one.r1 == str((tmp_path / "a_R1.fq.gz").resolve())
    lanes = build_config({"chemistry": "10x_atac", "input": {
        "r1": ["L1_R1.fq.gz", "L2_R1.fq.gz"], "r2": ["L1_R2.fq.gz", "L2_R2.fq.gz"],
        "r3": ["L1_R3.fq.gz", "L2_R3.fq.gz"]}})
    assert lanes.input.r1 == [str((tmp_path / n).resolve()) for n in ("L1_R1.fq.gz", "L2_R1.fq.gz")]
    assert read_files(lanes.input.r3) == lanes.input.r3
    assert read_files(one.r1) == [one.r1] and read_files(None) == []
    # a list of one file is that file: the run and its records are the same either way
    assert build_config({"input": {"r1": ["a_R1.fq.gz"], "r2": "a_R2.fq.gz"}}).input.r1 == one.r1
    assert build_config({"input": {"r1": [], "r2": []}}).input.r1 is None
    # the lists survive the resolved configuration a run directory keeps
    path = tmp_path / "config.resolved.yaml"
    path.write_text(lanes.to_yaml())
    assert load_config(path).input.model_dump() == lanes.input.model_dump()


@pytest.mark.parametrize("reads", [
    {"r1": ["a", "b"], "r2": "c"},
    {"r1": ["a", "b"], "r2": ["c", "d"], "r3": ["e"]},
])
def test_every_read_needs_a_file_for_every_lane(reads):
    with pytest.raises(ValueError, match="same number of FASTQ files"):
        build_config({"chemistry": "10x_atac", "input": reads})


def test_other_inputs_stay_single_files():
    with pytest.raises(ValueError):
        build_config({"input": {"image": ["a.tif", "b.tif"]}})
    with pytest.raises(ValueError, match="file names only"):
        build_config({"input": {"r1": ["a", 3], "r2": ["c", "d"]}})


def test_orientation_of_the_barcode_read():
    assert build_config().barcode.orientation == "auto"
    cfg = build_config({"chemistry": "10x_atac", "barcode": {"orientation": "reverse_complement"}})
    assert cfg.barcode.orientation == "reverse_complement"
    with pytest.raises(ValueError):
        build_config({"barcode": {"orientation": "backwards"}})


def test_digest_follows_only_the_named_sections():
    a, b = build_config(), build_config({"qc": {"min_fragments": 123}})
    assert a.digest("qc") != b.digest("qc")
    assert a.digest("analysis") == b.digest("analysis")
    assert a.digest() != b.digest()


def test_round_trip_through_yaml(tmp_path):
    cfg = build_config({"sample_id": "s1", "qc": {"min_fragments": 321},
                        "execution": {"outdir": str(tmp_path / "o")}})
    path = tmp_path / "config.resolved.yaml"
    path.write_text(cfg.to_yaml())
    again = load_config(path)
    assert again.model_dump() == cfg.model_dump()
    assert load_config(path, {"qc": {"min_fragments": 9}}).qc.min_fragments == 9


def test_load_config_errors(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / "nothing.yaml")
    bad = tmp_path / "list.yaml"
    bad.write_text("- 1\n- 2\n")
    with pytest.raises(ValueError, match="mapping"):
        load_config(bad)
    empty = tmp_path / "empty.yaml"
    empty.write_text("")
    assert isinstance(load_config(empty), Config)


def test_prune_drops_unset_options():
    assert prune({"a": None, "b": {"c": None, "d": 0}, "e": {"f": None}}) == {"b": {"d": 0}}


def test_reference_directory_fills_the_file_paths(tmp_path):
    ref = tmp_path / "hg38"
    ref.mkdir()
    for name in ("tss.bed", "genes.bed", "chrom.sizes"):
        (ref / name).write_text("chr1\t0\t1\n")
    (ref / "reference.json").write_text(json.dumps({
        "genome": "hg38", "genome_size": "hs",
        "files": {"tss": "tss.bed", "genes": "genes.bed", "chrom_sizes": "chrom.sizes",
                  "blacklist": "missing.bed"}}))
    out = resolve_reference({"path": str(ref)})
    assert out["tss"] == str(ref / "tss.bed") and out["genome"] == "hg38"
    assert "blacklist" not in out                       # listed but not on disk
    # a path given explicitly wins over the directory
    other = tmp_path / "other_tss.bed"
    other.write_text("chr1\t5\t6\n")
    cfg = build_config({"reference": {"path": str(ref), "tss": str(other)}})
    assert cfg.reference.tss == str(other) and cfg.reference.genes == str(ref / "genes.bed")
    assert cfg.reference.genome_size == "hs"


def test_reference_by_name(tmp_path, monkeypatch):
    ref = tmp_path / "refs" / "mm10"
    ref.mkdir(parents=True)
    (ref / "reference.json").write_text(json.dumps({"genome": "mm10", "files": {}}))
    monkeypatch.setenv("SPATACFLOW_REFERENCES", str(tmp_path / "refs"))
    assert build_config({"reference": {"genome": "mm10"}}).reference.path == str(ref)
    # an unknown name stays a name
    cfg = build_config({"reference": {"genome": "danRer11"}})
    assert cfg.reference.path is None and cfg.reference.genome == "danRer11"


@pytest.mark.parametrize("name", ["dbit_50um.yaml", "dbit_10um.yaml", "10x_atac.yaml"])
def test_example_configurations_are_valid(name):
    path = REPO / "configs" / name
    cfg = load_config(path)
    data = yaml.safe_load(path.read_text())
    assert cfg.chemistry == data["chemistry"] in CHEMISTRY_PRESETS
    if name == "dbit_50um.yaml":
        # the reference file lists the defaults: it must not drift from the code
        defaults = build_config().model_dump(mode="json")
        for section in ("barcode", "alignment", "qc", "artifact", "analysis"):
            for key, value in data[section].items():
                assert defaults[section][key] == value, f"{section}.{key}"
    if name == "dbit_10um.yaml":
        assert cfg.geometry.fill == 0.5 and cfg.geometry.pitch == 20
    if name == "10x_atac.yaml":
        assert not cfg.is_spatial and cfg.input.r3
