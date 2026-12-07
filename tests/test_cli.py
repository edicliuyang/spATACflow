"""The command line: commands, option layering, messages for requests that cannot work."""
from __future__ import annotations

import re

import pytest
import yaml

from conftest import spatacflow
from spatacflow import __version__, cli

COMMANDS = ["mkref", "count", "spatial", "qc", "artifact", "analyze", "aggregate", "simulate",
            "report", "run"]


def test_version_and_commands():
    assert spatacflow("--version").stdout.strip() == f"spatacflow {__version__}"
    text = spatacflow("--help").stdout
    for command in COMMANDS + ["status"]:
        assert re.search(rf"\b{command}\b", text), command


@pytest.mark.parametrize("command", COMMANDS)
def test_every_command_has_help(command):
    text = spatacflow(command, "--help").stdout
    assert "--outdir" in text or "-o" in text


def test_options_layer_over_the_configuration_file(tmp_path):
    path = tmp_path / "run.yaml"
    path.write_text(yaml.safe_dump({"sample_id": "from_file", "qc": {"min_fragments": 700,
                                                                    "min_tss": 3.5}}))
    cfg, source = cli.make_config(path, ["qc.min_fragments=250", "analysis.resolution=1.2",
                                         "qc.exclude_flags=[MISSING, OFF_TISSUE]"],
                                  outdir=tmp_path / "out", sample_id="from_option", threads=3)
    assert source == str(path)
    assert cfg.sample_id == "from_option" and cfg.execution.threads == 3
    assert cfg.qc.min_fragments == 250 and cfg.qc.min_tss == 3.5
    assert cfg.analysis.resolution == 1.2 and cfg.qc.exclude_flags == ["MISSING", "OFF_TISSUE"]
    assert cfg.execution.outdir == str((tmp_path / "out").resolve())


def test_a_run_directory_remembers_its_configuration(tmp_path):
    first, _ = cli.make_config(None, ["qc.min_fragments=640"], outdir=tmp_path, sample_id="kept")
    (tmp_path / cli.RESOLVED).write_text(first.to_yaml())
    cfg, source = cli.make_config(None, ["qc.min_tss=5"], outdir=tmp_path)
    assert "last run with" in source
    assert cfg.sample_id == "kept" and cfg.qc.min_fragments == 640 and cfg.qc.min_tss == 5


def test_bad_settings_are_reported_with_their_name(tmp_path):
    for args, text in (
            (["--set", "qc.min_fragmnts=5"], "qc.min_fragmnts"),
            (["--set", "analysis.resolution=-1"], "analysis.resolution"),
            (["--set", "noequals"], "section.key=value"),
            (["--chemistry", "visium"], "unknown chemistry")):
        proc = spatacflow("run", "--outdir", tmp_path / "o", *args, check=False)
        assert proc.returncode == 2 and text in proc.stderr, args
    assert not (tmp_path / "o").exists()


def test_requests_without_inputs_say_what_is_missing(tmp_path):
    proc = spatacflow("run", "--outdir", tmp_path / "o", check=False)
    assert proc.returncode == 2 and "no fragment file" in proc.stderr
    proc = spatacflow("status", "--outdir", tmp_path, check=False)
    assert proc.returncode == 2 and "not a spATACflow run directory" in proc.stderr
    proc = spatacflow("aggregate", "--samples", tmp_path / "none.csv", "--outdir", tmp_path / "j",
                      check=False)
    assert proc.returncode == 2 and "file not found" in proc.stderr
    proc = spatacflow("spatial", "--chemistry", "10x_atac", "--outdir", tmp_path / "o",
                      check=False)
    assert proc.returncode == 2          # `spatial` takes no --chemistry: there is no 10x array


def test_run_pipeline_script_calls_the_same_command():
    from pathlib import Path

    script = (Path(__file__).resolve().parents[1] / "scripts" / "run_pipeline.sh").read_text()
    assert 'run --config "$CONFIG"' in script and "--from" in script
    assert "python -m spatacflow" in script
