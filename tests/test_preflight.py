"""Checks made before a run from reads: lanes and the barcodes of a 10x library."""
from __future__ import annotations

import gzip
import random

import pytest

from spatacflow import preflight
from spatacflow.config import build_config
from spatacflow.preprocessing.trimming import revcomp


def random_seq(rng, n):
    return "".join(rng.choice("ACGT") for _ in range(n))


def write_fastq(path, names, seqs):
    text = "".join(f"@{n}\n{s}\n+\n{'I' * len(s)}\n" for n, s in zip(names, seqs))
    with (gzip.open(path, "wt") if str(path).endswith(".gz") else open(path, "w")) as fh:
        fh.write(text)
    return str(path)


@pytest.fixture()
def library(tmp_path):
    """Two lanes of a 10x-style library and its whitelist."""
    rng = random.Random(3)
    whitelist = [random_seq(rng, 16) for _ in range(200)]
    (tmp_path / "whitelist.txt.gz").write_bytes(
        gzip.compress("".join(f"{b}-1\n" for b in whitelist).encode()))
    files: dict = {"r1": [], "r2": [], "r3": []}
    for lane in (1, 2):
        names = [f"M1:7:FC:{lane}:1101:{i}:{i}" for i in range(400)]
        barcodes = [rng.choice(whitelist) if rng.random() < 0.9 else random_seq(rng, 16)
                    for _ in names]
        files["r1"].append(write_fastq(tmp_path / f"L00{lane}_R1.fastq.gz",
                                       [n + " 1:N:0:1" for n in names],
                                       [random_seq(rng, 30) for _ in names]))
        files["r2"].append(write_fastq(tmp_path / f"L00{lane}_R2.fastq.gz",
                                       [n + " 2:N:0:1" for n in names], barcodes))
        files["r3"].append(write_fastq(tmp_path / f"L00{lane}_R3.fastq.gz",
                                       [n + " 3:N:0:1" for n in names],
                                       [random_seq(rng, 30) for _ in names]))
    return {"dir": tmp_path, "files": files, "whitelist": str(tmp_path / "whitelist.txt.gz"),
            "barcodes": whitelist, "rng": rng}


def check(library, files=None, **sections):
    reads = dict(files or library["files"], whitelist=sections.pop("whitelist", library["whitelist"]))
    cfg = build_config(dict({"chemistry": "10x_atac", "input": reads}, **sections))
    rep = preflight.Report()
    preflight.check_reads(cfg, rep)
    return rep


def test_lanes_and_cell_barcodes_are_reported(library):
    rep = check(library)
    assert rep.ok and not rep.warnings
    reads, barcodes = rep.notes
    assert reads.startswith("reads: R1 30 nt, R2 16 nt, R3 30 nt") and reads.endswith("in 2 lanes")
    assert barcodes.startswith("barcodes (200 in the whitelist): ")
    assert "0% reverse-complemented; used as read" in barcodes


def test_reverse_complemented_barcode_reads_are_recognised(library):
    files = dict(library["files"])
    flipped = []
    for lane, path in enumerate(files["r2"], start=1):
        with gzip.open(path, "rt") as fh:
            lines = fh.read().splitlines()
        names = [lines[i][1:] for i in range(0, len(lines), 4)]
        seqs = [revcomp(lines[i]) for i in range(1, len(lines), 4)]
        flipped.append(write_fastq(library["dir"] / f"rc_L00{lane}_R2.fastq.gz", names, seqs))
    files["r2"] = flipped
    rep = check(library, files)
    assert rep.ok and "used reverse complement" in rep.notes[1]
    # a setting that contradicts the reads is pointed out, and the run is left to the user
    rep = check(library, files, barcode={"orientation": "forward"})
    assert rep.ok and "remove the setting" in rep.warnings[0]
    rep = check(library, files, barcode={"orientation": "reverse_complement"})
    assert rep.ok and not rep.warnings


def test_a_whitelist_of_another_chemistry_is_an_error(library):
    other = library["dir"] / "other.txt"
    other.write_text("\n".join(random_seq(library["rng"], 16) for _ in range(200)) + "\n")
    rep = check(library, whitelist=str(other))
    assert not rep.ok
    assert "the whitelist does not fit these reads" in rep.errors[0]
    assert "737K-cratac-v1" in rep.errors[0]


def test_lanes_in_a_different_order_are_an_error(library):
    files = dict(library["files"])
    files["r2"] = files["r2"][::-1]
    rep = check(library, files)
    assert len(rep.errors) == 1
    assert "lanes are listed in a different order for R1 and R2" in rep.errors[0]


def test_files_that_do_not_belong_together_are_a_warning(library):
    files = {k: v[:1] for k, v in library["files"].items()}
    stranger = write_fastq(library["dir"] / "stranger_R3.fastq", ["other:1 3"], ["ACGT" * 8])
    files["r3"] = [stranger]
    rep = check(library, files)
    assert rep.ok and len(rep.warnings) == 1
    assert "first reads of R1 and R3 have different names" in rep.warnings[0]


def test_a_missing_lane_file_is_named(library):
    files = dict(library["files"])
    files["r1"] = [files["r1"][0], str(library["dir"] / "nowhere_R1.fastq.gz")]
    rep = check(library, files)
    assert [e for e in rep.errors if e.startswith("input.r1, lane 2: file not found")]


def test_a_missing_whitelist_is_reported_before_the_run(library):
    rep = check(library, whitelist="/path/to/737K-cratac-v1.txt.gz")
    assert rep.errors == ["input.whitelist: file not found: /path/to/737K-cratac-v1.txt.gz"]


@pytest.mark.parametrize("header, name", [
    ("@A00:1:FC:2:1101:10:20 1:N:0:ACGT\n", "A00:1:FC:2:1101:10:20"),
    ("@read7/2\n", "read7"), ("@SRR1.5.1 5 length=50\n", "SRR1.5"), ("@x_3\n", "x"), ("@\n", ""),
])
def test_read_names_without_the_mark_of_the_mate(header, name):
    assert preflight._read_name(header) == name
