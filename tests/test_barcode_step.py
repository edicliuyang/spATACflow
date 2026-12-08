"""Barcode extraction from reads: lanes, the orientation of 10x barcode reads,
gzipped inputs, and the DBiT read structure.

The reads are small synthetic FASTQs; no aligner is involved.
"""
from __future__ import annotations

import gzip
import json
import random

import pytest

from spatacflow.preprocessing import alignment, barcode
from spatacflow.preprocessing.trimming import ME_SEQUENCE, revcomp

N_READS = 600


def random_seq(rng, n):
    return "".join(rng.choice("ACGT") for _ in range(n))


def distinct_barcodes(rng, n, length):
    """Barcodes at least three mismatches apart, so one error is never ambiguous."""
    out: list[str] = []
    while len(out) < n:
        s = random_seq(rng, length)
        if all(sum(a != b for a, b in zip(s, t)) >= 3 for t in out):
            out.append(s)
    return out


def write_fastq(path, records):
    """records: (name, sequence, quality); .gz paths are compressed."""
    text = "".join(f"@{name}\n{seq}\n+\n{qual}\n" for name, seq, qual in records)
    if str(path).endswith(".gz"):
        with gzip.open(path, "wt") as fh:
            fh.write(text)
    else:
        path.write_text(text)
    return path


def read_fastq(path):
    lines = path.read_text().splitlines()
    return [(lines[i][1:].split()[0], lines[i + 1], lines[i + 3]) for i in range(0, len(lines), 4)]


def quality(rng, n):
    return "".join(rng.choice("FGHI5") for _ in range(n))


@pytest.fixture(scope="module")
def tenx(tmp_path_factory):
    """A 10x-style library: R2 is the 16-nt barcode, R1 and R3 are genomic."""
    rng = random.Random(11)
    root = tmp_path_factory.mktemp("tenx")
    whitelist = distinct_barcodes(rng, 60, 16)
    cells = whitelist[:25]                       # the other barcodes stay unused
    r1, r2, r3, truth = [], [], [], {}
    for i in range(N_READS):
        name = f"read{i}"
        bc = rng.choice(cells)
        seq = bc
        kind = rng.random()
        if kind < 0.10:                          # one sequencing error: corrected
            pos = rng.randrange(16)
            seq = bc[:pos] + rng.choice([b for b in "ACGT" if b != bc[pos]]) + bc[pos + 1:]
            truth[name] = bc
        elif kind < 0.18:                        # not a barcode of the list: dropped
            seq = random_seq(rng, 16)
        else:
            truth[name] = bc
        r2.append((name + " 2:N:0", seq, quality(rng, 16)))
        r1.append((name + " 1:N:0", random_seq(rng, 40), quality(rng, 40)))
        r3.append((name + " 3:N:0", random_seq(rng, 40), quality(rng, 40)))
    (root / "whitelist.txt").write_text("".join(f"{b}-1\n" for b in whitelist))
    return {"root": root, "whitelist": root / "whitelist.txt", "barcodes": whitelist,
            "r1": r1, "r2": r2, "r3": r3, "truth": truth}


def flipped(records):
    """The same barcode reads as a sequencer that reads the other strand gives them."""
    return [(name, revcomp(seq), qual[::-1]) for name, seq, qual in records]


def run_10x(out, r1, r2, r3, whitelist, *extra):
    out.mkdir(parents=True, exist_ok=True)
    as_list = lambda v: [str(p) for p in (v if isinstance(v, list) else [v])]  # noqa: E731
    rc = barcode.main([
        "--platform", "10x", "--r1", *as_list(r1), "--r2", *as_list(r2), "--r3", *as_list(r3),
        "--whitelist", str(whitelist), "--out-r1", str(out / "R1.fastq"),
        "--out-r2", str(out / "R3.fastq"), "--out-barcodes", str(out / "BC.fastq"),
        "--out-metrics", str(out / "metrics.json"), "--out-barcode-stats", str(out / "stats.tsv"),
        "--out-unmatched", str(out / "unmatched.tsv"), "--threads", "2", *extra])
    metrics = json.loads((out / "metrics.json").read_text()) if rc == 0 else None
    return rc, metrics


@pytest.fixture(scope="module")
def forward_run(tenx):
    root = tenx["root"]
    files = [write_fastq(root / f"fwd_R{n}.fastq", tenx[f"r{n}"]) for n in (1, 2, 3)]
    rc, metrics = run_10x(root / "forward", *files, tenx["whitelist"])
    assert rc == 0
    return {"out": root / "forward", "metrics": metrics, "files": files}


def test_10x_barcodes_are_matched_and_corrected(tenx, forward_run):
    out, m = forward_run["out"], forward_run["metrics"]
    got = {name: seq for name, seq, _ in read_fastq(out / "BC.fastq")}
    assert got == tenx["truth"]                           # every kept read, its true barcode
    assert m["total_reads"] == N_READS and m["reads_written"] == len(tenx["truth"])
    assert m["corrected_matches"] > 20 and m["dropped_no_map"] > 20
    assert m["barcode_orientation"] == "forward"
    check = m["barcode_orientation_check"]
    assert check["mode"] == "auto" and check["reads_sampled"] == N_READS
    assert check["forward"] > 0.7 and check["reverse_complement"] == 0
    # the genomic reads of the kept pairs, in the order of the input
    kept = [name for name, _, _ in read_fastq(out / "BC.fastq")]
    assert [name for name, _, _ in read_fastq(out / "R1.fastq")] == kept
    assert [name for name, _, _ in read_fastq(out / "R3.fastq")] == kept


def test_a_list_of_cell_barcodes_is_not_judged_like_the_channels_of_a_chip(tenx, forward_run):
    m = forward_run["metrics"]
    assert m["whitelist_size"] == 60 and m["barcodes_observed"] == 25
    # 35 barcodes of the list were never seen: normal for cells, so not reported
    assert m["silent_bc2_blocks"] == [] and m["silent_bc1_blocks"] == []
    assert m["suspected_missing_whitelist_blocks"] == []
    stats = (forward_run["out"] / "stats.tsv").read_text().splitlines()
    assert len(stats) == 61 and stats[1].split("\t")[0] == tenx["barcodes"][0]


def test_reverse_complemented_barcode_reads_give_the_same_result(tenx, forward_run):
    root = tenx["root"]
    r2 = write_fastq(root / "rc_R2.fastq", flipped(tenx["r2"]))
    rc, m = run_10x(root / "reverse", forward_run["files"][0], r2, forward_run["files"][2],
                    tenx["whitelist"])
    assert rc == 0
    assert m["barcode_orientation"] == "reverse_complement"
    assert m["barcode_orientation_check"]["reverse_complement"] > 0.7
    assert m["barcode_orientation_check"]["forward"] == 0
    # barcodes are written as they stand in the whitelist, qualities turned with them
    for name in ("BC.fastq", "R1.fastq", "R3.fastq", "stats.tsv"):
        assert (root / "reverse" / name).read_bytes() == (forward_run["out"] / name).read_bytes()
    for key in ("reads_written", "exact_matches", "corrected_matches", "dropped_no_map"):
        assert m[key] == forward_run["metrics"][key]


def test_a_set_orientation_is_used_even_when_it_does_not_fit(tenx, forward_run, capsys):
    root = tenx["root"]
    r2 = root / "rc_R2.fastq"
    if not r2.exists():
        write_fastq(r2, flipped(tenx["r2"]))
    rc, m = run_10x(root / "forced", forward_run["files"][0], r2, forward_run["files"][2],
                    tenx["whitelist"], "--barcode-orientation", "forward")
    assert rc == 0 and m["barcode_orientation"] == "forward"
    assert m["barcode_orientation_check"]["mode"] == "set"
    assert m["reads_written"] < 0.05 * N_READS
    assert "the other orientation matches" in capsys.readouterr().err


def test_a_whitelist_that_fits_neither_way_stops_the_step(tenx, forward_run, capsys):
    root = tenx["root"]
    other = root / "other_whitelist.txt"
    other.write_text("\n".join(distinct_barcodes(random.Random(99), 60, 16)) + "\n")
    rc, _ = run_10x(root / "wrong", *forward_run["files"], other)
    err = capsys.readouterr().err
    assert rc == 3
    assert "the whitelist does not fit these reads" in err and "737K-arc-v1" in err
    assert not (root / "wrong" / "BC.fastq").exists()


def test_two_lanes_give_what_the_joined_files_give(tenx, forward_run):
    root = tenx["root"]
    cut = 250
    lanes = {n: [write_fastq(root / f"L00{lane}_R{n}.fastq", part)
                 for lane, part in ((1, tenx[f"r{n}"][:cut]), (2, tenx[f"r{n}"][cut:]))]
             for n in (1, 2, 3)}
    rc, m = run_10x(root / "lanes", lanes[1], lanes[2], lanes[3], tenx["whitelist"])
    assert rc == 0 and m["lanes"] == 2
    for name in ("BC.fastq", "R1.fastq", "R3.fastq", "stats.tsv"):
        assert (root / "lanes" / name).read_bytes() == (forward_run["out"] / name).read_bytes()
    assert "lanes" not in forward_run["metrics"]


def test_gzipped_reads_and_whitelist(tenx, forward_run):
    root = tenx["root"]
    files = [write_fastq(root / f"gz_L00{lane}_R{n}.fastq.gz", part)
             for n in (1, 2, 3)
             for lane, part in ((1, tenx[f"r{n}"][:100]), (2, tenx[f"r{n}"][100:]))]
    whitelist = root / "whitelist.txt.gz"
    with gzip.open(whitelist, "wt") as fh:
        fh.write(tenx["whitelist"].read_text())
    rc, m = run_10x(root / "gz", files[0:2], files[2:4], files[4:6], whitelist)
    assert rc == 0 and m["whitelist_size"] == 60
    assert (root / "gz" / "BC.fastq").read_bytes() == (forward_run["out"] / "BC.fastq").read_bytes()
    # the aligner gets the same list as plain text
    assert alignment.write_plain_whitelist(whitelist, root / "plain.txt") == 60
    assert (root / "plain.txt").read_text().split() == tenx["barcodes"]
    assert barcode.read_whitelist(whitelist, "10x") == tenx["barcodes"]


@pytest.mark.parametrize("read, message", [
    (1, "R1/R2 record count mismatch at read 301 in lane 2"),
    (2, "R1/R2 record count mismatch at read 301 in lane 2"),
    (3, "R3 ended before R1/R2 at read 301 in lane 2"),
])
def test_a_lane_that_is_cut_short_is_named(tenx, read, message):
    root = tenx["root"] / f"short_{read}"
    root.mkdir()
    lanes = {}
    for n in (1, 2, 3):
        second = tenx[f"r{n}"][250:]
        if n == read:
            second = second[:300]                # the file of this read lost its end
        lanes[n] = [write_fastq(root / f"L001_R{n}.fastq", tenx[f"r{n}"][:250]),
                    write_fastq(root / f"L002_R{n}.fastq", second)]
    with pytest.raises(RuntimeError, match=message):
        run_10x(root / "out", lanes[1], lanes[2], lanes[3], tenx["whitelist"])


def test_r3_with_more_reads_than_the_others_is_an_error(tenx):
    root = tenx["root"] / "long_r3"
    root.mkdir()
    files = [write_fastq(root / f"R{n}.fastq", tenx[f"r{n}"][:200 if n < 3 else 201])
             for n in (1, 2, 3)]
    with pytest.raises(RuntimeError, match="R3 holds more records than R1/R2"):
        run_10x(root / "out", *files, tenx["whitelist"])


def test_lanes_need_a_file_for_every_read(tenx, forward_run, capsys):
    f1, f2, f3 = forward_run["files"]
    with pytest.raises(SystemExit):
        run_10x(tenx["root"] / "uneven", [f1, f1], f2, f3, tenx["whitelist"])
    assert "same number of files" in capsys.readouterr().err


# ── DBiT: barcodes inside read 2 ──────────────────────────────────────────────

LINKERS = ("G" * 32, "C" * 30, "T" * 30)


@pytest.fixture(scope="module")
def dbit(tmp_path_factory):
    rng = random.Random(5)
    root = tmp_path_factory.mktemp("dbit")
    rows, cols = distinct_barcodes(rng, 6, 8), distinct_barcodes(rng, 6, 8)
    (root / "whitelist.csv").write_text("".join(f"{a}{b}\n" for a in rows for b in cols))
    r1, r2, truth = [], [], {}
    for i in range(300):
        name = f"spot{i}"
        a, b = rng.choice(rows[:5]), rng.choice(cols)      # the sixth row is never used
        tail = random_seq(rng, 30)
        seq = LINKERS[0] + a + LINKERS[1] + b + LINKERS[2] + ME_SEQUENCE + tail
        r2.append((name + " 2", seq, quality(rng, len(seq))))
        r1.append((name + " 1", random_seq(rng, 40), quality(rng, 40)))
        truth[name] = (a + b, tail)
    return {"root": root, "whitelist": root / "whitelist.csv", "rows": rows, "r1": r1, "r2": r2,
            "truth": truth}


def run_dbit(out, r1, r2, whitelist):
    out.mkdir(parents=True, exist_ok=True)
    as_list = lambda v: [str(p) for p in (v if isinstance(v, list) else [v])]  # noqa: E731
    rc = barcode.main([
        "--platform", "dbit", "--r1", *as_list(r1), "--r2", *as_list(r2),
        "--whitelist", str(whitelist), "--out-r1", str(out / "R1.fastq"),
        "--out-r2", str(out / "R2.fastq"), "--out-barcodes", str(out / "BC.fastq"),
        "--out-metrics", str(out / "metrics.json"), "--genomic-start", "auto", "--threads", "2"])
    assert rc == 0
    return json.loads((out / "metrics.json").read_text())


def test_dbit_reads_are_cut_as_before(dbit):
    root = dbit["root"]
    m = run_dbit(root / "one", write_fastq(root / "R1.fastq", dbit["r1"]),
                 write_fastq(root / "R2.fastq", dbit["r2"]), dbit["whitelist"])
    assert m["reads_written"] == 300 and m["valid_barcode_fraction"] == 1.0
    barcodes = {name: seq for name, seq, _ in read_fastq(root / "one" / "BC.fastq")}
    tails = {name: seq for name, seq, _ in read_fastq(root / "one" / "R2.fastq")}
    assert {name: (barcodes[name], tails[name]) for name in barcodes} == dbit["truth"]
    # the channel checks still apply to a chip: the unused row barcode is reported
    assert m["silent_bc2_blocks"] == [dbit["rows"][5]] and m["silent_bc1_blocks"] == []
    # nothing about the orientation of an index read is added to a DBiT report
    assert "barcode_orientation" not in m and "lanes" not in m
    assert m["me"]["found_fraction"] == 1.0


def test_dbit_lanes_give_what_the_joined_files_give(dbit):
    root = dbit["root"]
    if not (root / "one" / "BC.fastq").exists():
        run_dbit(root / "one", write_fastq(root / "R1.fastq", dbit["r1"]),
                 write_fastq(root / "R2.fastq", dbit["r2"]), dbit["whitelist"])
    lanes = {n: [write_fastq(root / f"L00{lane}_R{n}.fastq.gz", part)
                 for lane, part in ((1, dbit[f"r{n}"][:120]), (2, dbit[f"r{n}"][120:]))]
             for n in (1, 2)}
    m = run_dbit(root / "lanes", lanes[1], lanes[2], dbit["whitelist"])
    assert m["lanes"] == 2 and m["reads_written"] == 300
    for name in ("BC.fastq", "R1.fastq", "R2.fastq"):
        assert (root / "lanes" / name).read_bytes() == (root / "one" / name).read_bytes()


def test_orientations_are_counted_on_the_barcode_window():
    wl = {"AAAACCCC", "ACGTACGA"}
    reads = ["AAAACCCC", "GGGGTTTT", "TCGTACGT", "TTTTTTTT", "NN"]
    got = barcode.count_orientations(reads, wl, 0, 8)
    # AAAACCCC as read; GGGGTTTT and TCGTACGT are reverse complements of list entries
    assert got == {"reads_sampled": 5, "forward": 0.2, "reverse_complement": 0.4}
    assert barcode.count_orientations([], wl, 0, 8)["forward"] == 0.0
