"""`spatacflow mkref`: the reference directory and its genome index.

chromap is replaced by a small script that writes a file where `-o` points, so
the tests need no aligner.
"""
import json
import stat

import pytest

from spatacflow.reference import mkref

FASTA = ">chr1\n" + "ACGT" * 50 + "\n>chrM\n" + "TTGCA" * 8 + "\n"
GTF = (
    'chr1\tsrc\tgene\t11\t150\t.\t+\t.\tgene_id "G1"; gene_name "Alpha"; gene_type "protein_coding";\n'
    'chr1\tsrc\ttranscript\t11\t150\t.\t+\t.\tgene_id "G1"; gene_name "Alpha"; gene_type "protein_coding";\n'
    'chr1\tsrc\ttranscript\t41\t150\t.\t+\t.\tgene_id "G1"; gene_name "Alpha"; gene_type "protein_coding";\n'
    'chr1\tsrc\tgene\t101\t190\t.\t-\t.\tgene_id "G2"; gene_name "Beta"; gene_type "lncRNA";\n'
    'chr1\tsrc\ttranscript\t101\t190\t.\t-\t.\tgene_id "G2"; gene_name "Beta"; gene_type "lncRNA";\n'
)


def fake_chromap(folder, name, content, exit_code=0):
    """An executable that writes `content` to the file given after -o."""
    script = folder / name
    script.write_text(
        "#!/usr/bin/env bash\n"
        'while [ $# -gt 0 ]; do\n  case "$1" in -o) out="$2"; shift;; esac\n  shift\ndone\n'
        f"printf '{content}' > \"$out\"\n"
        f"exit {exit_code}\n")
    script.chmod(script.stat().st_mode | stat.S_IXUSR)
    return str(script)


@pytest.fixture()
def sources(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    (src / "genome.fa").write_text(FASTA)
    (src / "genes.gtf").write_text(GTF)
    return src


def build(sources, out, chromap, **kwargs):
    return mkref(out, genome="hg38", fasta=sources / "genome.fa", gtf=sources / "genes.gtf",
                 genome_size="hs", chromap=chromap, log=lambda *_: None, **kwargs)


def test_mkref_writes_the_reference_directory(sources, tmp_path):
    out = tmp_path / "ref"
    meta = build(sources, out, fake_chromap(tmp_path, "chromap_ok", "index"))
    assert sorted(p.name for p in out.iterdir()) == [
        "chrom.sizes", "chromap_index", "chromap_index.log", "genes.bed", "reference.json", "tss.bed"]
    assert (out / "chromap_index").read_text() == "index"
    assert (out / "chrom.sizes").read_text() == "chr1\t200\nchrM\t40\n"
    assert (out / "tss.bed").read_text().splitlines() == [
        "chr1\t10\t11\tAlpha\t0\t+", "chr1\t40\t41\tAlpha\t0\t+", "chr1\t189\t190\tBeta\t0\t-"]
    assert (out / "genes.bed").read_text().splitlines() == [
        "chr1\t10\t150\tAlpha\t0\t+\tG1\tprotein_coding", "chr1\t100\t190\tBeta\t0\t-\tG2\tlncRNA"]
    assert meta == json.loads((out / "reference.json").read_text())
    assert meta["genome"] == "hg38" and meta["genome_size"] == "hs"
    assert meta["mitochondrial_contigs"] == ["chrM"] and meta["contigs"] == 2
    # the genome and the annotation stay where they are; the directory names them
    assert meta["files"]["fasta"] == str((sources / "genome.fa").resolve())
    assert meta["files"]["gtf"] == str((sources / "genes.gtf").resolve())
    assert meta["files"]["chromap_index"] == "chromap_index"


def test_a_failed_index_build_leaves_nothing_that_looks_like_an_index(sources, tmp_path):
    out = tmp_path / "ref"
    with pytest.raises(RuntimeError, match="chromap index failed"):
        build(sources, out, fake_chromap(tmp_path, "chromap_bad", "half", exit_code=1))
    assert not (out / "chromap_index").exists()
    assert not (out / "chromap_index.partial").exists()
    assert not (out / "reference.json").exists()
    build(sources, out, fake_chromap(tmp_path, "chromap_ok", "index"))
    assert (out / "chromap_index").read_text() == "index"


def test_a_build_that_was_killed_is_started_again(sources, tmp_path):
    # what a job leaves behind when it is stopped while chromap is writing
    out = tmp_path / "ref"
    out.mkdir()
    (out / "chromap_index.partial").write_text("half")
    build(sources, out, fake_chromap(tmp_path, "chromap_ok", "index"))
    assert (out / "chromap_index").read_text() == "index"
    assert not (out / "chromap_index.partial").exists()


def test_a_finished_index_is_not_built_again(sources, tmp_path):
    out = tmp_path / "ref"
    build(sources, out, fake_chromap(tmp_path, "chromap_ok", "index"))
    build(sources, out, fake_chromap(tmp_path, "chromap_other", "another"))
    assert (out / "chromap_index").read_text() == "index"
    # without chromap the reference can still be made, and says what is missing
    meta = build(sources, tmp_path / "no_index", "no-such-program", build_index=False)
    assert "chromap_index" not in meta["files"]
    assert any("no chromap index" in note for note in meta["notes"])
