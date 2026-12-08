"""Reference packages: `spatacflow mkref`.

A reference is a directory with a `reference.json` that names its files:

    reference.json      genome name, effective size, mitochondrial contigs, files
    genome.fa(.fai)     the genome (referenced in place unless --copy-fasta)
    chromap_index       chromap index of the genome
    chrom.sizes         contig lengths
    tss.bed             one row per unique transcription start site (BED6)
    genes.bed           chrom start end gene_name score strand gene_id gene_type
    blacklist.bed       optional: regions to exclude
    motifs.jaspar       optional: JASPAR (or MEME) motif file
    peaks.bed           optional: reference peak set for a first FRiP

`reference: {path: <dir>}` or `--reference <dir>` then fills in every path; a
bare genome name is looked up under $SPATACFLOW_REFERENCES.

Building blocks can be left out: without a FASTA no index is built and the
reference still serves QC and analysis that start from a fragment file (give
--chrom-sizes, or let them be taken from the FASTA index).
"""
from __future__ import annotations

import datetime as _dt
import gzip
import json
import re
import shutil
import subprocess
from pathlib import Path

from spatacflow import __version__
from spatacflow.utils.io import MITO_NAMES, is_primary_contig, open_text

# Effective (mappable) genome sizes used for MACS3 -g, as tabulated by deepTools.
EFFECTIVE_SIZES = {
    "hg38": 2913022398, "grch38": 2913022398, "hg19": 2864785220, "grch37": 2864785220,
    "mm10": 2652783500, "grcm38": 2652783500, "mm39": 2654621783, "grcm39": 2654621783,
    "dm6": 142573017, "danrer11": 1368780147, "grcz11": 1368780147, "ce11": 100286401,
    "rn7": 2626580772,
}

_ATTR = re.compile(r'(\S+)\s+"([^"]*)"')


def parse_gtf(path: str | Path):
    """Genes and transcription start sites of a GTF (plain or gzipped).

    Returns (genes, tss): lists of tuples
        genes  (chrom, start, end, gene_name, strand, gene_id, gene_type)   0-based, half-open
        tss    (chrom, position, gene_name, strand)                        0-based
    Genes come from `gene` records, or from the span of their transcripts when
    the file has none; TSSs from `transcript` records (or genes without them).
    """
    genes: dict = {}
    spans: dict = {}
    tss: set = set()
    saw_transcript = False
    with open_text(path) as fh:
        for line in fh:
            if line.startswith("#"):
                continue
            cols = line.rstrip("\n").split("\t")
            if len(cols) < 9 or cols[2] not in ("gene", "transcript"):
                continue
            chrom, feature, strand = cols[0], cols[2], cols[6]
            start, end = int(cols[3]) - 1, int(cols[4])
            attr = dict(_ATTR.findall(cols[8]))
            gid = attr.get("gene_id", "")
            name = attr.get("gene_name") or attr.get("gene") or gid
            gtype = attr.get("gene_type") or attr.get("gene_biotype") or ""
            if strand not in ("+", "-"):
                strand = "+"
            if feature == "gene":
                genes[gid] = (chrom, start, end, name, strand, gid, gtype)
            else:
                saw_transcript = True
                pos = end - 1 if strand == "-" else start
                tss.add((chrom, pos, name, strand))
                old = spans.get(gid)
                if old is None:
                    spans[gid] = [chrom, start, end, name, strand, gid, gtype]
                else:
                    old[1], old[2] = min(old[1], start), max(old[2], end)
    if not genes:
        genes = {k: tuple(v) for k, v in spans.items()}
    if not saw_transcript:
        for chrom, start, end, name, strand, _gid, _t in genes.values():
            tss.add((chrom, end - 1 if strand == "-" else start, name, strand))
    return sorted(genes.values(), key=lambda g: (g[0], g[1], g[2])), sorted(tss)


def write_tss_bed(path: str | Path, tss) -> int:
    """BED6 with one row per unique (contig, position, strand) on primary contigs."""
    seen, n = set(), 0
    with open(path, "wt", newline="\n") as fh:
        for chrom, pos, name, strand in tss:
            if not is_primary_contig(chrom) or (chrom, pos, strand) in seen:
                continue
            seen.add((chrom, pos, strand))
            fh.write(f"{chrom}\t{pos}\t{pos + 1}\t{name}\t0\t{strand}\n")
            n += 1
    return n


def write_gene_bed(path: str | Path, genes) -> int:
    n = 0
    with open(path, "wt", newline="\n") as fh:
        for chrom, start, end, name, strand, gid, gtype in genes:
            if not is_primary_contig(chrom):
                continue
            fh.write(f"{chrom}\t{start}\t{end}\t{name}\t0\t{strand}\t{gid}\t{gtype}\n")
            n += 1
    return n


def fasta_index(fasta: Path, log=print) -> Path:
    """Create <fasta>.fai (samtools, pysam, or a plain scan) and return its path."""
    fai = Path(str(fasta) + ".fai")
    if fai.exists() and fai.stat().st_mtime >= fasta.stat().st_mtime:
        return fai
    if shutil.which("samtools"):
        if subprocess.run(["samtools", "faidx", str(fasta)]).returncode == 0 and fai.exists():
            return fai
    try:
        import pysam

        pysam.faidx(str(fasta))
        if fai.exists():
            return fai
    except Exception:                                   # noqa: BLE001 - fall back to the scan
        pass
    log("indexing the FASTA without samtools (slow for large genomes)")
    with open(fasta, "rb") as fh, open(fai, "wt", newline="\n") as out:
        name, length, offset, line_bases, line_bytes = None, 0, 0, 0, 0
        pos = 0
        for raw in fh:
            if raw.startswith(b">"):
                if name is not None:
                    out.write(f"{name}\t{length}\t{offset}\t{line_bases}\t{line_bytes}\n")
                name = raw[1:].split()[0].decode()
                length, line_bases, line_bytes = 0, 0, 0
                offset = pos + len(raw)
            else:
                stripped = len(raw.rstrip(b"\r\n"))
                if line_bases == 0:
                    line_bases, line_bytes = stripped, len(raw)
                length += stripped
            pos += len(raw)
        if name is not None:
            out.write(f"{name}\t{length}\t{offset}\t{line_bases}\t{line_bytes}\n")
    return fai


def _copy(src: str | Path, dst: Path) -> Path:
    src = Path(src)
    if src.resolve() == Path(dst).resolve():          # already in place
        return dst
    if str(src).endswith(".gz") and not str(dst).endswith(".gz"):
        with gzip.open(src, "rb") as fin, open(dst, "wb") as fout:
            shutil.copyfileobj(fin, fout)
    else:
        shutil.copyfile(src, dst)
    return dst


def mkref(outdir: str | Path, *, genome: str, fasta: str | Path | None = None,
          gtf: str | Path | None = None, chrom_sizes: str | Path | None = None,
          tss: str | Path | None = None, genes: str | Path | None = None,
          blacklist: str | Path | None = None, motifs: str | Path | None = None,
          peaks: str | Path | None = None, genome_size=None, copy_fasta: bool = False,
          build_index: bool = True, chromap: str = "chromap", log=print) -> dict:
    """Build a reference directory; returns the content of its reference.json."""
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    files: dict = {}
    notes: list[str] = []
    for label, p in (("fasta", fasta), ("gtf", gtf), ("chrom_sizes", chrom_sizes), ("tss", tss),
                     ("genes", genes), ("blacklist", blacklist), ("motifs", motifs),
                     ("peaks", peaks)):
        if p and not Path(p).exists():
            raise FileNotFoundError(f"--{label.replace('_', '-')}: {p} does not exist")

    sizes: dict = {}
    if fasta:
        fasta = Path(fasta).resolve()
        gz = str(fasta).endswith(".gz")
        if copy_fasta or gz:
            log(f"copying the genome into {out}" + (" (decompressed)" if gz else ""))
            fasta = _copy(fasta, out / "genome.fa")
            files["fasta"] = "genome.fa"
        else:
            inside = fasta.parent == out.resolve()
            files["fasta"] = fasta.name if inside else str(fasta)
        fai = fasta_index(fasta, log)
        for line in open(fai):
            parts = line.split("\t")
            sizes[parts[0]] = int(parts[1])
        if build_index:
            index = out / "chromap_index"
            if index.exists() and index.stat().st_mtime >= fasta.stat().st_mtime:
                log(f"chromap index is up to date: {index}")
            else:
                if not shutil.which(chromap):
                    raise RuntimeError(
                        f"`{chromap}` is not on PATH: install chromap (conda install -c bioconda "
                        "chromap) or use --no-index to build the reference without an index")
                log("building the chromap index (this takes a while for a mammalian genome)")
                # Written under another name and renamed when chromap has finished: a job
                # that is killed half way must not leave a file that looks like an index.
                partial = out / "chromap_index.partial"
                with open(out / "chromap_index.log", "wb") as fh:
                    rc = subprocess.run([chromap, "-i", "-r", str(fasta), "-o", str(partial)],
                                        stdout=fh, stderr=subprocess.STDOUT).returncode
                if rc != 0 or not partial.exists():
                    partial.unlink(missing_ok=True)
                    raise RuntimeError(f"chromap index failed (exit code {rc}); "
                                       f"see {out / 'chromap_index.log'}")
                partial.replace(index)
            files["chromap_index"] = "chromap_index"
        else:
            notes.append("no chromap index (--no-index): alignment needs one")
    else:
        notes.append("no FASTA: alignment and motif analysis are not possible with this reference")
    if chrom_sizes:
        sizes = {}
        with open_text(chrom_sizes) as fh:
            for line in fh:
                parts = line.split()
                if len(parts) >= 2 and not line.startswith("#"):
                    sizes[parts[0]] = int(parts[1])
    if sizes:
        with open(out / "chrom.sizes", "wt", newline="\n") as fh:
            fh.write("".join(f"{c}\t{n}\n" for c, n in sizes.items()))
        files["chrom_sizes"] = "chrom.sizes"
    else:
        notes.append("no contig lengths: they will be estimated from the fragment file")

    if gtf:
        log(f"reading {gtf}")
        gene_rows, tss_rows = parse_gtf(gtf)
        n_tss = write_tss_bed(out / "tss.bed", tss_rows)
        n_genes = write_gene_bed(out / "genes.bed", gene_rows)
        files.update(tss="tss.bed", genes="genes.bed", gtf=str(Path(gtf).resolve()))
        log(f"annotation: {n_genes:,} genes, {n_tss:,} unique TSSs")
        if n_tss == 0:
            raise RuntimeError(f"no gene or transcript records were found in {gtf}")
    if tss:
        _copy(tss, out / "tss.bed")
        files["tss"] = "tss.bed"
    if genes:
        _copy(genes, out / "genes.bed")
        files["genes"] = "genes.bed"
    if "tss" not in files:
        notes.append("no annotation: TSS enrichment and gene activity are not available")
    for label, src, name in (("blacklist", blacklist, "blacklist.bed"),
                             ("motifs", motifs, "motifs.jaspar"), ("peaks", peaks, "peaks.bed")):
        if src:
            _copy(src, out / name)
            files[label] = name

    if sizes and "tss" in files:                     # contig naming must agree
        with open(out / "tss.bed") as fh:
            tss_contigs = {line.split("\t", 1)[0] for line in fh}
        if not tss_contigs & set(sizes):
            raise RuntimeError(
                "the annotation and the genome use different contig names "
                f"(annotation: {sorted(tss_contigs)[:3]}, genome: {list(sizes)[:3]}); "
                "use a GTF and a FASTA from the same source (UCSC or Ensembl)")

    size = genome_size
    if size in (None, ""):
        size = EFFECTIVE_SIZES.get(str(genome).lower())
    if size in (None, "") and sizes:
        size = int(0.9 * sum(n for c, n in sizes.items() if is_primary_contig(c)))
        notes.append("effective genome size estimated as 90% of the primary contigs")
    meta = {
        "genome": genome, "genome_size": size,
        "mitochondrial_contigs": [c for c in sizes if c in MITO_NAMES] or ["chrM", "MT"],
        "contigs": len(sizes), "primary_contigs": sum(1 for c in sizes if is_primary_contig(c)),
        "files": files, "notes": notes,
        "spatacflow_version": __version__,
        "created": _dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    (out / "reference.json").write_text(json.dumps(meta, indent=2) + "\n")
    for note in notes:
        log(f"note: {note}")
    log(f"reference written: {out}")
    return meta


def describe(path: str | Path) -> dict:
    """reference.json of a reference directory, with absolute file paths."""
    base = Path(path)
    meta = json.loads((base / "reference.json").read_text())
    meta["files"] = {k: str((base / v)) for k, v in (meta.get("files") or {}).items()}
    meta["path"] = str(base.resolve())
    return meta
