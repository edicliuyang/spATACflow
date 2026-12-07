"""Checks made before a run starts.

Everything is collected and reported together, so a run that cannot work is
fixed in one go and not one error at a time:

    errors    the run cannot work (a missing file or tool, a read structure
              that leaves nothing to align, an array that does not match)
    warnings  it runs, but a result will be missing or should be looked at

Only the stages that are going to run are checked.
"""

from __future__ import annotations

import gzip
import importlib.util
import shutil
from dataclasses import dataclass, field
from pathlib import Path

from .pipeline import CHROMAP_MIN_READ_LENGTH, SHORTEST_ALIGNABLE

SAMPLE_READS = 20_000

# stage -> executables it cannot run without
TOOLS = {
    "align": ("chromap", "samtools"),
    "fragments": ("samtools", "bgzip", "tabix", "sort"),
}
# stage -> importable modules (import name, package name shown to the user)
MODULES = {
    "tissue": (("cv2", "opencv-python-headless"), ("skimage", "scikit-image")),
    "nuclei": (("cv2", "opencv-python-headless"), ("skimage", "scikit-image")),
    "matrices": (("anndata", "anndata"), ("h5py", "h5py")),
    "analysis": (("anndata", "anndata"), ("sklearn", "scikit-learn")),
    "report": (("jinja2", "jinja2"), ("plotly", "plotly")),
}


@dataclass
class Report:
    errors: list = field(default_factory=list)
    warnings: list = field(default_factory=list)
    notes: list = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors

    def lines(self) -> list[str]:
        out = [f"  ok       {n}" for n in self.notes]
        out += [f"  warning  {w}" for w in self.warnings]
        out += [f"  ERROR    {e}" for e in self.errors]
        return out


def _has_module(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def _size(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024:
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} TB"


def _sample_reads(path: str, n: int = SAMPLE_READS) -> list[str]:
    """Sequences of the first n records of a FASTQ (plain or gzip)."""
    opener = gzip.open if str(path).endswith((".gz", ".bgz")) else open
    out = []
    with opener(path, "rt", errors="replace") as fh:
        for i, line in enumerate(fh):
            if i % 4 == 0 and not line.startswith("@"):
                raise ValueError(f"record {i // 4 + 1} does not start with '@'")
            if i % 4 == 1:
                out.append(line.rstrip("\r\n"))
                if len(out) >= n:
                    break
    return out


def _mode(values: list) -> tuple:
    counts: dict = {}
    for v in values:
        counts[v] = counts.get(v, 0) + 1
    best = max(counts, key=counts.get)
    return best, counts[best] / len(values)


# ── single checks ─────────────────────────────────────────────────────────────

def check_tools(ids: set, cfg, rep: Report) -> None:
    for stage, tools in TOOLS.items():
        if stage in ids:
            for tool in tools:
                if shutil.which(tool) is None:
                    rep.errors.append(f"`{tool}` is not on PATH (needed by the {stage} stage)")
    for stage, modules in MODULES.items():
        if stage in ids:
            for mod, package in modules:
                if not _has_module(mod):
                    rep.errors.append(f"Python package `{package}` is not installed "
                                      f"(needed by the {stage} stage)")
    if ids & {"tissue_fragments", "qc_flags"} and shutil.which("bgzip") is None:
        rep.warnings.append("`bgzip` is not on PATH: filtered fragment files are written "
                            "with gzip and cannot be indexed")
    if "peaks" in ids and cfg.analysis.peak_caller == "macs3" and not cfg.input.peaks \
            and shutil.which("macs3") is None:
        rep.warnings.append("`macs3` is not on PATH: peaks are called with the built-in "
                            "caller (analysis.peak_caller: builtin)")
    if "analysis" in ids:
        if cfg.analysis.clustering == "leiden" and not (_has_module("leidenalg")
                                                        and _has_module("igraph")):
            rep.warnings.append("`leidenalg` / `igraph` are not installed: k-means is used "
                                "for clusters and domains")
        if not _has_module("umap"):
            rep.warnings.append("`umap-learn` is not installed: the 2-D embedding is the "
                                "first two LSI components")
    if "tracks" in ids and not _has_module("pyBigWig") \
            and shutil.which("bedGraphToBigWig") is None:
        rep.warnings.append("neither `pyBigWig` nor `bedGraphToBigWig` is available: "
                            "coverage tracks are written as bedGraph.gz")


def check_reads(cfg, rep: Report) -> None:
    reads = {"input.r1": cfg.input.r1, "input.r2": cfg.input.r2}
    if cfg.platform == "10x":
        reads["input.r3"] = cfg.input.r3
        if not cfg.input.r3:
            rep.errors.append("10x chemistry needs input.r3 (the second genomic read)")
        if not cfg.input.whitelist:
            rep.errors.append("10x chemistry needs input.whitelist (the cell barcode list)")
    given = {k: v for k, v in reads.items() if v}
    samples = {}
    for label, path in given.items():
        if not Path(path).is_file():
            rep.errors.append(f"{label}: file not found: {path}")
            continue
        try:
            sample = _sample_reads(path)
        except (OSError, ValueError, EOFError) as exc:
            rep.errors.append(f"{label}: not a readable FASTQ ({exc}): {path}")
            continue
        if not sample:
            rep.errors.append(f"{label}: the file has no reads: {path}")
            continue
        samples[label] = sample
    if samples and len(samples) == len(given):
        total = sum(Path(p).stat().st_size for p in given.values())
        lengths = ", ".join(f"{k.split('.')[1].upper()} {_mode([len(s) for s in v])[0]} nt"
                            for k, v in samples.items())
        rep.notes.append(f"reads: {lengths}; {_size(total)} of FASTQ")
    if cfg.platform == "dbit" and "input.r2" in samples and cfg.whitelist \
            and Path(cfg.whitelist).is_file():
        check_read_structure(cfg, samples["input.r2"], rep)


def check_read_structure(cfg, r2: list[str], rep: Report) -> None:
    """Barcode offsets and the start of the genomic tail, from the first reads of R2."""
    from .preprocessing.barcode import read_whitelist

    b = cfg.barcode
    try:
        whitelist = read_whitelist(cfg.whitelist, "dbit")
    except (OSError, ValueError) as exc:
        rep.errors.append(f"whitelist: {exc}")
        return
    k2, k1 = b.bc2_len, b.bc1_len
    widths = {len(w) for w in whitelist}
    if widths != {k2 + k1}:
        rep.errors.append(f"whitelist barcodes are {sorted(widths)} nt long, but the read "
                          f"structure makes {k2} + {k1} = {k2 + k1} nt barcodes")
        return
    set2 = {w[:k2] for w in whitelist}
    set1 = {w[k2:] for w in whitelist}
    hit2 = sum(s[b.bc2_start:b.bc2_end] in set2 for s in r2) / len(r2)
    hit1 = sum(s[b.bc1_start:b.bc1_end] in set1 for s in r2) / len(r2)
    if min(hit1, hit2) < 0.20:
        rep.errors.append(
            f"only {100 * hit2:.0f}% of reads carry a whitelist barcode at R2 "
            f"{b.bc2_start}-{b.bc2_end} and {100 * hit1:.0f}% at {b.bc1_start}-{b.bc1_end}: "
            f"the barcode positions (barcode.*) or the whitelist do not fit these reads")
    else:
        rep.notes.append(f"barcodes: {100 * hit2:.0f}% / {100 * hit1:.0f}% of reads match the "
                         f"whitelist exactly at the configured positions")

    me = b.me_sequence
    ends = [s.find(me) + len(me) for s in r2 if me and me in s]
    read_len = _mode([len(s) for s in r2])[0]
    found = len(ends) / len(r2)
    if b.genomic_start == "auto":
        if found < 0.5:
            rep.warnings.append(
                f"barcode.genomic_start is auto, but the ME sequence is found in only "
                f"{100 * found:.0f}% of reads; the others use the fixed start or are dropped "
                f"(barcode.on_missing_me: {b.on_missing_me})")
        start = _mode(ends)[0] if ends else None
    else:
        start = int(b.genomic_start)
        if ends and found >= 0.5:
            end, share = _mode(ends)
            if share >= 0.5 and end != start:
                what = (f"the tail starts with {end - start} nt of adapter, which costs "
                        f"mapped reads and moves the R2 end of fragments"
                        if end > start else f"{start - end} nt of genome are discarded")
                rep.warnings.append(
                    f"the ME sequence ends at R2 position {end} in {100 * found * share:.0f}% "
                    f"of reads, but barcode.genomic_start is {start}: {what}. "
                    f"Set barcode.genomic_start to {end} (or auto)")
            elif end == start:
                rep.notes.append(f"genomic tail starts right after the ME sequence ({start})")
    if start is not None:
        tail = read_len - start
        if tail < 1:
            rep.errors.append(f"R2 reads are {read_len} nt long: nothing is left after "
                              f"position {start} (barcode.genomic_start)")
        elif tail < SHORTEST_ALIGNABLE:
            rep.errors.append(
                f"the genomic tail of R2 is {tail} nt ({read_len} - {start}): too short to "
                f"align. Longer reads are needed for this read structure")
        elif cfg.alignment.min_read_length and tail < cfg.alignment.min_read_length:
            rep.errors.append(
                f"the genomic tail of R2 is {tail} nt ({read_len} - {start}), shorter than "
                f"alignment.min_read_length ({cfg.alignment.min_read_length}): no read pair "
                f"would align. Remove the setting or lower it to {tail}")
        elif tail < CHROMAP_MIN_READ_LENGTH:
            rep.notes.append(f"genomic tail of R2: {tail} nt; chromap's minimum read length "
                             f"({CHROMAP_MIN_READ_LENGTH}) is lowered to match")
        else:
            rep.notes.append(f"genomic tail of R2: {tail} nt")


def check_array(cfg, ids: set, rep: Report) -> None:
    if not cfg.is_spatial:
        return
    only_positions = cfg.input.positions and not cfg.input.layout and not cfg.input.whitelist
    for label, path in (("input.whitelist", cfg.input.whitelist),
                        ("input.layout", cfg.input.layout),
                        ("input.positions", cfg.input.positions)):
        if path and not Path(path).is_file():
            rep.errors.append(f"{label}: file not found: {path}")
            return
    try:
        if only_positions:
            from .utils.spots import grid_shape, read_spot_table
            n_rows, n_cols = grid_shape(read_spot_table(cfg.input.positions))
        else:
            from .spatial.barcode_layout import load_layout
            from .spatial.geometry import geometry_from_config
            layout = load_layout(cfg.whitelist, cfg.input.layout, cfg.barcode.bc2_len)
            n_rows, n_cols = layout.shape
            geometry_from_config(cfg, layout)
    except (ValueError, OSError) as exc:
        rep.errors.append(f"array layout: {exc}")
        return
    g = cfg.geometry
    rep.notes.append(f"array: {n_rows} x {n_cols} spots, {g.spot_width_um:g} um wide, "
                     f"pitch {g.pitch:g} um")
    if "tissue" not in ids:
        return
    image = cfg.input.image
    if not Path(image).is_file():
        rep.errors.append(f"input.image: file not found: {image}")
    elif _has_module("cv2"):
        import cv2
        img = cv2.imread(str(image), cv2.IMREAD_UNCHANGED)
        if img is None:
            rep.errors.append(f"input.image: the image cannot be read: {image}")
        else:
            rep.notes.append(f"image: {img.shape[1]} x {img.shape[0]} px")
    r = cfg.spatial.registration
    if r.mode == "landmarks":
        n = len(r.landmarks)
        if r.landmarks_file:
            n = 0
            if not Path(r.landmarks_file).is_file():
                rep.errors.append(f"spatial.registration.landmarks_file not found: "
                                  f"{r.landmarks_file}")
            else:
                from .spatial.registration import read_landmarks
                try:
                    n = len(read_landmarks(r.landmarks_file))
                except ValueError as exc:
                    rep.errors.append(str(exc))
        need = 3 if r.model == "affine" else 2
        if n < need:
            rep.errors.append(f"registration mode 'landmarks' with a {r.model} model needs "
                              f"at least {need} landmarks ({n} given)")
    if cfg.spatial.overrides and not Path(cfg.spatial.overrides).is_file():
        rep.errors.append(f"spatial.overrides: file not found: {cfg.spatial.overrides}")


def _first_contigs(path: str, n_lines: int = 50_000) -> set:
    opener = gzip.open if str(path).endswith((".gz", ".bgz")) else open
    out = set()
    with opener(path, "rt", errors="replace") as fh:
        for i, line in enumerate(fh):
            if i >= n_lines:
                break
            if line.strip() and not line.startswith(("#", "track", "browser")):
                out.add(line.split("\t", 1)[0].split(" ", 1)[0].strip())
    return out


def _fragment_contigs(path: Path) -> set:
    """Contigs of a fragment file: from its tabix index, else from its first lines."""
    import subprocess

    if shutil.which("tabix") and any(Path(str(path) + ext).exists() for ext in (".tbi", ".csi")):
        proc = subprocess.run(["tabix", "-l", str(path)], capture_output=True, text=True)
        if proc.returncode == 0 and proc.stdout.strip():
            return set(proc.stdout.split())
    try:
        return _first_contigs(str(path), 200_000)
    except (OSError, EOFError):
        return set()


def check_reference(cfg, ids: set, fragments: Path | None, rep: Report) -> None:
    ref = cfg.reference
    missing = False
    for key in ("fasta", "chromap_index", "tss", "genes", "chrom_sizes", "blacklist", "peaks",
                "motifs"):
        value = getattr(ref, key)
        if value and not Path(value).exists():
            rep.errors.append(f"reference.{key}: not found: {value}")
            missing = True
    if cfg.input.peaks and not Path(cfg.input.peaks).is_file():
        rep.errors.append(f"input.peaks: file not found: {cfg.input.peaks}")
        missing = True
    # files a stage would otherwise silently do without
    if "analysis" in ids and cfg.analysis.signatures \
            and not Path(cfg.analysis.signatures).is_file():
        rep.errors.append(f"analysis.signatures: file not found: {cfg.analysis.signatures}")
    if "metrics" in ids and cfg.qc.registry and not Path(cfg.qc.registry).is_file():
        rep.errors.append(f"qc.registry: file not found: {cfg.qc.registry}")
    if "align" in ids:
        for key in ("fasta", "chromap_index"):
            if not getattr(ref, key):
                rep.errors.append(f"alignment needs reference.{key}; `spatacflow mkref` builds "
                                  f"a reference directory to give as reference.path")
    if "peaks" in ids and cfg.analysis.peak_caller == "none" and not cfg.input.peaks:
        rep.errors.append("analysis.peak_caller is 'none' and no peak set was given "
                          "(input.peaks)")
    if "qc_metrics" in ids and not ref.tss:
        rep.warnings.append("no TSS annotation (reference.tss): TSS enrichment is not computed "
                            "and LOW_TSS is not evaluated")
    if "matrices" in ids and cfg.analysis.gene_activity and not ref.genes:
        rep.warnings.append("no gene annotation (reference.genes): gene activity is skipped")
    if "analysis" in ids and cfg.analysis.motif_activity and not (ref.motifs and ref.fasta):
        rep.warnings.append("motif analysis needs reference.fasta and reference.motifs: "
                            "it is skipped")
    if ids & {"peaks", "matrices", "tracks"} and not ref.chrom_sizes \
            and not (ref.fasta and Path(ref.fasta + ".fai").exists()):
        rep.warnings.append("no chromosome sizes (reference.chrom_sizes): they are taken from "
                            "the largest fragment end on each contig")
    if missing or fragments is None or not fragments.is_file():
        return
    # contig names: an annotation that names chromosomes differently counts nothing.
    # Judged on the main chromosomes only (a fragment file may start with unplaced contigs).
    from .utils.io import is_primary_contig
    seen = {c for c in _fragment_contigs(fragments) if is_primary_contig(c)}
    for key in ("tss", "genes", "chrom_sizes", "peaks"):
        value = getattr(ref, key)
        if not (seen and value):
            continue
        try:
            known = _first_contigs(value, 2_000_000)
        except (OSError, EOFError):
            continue
        if known and not (seen & known):
            rep.errors.append(
                f"reference.{key} names contigs like {sorted(known)[0]!r}, the fragment file "
                f"like {sorted(seen)[0]!r}: not the same genome build or contig naming")


def check_space(cfg, ids: set, rep: Report) -> None:
    probe = Path(cfg.execution.outdir)
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    try:
        free = shutil.disk_usage(probe).free
    except OSError:
        return
    if "barcodes" not in ids:
        return
    need = 3 * sum(Path(p).stat().st_size for p in (cfg.input.r1, cfg.input.r2, cfg.input.r3)
                   if p and Path(p).is_file())
    if need and free < need:
        rep.warnings.append(f"{_size(free)} free at {probe}; about {_size(need)} are needed "
                            f"for the filtered reads, the BAM and the fragment files")


# ── entry point ───────────────────────────────────────────────────────────────

def check(cfg, stages: list) -> Report:
    """Check a configuration against the stages that are going to run."""
    from .pipeline import fragments_path

    ids = {s.id for s in stages}
    rep = Report()
    check_tools(ids, cfg, rep)
    if "barcodes" in ids:
        check_reads(cfg, rep)
    if ids & {"layout", "tissue"}:
        check_array(cfg, ids, rep)
    check_reference(cfg, ids,
                    None if "barcodes" in ids else fragments_path(cfg, cfg.paths()), rep)
    check_space(cfg, ids, rep)
    return rep
