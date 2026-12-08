"""Stage lists: what every command runs.

Each stage function calls one module of the package; the builders at the end
put the stages a command needs in order.  Nothing here runs anything: the
lists are handed to spatacflow.workflow.Workflow, which is the only place a
stage is started, logged, recorded and resumed.

    command     stages
    count       barcodes, align, fragments, saturation
    spatial     layout, tissue, nuclei, tissue_fragments
    qc          layout, tissue_fragments, qc_metrics, qc_flags
    artifact    layout, artifact, lane_repair
    analyze     layout, tissue_fragments, qc_metrics, peaks, qc_flags, matrices,
                analysis, tracks, domain_peaks
    report      metrics, report
    run         all of the above, in the order of STAGE_ORDER

A stage is left out when the configuration has no use for it (no image: no
tissue stage; 10x chemistry: no layout, tissue or artifact stage; an existing
fragment file: no barcode, alignment or fragment stage; lane repair not asked
for: no lane_repair stage).  lane_repair writes an extra fragment file that no
other stage reads, so it comes last before the report: starting a run again
from it repeats nothing else.

Files two stages would both write are avoided on purpose: resume compares the
outputs a stage recorded with what is on disk, so a later stage that rewrote
them would make the earlier one stale on every run.  That is why FRiP against
the final peaks is written to spot_qc.tsv (qc_flags) and not back into
spot_metrics.tsv (qc_metrics).
"""

from __future__ import annotations

import json
import shlex
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

from . import __version__
from .workflow import Stage, StageContext, StageError, fingerprint, status_table

CHROMAP_MIN_READ_LENGTH = 30      # chromap's default --min-read-length
SHORTEST_ALIGNABLE = 18           # below this a read has no room for a seed

STAGE_ORDER = ["barcodes", "align", "fragments", "layout", "tissue", "nuclei", "saturation",
               "tissue_fragments", "qc_metrics", "artifact", "peaks", "qc_flags", "matrices",
               "analysis", "tracks", "domain_peaks", "lane_repair", "metrics", "report"]

COMMANDS = {
    "count": ["barcodes", "align", "fragments", "saturation"],
    "spatial": ["layout", "tissue", "nuclei", "tissue_fragments"],
    "qc": ["layout", "tissue_fragments", "qc_metrics", "qc_flags"],
    "artifact": ["layout", "artifact", "lane_repair"],
    "analyze": ["layout", "tissue_fragments", "qc_metrics", "peaks", "qc_flags", "matrices",
                "analysis", "tracks", "domain_peaks"],
    "report": ["metrics", "report"],
    "run": list(STAGE_ORDER),
}

# Stages that must have completed before a stage may run.  Entries that are not
# part of the list being built are dropped: their files are then plain inputs.
NEEDS = {
    "align": ["barcodes"],
    "fragments": ["align"],
    "tissue": ["layout", "fragments"],
    "nuclei": ["tissue"],
    "saturation": ["fragments", "tissue"],
    "tissue_fragments": ["fragments", "layout", "tissue"],
    "qc_metrics": ["fragments", "layout", "tissue"],
    "artifact": ["layout", "qc_metrics"],
    "peaks": ["qc_metrics"],
    "qc_flags": ["qc_metrics", "artifact", "peaks"],
    "matrices": ["qc_flags", "peaks"],
    "analysis": ["matrices"],
    "tracks": ["analysis", "qc_flags"],
    "domain_peaks": ["analysis"],
    "lane_repair": ["artifact"],
    "report": ["metrics"],
}


@dataclass
class Options:
    """Choices of one invocation that are not part of the configuration."""

    qc_table: Optional[str] = None     # `artifact --qc`: spot table with depth and tissue calls
    cdn: bool = False                  # report: load plotly.js from its CDN
    report_path: Optional[str] = None  # report: write the HTML here


# ── what a configuration gives us ─────────────────────────────────────────────

def from_fastq(cfg) -> bool:
    """True when the run starts from reads (an existing fragment file wins)."""
    return bool(cfg.input.r1 and cfg.input.r2) and not cfg.input.fragments


def fragments_path(cfg, paths) -> Path:
    return Path(cfg.input.fragments) if cfg.input.fragments else paths.fragments


def _existing(*candidates) -> list:
    """The paths that are set; a read given as several files counts every one."""
    out: list = []
    for p in candidates:
        if p:
            out += [Path(q) for q in p] if isinstance(p, (list, tuple)) else [Path(p)]
    return out


def spot_table(cfg, paths):
    """The spot table of a spatial run (None for chemistries without an array)."""
    if not cfg.is_spatial:
        return None
    from .utils.spots import load_spots

    detected = paths.spatial / "tissue_positions.csv"
    return load_spots(
        positions=detected if detected.exists() else cfg.input.positions,
        layout=paths.layout_table if paths.layout_table.exists() else cfg.input.layout,
        whitelist=cfg.whitelist, bc2_len=cfg.barcode.bc2_len,
        spot_um=cfg.geometry.spot_width_um, pitch_um=cfg.geometry.pitch,
        overlap_npy=paths.spatial / "overlap_fraction.npy")


def tissue_calls_expected(cfg, paths) -> bool:
    """Will the spot table say which spots are under tissue?"""
    if not cfg.is_spatial:
        return False
    if cfg.run_image or (paths.spatial / "tissue_positions.csv").exists():
        return True
    if cfg.input.positions and Path(cfg.input.positions).exists():
        from .utils.spots import has_tissue_calls, read_spot_table
        try:
            return bool(has_tissue_calls(read_spot_table(cfg.input.positions)))
        except (ValueError, OSError):
            return False
    return False


_CACHE: dict = {}


def load_fragments(path, log: Optional[Callable] = None):
    """The fragment file in memory; consecutive stages of one process share it.

    The object is shared: stages take subsets or re-coded copies and never
    change it.
    """
    from .utils.io import read_fragments

    key = (str(Path(path).resolve()), json.dumps(fingerprint(Path(path)), sort_keys=True))
    if _CACHE.get("key") != key:
        _CACHE.clear()
        frags = read_fragments(path)
        _CACHE.update(key=key, frags=frags)
        if log:
            log(f"read {len(frags):,} fragments of {frags.n_barcodes:,} barcodes from {path}")
    return _CACHE["frags"]


def chrom_sizes(cfg, frags=None) -> dict:
    from .utils.io import chrom_sizes_from_fragments, read_chrom_sizes

    if cfg.reference.chrom_sizes and Path(cfg.reference.chrom_sizes).exists():
        return read_chrom_sizes(cfg.reference.chrom_sizes)
    if cfg.reference.fasta and Path(cfg.reference.fasta + ".fai").exists():
        return read_chrom_sizes(cfg.reference.fasta + ".fai")
    if frags is None:
        raise StageError("no chromosome sizes: set reference.chrom_sizes (or reference.path)")
    return chrom_sizes_from_fragments(frags)


def blacklist(cfg):
    if cfg.reference.blacklist and Path(cfg.reference.blacklist).exists():
        from .qc.atac_metrics import read_intervals
        return read_intervals(cfg.reference.blacklist)
    return None


def _write_json(path: Path, data) -> None:
    from .qc.filtering import write_json
    write_json(path, data)


def _read_json(path: Path) -> dict:
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return {}


def _layout(cfg):
    from .spatial.barcode_layout import load_layout
    return load_layout(cfg.whitelist, cfg.input.layout, cfg.barcode.bc2_len)


def _bin_label(bin_size: int) -> str:
    return f"{bin_size // 1000}kb" if bin_size % 1000 == 0 else f"{bin_size}bp"


# ── Module 1: reads to fragments ──────────────────────────────────────────────

def _filtered_reads(paths) -> tuple[Path, Path, Path]:
    return (paths.tmp / "filtered_R1.fastq.gz", paths.tmp / "filtered_R2.fastq.gz",
            paths.tmp / "barcodes.fastq.gz")


def _barcode_step(ctx: StageContext, report_dir: Path) -> None:
    cfg, paths, b = ctx.cfg, ctx.paths, ctx.cfg.barcode
    if not cfg.whitelist:
        raise StageError("no barcode whitelist: set input.whitelist")
    from .config import read_files

    r1, r2, bc = _filtered_reads(paths)
    report_dir.mkdir(parents=True, exist_ok=True)
    args = ["--platform", cfg.platform, "--r1", *read_files(cfg.input.r1),
            "--r2", *read_files(cfg.input.r2),
            "--whitelist", cfg.whitelist, "--out-r1", r1, "--out-r2", r2, "--out-barcodes", bc,
            "--bc2-start", b.bc2_start, "--bc2-len", b.bc2_len,
            "--max-mismatch", b.max_mismatch, "--min-posterior", b.min_posterior,
            "--threads", ctx.threads,
            "--out-metrics", report_dir / "barcode_metrics.json",
            "--out-barcode-stats", report_dir / "barcode_stats.tsv",
            "--out-unmatched", report_dir / "unmatched_barcodes.tsv"]
    if cfg.platform == "10x":
        if not cfg.input.r3:
            raise StageError("10x chemistry needs input.r3 (the second genomic read)")
        args += ["--r3", *read_files(cfg.input.r3), "--barcode-orientation", b.orientation]
    else:
        args += ["--bc1-start", b.bc1_start, "--bc1-len", b.bc1_len,
                 "--genomic-start", b.genomic_start, "--me-sequence", b.me_sequence,
                 "--me-window", b.me_search_window, "--me-max-mismatch", b.me_max_mismatch,
                 "--on-missing-me", b.on_missing_me,
                 "--min-genomic-length", b.min_genomic_length]
        if b.me_expected_start is not None:
            args += ["--me-expected-start", b.me_expected_start]
        if b.trim_adapter_3p:
            args.append("--trim-adapter-3p")
    ctx.run_module("spatacflow.preprocessing.barcode", args)


def st_barcodes(ctx: StageContext) -> None:
    _barcode_step(ctx, ctx.paths.outs)
    m = _read_json(ctx.paths.outs / "barcode_metrics.json")
    if m.get("total_reads"):
        ctx.info(f"{m['total_reads']:,} read pairs, "
                 f"{100 * (m.get('valid_barcode_fraction') or 0):.1f}% with a valid barcode")


def _sort_memory(cfg, threads: int) -> Optional[str]:
    if not cfg.execution.memory_gb:
        return None
    per_thread = max(256, int(cfg.execution.memory_gb * 1024 * 0.4 / max(threads, 1)))
    return f"{min(per_thread, 4096)}M"


def st_align(ctx: StageContext) -> None:
    cfg, paths, a = ctx.cfg, ctx.paths, ctx.cfg.alignment
    for name in ("fasta", "chromap_index"):
        if not getattr(cfg.reference, name):
            raise StageError(f"alignment needs reference.{name} (or reference.path from "
                             f"`spatacflow mkref`)")
    r1, r2, bc = _filtered_reads(paths)
    if not all(p.exists() for p in (r1, r2, bc)):
        # Removed after an earlier run; the reports of that run stay as they are.
        ctx.info("barcode-filtered reads are no longer on disk: extracting them again")
        _barcode_step(ctx, paths.tmp / "barcode_rerun")
    args = ["--r1", r1, "--r2", r2, "--barcodes", bc, "--reference", cfg.reference.fasta,
            "--index", cfg.reference.chromap_index, "--whitelist", cfg.whitelist,
            "--out-bam", paths.bam, "--tmpdir", paths.tmp / "align",
            "--log", paths.logs / "chromap.log",
            "--report", paths.outs / "alignment_metrics.json", "--threads", ctx.threads,
            "--min-mapq", a.min_mapq, "--max-insert-size", a.max_insert_size,
            "--bc-error-threshold", a.bc_error_threshold, "--max-retries", a.max_retries,
            "--retry-backoff-sec", a.retry_backoff_sec]
    min_len = a.min_read_length
    if not min_len:
        # chromap skips reads under 30 nt; the genomic tail of a 150-nt read 2 is 23 nt
        from .utils.io import fastq_read_lengths
        lengths = sorted(fastq_read_lengths(r2, 4000))
        short = lengths[len(lengths) // 20] if lengths else CHROMAP_MIN_READ_LENGTH
        if short < CHROMAP_MIN_READ_LENGTH:
            min_len = max(short, SHORTEST_ALIGNABLE)
            ctx.info(f"the genomic part of read 2 is {short} nt: chromap's minimum read "
                     f"length is lowered from {CHROMAP_MIN_READ_LENGTH} to {min_len} "
                     f"(alignment.min_read_length)")
    if min_len:
        args += ["--min-read-length", min_len]
    if not a.trim_adapters:
        args.append("--no-trim-adapters")
    if a.split_alignment:
        args.append("--split-alignment")
    if a.allow_low_map_rate:
        args.append("--allow-low-map-rate")
    mem = _sort_memory(cfg, ctx.threads)
    if mem:
        args += ["--sort-memory", mem]
    (paths.tmp / "align").mkdir(parents=True, exist_ok=True)
    ctx.run_module("spatacflow.preprocessing.alignment", args)


def _bgzip(ctx: StageContext, plain: Path, dest: Path, *, drop_counts: bool = False) -> None:
    """Compress a sorted fragment table to dest (bgzip) and index it."""
    from .utils.io import have_bgzip, tabix_index

    if not have_bgzip():
        raise StageError("bgzip (htslib) is needed to write the fragment file")
    tmp = dest.with_name(dest.name + ".tmp")
    with open(tmp, "wb") as out:
        if drop_counts:
            cut = subprocess.Popen(["cut", "-f", "1-4", str(plain)], stdout=subprocess.PIPE)
            rc = subprocess.run(["bgzip", "-@", str(ctx.threads), "-c"], stdin=cut.stdout,
                                stdout=out).returncode
            cut.stdout.close()
            rc = rc or cut.wait()
        else:
            rc = subprocess.run(["bgzip", "-@", str(ctx.threads), "-c", str(plain)],
                                stdout=out).returncode
    if rc != 0:
        tmp.unlink(missing_ok=True)
        raise StageError(f"bgzip failed on {plain}")
    tmp.replace(dest)
    if not tabix_index(dest):
        raise StageError(f"tabix could not index {dest}")


def st_fragments(ctx: StageContext) -> None:
    cfg, paths, a = ctx.cfg, ctx.paths, ctx.cfg.alignment
    plain = paths.tmp / "fragments.tsv"
    args = ["--bam", paths.bam, "--output", plain,
            "--exclude-chroms", ",".join(cfg.reference.mitochondrial_contigs),
            "--min-mapq", a.min_mapq,
            "--out-metrics", paths.outs / "fragment_metrics.json",
            "--out-barcode-counts", paths.barcode_counts,
            "--out-fragment-stats", paths.outs / "fragment_stats.tsv",
            "--sort-tmpdir", paths.tmp, "--threads", ctx.threads]
    if not a.tn5_shift:
        args.append("--no-tn5-shift")
    if cfg.execution.memory_gb:
        args += ["--sort-memory", f"{max(1, int(cfg.execution.memory_gb * 0.4))}G"]
    ctx.run_module("spatacflow.preprocessing.fragments", args)
    _bgzip(ctx, plain, paths.fragments, drop_counts=not a.retain_duplicate_counts)
    m = _read_json(paths.outs / "fragment_metrics.json")
    if m:
        ctx.info(f"{m.get('output_rows_collapsed', 0):,} unique fragments from "
                 f"{m.get('effective_fragments', 0):,} read pairs "
                 f"(duplicate rate {100 * (m.get('duplicate_rate') or 0):.1f}%)")
    if not cfg.execution.keep_intermediate:
        for p in (plain, *_filtered_reads(paths)):
            p.unlink(missing_ok=True)
        shutil.rmtree(paths.tmp / "align", ignore_errors=True)
        shutil.rmtree(paths.tmp / "barcode_rerun", ignore_errors=True)


def st_saturation(ctx: StageContext) -> None:
    from .preprocessing import saturation

    cfg, paths = ctx.cfg, ctx.paths
    spots = None
    listed = paths.spatial / "tissue_barcodes.txt"
    if listed.exists():
        spots = [ln.strip() for ln in listed.read_text().splitlines() if ln.strip()]
    s = saturation.run(fragments_path(cfg, paths), paths.outs / "saturation.tsv",
                       paths.outs / "saturation.json", spots)
    if s.get("sequencing_saturation") is not None:
        ctx.info(f"sequencing saturation {100 * s['sequencing_saturation']:.1f}%, estimated "
                 f"library size {s.get('estimated_library_size') or 0:,} fragments")
    elif s.get("note"):
        ctx.info(s["note"])


# ── Module 2: the array and the image ─────────────────────────────────────────

def st_layout(ctx: StageContext) -> None:
    from .spatial import geometry as geo

    cfg, paths = ctx.cfg, ctx.paths
    custom_positions = (cfg.input.positions and not cfg.input.layout
                        and not cfg.input.whitelist)
    if custom_positions:
        # Only a spot table was given: the array is what that table describes.
        from .utils.spots import grid_shape, read_spot_table
        table = read_spot_table(cfg.input.positions)
        n_rows, n_cols = grid_shape(table)
        g = geo.geometry_for(n_rows, n_cols, cfg.geometry.spot_width_um, cfg.geometry.pitch_um,
                             cfg.geometry.rows, cfg.geometry.columns)
        k = cfg.barcode.bc2_len
        records = []
        for bc, r, c in zip(table["barcode"], table["array_row"], table["array_col"]):
            x, y = g.center_um(int(r), int(c))
            records.append({"barcode": bc, "barcode_A": bc[k:], "barcode_B": bc[:k],
                            "row": int(r), "col": int(c), "x_um": round(x, 3),
                            "y_um": round(y, 3)})
    else:
        layout = _layout(cfg)
        g = geo.geometry_from_config(cfg, layout)
        records = geo.layout_rows_from_layout(layout, g)
    geo.write_layout(paths.layout_table, records)
    ctx.info(f"{g.n_rows} x {g.n_cols} spots of {g.spot_um:g} um, pitch {g.pitch_um:g} um "
             f"({g.width_um:g} x {g.height_um:g} um)")


def _ensure_barcode_counts(ctx: StageContext) -> bool:
    """outs/barcode_counts.tsv for the orientation check, when fragments exist."""
    cfg, paths = ctx.cfg, ctx.paths
    if paths.barcode_counts.exists():
        return True
    src = fragments_path(cfg, paths)
    if not src.exists():
        return False
    import re

    from .preprocessing.fragment_counts import scan_fragments, write_barcode_counts
    counts: dict = {}
    for bc, (unique, reads) in scan_fragments(src).items():
        entry = counts.setdefault(re.sub(r"-\d+$", "", bc), [0, 0])
        entry[0] += unique
        entry[1] += reads
    write_barcode_counts(paths.barcode_counts, counts)
    return True


def st_tissue(ctx: StageContext) -> None:
    from .spatial import geometry as geo
    from .spatial import registration as reg

    cfg, paths, sp = ctx.cfg, ctx.paths, ctx.cfg.spatial
    paths.spatial.mkdir(parents=True, exist_ok=True)
    g = geo.geometry_from_config(cfg, _layout(cfg))

    # 1. registration: array micrometres <-> image pixels
    r = sp.registration
    landmarks = [lm.model_dump() for lm in r.landmarks]
    if r.landmarks_file:
        landmarks = reg.read_landmarks(r.landmarks_file)
    try:
        record = reg.register(cfg.input.image, g, paths.spatial, mode=r.mode, model=r.model,
                              landmarks=landmarks or None, max_rmse_px=r.max_rmse_px)
    except ValueError as exc:
        raise StageError(str(exc)) from exc
    ctx.info(f"registration: mode {record['mode']}, model {record.get('model')}, "
             f"{(record.get('transform') or {}).get('pixel_size_um') or float('nan'):.3f} um/px, "
             f"QA {record['qa']['status']}")
    for check in record["qa"]["checks"]:
        if check["level"] != "ok":
            ctx.info(f"  {check['level']}: {check['message']}")
    if record["qa"]["status"] == "error":
        raise StageError("image registration failed its checks (see spatial/registration.json "
                         "and spatial/grid_overlay.png)")

    # 2. tissue detection on the registered image
    orientation = sp.orientation
    if record["mode"] == "landmarks" and orientation == "auto":
        orientation = "fixed"          # landmarks already fix the frame of the array
    args = ["--image", record["image_for_detection"], "--out-dir", paths.spatial,
            "--orientation", orientation, "--loose-threshold", sp.loose_threshold,
            "--strict-threshold", sp.strict_threshold, "--whitelist", cfg.whitelist,
            "--final-mode", sp.final_mode]
    layout_args = ["--layout", cfg.input.layout] if cfg.input.layout else []
    if _ensure_barcode_counts(ctx):
        args += ["--outs-dir", paths.outs]
    else:
        ctx.info("no fragments yet: the image orientation is not checked against them")
    ctx.run_module("spatacflow.spatial.tissue_detection",
                   args + layout_args + shlex.split(sp.tissue_flags or ""))

    # 3. manual corrections of single spots
    if sp.overrides:
        oriented = paths.spatial / "image_oriented.png"
        ctx.run_module("spatacflow.spatial.manual_override",
                       ["--tissue-dir", paths.spatial, "--overrides", sp.overrides,
                        "--whitelist", cfg.whitelist, "--final-mode", sp.final_mode,
                        "--image", oriented if oriented.exists()
                        else record["image_for_detection"]] + layout_args)

    mask = paths.spatial / "refined_mask.png"
    if mask.exists():
        shutil.copyfile(mask, paths.spatial / "tissue_mask.png")
    final = reg.finalize(paths.spatial, g)
    if final and final.get("qa"):
        ctx.info(f"registration QA after tissue detection: {final['qa'].get('status')}")
    rc = ctx.run_module("spatacflow.spatial.image_metrics",
                        ["--tissue-dir", paths.spatial, "--run-dir", paths.root,
                         "--outs-dir", paths.outs, "--whitelist", cfg.whitelist] + layout_args,
                        check=False)
    if rc != 0:
        ctx.info("warning: image QC metrics could not be computed (see the stage log)")
    n = sum(1 for ln in (paths.spatial / "tissue_barcodes.txt").read_text().splitlines()
            if ln.strip())
    ctx.info(f"{n:,} of {g.n_rows * g.n_cols:,} spots are under tissue")


def st_nuclei(ctx: StageContext) -> None:
    cfg, paths, sp = ctx.cfg, ctx.paths, ctx.cfg.spatial
    args = ["--spatial-dir", paths.spatial, "--whitelist", cfg.whitelist,
            "--bc2-len", cfg.barcode.bc2_len, "--spot-um", cfg.geometry.spot_width_um or 50.0,
            "--method", sp.nuclei]
    if cfg.geometry.pitch:
        args += ["--pitch-um", cfg.geometry.pitch]
    if cfg.input.layout:
        args += ["--layout", cfg.input.layout]
    if sp.nuclei_channel is not None:
        args += ["--channel", sp.nuclei_channel]
    ctx.run_module("spatacflow.spatial.nuclei_detection", args)


def st_tissue_fragments(ctx: StageContext) -> None:
    from .utils.io import filter_fragment_file
    from .utils.spots import has_tissue_calls

    cfg, paths = ctx.cfg, ctx.paths
    spots = spot_table(cfg, paths)
    if not has_tissue_calls(spots):
        raise StageError("the spot table has no tissue calls (in_tissue)")
    keep = set(spots.loc[spots["in_tissue"] > 0, "barcode"])
    s = filter_fragment_file(fragments_path(cfg, paths), paths.fragments_tissue, keep,
                             threads=ctx.threads)
    share = s["fragments_kept"] / max(s["fragments_total"], 1)
    ctx.info(f"{s['fragments_kept']:,} of {s['fragments_total']:,} fragments "
             f"({100 * share:.1f}%) are in the {len(keep):,} spots under tissue")


# ── Module 3: quality control ─────────────────────────────────────────────────

def _signal_barcodes(cfg, paths) -> Optional[list]:
    """Barcodes a pseudobulk is made of: spots under tissue, or called cells."""
    from .qc import filtering as flt

    metrics = paths.qc / flt.METRICS_FILE
    if metrics.exists():
        t = flt.read_table(metrics)
        if not cfg.is_spatial:
            return t.loc[t["fragments"] >= cfg.qc.min_fragments, "barcode"].astype(str).tolist()
        if "in_tissue" in t.columns and t["in_tissue"].notna().any():
            return t.loc[(t["in_tissue"] > 0) & (t["fragments"] > 0),
                         "barcode"].astype(str).tolist()
        return None
    spots = spot_table(cfg, paths)
    if spots is not None and spots["in_tissue"].notna().any():
        return spots.loc[spots["in_tissue"] > 0, "barcode"].astype(str).tolist()
    return None


def st_qc_metrics(ctx: StageContext) -> None:
    from .features import peaks as pk
    from .qc import filtering as flt

    cfg, paths = ctx.cfg, ctx.paths
    src = fragments_path(cfg, paths)
    frags = load_fragments(src, ctx.info)
    spots = spot_table(cfg, paths)
    given = cfg.input.peaks or cfg.reference.peaks
    if given:
        peaks = pk.read_peaks(given)
        source = "provided" if cfg.input.peaks else "reference"
    else:
        # No peak set yet: a quick call on the pseudobulk gives a first FRiP; it is
        # replaced by FRiP against the final peaks when spots are flagged.
        barcodes = None
        if spots is not None and spots["in_tissue"].notna().any():
            barcodes = spots.loc[spots["in_tissue"] > 0, "barcode"].astype(str).tolist()
        peaks, info = pk.call_peaks(src, paths.qc / "preliminary", caller="builtin",
                                    barcodes=barcodes, frags=frags,
                                    chrom_sizes=chrom_sizes(cfg, frags),
                                    width=cfg.analysis.peak_width, blacklist=blacklist(cfg),
                                    log=ctx.info)
        paths.qc.mkdir(parents=True, exist_ok=True)
        pk.write_peaks(paths.qc / "preliminary_peaks.bed", peaks)
        source = "preliminary"
        ctx.info(f"{len(peaks):,} preliminary peaks (built-in caller) for a first FRiP")
    stats = paths.outs / "fragment_stats.tsv"
    nuclei = paths.spatial / "nuclei_counts.tsv"
    table, lib = flt.compute_metrics(
        src, paths.qc, spots=spots, tss=cfg.reference.tss,
        peaks=pk.peak_intervals(peaks) if len(peaks) else None, peaks_source=source,
        blacklist=cfg.reference.blacklist,
        fragment_stats=stats if stats.exists() and not cfg.input.fragments else None,
        nuclei_counts=nuclei if nuclei.exists() else None, seed=cfg.analysis.seed, frags=frags)
    if not cfg.reference.tss:
        ctx.info("no TSS annotation (reference.tss): TSS enrichment is not computed")
    tss = lib.get("tss_enrichment_score")
    frip = lib.get("frip")
    ctx.info(f"{len(table):,} {'spots' if spots is not None else 'barcodes'}; library TSS "
             f"enrichment {tss if tss is None else round(tss, 2)}, "
             f"FRiP ({source} peaks) {frip if frip is None else round(frip, 3)}")


def st_qc_flags(ctx: StageContext) -> None:
    from .artifacts.run import SPOT_FILE
    from .features import peaks as pk
    from .qc import atac_metrics as am
    from .qc import filtering as flt
    from .utils.io import filter_fragment_file

    cfg, paths = ctx.cfg, ctx.paths
    src = fragments_path(cfg, paths)
    table = flt.read_table(paths.qc / flt.METRICS_FILE)
    extra = {}
    if paths.peaks.exists():
        peaks = pk.read_peaks(paths.peaks)
        frags = load_fragments(src, ctx.info).reorder_barcodes(list(table["barcode"]))
        lib = am.update_frip(table, frags, pk.peak_intervals(peaks), "final")
        extra = {"frip_library": lib, "frip_source": "final", "frip_peaks": int(len(peaks))}
        del frags
    art = paths.artifacts / SPOT_FILE
    qc, summary = flt.apply_flags(paths.qc, flt.Thresholds.from_config(cfg.qc),
                                  artifacts=art if art.exists() else None, metrics=table,
                                  extra=extra)
    kept = set(flt.kept_barcodes(qc))
    counts = ", ".join(f"{k} {v:,}" for k, v in (summary.get("flag_counts") or {}).items() if v)
    ctx.info(f"{len(kept):,} of {len(qc):,} "
             f"{'spots' if cfg.is_spatial else 'barcodes'} kept for analysis ({counts})")
    if summary.get("not_evaluated"):
        ctx.info("not evaluated (metric missing): " + ", ".join(summary["not_evaluated"]))
    s = filter_fragment_file(src, paths.fragments_filtered, kept, threads=ctx.threads)
    ctx.info(f"fragments_filtered.tsv.gz: {s['fragments_kept']:,} fragments")
    if not kept:
        raise StageError("no spot is kept with the current thresholds (qc.*); "
                         "see qc/qc_summary.json")


# ── Module 4: artifacts ───────────────────────────────────────────────────────

def make_artifact_stage(options: Options):
    def st_artifact(ctx: StageContext) -> None:
        from .artifacts.run import run_artifacts
        from .qc import filtering as flt

        cfg, paths, a = ctx.cfg, ctx.paths, ctx.cfg.artifact
        src = fragments_path(cfg, paths)
        metrics = paths.qc / flt.METRICS_FILE
        if options.qc_table:
            spots = flt.read_table(options.qc_table)
            for col in ("array_row", "array_col"):
                if col not in spots.columns:
                    raise StageError(f"{options.qc_table} has no '{col}' column")
            if "in_tissue" not in spots.columns:
                spots["in_tissue"] = float("nan")
        elif metrics.exists():
            spots = flt.read_table(metrics)
        else:
            spots = spot_table(cfg, paths)
        frags = None
        if a.detect_leakage or "fragments" not in spots.columns:
            frags = load_fragments(src, ctx.info)
        try:
            res = run_artifacts(
                src, spots, paths.artifacts, detect_channels=a.detect_channels,
                detect_stripes=a.detect_stripes, detect_leakage=a.detect_leakage,
                correct=a.correction, method=a.method,
                max_spots_per_site=a.leakage_max_spots_per_site, n_basis=a.smooth_knots,
                ridge=a.ridge, min_confidence=a.min_confidence, bc2_len=cfg.barcode.bc2_len,
                frags=frags, log=ctx.info)
        except ValueError as exc:
            raise StageError(str(exc)) from exc
        s = res["summary"]
        ctx.info(f"{s.get('spots_flagged_channel_artifact', 0):,} spots flagged "
                 f"CHANNEL_ARTIFACT; the fragment file is unchanged (size factors are in "
                 f"artifacts/)")
    return st_artifact


def st_lane_repair(ctx: StageContext) -> None:
    """Optional: an extra fragment file with failed and weak channels filled."""
    from .artifacts import lane_repair as lr
    from .utils.spots import has_tissue_calls

    cfg, paths, a = ctx.cfg, ctx.paths, ctx.cfg.artifact
    tissue = None
    spots = spot_table(cfg, paths)
    if spots is not None and has_tissue_calls(spots):
        tissue = set(spots.loc[spots["in_tissue"] > 0, "barcode"])
    try:
        report = lr.run(paths.artifacts, fragments_path(cfg, paths), paths.lane_repair,
                        tissue=tissue, fill=a.lane_repair_fill, max_gap=a.lane_repair_max_gap,
                        seed=a.lane_repair_seed, threads=ctx.threads, log=ctx.info)
    except (ValueError, OSError) as exc:
        raise StageError(str(exc)) from exc
    # The files written depend on what was found, so they are added here: resume
    # then notices when one of them is removed or replaced.
    for name in report.get("outputs") or {}:
        ctx.stage.outputs.append(paths.lane_repair / name)
    ctx.info("the measured fragment files are unchanged; the repaired files are in "
             "lane_repair/ and no other stage reads them")


# ── Module 5: features ────────────────────────────────────────────────────────

def _peak_settings(cfg, sizes: dict) -> dict:
    an = cfg.analysis
    from .reference import EFFECTIVE_SIZES
    genome_size = cfg.reference.genome_size
    if genome_size in (None, "") and cfg.reference.genome:
        genome_size = EFFECTIVE_SIZES.get(str(cfg.reference.genome).lower())
    return dict(caller=an.peak_caller, chrom_sizes=sizes, genome_size=genome_size,
                qvalue=an.peak_qvalue, width=an.peak_width, peak_input=an.peak_input, blacklist=blacklist(cfg))


def _sizes_for(ctx: StageContext, src: Path, frags=None) -> dict:
    """Chromosome sizes; from the fragments themselves when no file gives them."""
    try:
        return chrom_sizes(ctx.cfg, frags)
    except StageError:
        return chrom_sizes(ctx.cfg, load_fragments(src, ctx.info))


def st_peaks(ctx: StageContext) -> None:
    from .features import peaks as pk

    cfg, paths, an = ctx.cfg, ctx.paths, ctx.cfg.analysis
    paths.features.mkdir(parents=True, exist_ok=True)
    if cfg.input.peaks:
        peaks = pk.read_peaks(cfg.input.peaks)
        info = {"caller": "provided", "source": str(cfg.input.peaks), "peaks": int(len(peaks))}
    elif an.peak_caller == "none":
        raise StageError("analysis.peak_caller is 'none' and no peak set was given "
                         "(input.peaks)")
    else:
        src = fragments_path(cfg, paths)
        barcodes = _signal_barcodes(cfg, paths)
        use_builtin = an.peak_caller == "builtin" or not pk.have_macs3()
        frags = load_fragments(src, ctx.info) if use_builtin else None
        peaks, info = pk.call_peaks(src, paths.features, barcodes=barcodes, frags=frags,
                                    log=ctx.info,
                                    **_peak_settings(cfg, _sizes_for(ctx, src, frags)))
        info["pseudobulk_of"] = ("all barcodes" if barcodes is None
                                 else f"{len(barcodes):,} barcodes")
    if not len(peaks):
        raise StageError("no peaks were called")
    pk.write_peaks(paths.peaks, peaks)
    _write_json(paths.features / "peaks_info.json", info)
    ctx.info(f"{len(peaks):,} peaks ({info.get('caller')})")


def st_matrices(ctx: StageContext) -> None:
    from .features import gene_activity as ga
    from .features import matrix as mx
    from .features import peaks as pk
    from .qc import filtering as flt

    cfg, paths, an = ctx.cfg, ctx.paths, ctx.cfg.analysis
    qc = flt.read_table(paths.spot_qc)
    rows = qc if cfg.is_spatial else qc[qc["keep"] > 0].reset_index(drop=True)
    peaks = pk.read_peaks(paths.peaks)
    frags = load_fragments(fragments_path(cfg, paths), ctx.info)
    sizes = chrom_sizes(cfg, frags)
    frags = frags.reorder_barcodes(list(rows["barcode"]))
    genome = cfg.reference.genome or ""
    summary = {"count_mode": an.count_mode, "barcodes": int(len(rows)),
               "peaks": _read_json(paths.features / "peaks_info.json") or {"peaks": len(peaks)}}

    A = mx.peak_matrix(frags, peaks, rows, mode=an.count_mode, uns={"genome": genome})
    adjusted = "size_factor" in rows.columns and rows["size_factor"].notna().any()
    if adjusted:
        mx.add_adjusted_layer(A, rows["size_factor"].to_numpy())
    mx.write_h5ad(paths.features / "peak_matrix.h5ad", A)
    mx.write_10x_h5(paths.features / "peak_matrix.h5", A.X, list(A.obs_names), A.var,
                    genome=genome)
    summary["peak_matrix"] = {"shape": list(A.shape), "counts": int(A.X.sum()),
                              "adjusted_layer": bool(adjusted)}
    ctx.info(f"peak matrix {A.shape[0]:,} x {A.shape[1]:,}, {int(A.X.sum()):,} counts"
             + (" (+ layer 'adjusted')" if adjusted else ""))
    del A

    name = f"bin_matrix_{_bin_label(an.bin_size)}.h5ad"
    B = mx.bin_matrix(frags, sizes, rows, bin_size=an.bin_size, mode=an.count_mode,
                      uns={"genome": genome})
    mx.write_h5ad(paths.features / name, B)
    summary["bin_matrix"] = {"file": name, "shape": list(B.shape), "bin_size": an.bin_size}
    ctx.info(f"bin matrix ({_bin_label(an.bin_size)}) {B.shape[0]:,} x {B.shape[1]:,}")
    del B

    if an.gene_activity and cfg.reference.genes:
        genes = ga.read_genes(cfg.reference.genes)
        G = ga.gene_activity(frags, genes, rows, upstream=an.gene_upstream, chrom_sizes=sizes)
        mx.write_h5ad(paths.features / "gene_activity.h5ad", G)
        summary["gene_activity"] = {"shape": list(G.shape), "upstream": an.gene_upstream}
        ctx.info(f"gene activity {G.shape[0]:,} x {G.shape[1]:,}")
    else:
        (paths.features / "gene_activity.h5ad").unlink(missing_ok=True)
        if an.gene_activity:
            ctx.info("no gene annotation (reference.genes): gene activity is not computed")
    _write_json(paths.features / "features_summary.json", summary)


def _domains(paths, refined: bool) -> dict:
    """{barcode: domain} of the analysed spots."""
    import pandas as pd

    table = pd.read_csv(paths.analysis / "spots.tsv", sep="\t", dtype={"barcode": str})
    col = "domain_refined" if refined and "domain_refined" in table.columns else "domain"
    if col not in table.columns:
        col = "cluster"
    t = table[table[col].notna()]
    if "analysed" in t.columns:
        t = t[t["analysed"] > 0]
    return {bc: int(v) for bc, v in zip(t["barcode"], t[col])}


def st_tracks(ctx: StageContext) -> None:
    import pandas as pd

    from .features import tracks as tr
    from .qc import filtering as flt

    cfg, paths, an = ctx.cfg, ctx.paths, ctx.cfg.analysis
    kept = flt.kept_barcodes(flt.read_table(paths.spot_qc))
    frags = load_fragments(fragments_path(cfg, paths), ctx.info)
    sizes = chrom_sizes(cfg, frags)
    frags = frags.reorder_barcodes(kept)
    groups = None
    if (paths.analysis / "spots.tsv").exists():
        groups = _domains(paths, an.spatial_refine)
    out = paths.features / "tracks"
    records = tr.write_tracks(out, frags, sizes, groups=groups, bin_size=an.track_bin,
                              log=ctx.info)
    index = pd.DataFrame(records)
    if "path" in index.columns:
        index["path"] = [Path(p).name for p in index["path"]]
    index.to_csv(out / "tracks.tsv", sep="\t", index=False)
    ctx.info(f"{len(records)} coverage track(s) in features/tracks/")


def st_domain_peaks(ctx: StageContext) -> None:
    from .features import peaks as pk

    cfg, paths = ctx.cfg, ctx.paths
    src = fragments_path(cfg, paths)
    domains = _domains(paths, cfg.analysis.spatial_refine)
    use_builtin = cfg.analysis.peak_caller == "builtin" or not pk.have_macs3()
    frags = load_fragments(src, ctx.info) if use_builtin else None
    settings = _peak_settings(cfg, _sizes_for(ctx, src, frags))
    if settings["caller"] == "none":
        settings["caller"] = "macs3"
    merged, info = pk.call_domain_peaks(src, paths.features / "domain_peaks", domains,
                                        frags=frags, log=ctx.info, **settings)
    pk.write_peaks(paths.features / "domain_peaks.bed", merged)
    _write_json(paths.features / "domain_peaks.json", info)
    ctx.info(f"{len(merged):,} peaks from per-domain calls")


# ── Module 6: analysis ────────────────────────────────────────────────────────

ANALYSIS_KEYS = ("n_components", "n_neighbors", "resolution", "clustering", "scale_components",
                 "min_spots_per_peak", "n_top_features", "spatial_weight", "spatial_refine",
                 "motif_activity", "max_motif_peaks", "spatial_permutations", "spatial_radius",
                 "artifact_aware", "seed")


def st_analysis(ctx: StageContext) -> None:
    from .analysis.run import run_analysis

    cfg, paths, an = ctx.cfg, ctx.paths, ctx.cfg.analysis
    genes = paths.features / "gene_activity.h5ad"
    try:
        s = run_analysis(paths.features / "peak_matrix.h5ad", paths.analysis,
                         genes_h5ad=genes if genes.exists() else None,
                         params={k: getattr(an, k) for k in ANALYSIS_KEYS},
                         fasta=cfg.reference.fasta, motif_file=cfg.reference.motifs,
                         signatures=an.signatures, log=ctx.info)
    except ValueError as exc:
        raise StageError(str(exc)) from exc
    cl = s.get("clustering") or {}
    ctx.info(f"{s.get('spots_analysed', 0):,} spots analysed ({s.get('spot_selection')}); "
             f"{cl.get('n_clusters')} clusters, {cl.get('n_domains')} domains")


# ── metrics and report ────────────────────────────────────────────────────────

def write_run_info(cfg, paths, stages: Optional[list] = None) -> dict:
    g = cfg.geometry
    geometry = None
    if cfg.is_spatial:
        rows = cols = None
        if paths.layout_table.exists():
            from .utils.spots import grid_shape, read_spot_table
            try:
                rows, cols = grid_shape(read_spot_table(paths.layout_table))
            except (ValueError, OSError):
                pass
        geometry = {"rows": rows or g.rows, "columns": cols or g.columns,
                    "spot_width_um": g.spot_width_um, "pitch_um": g.pitch}
    info = {
        "sample_id": cfg.sample_id, "chemistry": cfg.chemistry, "version": __version__,
        "reference": cfg.reference.genome or (Path(cfg.reference.path).name
                                              if cfg.reference.path else None),
        "geometry": geometry,
        "inputs": {k: v for k, v in cfg.input.model_dump().items() if v},
        "stages": [{k: row[k] for k in ("stage", "status", "duration_sec", "title")}
                   for row in status_table(paths.root, stages)],
    }
    _write_json(paths.outs / "run_info.json", info)
    return info


def st_metrics(ctx: StageContext) -> None:
    from .qc import metric_eval

    cfg, paths = ctx.cfg, ctx.paths
    write_run_info(cfg, paths)
    metric_eval.run(paths.outs, cfg.qc.registry, log=ctx.info)


def make_report_stage(options: Options):
    def st_report(ctx: StageContext) -> None:
        from .reporting import web_summary

        cfg, paths = ctx.cfg, ctx.paths
        write_run_info(cfg, paths)
        try:
            from .reporting import plotting
            made = plotting.write_all(paths.outs, log=ctx.info)
            ctx.info(f"{len(made)} static figure(s) in outs/plots/")
        except Exception as exc:                      # noqa: BLE001 - figures never stop a report
            ctx.info(f"static figures skipped: {exc}")
        web_summary.build(paths.outs, options.report_path or paths.web_summary,
                          sample_id=cfg.sample_id, registry=cfg.qc.registry, cdn=options.cdn,
                          log=ctx.info)
    return st_report


# ── stage definitions ─────────────────────────────────────────────────────────

def _dump(section) -> dict:
    return section.model_dump(mode="json")


def _barcode_params(cfg) -> dict:
    """The barcode settings the `barcodes` stage depends on.

    The orientation of the barcode read is a setting of the 10x chemistry; it is
    left out for the others, so their stage records are what they were before
    the setting existed and no finished run is redone.
    """
    out = _dump(cfg.barcode)
    if cfg.platform != "10x":
        out.pop("orientation", None)
    return out


def define(cfg, options: Optional[Options] = None) -> dict:
    """Every stage this configuration can run, by id (not yet ordered)."""
    options = options or Options()
    paths = cfg.paths()
    ref, an = cfg.reference, cfg.analysis
    src = fragments_path(cfg, paths)
    reads = from_fastq(cfg)
    spatial = cfg.is_spatial
    positions = paths.spatial / "tissue_positions.csv"
    spot_inputs = _existing(cfg.input.positions, cfg.input.layout, cfg.whitelist) if spatial \
        else []
    spot_files = [positions, paths.layout_table] + spot_inputs if spatial else []
    out: dict = {}

    def add(stage: Stage) -> None:
        out[stage.id] = stage

    if reads:
        add(Stage("barcodes", "barcode extraction and correction", st_barcodes,
                  inputs=_existing(cfg.input.r1, cfg.input.r2, cfg.input.r3, cfg.whitelist),
                  outputs=[paths.outs / "barcode_metrics.json", paths.outs / "barcode_stats.tsv"],
                  params={"barcode": _barcode_params(cfg), "chemistry": cfg.chemistry},
                  group="count"))
        add(Stage("align", "alignment (chromap)", st_align,
                  inputs=_existing(ref.fasta, ref.chromap_index, cfg.whitelist),
                  outputs=[paths.bam, paths.outs / "alignment_metrics.json"],
                  params={"alignment": _dump(cfg.alignment)}, group="count"))
        add(Stage("fragments", "fragments: filtering, Tn5 shift, duplicate collapsing",
                  st_fragments, inputs=[paths.bam],
                  outputs=[paths.fragments, Path(str(paths.fragments) + ".tbi"),
                           paths.outs / "fragment_metrics.json",
                           paths.outs / "fragment_stats.tsv", paths.barcode_counts],
                  params={"min_mapq": cfg.alignment.min_mapq,
                          "tn5_shift": cfg.alignment.tn5_shift,
                          "counts": cfg.alignment.retain_duplicate_counts,
                          "mito": list(ref.mitochondrial_contigs)}, group="count"))

    add(Stage("saturation", "sequencing saturation", st_saturation, inputs=[src],
              optional_inputs=[paths.spatial / "tissue_barcodes.txt"],
              outputs=[paths.outs / "saturation.tsv", paths.outs / "saturation.json"],
              optional=True, group="count"))

    if spatial:
        add(Stage("layout", "array geometry and barcode layout", st_layout, inputs=spot_inputs,
                  outputs=[paths.layout_table],
                  params={"geometry": _dump(cfg.geometry), "bc2_len": cfg.barcode.bc2_len},
                  group="spatial"))
    if cfg.run_image:
        add(Stage("tissue", "image registration and tissue detection", st_tissue,
                  inputs=_existing(cfg.input.image, cfg.whitelist, cfg.input.layout,
                                   cfg.spatial.overrides, cfg.spatial.registration.landmarks_file),
                  optional_inputs=[paths.barcode_counts] if reads else [src],
                  outputs=[paths.spatial / n for n in (
                      "tissue_positions.csv", "tissue_barcodes.txt", "tissue_mask.png",
                      "tissue_hires_image.png", "tissue_lowres_image.png",
                      "scalefactors_json.json", "registration.json")],
                  params={"spatial": {k: v for k, v in _dump(cfg.spatial).items()
                                      if k not in ("nuclei", "nuclei_channel")},
                          "geometry": _dump(cfg.geometry)}, group="spatial"))
        if cfg.spatial.nuclei != "none":
            add(Stage("nuclei", "nuclei per spot", st_nuclei,
                      inputs=[paths.spatial / "registration.json"],
                      outputs=[paths.spatial / "nuclei_counts.tsv"],
                      params={"method": cfg.spatial.nuclei,
                              "channel": cfg.spatial.nuclei_channel},
                      optional=True, group="spatial"))
    if tissue_calls_expected(cfg, paths):
        add(Stage("tissue_fragments", "fragments of spots under tissue", st_tissue_fragments,
                  inputs=[src], optional_inputs=spot_files,
                  outputs=[paths.fragments_tissue], group="spatial"))

    add(Stage("qc_metrics", "per-spot QC metrics", st_qc_metrics, inputs=[src],
              optional_inputs=spot_files + _existing(
                  ref.tss, ref.blacklist, cfg.input.peaks, ref.peaks,
                  paths.outs / "fragment_stats.tsv", paths.spatial / "nuclei_counts.tsv"),
              outputs=[paths.qc / "spot_metrics.tsv", paths.qc / "qc_metrics.json"],
              params={"seed": an.seed, "peak_width": an.peak_width,
                      "geometry": _dump(cfg.geometry)}, group="qc"))

    art = cfg.artifact
    if spatial and (art.detect_channels or art.detect_stripes or art.detect_leakage):
        add(Stage("artifact", "channel, stripe and leakage artifacts",
                  make_artifact_stage(options), inputs=[src],
                  optional_inputs=_existing(options.qc_table) or [paths.qc / "spot_metrics.tsv"]
                  + spot_files,
                  outputs=[paths.artifacts / "spot_artifacts.tsv",
                           paths.artifacts / "artifact_summary.json"],
                  # lane repair has its own stage: its settings must not make this one stale
                  params={"artifact": {k: v for k, v in _dump(art).items()
                                       if not k.startswith("lane_repair")},
                          "bc2_len": cfg.barcode.bc2_len},
                  group="artifact"))

    peak_params = {k: getattr(an, k) for k in ("peak_caller", "peak_input", "peak_qvalue",
                                               "peak_width")}
    peak_params["genome_size"] = ref.genome_size
    add(Stage("peaks", "peak calling on the pseudobulk", st_peaks,
              inputs=_existing(cfg.input.peaks) or [src],
              optional_inputs=[paths.qc / "spot_metrics.tsv"] + _existing(
                  ref.blacklist, ref.chrom_sizes),
              outputs=[paths.peaks], params=peak_params, group="features"))

    add(Stage("qc_flags", "QC flags and the filtered fragment file", st_qc_flags,
              inputs=[src, paths.qc / "spot_metrics.tsv"],
              optional_inputs=[paths.peaks, paths.artifacts / "spot_artifacts.tsv"],
              outputs=[paths.spot_qc, paths.qc / "qc_summary.json", paths.fragments_filtered],
              params={"qc": {k: v for k, v in _dump(cfg.qc).items() if k != "registry"}},
              group="qc"))

    matrix_outputs = [paths.features / "peak_matrix.h5ad", paths.features / "peak_matrix.h5",
                      paths.features / f"bin_matrix_{_bin_label(an.bin_size)}.h5ad",
                      paths.features / "features_summary.json"]
    if an.gene_activity and ref.genes:
        matrix_outputs.append(paths.features / "gene_activity.h5ad")
    add(Stage("matrices", "peak, bin and gene-activity matrices", st_matrices,
              inputs=[src, paths.peaks, paths.spot_qc],
              optional_inputs=_existing(ref.genes, ref.chrom_sizes),
              outputs=matrix_outputs,
              params={k: getattr(an, k) for k in ("count_mode", "bin_size", "gene_activity",
                                                  "gene_upstream")}, group="features"))

    add(Stage("analysis", "reduction, domains, markers, spatial peaks, motifs", st_analysis,
              inputs=[paths.features / "peak_matrix.h5ad"],
              optional_inputs=[paths.features / "gene_activity.h5ad"] + _existing(
                  ref.fasta, ref.motifs, an.signatures),
              outputs=[paths.analysis / n for n in ("analysis.h5ad", "spots.tsv",
                                                    "analysis_summary.json")],
              params={k: getattr(an, k) for k in ANALYSIS_KEYS}, group="analysis"))

    if an.tracks:
        add(Stage("tracks", "coverage tracks", st_tracks, inputs=[src, paths.spot_qc],
                  optional_inputs=[paths.analysis / "spots.tsv"] + _existing(ref.chrom_sizes),
                  outputs=[paths.features / "tracks" / "tracks.tsv"],
                  params={"track_bin": an.track_bin, "refined": an.spatial_refine},
                  optional=True, group="features"))
    if an.domain_peaks:
        add(Stage("domain_peaks", "peaks called per domain", st_domain_peaks,
                  inputs=[src, paths.analysis / "spots.tsv"],
                  outputs=[paths.features / "domain_peaks.bed"],
                  params=peak_params | {"refined": an.spatial_refine},
                  optional=True, group="features"))

    if spatial and art.lane_repair and art.detect_channels:
        from .artifacts.lane_repair import MODULE_VERSION as lane_rule
        add(Stage("lane_repair", "lane repair (extra fragment file)",
                  st_lane_repair, inputs=[src],
                  # the channel tables are optional here: without them the stage
                  # reports that there was nothing to repair from
                  optional_inputs=[paths.artifacts / "channel_qc.tsv",
                                   paths.artifacts / "channel_efficiency.tsv"] + spot_files,
                  outputs=[paths.lane_repair / "lane_repair.json"],
                  params={"fill": sorted(art.lane_repair_fill),
                          "max_gap": art.lane_repair_max_gap, "seed": art.lane_repair_seed,
                          "rule": lane_rule},
                  optional=True, group="artifact"))

    add(Stage("metrics", "run metrics and alerts", st_metrics,
              outputs=[paths.outs / "summary_metrics.json", paths.outs / "alarms.json"],
              always=True, group="report"))
    add(Stage("report", "interactive report", make_report_stage(options),
              outputs=[Path(options.report_path) if options.report_path else paths.web_summary],
              always=True, optional=True, group="report"))
    return out


def build(cfg, command: str = "run", options: Optional[Options] = None) -> list[Stage]:
    """The ordered stages of a command for this configuration."""
    if command not in COMMANDS:
        raise ValueError(f"unknown command {command!r}; one of {', '.join(COMMANDS)}")
    defined = define(cfg, options)
    wanted = set(COMMANDS[command])
    stages = [defined[sid] for sid in STAGE_ORDER if sid in wanted and sid in defined]
    present = {s.id for s in stages}
    for stage in stages:
        stage.needs = [d for d in NEEDS.get(stage.id, []) if d in present
                       and not defined[d].optional]
    return stages


def check_command(cfg, command: str, stages: list[Stage]) -> None:
    """Plain errors for requests that cannot work, before anything runs."""
    paths = cfg.paths()
    ids = {s.id for s in stages}
    if command == "count" and "barcodes" not in ids:
        raise StageError("`count` starts from reads: give input.r1 and input.r2 "
                         "(and leave input.fragments unset)")
    if command == "spatial":
        if not cfg.is_spatial:
            raise StageError(f"chemistry {cfg.chemistry} has no array: there is no spatial "
                             f"module to run")
        if "tissue" not in ids and not tissue_calls_expected(cfg, paths):
            raise StageError("`spatial` needs a tissue image (input.image)")
    if command == "artifact" and "artifact" not in ids:
        raise StageError("the artifact module needs a spatial chemistry with at least one of "
                         "artifact.detect_channels / detect_stripes / detect_leakage on")
    if cfg.artifact.lane_repair and command in ("run", "artifact") and "lane_repair" not in ids:
        raise StageError("artifact.lane_repair needs a spatial chemistry and "
                         "artifact.detect_channels: it repairs the lanes the channel test "
                         "calls failed, low or partial")
    if command in ("run", "qc", "artifact", "analyze") and "barcodes" not in ids:
        src = fragments_path(cfg, paths)
        if not src.exists():
            hint = ("input.fragments does not exist" if cfg.input.fragments else
                    "give reads (input.r1, input.r2), a fragment file (input.fragments), or run "
                    "`spatacflow count` into this output directory first")
            raise StageError(f"no fragment file at {src}: {hint}")
