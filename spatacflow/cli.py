"""spatacflow: spatial ATAC-seq from reads to domains.

Every command that works on one sample builds a list of stages
(spatacflow.pipeline) and runs it with the workflow engine
(spatacflow.workflow), so a module started on its own behaves exactly as it
does inside `spatacflow run`: same logs, same records, same resume.

Settings come from, in rising priority: the chemistry preset, the
configuration file (--config), and options on the command line.  Without
--config a command reuses the configuration the output directory was last run
with (<outdir>/config.resolved.yaml), which is what makes
`spatacflow qc --outdir results --set qc.min_fragments=500` a re-flagging of an
existing run.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Annotated, Optional

import typer
import yaml

from . import __version__

app = typer.Typer(add_completion=False, no_args_is_help=True, pretty_exceptions_enable=False,
                  context_settings={"help_option_names": ["-h", "--help"]},
                  help="spATACflow: a modular, end-to-end spatial ATAC-seq workflow.")

RESOLVED = "config.resolved.yaml"

# ── options shared by the single-sample commands ──────────────────────────────

P_CFG, P_IN, P_RUN = "Configuration", "Inputs", "Execution"

ConfigOpt = Annotated[Optional[Path], typer.Option(
    "--config", "-c", help="Run configuration (YAML); see configs/.", rich_help_panel=P_CFG)]
SetOpt = Annotated[Optional[list[str]], typer.Option(
    "--set", "-s", help="Any setting as section.key=value, e.g. --set qc.min_fragments=500. "
    "Repeatable.", rich_help_panel=P_CFG)]
SampleOpt = Annotated[Optional[str], typer.Option(
    "--sample-id", help="Sample name shown in the report.", rich_help_panel=P_CFG)]
ChemistryOpt = Annotated[Optional[str], typer.Option(
    "--chemistry", help="dbit_atac or 10x_atac.", rich_help_panel=P_CFG)]
ReferenceOpt = Annotated[Optional[str], typer.Option(
    "--reference", "-r", help="Reference directory made by `spatacflow mkref`, or the name of "
    "one inside $SPATACFLOW_REFERENCES.", rich_help_panel=P_CFG)]
R1Opt = Annotated[Optional[list[Path]], typer.Option(
    "--r1", help="Read 1 FASTQ (genomic). Repeat the option for several lanes.",
    rich_help_panel=P_IN)]
R2Opt = Annotated[Optional[list[Path]], typer.Option(
    "--r2", help="Read 2 FASTQ (DBiT: barcodes + genomic tail; 10x: barcodes). "
    "Repeat for several lanes, in the same order.", rich_help_panel=P_IN)]
R3Opt = Annotated[Optional[list[Path]], typer.Option(
    "--r3", help="Read 3 FASTQ (10x: genomic). Repeat for several lanes, in the same order.",
    rich_help_panel=P_IN)]
ImageOpt = Annotated[Optional[Path], typer.Option("--image", help="Tissue image.",
                                                  rich_help_panel=P_IN)]
WhitelistOpt = Annotated[Optional[Path], typer.Option(
    "--whitelist", help="Barcode whitelist (default: the chemistry's).", rich_help_panel=P_IN)]
LayoutOpt = Annotated[Optional[Path], typer.Option(
    "--layout", help="Layout file: barcode,barcode_A,barcode_B,row,col,x_um,y_um.",
    rich_help_panel=P_IN)]
FragmentsOpt = Annotated[Optional[Path], typer.Option(
    "--fragments", help="Start from an existing fragment file.", rich_help_panel=P_IN)]
PositionsOpt = Annotated[Optional[Path], typer.Option(
    "--positions", help="Spot table with tissue calls (tissue_positions.csv).",
    rich_help_panel=P_IN)]
PeaksOpt = Annotated[Optional[Path], typer.Option(
    "--peaks", help="Use this peak set (BED) and do not call peaks.", rich_help_panel=P_IN)]
OutdirOpt = Annotated[Optional[Path], typer.Option(
    "--outdir", "-o", help="Run directory (results are in <outdir>/outs).",
    rich_help_panel=P_RUN)]
ThreadsOpt = Annotated[Optional[int], typer.Option("--threads", "-t", rich_help_panel=P_RUN)]
ResumeOpt = Annotated[Optional[bool], typer.Option(
    "--resume/--no-resume", help="Reuse finished stages whose inputs and settings are "
    "unchanged (default: on).", rich_help_panel=P_RUN)]
ForceOpt = Annotated[Optional[list[str]], typer.Option(
    "--force", help="Run this stage again even when it is up to date. Repeatable.",
    rich_help_panel=P_RUN)]
FromOpt = Annotated[Optional[str], typer.Option(
    "--from", help="Run again from this stage on.", rich_help_panel=P_RUN)]
UntilOpt = Annotated[Optional[str], typer.Option(
    "--until", help="Stop after this stage.", rich_help_panel=P_RUN)]
DryOpt = Annotated[bool, typer.Option(
    "--dry-run", help="Check the inputs and list the stages; run nothing.",
    rich_help_panel=P_RUN)]
NoCheckOpt = Annotated[bool, typer.Option(
    "--skip-preflight", help="Do not check inputs and tools first.", rich_help_panel=P_RUN)]


def _say(message: str = "") -> None:
    typer.echo(message)


def _fail(message: str, code: int = 2) -> None:
    typer.echo(f"error: {message}", err=True)
    raise typer.Exit(code)


def _set(target: dict, dotted: str, value) -> None:
    keys = dotted.split(".")
    for key in keys[:-1]:
        target = target.setdefault(key, {})
        if not isinstance(target, dict):
            raise ValueError(f"{dotted}: '{key}' is not a section")
    target[keys[-1]] = value


def _reference(value: Optional[str]) -> dict:
    if not value:
        return {}
    if (Path(value) / "reference.json").exists():
        return {"path": str(Path(value))}
    return {"genome": value}


def make_config(config: Optional[Path] = None, sets: Optional[list[str]] = None, *,
                outdir: Optional[Path] = None, reference: Optional[str] = None,
                sections: Optional[dict] = None, **inputs):
    """The validated configuration of an invocation, and where its base came from."""
    from .config import build_config, load_config, prune

    def text(value):
        if isinstance(value, (list, tuple)):          # a read given once per lane
            return [str(v) for v in value] or None
        return str(value) if value is not None else None

    over: dict = {"input": {k: text(v) for k, v in inputs.items()
                            if k not in ("sample_id", "chemistry", "threads")},
                  "sample_id": inputs.get("sample_id"), "chemistry": inputs.get("chemistry"),
                  "reference": _reference(reference),
                  "execution": {"outdir": str(outdir) if outdir else None,
                                "threads": inputs.get("threads")}}
    for section, values in (sections or {}).items():
        over.setdefault(section, {}).update(values)
    over = prune(over)
    for item in sets or []:
        if "=" not in item:
            _fail(f"--set {item}: write section.key=value")
        key, text = item.split("=", 1)
        try:
            _set(over, key.strip(), yaml.safe_load(text))
        except ValueError as exc:
            _fail(f"--set {exc}")

    source = None
    if config is None and outdir is not None and (Path(outdir) / RESOLVED).exists():
        config = Path(outdir) / RESOLVED
        source = f"{config} (the configuration this directory was last run with)"
    try:
        cfg = load_config(config, over) if config else build_config({}, over)
    except Exception as exc:                          # noqa: BLE001 - shown as a message
        errors = getattr(exc, "errors", None)
        if callable(errors):                          # pydantic: one line per setting
            exc = "; ".join(f"{'.'.join(str(p) for p in e['loc'])}: {e['msg']}"
                            for e in errors())
        _fail(f"configuration: {exc}")
    if reference and not cfg.reference.path:
        _say(f"note: no reference directory named '{reference}' was found (as a path or in "
             f"$SPATACFLOW_REFERENCES): it is used as the genome name only")
    return cfg, source or (str(config) if config else "defaults and command-line options")


def execute(command: str, cfg, source: str, *, options=None, resume: Optional[bool] = None,
            force=(), start_from: Optional[str] = None, until: Optional[str] = None,
            dry_run: bool = False, skip_preflight: bool = False) -> None:
    """Build the stages of a command, check them, and hand them to the engine."""
    from . import pipeline, preflight
    from .workflow import StageError, Workflow

    stages = pipeline.build(cfg, command, options)
    try:
        pipeline.check_command(cfg, command, stages)
    except StageError as exc:
        _fail(str(exc))
    paths = cfg.paths()
    _say(f"spATACflow {__version__}  {command}  sample {cfg.sample_id}  ->  {paths.root}")
    _say(f"configuration: {source}")
    if not skip_preflight:
        report = preflight.check(cfg, stages)
        if report.lines():
            _say("preflight:")
            for line in report.lines():
                _say(line)
        if not report.ok:
            _fail(f"{len(report.errors)} problem(s) found before the run; nothing was started")
    if dry_run:
        wf = Workflow(cfg, quiet=True) if paths.state.exists() else None
        forcing = False
        again: set = set()
        _say("stages:")
        for s in stages:
            forcing = forcing or s.id == start_from
            state = "run"
            redo = [d for d in s.needs if d in again]
            if redo:
                state = f"run ({redo[0]} runs again)"
            elif wf is not None and not s.always and not forcing and s.id not in (force or ()):
                current, why = wf.is_current(s)
                state = "up to date" if current else f"run ({why})"
            if state != "up to date":
                again.add(s.id)
            _say(f"  {s.id:<17}{s.title:<52}{state}")
            if until and s.id == until:
                break
        raise typer.Exit(0)

    wf = Workflow(cfg)
    (paths.root / RESOLVED).write_text(cfg.to_yaml())
    try:
        rc = wf.run(stages, resume=resume, force=force or (), start_from=start_from, until=until)
    except StageError as exc:
        _fail(str(exc))
    finally:
        wf.log.close()
    if rc == 0:
        if paths.web_summary.exists() and command in ("run", "report"):
            _say(f"report: {paths.web_summary}")
        _say(f"outputs: {paths.outs}")
    raise typer.Exit(rc)


# ── single-sample commands ────────────────────────────────────────────────────

@app.command()
def run(config: ConfigOpt = None, sets: SetOpt = None, sample_id: SampleOpt = None,
        chemistry: ChemistryOpt = None, reference: ReferenceOpt = None, r1: R1Opt = None,
        r2: R2Opt = None, r3: R3Opt = None, image: ImageOpt = None,
        whitelist: WhitelistOpt = None, layout: LayoutOpt = None,
        fragments: FragmentsOpt = None, positions: PositionsOpt = None, peaks: PeaksOpt = None,
        outdir: OutdirOpt = None, threads: ThreadsOpt = None, resume: ResumeOpt = None,
        force: ForceOpt = None, start_from: FromOpt = None, until: UntilOpt = None,
        dry_run: DryOpt = False, skip_preflight: NoCheckOpt = False):
    """Run everything the configuration asks for, from reads (or fragments) to the report."""
    cfg, source = make_config(config, sets, outdir=outdir, reference=reference,
                              sample_id=sample_id, chemistry=chemistry, threads=threads, r1=r1,
                              r2=r2, r3=r3, image=image, whitelist=whitelist, layout=layout,
                              fragments=fragments, positions=positions, peaks=peaks)
    execute("run", cfg, source, resume=resume, force=force, start_from=start_from, until=until,
            dry_run=dry_run, skip_preflight=skip_preflight)


@app.command()
def count(config: ConfigOpt = None, sets: SetOpt = None, sample_id: SampleOpt = None,
          chemistry: ChemistryOpt = None, reference: ReferenceOpt = None, r1: R1Opt = None,
          r2: R2Opt = None, r3: R3Opt = None, whitelist: WhitelistOpt = None,
          outdir: OutdirOpt = None, threads: ThreadsOpt = None, resume: ResumeOpt = None,
          force: ForceOpt = None, start_from: FromOpt = None, until: UntilOpt = None,
          dry_run: DryOpt = False, skip_preflight: NoCheckOpt = False):
    """Module 1. Reads to fragments: barcodes, alignment, duplicate collapsing, saturation."""
    cfg, source = make_config(config, sets, outdir=outdir, reference=reference,
                              sample_id=sample_id, chemistry=chemistry, threads=threads, r1=r1,
                              r2=r2, r3=r3, whitelist=whitelist)
    execute("count", cfg, source, resume=resume, force=force, start_from=start_from,
            until=until, dry_run=dry_run, skip_preflight=skip_preflight)


@app.command()
def spatial(config: ConfigOpt = None, sets: SetOpt = None, sample_id: SampleOpt = None,
            image: ImageOpt = None, whitelist: WhitelistOpt = None, layout: LayoutOpt = None,
            fragments: FragmentsOpt = None,
            orientation: Annotated[Optional[str], typer.Option(
                help="auto, fixed, or one operation (flip_tb, rot90cw, ...).")] = None,
            registration: Annotated[Optional[str], typer.Option(
                help="cropped, landmarks or auto.")] = None,
            landmarks: Annotated[Optional[Path], typer.Option(
                help="Landmark CSV: row,col,x_px,y_px[,anchor].")] = None,
            overrides: Annotated[Optional[Path], typer.Option(
                help="Manual tissue calls: CSV row,col,action (add|remove).")] = None,
            outdir: OutdirOpt = None, threads: ThreadsOpt = None, resume: ResumeOpt = None,
            force: ForceOpt = None, dry_run: DryOpt = False, skip_preflight: NoCheckOpt = False):
    """Module 2. Array layout, image registration, tissue detection, spots under tissue."""
    reg = {"mode": registration or ("landmarks" if landmarks else None),
           "landmarks_file": str(landmarks) if landmarks else None}
    cfg, source = make_config(
        config, sets, outdir=outdir, sample_id=sample_id, threads=threads, image=image,
        whitelist=whitelist, layout=layout, fragments=fragments,
        sections={"spatial": {"orientation": orientation, "registration": reg,
                              "overrides": str(overrides) if overrides else None}})
    execute("spatial", cfg, source, resume=resume, force=force, dry_run=dry_run,
            skip_preflight=skip_preflight)


@app.command()
def qc(config: ConfigOpt = None, sets: SetOpt = None, sample_id: SampleOpt = None,
       chemistry: ChemistryOpt = None, reference: ReferenceOpt = None,
       fragments: FragmentsOpt = None, positions: PositionsOpt = None,
       whitelist: WhitelistOpt = None, layout: LayoutOpt = None, peaks: PeaksOpt = None,
       min_fragments: Annotated[Optional[int], typer.Option(help="LOW_DEPTH below this.")] = None,
       min_tss: Annotated[Optional[float], typer.Option(help="LOW_TSS below this.")] = None,
       min_frip: Annotated[Optional[float], typer.Option(help="LOW_FRIP below this.")] = None,
       outdir: OutdirOpt = None, threads: ThreadsOpt = None, resume: ResumeOpt = None,
       force: ForceOpt = None, dry_run: DryOpt = False, skip_preflight: NoCheckOpt = False):
    """Module 3. Per-spot metrics and flags. Changing a threshold only redoes the flags."""
    cfg, source = make_config(
        config, sets, outdir=outdir, reference=reference, sample_id=sample_id,
        chemistry=chemistry, threads=threads, fragments=fragments, positions=positions,
        whitelist=whitelist, layout=layout, peaks=peaks,
        sections={"qc": {"min_fragments": min_fragments, "min_tss": min_tss,
                         "min_frip": min_frip}})
    execute("qc", cfg, source, resume=resume, force=force, dry_run=dry_run,
            skip_preflight=skip_preflight)


@app.command()
def artifact(config: ConfigOpt = None, sets: SetOpt = None, sample_id: SampleOpt = None,
             fragments: FragmentsOpt = None, positions: PositionsOpt = None,
             whitelist: WhitelistOpt = None, layout: LayoutOpt = None,
             qc_table: Annotated[Optional[Path], typer.Option(
                 "--qc", help="Spot QC table to take depth and tissue calls from "
                 "(default: the run's qc/spot_metrics.tsv).")] = None,
             method: Annotated[Optional[str], typer.Option(
                 help="nb (penalised negative binomial) or robust (median channels).")] = None,
             lane_repair: Annotated[Optional[bool], typer.Option(
                 "--lane-repair/--no-lane-repair",
                 help="Also write outs/lane_repair/: a second fragment file in which failed "
                 "channels are filled and weak ones topped up from the neighbouring lanes "
                 "(default: artifact.lane_repair, off).")] = None,
             outdir: OutdirOpt = None, threads: ThreadsOpt = None, resume: ResumeOpt = None,
             force: ForceOpt = None, dry_run: DryOpt = False,
             skip_preflight: NoCheckOpt = False):
    """Module 4. Channel efficiency, stripes, leakage; the measured fragment file is never changed."""
    from .pipeline import Options

    if qc_table is not None and not qc_table.is_file():
        _fail(f"--qc: file not found: {qc_table}")
    cfg, source = make_config(config, sets, outdir=outdir, sample_id=sample_id, threads=threads,
                              fragments=fragments, positions=positions, whitelist=whitelist,
                              layout=layout, sections={"artifact": {"method": method,
                                                                    "lane_repair": lane_repair}})
    execute("artifact", cfg, source,
            options=Options(qc_table=str(qc_table.resolve()) if qc_table else None),
            resume=resume, force=force, dry_run=dry_run, skip_preflight=skip_preflight)


@app.command()
def analyze(config: ConfigOpt = None, sets: SetOpt = None, sample_id: SampleOpt = None,
            chemistry: ChemistryOpt = None, reference: ReferenceOpt = None,
            fragments: FragmentsOpt = None, positions: PositionsOpt = None,
            whitelist: WhitelistOpt = None, layout: LayoutOpt = None, peaks: PeaksOpt = None,
            resolution: Annotated[Optional[float], typer.Option(
                help="Clustering resolution.")] = None,
            spatial_weight: Annotated[Optional[float], typer.Option(
                help="Share of the array graph in domains (0: chromatin only).")] = None,
            outdir: OutdirOpt = None, threads: ThreadsOpt = None, resume: ResumeOpt = None,
            force: ForceOpt = None, start_from: FromOpt = None, until: UntilOpt = None,
            dry_run: DryOpt = False, skip_preflight: NoCheckOpt = False):
    """Modules 5-6. Peaks, matrices, domains, markers, spatial peaks, motifs, tracks."""
    cfg, source = make_config(
        config, sets, outdir=outdir, reference=reference, sample_id=sample_id,
        chemistry=chemistry, threads=threads, fragments=fragments, positions=positions,
        whitelist=whitelist, layout=layout, peaks=peaks,
        sections={"analysis": {"resolution": resolution, "spatial_weight": spatial_weight}})
    execute("analyze", cfg, source, resume=resume, force=force, start_from=start_from,
            until=until, dry_run=dry_run, skip_preflight=skip_preflight)


@app.command()
def report(config: ConfigOpt = None, sets: SetOpt = None, sample_id: SampleOpt = None,
           outdir: OutdirOpt = None,
           out: Annotated[Optional[Path], typer.Option(
               help="Write the HTML here (default: <outdir>/outs/web_summary.html).")] = None,
           cdn: Annotated[bool, typer.Option(
               help="Load plotly.js from its CDN: a small file that needs a connection.")] = False):
    """Metrics, alerts and the interactive report of a run directory."""
    from .pipeline import Options

    cfg, source = make_config(config, sets, outdir=outdir, sample_id=sample_id)
    execute("report", cfg, source, skip_preflight=True,
            options=Options(cdn=cdn, report_path=str(out.resolve()) if out else None))


@app.command()
def status(outdir: Annotated[Path, typer.Option("--outdir", "-o", help="Run directory.")]):
    """Where a run stands: every stage, its state and how long it took."""
    from . import pipeline
    from .workflow import status_table

    if not (outdir / ".state").is_dir():
        _fail(f"{outdir} is not a spATACflow run directory (no .state folder)")
    stages = None
    if (outdir / RESOLVED).exists():
        try:
            cfg, _ = make_config(None, None, outdir=outdir)
            stages = pipeline.build(cfg, "run")
        except typer.Exit:
            stages = None
    rows = status_table(outdir, stages)
    _say(f"{'stage':<18}{'status':<11}{'finished':<21}{'seconds':>9}  title")
    for r in rows:
        _say(f"{r['stage']:<18}{r['status']:<11}{r['finished_at']:<21}"
             f"{str(r['duration_sec']):>9}  {r['title']}")
        if r["error"]:
            _say(f"{'':<18}{r['error']}")


# ── commands outside a single run ─────────────────────────────────────────────

@app.command()
def mkref(genome: Annotated[str, typer.Option(help="Name of the genome, e.g. hg38.")],
          outdir: Annotated[Path, typer.Option("--outdir", "-o", help="Reference directory.")],
          fasta: Annotated[Optional[Path], typer.Option(help="Genome FASTA (.fa or .fa.gz).")] = None,
          gtf: Annotated[Optional[Path], typer.Option(
              help="Gene annotation (GTF): TSS and gene tables are made from it.")] = None,
          chrom_sizes: Annotated[Optional[Path], typer.Option(
              help="chrom.sizes, when there is no FASTA.")] = None,
          tss: Annotated[Optional[Path], typer.Option(help="TSS BED, instead of a GTF.")] = None,
          genes: Annotated[Optional[Path], typer.Option(help="Gene BED, instead of a GTF.")] = None,
          blacklist: Annotated[Optional[Path], typer.Option(help="Blacklist regions (BED).")] = None,
          motifs: Annotated[Optional[Path], typer.Option(
              help="Motifs in JASPAR or MEME format.")] = None,
          peaks: Annotated[Optional[Path], typer.Option(
              help="Reference peak set (BED) for a first FRiP.")] = None,
          genome_size: Annotated[Optional[str], typer.Option(
              help="Effective genome size for MACS3: a number, hs or mm.")] = None,
          copy_fasta: Annotated[bool, typer.Option(
              help="Copy the FASTA into the reference directory.")] = False,
          index: Annotated[bool, typer.Option(
              "--index/--no-index", help="Build the chromap index.")] = True):
    """Build a reference directory: genome index, TSS and gene tables, blacklist, motifs."""
    from .reference import mkref as build

    try:
        build(outdir, genome=genome, fasta=fasta, gtf=gtf, chrom_sizes=chrom_sizes, tss=tss,
              genes=genes, blacklist=blacklist, motifs=motifs, peaks=peaks,
              genome_size=int(genome_size) if genome_size and genome_size.isdigit()
              else genome_size, copy_fasta=copy_fasta, build_index=index, log=_say)
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        _fail(str(exc))
    _say(f"use it with:  --reference {outdir}   (or reference.path in the configuration)")


@app.command()
def aggregate(samples: Annotated[Path, typer.Option(
                  help="Sample sheet (CSV): sample, outdir | fragments + positions, and any "
                  "annotation columns (donor, condition, ...).")],
              outdir: Annotated[Path, typer.Option("--outdir", "-o", help="Run directory.")],
              reference: ReferenceOpt = None, config: ConfigOpt = None, sets: SetOpt = None,
              batch_correction: Annotated[Optional[str], typer.Option(
                  help="none or harmony; the uncorrected embedding is always kept.")] = None,
              batch_key: Annotated[Optional[str], typer.Option(
                  help="Sample-sheet column that names the batch.")] = None,
              condition_key: Annotated[Optional[str], typer.Option(
                  help="Column to compare (pseudobulk test over replicates).")] = None,
              replicate_key: Annotated[Optional[str], typer.Option(
                  help="Column that names the biological replicate.")] = None,
              min_samples: Annotated[Optional[int], typer.Option(
                  help="Keep consensus peaks supported by at least this many samples.")] = None,
              threads: ThreadsOpt = None, resume: ResumeOpt = None):
    """Module 7. Consensus peaks, joint embedding and sample-level comparison."""
    from .integration.aggregate import make_stage
    from .workflow import StageError, Workflow

    if not samples.is_file():
        _fail(f"--samples: file not found: {samples}")
    cfg, source = make_config(
        config, sets, outdir=outdir, reference=reference, threads=threads,
        sections={"integration": {"batch_correction": batch_correction, "batch_key": batch_key,
                                  "condition_key": condition_key,
                                  "replicate_key": replicate_key,
                                  "min_samples_per_peak": min_samples}})
    try:
        stage = make_stage(cfg, samples.resolve())
    except (ValueError, OSError) as exc:
        _fail(str(exc))
    _say(f"spATACflow {__version__}  aggregate  ->  {cfg.paths().root}")
    _say(f"configuration: {source}")
    wf = Workflow(cfg)
    (cfg.paths().root / RESOLVED).write_text(cfg.to_yaml())
    try:
        rc = wf.run([stage], resume=resume)
    except StageError as exc:
        _fail(str(exc))
    finally:
        wf.log.close()
    if rc == 0:
        _say(f"outputs: {cfg.paths().outs}")
    raise typer.Exit(rc)


@app.command()
def simulate(outdir: Annotated[Path, typer.Option("--outdir", "-o")],
             rows: Annotated[int, typer.Option(help="Array rows.")] = 30,
             cols: Annotated[int, typer.Option(help="Array columns.")] = 30,
             domains: Annotated[int, typer.Option(help="Tissue domains.")] = 4,
             mean_fragments: Annotated[float, typer.Option(
                 help="Mean unique fragments per spot under tissue.")] = 3000.0,
             frip: Annotated[float, typer.Option(help="Fraction of fragments in peaks.")] = 0.35,
             genome_mb: Annotated[Optional[float], typer.Option(
                 help="Genome size in Mb (default: 90, or 12 with --fastq).")] = None,
             depleted: Annotated[int, typer.Option(help="Channels with reduced efficiency.")] = 0,
             depletion: Annotated[float, typer.Option(
                 help="Fraction of fragments a depleted channel loses.")] = 0.6,
             enriched: Annotated[int, typer.Option(help="Channels with raised efficiency.")] = 0,
             enrichment: Annotated[float, typer.Option(help="Fold of an enriched channel.")] = 2.0,
             partial: Annotated[int, typer.Option(help="Channels blocked along part of their "
                                                  "length.")] = 0,
             leakage: Annotated[float, typer.Option(
                 help="Fraction of fragments copied to other spots of the same channel.")] = 0.0,
             dropout: Annotated[float, typer.Option(help="Fraction of spots dropped.")] = 0.0,
             fastq: Annotated[bool, typer.Option(
                 help="Also write reads (DBiT layout), a genome and a chromap index.")] = False,
             r1_length: Annotated[int, typer.Option(help="Read 1 length.")] = 50,
             r2_length: Annotated[int, typer.Option(
                 help="Read 2 length (127 nt of barcodes, linkers and ME come first).")] = 150,
             error_rate: Annotated[float, typer.Option(help="Substitutions per base.")] = 0.002,
             index: Annotated[bool, typer.Option(
                 "--index/--no-index", help="With --fastq: build the chromap index.")] = True,
             threads: Annotated[int, typer.Option("--threads", "-t")] = 4,
             seed: Annotated[int, typer.Option(
                 help="The experiment: genome, barcodes, peaks and domain markers.")] = 0,
             sample_seed: Annotated[Optional[int], typer.Option(
                 help="One sample of the experiment: tissue outline, depth and fragments. "
                 "Samples with the same --seed share their peaks.")] = None,
             condition_fold: Annotated[float, typer.Option(
                 help="Treated sample: accessibility fold of the condition-responsive peaks "
                 "(5% of the peaks, the same ones in every sample of a seed).")] = 1.0,
             image: Annotated[bool, typer.Option(
                 "--image/--no-image", help="Write a synthetic tissue image and call tissue "
                 "from it instead of using the true tissue calls.")] = False,
             image_margin: Annotated[float, typer.Option(
                 help="With --image: field of view around the array, as a fraction of its "
                 "size (the run then registers by landmarks).")] = 0.0,
             image_rotation: Annotated[float, typer.Option(
                 help="With --image: rotation of the array in the image, degrees.")] = 0.0):
    """A synthetic array with known domains, peaks and (optionally) injected artifacts."""
    from .simulate import simulate as build

    try:
        build(outdir, rows=rows, cols=cols, domains=domains, mean_fragments=mean_fragments,
              frip=frip, genome_mb=genome_mb, depleted=depleted, depletion=depletion,
              enriched=enriched, enrichment=enrichment, partial=partial, leakage=leakage,
              dropout=dropout, fastq=fastq, r1_length=r1_length, r2_length=r2_length,
              error_rate=error_rate, build_index=index, threads=threads, seed=seed,
              sample_seed=sample_seed, condition_fold=condition_fold, image=image,
              image_margin=image_margin, image_rotation=image_rotation, log=_say)
    except (ValueError, RuntimeError) as exc:
        _fail(str(exc))


def _version(value: bool) -> None:
    if value:
        typer.echo(f"spatacflow {__version__}")
        raise typer.Exit()


@app.callback()
def _main(version: Annotated[bool, typer.Option(
        "--version", callback=_version, is_eager=True, help="Show the version.")] = False):
    pass


def main() -> None:
    app()


if __name__ == "__main__":
    sys.exit(main())
