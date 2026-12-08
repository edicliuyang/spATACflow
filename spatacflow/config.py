"""Run configuration: one YAML file, validated with Pydantic.

Every experimental parameter of a run lives here.  A file only has to state
what differs from the chemistry preset named by `chemistry`:

    sample_id: ATACSF27
    chemistry: dbit_atac
    input:      {r1: R1.fastq.gz, r2: R2.fastq.gz, image: tissue.tif}
    reference:  {path: /refs/hg38}          # a directory made by `spatacflow mkref`
    execution:  {threads: 32, outdir: results/ATACSF27}

Relative paths are taken from the directory the command is started in.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Literal, Optional, Union

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

ME_SEQUENCE = "AGATGTGTATAAGAGACAG"      # Tn5 mosaic end; the genomic insert follows it

ORIENTATIONS = ("auto", "fixed", "flip_tb", "flip_lr", "rot180", "transpose",
                "rot90cw", "rot90ccw", "antitranspose")


class _Section(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True)


def _abs(path: Optional[str]) -> Optional[str]:
    if path is None or str(path).strip() == "":
        return None
    return str(Path(os.path.expandvars(str(path))).expanduser().resolve())


def read_files(value) -> list[str]:
    """The FASTQ files of one read as a list (a read may have one file per lane)."""
    if not value:
        return []
    return [value] if isinstance(value, (str, Path)) else list(value)


class InputConfig(_Section):
    # A read is one FASTQ file or a list of them, one per lane; the lanes are
    # listed in the same order for every read.
    r1: Optional[Union[str, list[str]]] = None   # genomic read 1
    r2: Optional[Union[str, list[str]]] = None   # DBiT: barcodes + genomic tail; 10x: barcode read
    r3: Optional[Union[str, list[str]]] = None   # 10x only: genomic read 2
    image: Optional[str] = None              # tissue image (TIFF/PNG/JPG)
    whitelist: Optional[str] = None          # default: the chemistry's bundled whitelist
    layout: Optional[str] = None             # explicit layout: barcode,row,col[,x_um,y_um]
    fragments: Optional[str] = None          # start from an existing fragment file
    positions: Optional[str] = None          # start from an existing spot table
    peaks: Optional[str] = None              # use these peaks instead of calling them

    @field_validator("*", mode="before")
    @classmethod
    def _paths(cls, v, info):
        if isinstance(v, (list, tuple)) and info.field_name in ("r1", "r2", "r3"):
            files = [_abs(p) for p in v if isinstance(p, (str, Path)) and str(p).strip()]
            if len(files) != len(v):
                raise ValueError("a list of FASTQ files must hold file names only")
            # one file stays a plain path, so a run reads the same either way
            return files[0] if len(files) == 1 else (files or None)
        return _abs(v) if isinstance(v, (str, Path)) else v

    @model_validator(mode="after")
    def _same_lanes(self):
        counts = {name: len(read_files(getattr(self, name))) for name in ("r1", "r2", "r3")}
        given = {name: n for name, n in counts.items() if n}
        if len(set(given.values())) > 1:
            listed = ", ".join(f"{name}: {n}" for name, n in given.items())
            raise ValueError(f"every read needs the same number of FASTQ files, one per lane "
                             f"({listed})")
        return self


class ReferenceConfig(_Section):
    path: Optional[str] = None               # directory written by `spatacflow mkref`
    genome: Optional[str] = None             # name, e.g. hg38 (looked up in $SPATACFLOW_REFERENCES)
    fasta: Optional[str] = None
    chromap_index: Optional[str] = None
    gtf: Optional[str] = None
    tss: Optional[str] = None                # TSS BED (made by mkref from the GTF)
    genes: Optional[str] = None              # gene BED (made by mkref from the GTF)
    chrom_sizes: Optional[str] = None
    blacklist: Optional[str] = None
    peaks: Optional[str] = None              # reference peak set for a first FRiP
    motifs: Optional[str] = None             # JASPAR-format motif file
    genome_size: Optional[Union[int, str]] = None   # for MACS3 (-g): number or hs/mm
    mitochondrial_contigs: list[str] = Field(default_factory=lambda: ["chrM", "MT"])

    @field_validator("path", "fasta", "chromap_index", "gtf", "tss", "genes",
                     "chrom_sizes", "blacklist", "peaks", "motifs", mode="before")
    @classmethod
    def _paths(cls, v):
        return _abs(v) if isinstance(v, (str, Path)) else v


class BarcodeConfig(_Section):
    bc1_start: Optional[int] = 70
    bc1_end: Optional[int] = 78
    bc2_start: int = 32
    bc2_end: int = 40
    # 0-based start of the genomic tail of R2, or "auto": the end of the ME
    # sequence is located in every read and the genome starts right after it.
    # auto is the default since 1.0 (benchmarks/genomic_start.py): cutting at 117,
    # as 0.6.0 did, leaves 10 nt of mosaic end on the read that is aligned.
    genomic_start: Union[int, Literal["auto"]] = "auto"
    # 10x only: the barcode read is the whitelist sequence (forward) or its
    # reverse complement, depending on the sequencer.  auto compares the first
    # reads with the whitelist both ways.  DBiT barcodes are part of read 2 and
    # have one orientation.
    orientation: Literal["auto", "forward", "reverse_complement"] = "auto"
    max_mismatch: int = Field(1, ge=0, le=1)
    min_posterior: float = Field(0.90, gt=0.0, le=1.0)
    me_sequence: str = ME_SEQUENCE
    me_search_window: int = Field(6, ge=0)   # ± positions around the expected ME site
    me_max_mismatch: int = Field(2, ge=0)
    me_expected_start: Optional[int] = None  # default: bc1_end + 30 (the linker)
    on_missing_me: Literal["fixed", "drop"] = "fixed"
    min_genomic_length: int = Field(20, ge=1)
    trim_adapter_3p: bool = False            # cut read-through ME (reverse complement) at 3' ends

    @property
    def bc2_len(self) -> int:
        return self.bc2_end - self.bc2_start

    @property
    def bc1_len(self) -> int:
        if self.bc1_start is None or self.bc1_end is None:
            return 0
        return self.bc1_end - self.bc1_start

    @model_validator(mode="after")
    def _check(self):
        if self.bc2_end <= self.bc2_start:
            raise ValueError("barcode.bc2_end must be greater than barcode.bc2_start")
        if (self.bc1_start is None) != (self.bc1_end is None):
            raise ValueError("give both barcode.bc1_start and barcode.bc1_end, or neither")
        if self.bc1_start is not None and self.bc1_end <= self.bc1_start:
            raise ValueError("barcode.bc1_end must be greater than barcode.bc1_start")
        return self


class GeometryConfig(_Section):
    rows: Optional[int] = Field(None, ge=1)          # default: from the whitelist / layout
    columns: Optional[int] = Field(None, ge=1)
    spot_width_um: Optional[float] = Field(50.0, gt=0)
    pitch_um: Optional[float] = Field(None, gt=0)    # default: 2 × spot_width_um

    @property
    def pitch(self) -> Optional[float]:
        if self.pitch_um:
            return self.pitch_um
        return 2.0 * self.spot_width_um if self.spot_width_um else None

    @property
    def fill(self) -> float:
        """Spot width / pitch (0.5 for the classic chip)."""
        if self.spot_width_um and self.pitch:
            return self.spot_width_um / self.pitch
        return 0.5

    @model_validator(mode="after")
    def _check(self):
        if self.spot_width_um and self.pitch_um and self.spot_width_um > self.pitch_um:
            raise ValueError("geometry.spot_width_um cannot exceed geometry.pitch_um")
        return self


class AlignmentConfig(_Section):
    aligner: Literal["chromap"] = "chromap"
    min_mapq: int = Field(30, ge=0, le=60)
    tn5_shift: bool = True                   # applied once, when fragments are made
    retain_duplicate_counts: bool = True     # column 5 = read pairs behind a fragment
    max_insert_size: int = Field(2000, ge=1)
    min_read_length: Optional[int] = Field(None, ge=1)   # chromap --min-read-length
    trim_adapters: bool = True               # chromap --trim-adapters
    split_alignment: bool = False
    bc_error_threshold: int = Field(0, ge=0)             # barcodes are corrected before chromap
    max_retries: int = Field(2, ge=1)
    retry_backoff_sec: int = Field(15, ge=0)
    allow_low_map_rate: bool = False


class Landmark(_Section):
    """A point seen in the image: an array position and its pixel coordinates."""
    row: float                               # array row (0 = top row of spots); may be fractional
    col: float
    x_px: float                              # pixel column in the supplied image
    y_px: float                              # pixel row
    anchor: Literal["center", "corner"] = "center"


class RegistrationConfig(_Section):
    # cropped:   the image is cropped to the array (the behaviour up to 0.6.0)
    # landmarks: an affine transform is fitted to the listed landmarks
    # auto:      the channel grid is looked for in the image; falls back to cropped
    mode: Literal["cropped", "landmarks", "auto"] = "cropped"
    model: Literal["similarity", "affine"] = "affine"
    landmarks: list[Landmark] = Field(default_factory=list)
    landmarks_file: Optional[str] = None     # CSV: row,col,x_px,y_px[,anchor]
    max_rmse_px: Optional[float] = None      # stop when the landmark fit is worse than this

    @field_validator("landmarks_file", mode="before")
    @classmethod
    def _paths(cls, v):
        return _abs(v) if isinstance(v, (str, Path)) else v


class SpatialConfig(_Section):
    orientation: Literal["auto", "fixed", "flip_tb", "flip_lr", "rot180", "transpose",
                         "rot90cw", "rot90ccw", "antitranspose"] = "auto"
    registration: RegistrationConfig = Field(default_factory=RegistrationConfig)
    loose_threshold: float = Field(0.20, ge=0, le=1)
    strict_threshold: float = Field(0.40, ge=0, le=1)
    final_mode: Literal["strict", "loose"] = "strict"
    tissue_flags: str = ""                   # passed to tissue detection, e.g. "--fluorescence"
    nuclei: Literal["none", "classical", "stardist", "cellpose"] = "none"
    nuclei_channel: Optional[int] = None     # image channel holding the nuclear stain
    overrides: Optional[str] = None          # CSV row,col,action (add|remove): manual tissue calls

    @field_validator("overrides", mode="before")
    @classmethod
    def _paths(cls, v):
        return _abs(v) if isinstance(v, (str, Path)) else v


class QCConfig(_Section):
    min_fragments: int = Field(1000, ge=0)
    min_tss: float = Field(2.0, ge=0)
    min_frip: float = Field(0.05, ge=0, le=1)
    min_tissue_overlap: float = Field(0.20, ge=0, le=1)
    max_mito_fraction: Optional[float] = Field(None, ge=0, le=1)
    max_contamination: float = Field(0.10, ge=0, le=1)   # excess shared-fragment fraction
    outlier_z: float = Field(4.0, gt=0)                  # local depth outlier (robust z)
    # flags that take a spot out of the analysis set; CHANNEL_ARTIFACT and
    # CONTAMINATION are reported but do not exclude unless listed here
    exclude_flags: list[str] = Field(default_factory=lambda: [
        "MISSING", "OFF_TISSUE", "LOW_DEPTH", "LOW_TSS", "LOW_FRIP", "HIGH_MITO"])
    registry: Optional[str] = None                       # alternative metrics_registry.csv


class ArtifactConfig(_Section):
    detect_channels: bool = True
    detect_stripes: bool = True
    detect_leakage: bool = True
    # Channel correction factors are estimated and stored next to the counts
    # (artifacts/correction_factors.tsv); the fragment file is never changed.
    correction: bool = True
    # nb:     penalised negative-binomial model with row, column and smooth terms
    # robust: two-sided median channel estimator (the 0.6.0 behaviour)
    method: Literal["nb", "robust"] = "nb"
    leakage_max_spots_per_site: int = Field(20, ge=2)    # sites seen in more spots are recurrent
    smooth_knots: int = Field(6, ge=3)                   # per axis, for the smooth spatial term
    ridge: float = Field(1.0, ge=0)                      # penalty on channel effects
    min_confidence: float = Field(0.95, ge=0, le=1)      # to apply a channel effect
    # Lane repair (optional): an extra fragment file, outs/lane_repair/, in which
    # failed channels are filled and weak ones topped up with fragments copied
    # from the neighbouring lanes.  The measured files and every statistic of
    # the run are unaffected.  [failed] alone is the selection of version 0.6.0.
    lane_repair: bool = False
    lane_repair_fill: list[Literal["failed", "low", "partial"]] = Field(
        default_factory=lambda: ["failed", "low", "partial"])
    lane_repair_max_gap: int = Field(3, ge=1)            # lanes between the two donor lanes
    lane_repair_seed: int = 0                            # of the draw of copied fragments


class AnalysisConfig(_Section):
    peak_caller: Literal["macs3", "builtin", "none"] = "macs3"
    peak_input: Literal["cutsites", "fragments"] = "cutsites"
    peak_qvalue: float = Field(0.01, gt=0, lt=1)
    peak_width: Optional[int] = Field(501, ge=50)        # fixed width around summits; null = as called
    count_mode: Literal["cutsites", "fragments"] = "cutsites"
    bin_size: int = Field(5000, ge=100)
    gene_activity: bool = True
    gene_upstream: int = Field(2000, ge=0)
    tracks: bool = True
    track_bin: int = Field(50, ge=1)
    clustering: Literal["leiden", "kmeans"] = "leiden"
    resolution: float = Field(0.8, gt=0)
    n_components: int = Field(30, ge=2)
    # false: LSI components weighted by their singular value; true: each at unit variance
    # (Signac / ArchR convention), which lets noise components outvote the informative ones
    scale_components: bool = False
    n_neighbors: int = Field(15, ge=2)
    min_spots_per_peak: int = Field(5, ge=0)
    spatial_weight: float = Field(0.3, ge=0, le=1)       # share of the spatial graph in domains
    spatial_refine: bool = False                         # majority smoothing of domain labels
    domain_peaks: bool = False                           # call peaks per domain as well
    motif_activity: bool = True
    max_motif_peaks: int = Field(50000, ge=100)
    n_top_features: int = Field(50000, ge=100)           # peaks used for the reduction
    spatial_permutations: int = Field(50, ge=0)          # pooled permutation null; 0: normal approximation
    spatial_radius: int = Field(2, ge=1, le=10)          # neighbourhood of Moran's I, in array steps
    # screen spatially variable peaks against the channel model (Module 4.4):
    # peaks whose pattern is explained by flagged rows/columns are marked
    artifact_aware: bool = True
    signatures: Optional[str] = None                     # reference signatures: name,gene[,weight]
    seed: int = 0

    @field_validator("signatures", mode="before")
    @classmethod
    def _paths(cls, v):
        return _abs(v) if isinstance(v, (str, Path)) else v


class IntegrationConfig(_Section):
    min_samples_per_peak: int = Field(1, ge=1)
    batch_correction: Literal["none", "harmony"] = "none"
    batch_key: str = "sample"
    condition_key: Optional[str] = None
    replicate_key: str = "donor"


class ExecutionConfig(_Section):
    threads: int = Field(8, ge=1)
    memory_gb: Optional[int] = Field(None, ge=1)
    resume: bool = True
    outdir: str = "results"
    tmpdir: Optional[str] = None
    keep_intermediate: bool = False          # keep the filtered FASTQs after alignment

    @field_validator("outdir", "tmpdir", mode="before")
    @classmethod
    def _paths(cls, v):
        return _abs(v) if isinstance(v, (str, Path)) else v


class Config(_Section):
    sample_id: str = "sample"
    chemistry: Literal["dbit_atac", "10x_atac"] = "dbit_atac"
    input: InputConfig = Field(default_factory=InputConfig)
    reference: ReferenceConfig = Field(default_factory=ReferenceConfig)
    barcode: BarcodeConfig = Field(default_factory=BarcodeConfig)
    geometry: GeometryConfig = Field(default_factory=GeometryConfig)
    alignment: AlignmentConfig = Field(default_factory=AlignmentConfig)
    spatial: SpatialConfig = Field(default_factory=SpatialConfig)
    qc: QCConfig = Field(default_factory=QCConfig)
    artifact: ArtifactConfig = Field(default_factory=ArtifactConfig)
    analysis: AnalysisConfig = Field(default_factory=AnalysisConfig)
    integration: IntegrationConfig = Field(default_factory=IntegrationConfig)
    execution: ExecutionConfig = Field(default_factory=ExecutionConfig)

    # ── derived ──────────────────────────────────────────────────────────────

    @property
    def is_spatial(self) -> bool:
        return self.chemistry != "10x_atac"

    @property
    def platform(self) -> str:
        """Name the step scripts use for the chemistry."""
        return "10x" if self.chemistry == "10x_atac" else "dbit"

    @property
    def whitelist(self) -> Optional[str]:
        if self.input.whitelist:
            return self.input.whitelist
        if self.chemistry == "dbit_atac":
            return str(bundled_whitelist("dbit_50x50"))
        return None

    @property
    def run_image(self) -> bool:
        return self.is_spatial and bool(self.input.image)

    def paths(self) -> "RunPaths":
        return RunPaths(Path(self.execution.outdir), self.execution.tmpdir)

    def to_yaml(self) -> str:
        return yaml.safe_dump(self.model_dump(mode="json"), sort_keys=False)

    def digest(self, *sections: str) -> str:
        """Short hash of the named sections: what a stage's result depends on."""
        import hashlib

        data = self.model_dump(mode="json")
        picked = {s: data.get(s) for s in sections} if sections else data
        return hashlib.sha256(json.dumps(picked, sort_keys=True).encode()).hexdigest()[:16]


class RunPaths:
    """Where a run keeps its files (all under execution.outdir)."""

    def __init__(self, outdir: Path, tmpdir: Optional[str] = None):
        self.root = Path(outdir)
        self.outs = self.root / "outs"
        self.spatial = self.outs / "spatial"
        self.qc = self.outs / "qc"
        self.artifacts = self.outs / "artifacts"
        self.lane_repair = self.outs / "lane_repair"
        self.features = self.outs / "features"
        self.analysis = self.outs / "analysis"
        self.logs = self.root / "logs"
        self.state = self.root / ".state"
        self.tmp = Path(tmpdir) if tmpdir else self.root / "tmp"

    # sequencing
    @property
    def fragments(self) -> Path:
        return self.outs / "fragments.tsv.gz"

    @property
    def fragments_tissue(self) -> Path:
        return self.outs / "fragments_tissue.tsv.gz"

    @property
    def fragments_filtered(self) -> Path:
        return self.outs / "fragments_filtered.tsv.gz"

    @property
    def bam(self) -> Path:
        return self.outs / "possorted_bam.bam"

    @property
    def barcode_counts(self) -> Path:
        return self.outs / "barcode_counts.tsv"

    @property
    def layout_table(self) -> Path:
        return self.outs / "barcode_layout.csv"

    @property
    def spot_qc(self) -> Path:
        return self.qc / "spot_qc.tsv"

    @property
    def peaks(self) -> Path:
        return self.features / "peaks.bed"

    @property
    def web_summary(self) -> Path:
        return self.outs / "web_summary.html"

    def make(self, *, image: bool = False) -> None:
        for d in (self.root, self.outs, self.logs, self.state, self.tmp):
            d.mkdir(parents=True, exist_ok=True)
        if image:
            self.spatial.mkdir(parents=True, exist_ok=True)


# ── presets and loading ───────────────────────────────────────────────────────

PACKAGE_DIR = Path(__file__).resolve().parent

CHEMISTRY_PRESETS: dict[str, dict[str, Any]] = {
    # DBiT-seq style spatial ATAC: R2 = linker | BC2 | linker | BC1 | linker | ME | genome
    "dbit_atac": {
        "barcode": {"bc2_start": 32, "bc2_end": 40, "bc1_start": 70, "bc1_end": 78,
                    "genomic_start": "auto"},
    },
    # 10x Chromium scATAC: R2 is the 16-nt barcode read, R1 + R3 are genomic
    "10x_atac": {
        "barcode": {"bc2_start": 0, "bc2_end": 16, "bc1_start": None, "bc1_end": None,
                    "genomic_start": 0},
        "artifact": {"detect_channels": False, "detect_stripes": False,
                     "detect_leakage": False, "correction": False},
    },
}


def bundled_whitelist(name: str) -> Path:
    return PACKAGE_DIR / "data" / "whitelists" / f"{name}.csv"


def _merge(base: dict, over: dict) -> dict:
    out = dict(base)
    for key, value in over.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _merge(out[key], value)
        else:
            out[key] = value
    return out


def resolve_reference(ref: dict) -> dict:
    """Fill reference file paths from a `spatacflow mkref` directory.

    `path` names the directory; `genome` may name one inside
    $SPATACFLOW_REFERENCES.  Paths given explicitly always win.
    """
    ref = dict(ref or {})
    path = ref.get("path")
    name = ref.get("genome")
    if not path and name:
        candidates = [Path(name)]
        root = os.environ.get("SPATACFLOW_REFERENCES")
        if root:
            candidates.insert(0, Path(root) / name)
        for cand in candidates:
            if (cand / "reference.json").exists():
                path = str(cand.resolve())
                break
    if path and (Path(path) / "reference.json").exists():
        base = Path(path)
        meta = json.loads((base / "reference.json").read_text())
        for key, rel in (meta.get("files") or {}).items():
            if not ref.get(key) and rel and (base / rel).exists():
                ref[key] = str(base / rel)
        for key in ("genome", "genome_size", "mitochondrial_contigs"):
            if ref.get(key) in (None, [], "") and meta.get(key) not in (None, [], ""):
                ref[key] = meta[key]
        ref["path"] = str(base)
    return ref


def build_config(data: Optional[dict] = None, overrides: Optional[dict] = None) -> Config:
    """Validate a configuration mapping (preset < file < overrides)."""
    data = dict(data or {})
    if overrides:
        data = _merge(data, overrides)
    chemistry = data.get("chemistry", "dbit_atac")
    if chemistry not in CHEMISTRY_PRESETS:
        raise ValueError(f"unknown chemistry {chemistry!r}; "
                         f"choose from {', '.join(CHEMISTRY_PRESETS)}")
    merged = _merge(CHEMISTRY_PRESETS[chemistry], data)
    merged["reference"] = resolve_reference(merged.get("reference") or {})
    return Config.model_validate(merged)


def load_config(path: str | Path, overrides: Optional[dict] = None) -> Config:
    """Read a YAML (or JSON) run configuration."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"configuration file not found: {path}")
    text = path.read_text()
    data = json.loads(text) if path.suffix.lower() == ".json" else yaml.safe_load(text)
    if data is None:
        data = {}
    if not isinstance(data, dict):
        raise ValueError(f"{path}: the configuration must be a mapping")
    return build_config(data, overrides)


def prune(mapping: dict) -> dict:
    """Drop None values (recursively) so that unset options do not override a file."""
    out = {}
    for key, value in mapping.items():
        if isinstance(value, dict):
            value = prune(value)
            if value:
                out[key] = value
        elif value is not None:
            out[key] = value
    return out
