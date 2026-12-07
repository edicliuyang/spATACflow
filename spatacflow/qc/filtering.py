"""Spot flags: the QC table every later module reads (spot_qc.tsv).

QC is done in two separate steps so that thresholds can be changed without
recomputing anything expensive:

  compute_metrics()   one pass over the fragment file -> qc/spot_metrics.tsv
  apply_flags()       thresholds -> qc/spot_qc.tsv   (seconds)

A spot can carry several flags; `flags` lists them and there is one 0/1 column
per flag:

  MISSING            the barcode has no fragment at all
  OFF_TISSUE         not under tissue (image-based call), or tissue covers less
                     of the spot than qc.min_tissue_overlap
  LOW_DEPTH          fewer unique fragments than qc.min_fragments
  LOW_TSS            TSS enrichment below qc.min_tss
  LOW_FRIP           fraction of fragments in peaks below qc.min_frip
  CHANNEL_ARTIFACT   the spot lies in a row or column flagged by the artifact
                     module (failed, low, high or partly failed channel, stripe)
                     or its depth is a local outlier (|local_depth_z| above
                     qc.outlier_z)
  CONTAMINATION      the share of the spot's fragments that it shares, beyond
                     the background rate, with spots on the same channels
                     exceeds qc.max_contamination (candidate barcode leakage)
  HIGH_MITO          only when qc.max_mito_fraction is set
  PASS               none of the above

Flags that cannot be evaluated (no image -> OFF_TISSUE, no TSS annotation ->
LOW_TSS, no peaks -> LOW_FRIP, artifact module not run -> CHANNEL_ARTIFACT by
channel and CONTAMINATION) are left unset and listed in qc_summary.json under
`not_evaluated`, so a PASS is never read as more than it is.

`keep` marks the spots used for analysis: those without any of the flags in
qc.exclude_flags and not on a channel the correction model masked.  By default
CHANNEL_ARTIFACT and CONTAMINATION do not exclude a spot (see DEFAULT_EXCLUDE).

Nothing is removed from fragments.tsv.gz.  fragments_filtered.tsv.gz holds the
fragments of the kept spots; the matrices keep every spot and carry the flags.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from spatacflow.qc import atac_metrics as am
from spatacflow.qc import spatial_metrics as sm
from spatacflow.utils.io import read_fragments
from spatacflow.utils.spots import COLUMNS as SPOT_COLUMNS
from spatacflow.utils.spots import has_tissue_calls

FLAGS = ["PASS", "LOW_DEPTH", "LOW_TSS", "LOW_FRIP", "OFF_TISSUE", "CHANNEL_ARTIFACT",
         "CONTAMINATION", "MISSING", "HIGH_MITO"]

METRICS_FILE = "spot_metrics.tsv"
QC_FILE = "spot_qc.tsv"
SUMMARY_FILE = "qc_summary.json"
LIBRARY_FILE = "qc_metrics.json"

# Flags that take a spot out of the analysis set (`keep` = 0).  CHANNEL_ARTIFACT and
# CONTAMINATION are reported but do not exclude by default: a channel effect is a
# depth effect that normalisation and the correction factors handle, and shared
# fragments are a candidate signal of leakage, not proof of it.
DEFAULT_EXCLUDE = ("MISSING", "OFF_TISSUE", "LOW_DEPTH", "LOW_TSS", "LOW_FRIP", "HIGH_MITO")


@dataclass
class Thresholds:
    min_fragments: int = 1000
    min_tss: float = 2.0
    min_frip: float = 0.05
    min_tissue_overlap: float = 0.20
    max_mito_fraction: float | None = None
    max_contamination: float = 0.10
    outlier_z: float = 4.0
    exclude_flags: tuple = DEFAULT_EXCLUDE

    @classmethod
    def from_config(cls, qc) -> "Thresholds":
        return cls(qc.min_fragments, qc.min_tss, qc.min_frip, qc.min_tissue_overlap,
                   qc.max_mito_fraction, qc.max_contamination, qc.outlier_z,
                   tuple(qc.exclude_flags))


def _json_safe(obj):
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        return None if not np.isfinite(obj) else float(obj)
    if isinstance(obj, np.ndarray):
        return _json_safe(obj.tolist())
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj


def write_json(path: str | Path, data) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(_json_safe(data), indent=2) + "\n")


def write_table(path: str | Path, df: pd.DataFrame) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, sep="\t", index=False, na_rep="NA", float_format="%.6g",
              lineterminator="\n")


def read_table(path: str | Path) -> pd.DataFrame:
    return pd.read_csv(path, sep="\t", na_values=["NA"], dtype={"barcode": str})


# ── metrics ───────────────────────────────────────────────────────────────────

def compute_metrics(fragments: str | Path, out_dir: str | Path, *,
                    spots: pd.DataFrame | None = None, tss: str | Path | None = None,
                    peaks: dict | None = None, peaks_source: str | None = None,
                    blacklist: str | Path | None = None,
                    fragment_stats: str | Path | None = None,
                    nuclei_counts: str | Path | None = None, seed: int = 0,
                    frags=None) -> tuple[pd.DataFrame, dict]:
    """Per-spot metrics of a fragment file -> spot_metrics.tsv and qc_metrics.json.

    spots   the spot table (None for data without an array, e.g. 10x: one row per
            barcode with fragments, no spatial metrics).
    peaks   merged peak intervals ({chrom: (starts, ends)}) for FRiP, and where
            they came from (peaks_source).
    frags   fragments already in memory (else read from `fragments`).
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if frags is None:
        frags = read_fragments(fragments)
    n_all = len(frags)
    outside = 0
    if spots is not None:
        known = set(spots["barcode"])
        outside = int(sum(n for b, n in zip(frags.barcodes, frags.per_barcode()[0])
                          if b not in known))
        frags = frags.reorder_barcodes(list(spots["barcode"]))

    tss_sites = am.read_tss(tss) if tss and Path(tss).exists() else None
    bl = am.read_intervals(blacklist) if blacklist and Path(blacklist).exists() else None
    stats = am.read_fragment_stats(fragment_stats) if fragment_stats else None
    metrics, library = am.spot_metrics(frags, tss=tss_sites, peaks=peaks, blacklist=bl,
                                       fragment_stats=stats)
    library["fragments_in_file"] = n_all
    library["fragments_outside_layout"] = outside
    library["frip_source"] = peaks_source if peaks else None
    library["tss_annotation"] = str(tss) if tss_sites else None

    if spots is not None:
        table = spots.merge(metrics, on="barcode", how="left")
        table["fragments"] = table["fragments"].fillna(0).astype(np.int64)
        table["read_pairs"] = table["read_pairs"].fillna(0).astype(np.int64)
        table, spatial = sm.add_spatial_metrics(table, seed=seed)
        table, morph = sm.add_nuclei(table, nuclei_counts)
    else:
        table = metrics[metrics["fragments"] > 0].reset_index(drop=True)
        spatial, morph = {"tissue_calls": False, "array": False}, {"available": False}
    library["spatial"] = spatial
    library["morphology"] = morph

    profile = None
    if library.get("tss_profile"):
        profile = pd.DataFrame({"distance": library.pop("tss_profile_x"),
                                "enrichment": library.pop("tss_profile")})
        write_table(out_dir / "tss_profile.tsv", profile)
    hist = library.pop("fragment_length_histogram", None)
    if hist:
        write_table(out_dir / "fragment_lengths.tsv",
                    pd.DataFrame({"length": np.arange(len(hist)), "fragments": hist}))
    write_table(out_dir / METRICS_FILE, table)
    write_json(out_dir / LIBRARY_FILE, library)
    return table, library


# ── flags ─────────────────────────────────────────────────────────────────────

def flag_spots(table: pd.DataFrame, thr: Thresholds,
               artifacts: pd.DataFrame | None = None) -> tuple[pd.DataFrame, list[str]]:
    """Add the flag columns to a metrics table; returns (table, flags not evaluated)."""
    t = table.copy()
    not_evaluated = []
    if artifacts is not None and len(artifacts):
        add = artifacts.drop_duplicates("barcode").set_index("barcode")
        for col in add.columns:
            if col in ("array_row", "array_col"):
                continue
            t[col] = t["barcode"].map(add[col])

    frag = t["fragments"].fillna(0).to_numpy()
    flags = {}
    flags["MISSING"] = frag == 0
    flags["LOW_DEPTH"] = (frag > 0) & (frag < thr.min_fragments)

    if "in_tissue" in t.columns and has_tissue_calls(t):
        off = t["in_tissue"].fillna(0).to_numpy() <= 0
        if "tissue_overlap" in t.columns and t["tissue_overlap"].notna().any():
            off |= (t["tissue_overlap"].fillna(0).to_numpy() < thr.min_tissue_overlap)
        flags["OFF_TISSUE"] = off
    else:
        flags["OFF_TISSUE"] = np.zeros(len(t), dtype=bool)
        not_evaluated.append("OFF_TISSUE")

    def below(col, limit):
        if col not in t.columns or not t[col].notna().any():
            return None
        v = t[col].to_numpy(dtype=float)
        return np.isfinite(v) & (v < limit) & (frag > 0)

    low_tss = below("tss_enrichment", thr.min_tss)
    flags["LOW_TSS"] = low_tss if low_tss is not None else np.zeros(len(t), dtype=bool)
    if low_tss is None:
        not_evaluated.append("LOW_TSS")
    low_frip = below("frip", thr.min_frip)
    flags["LOW_FRIP"] = low_frip if low_frip is not None else np.zeros(len(t), dtype=bool)
    if low_frip is None:
        not_evaluated.append("LOW_FRIP")

    channel = np.zeros(len(t), dtype=bool)
    if "channel_artifact" in t.columns:
        channel |= t["channel_artifact"].fillna(0).to_numpy(dtype=float) > 0
    else:
        not_evaluated.append("CHANNEL_ARTIFACT (channel and stripe detection not run)")
    if "local_depth_z" in t.columns and t["local_depth_z"].notna().any():
        z = t["local_depth_z"].to_numpy(dtype=float)
        channel |= np.isfinite(z) & (np.abs(z) > thr.outlier_z)
    flags["CHANNEL_ARTIFACT"] = channel

    if "contamination_score" in t.columns and t["contamination_score"].notna().any():
        c = t["contamination_score"].to_numpy(dtype=float)
        flags["CONTAMINATION"] = np.isfinite(c) & (c > thr.max_contamination)
    else:
        flags["CONTAMINATION"] = np.zeros(len(t), dtype=bool)
        not_evaluated.append("CONTAMINATION")

    if thr.max_mito_fraction is not None and "mito_fraction" in t.columns \
            and t["mito_fraction"].notna().any():
        m = t["mito_fraction"].to_numpy(dtype=float)
        flags["HIGH_MITO"] = np.isfinite(m) & (m > thr.max_mito_fraction)
    else:
        flags["HIGH_MITO"] = np.zeros(len(t), dtype=bool)

    bad = np.zeros(len(t), dtype=bool)
    for name in FLAGS[1:]:
        bad |= flags[name]
    flags["PASS"] = ~bad
    names = np.array(FLAGS)
    matrix = np.column_stack([flags[n] for n in FLAGS])
    t["flags"] = [",".join(names[row]) for row in matrix]
    t["pass"] = flags["PASS"].astype(int)
    drop = np.zeros(len(t), dtype=bool)
    for name in thr.exclude_flags:
        if name in flags:
            drop |= flags[name]
    if "masked" in t.columns:                  # channels the correction model gave up on
        drop |= t["masked"].fillna(0).to_numpy(dtype=float) > 0
    t["keep"] = (~drop).astype(int)
    for name in FLAGS:
        if name == "HIGH_MITO" and thr.max_mito_fraction is None:
            continue
        t[f"flag_{name.lower()}"] = flags[name].astype(int)
    return t, not_evaluated


def summarise(t: pd.DataFrame, thr: Thresholds, not_evaluated: list[str],
              library: dict | None = None) -> dict:
    n = len(t)
    counts = {}
    for name in FLAGS:
        col = f"flag_{name.lower()}"
        if col in t.columns:
            counts[name] = int(t[col].sum())
    passed = t["pass"].to_numpy() > 0
    kept = t["keep"].to_numpy() > 0 if "keep" in t.columns else passed
    tissue = (t["flag_off_tissue"].to_numpy() == 0) & (t["flag_missing"].to_numpy() == 0)

    def med(col, mask):
        if col not in t.columns:
            return None
        v = t.loc[mask, col].to_numpy(dtype=float)
        v = v[np.isfinite(v)]
        return float(np.median(v)) if len(v) else None

    summary = {
        "thresholds": asdict(thr),
        "spots": n,
        "flag_counts": counts,
        "not_evaluated": not_evaluated,
        "pass_fraction": float(passed.mean()) if n else None,
        "kept_spots": int(kept.sum()),
        "exclude_flags": list(thr.exclude_flags),
        "pass_fraction_of_tissue_spots": float(passed[tissue].mean()) if tissue.any() else None,
        "median_over_kept_spots": {c: med(c, kept) for c in (
            "fragments", "tss_enrichment", "frip", "duplicate_rate", "nfr_fraction",
            "mito_fraction", "nuclei")},
        "median_over_pass_spots": {c: med(c, passed) for c in (
            "fragments", "tss_enrichment", "frip", "duplicate_rate", "nfr_fraction",
            "mito_fraction", "nuclei")},
        "median_over_tissue_spots": {c: med(c, tissue) for c in (
            "fragments", "tss_enrichment", "frip", "duplicate_rate", "nfr_fraction",
            "mito_fraction", "nuclei")},
        "fragments_in_pass_spots": int(t.loc[passed, "fragments"].sum()),
        "fragments_in_kept_spots": int(t.loc[kept, "fragments"].sum()),
        "fragments_total": int(t["fragments"].sum()),
    }
    if library:
        summary["library"] = {k: v for k, v in library.items()
                              if k not in ("spatial", "morphology")}
        summary["spatial"] = library.get("spatial")
        summary["morphology"] = library.get("morphology")
    return summary


def apply_flags(qc_dir: str | Path, thr: Thresholds, *, artifacts: str | Path | None = None,
                metrics: pd.DataFrame | None = None,
                extra: dict | None = None) -> tuple[pd.DataFrame, dict]:
    """Flag spots from qc/spot_metrics.tsv -> qc/spot_qc.tsv and qc/qc_summary.json.

    metrics  the metrics table when the caller changed it in memory (FRiP against
             the final peaks); spot_metrics.tsv itself is never rewritten here.
    extra    entries added to the summary.
    """
    qc_dir = Path(qc_dir)
    if metrics is None:
        metrics = read_table(qc_dir / METRICS_FILE)
    art = None
    if artifacts and Path(artifacts).exists():
        art = read_table(artifacts)
    table, not_evaluated = flag_spots(metrics, thr, art)
    library = None
    try:
        library = json.loads((qc_dir / LIBRARY_FILE).read_text())
    except (OSError, ValueError):
        pass
    summary = summarise(table, thr, not_evaluated, library)
    summary["artifact_table"] = str(artifacts) if art is not None else None
    if extra:
        summary.update(extra)
    write_table(qc_dir / QC_FILE, table)
    write_json(qc_dir / SUMMARY_FILE, summary)
    return table, summary


def pass_barcodes(spot_qc: pd.DataFrame) -> list[str]:
    return spot_qc.loc[spot_qc["pass"] > 0, "barcode"].astype(str).tolist()


def kept_barcodes(spot_qc: pd.DataFrame) -> list[str]:
    """Spots kept for analysis (see DEFAULT_EXCLUDE / qc.exclude_flags)."""
    col = "keep" if "keep" in spot_qc.columns else "pass"
    return spot_qc.loc[spot_qc[col] > 0, "barcode"].astype(str).tolist()


def tissue_barcodes(spot_qc: pd.DataFrame) -> list[str]:
    """Spots under tissue (every spot with fragments when there are no tissue calls)."""
    if "flag_off_tissue" in spot_qc.columns:
        keep = (spot_qc["flag_off_tissue"] == 0) & (spot_qc["fragments"] > 0)
    else:
        keep = spot_qc["fragments"] > 0
    return spot_qc.loc[keep, "barcode"].astype(str).tolist()


def spot_columns(table: pd.DataFrame) -> list[str]:
    """Columns of a QC table that describe the spot, not its quality."""
    return [c for c in SPOT_COLUMNS if c in table.columns]
