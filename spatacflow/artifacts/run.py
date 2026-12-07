"""Artifact detection and correction for one sample: the four parts together.

    4.1 channel efficiency     artifacts/channel_qc.py
    4.2 stripes, local         artifacts/stripe_detection.py
    4.3 barcode leakage        artifacts/fragment_sharing.py
    4.4 correction factors     artifacts/correction.py

Files written to the output directory

    channel_qc.tsv               one line per channel: status, efficiency, z ...
    channel_efficiency.tsv       one line per spot: efficiency of its row and
                                 column, size factor, masked
    channel_artifact_map.png     observed map, corrected map, efficiencies
    stripes.tsv, segments.tsv, local_artifacts.tsv
    fragment_sharing_classes.tsv, fragment_sharing_distance.tsv,
    fragment_sharing_spots.tsv
    channel_model.tsv            the negative-binomial channel model
    correction_factors.tsv       size factor and adjusted depth per spot
    spot_artifacts.tsv           everything per spot, the table spot QC reads
    artifact_summary.json

Nothing here changes the fragment file.  The optional lane repair
(artifacts/lane_repair.py) is a stage of its own: it reads channel_qc.tsv and
channel_efficiency.tsv and writes a separate, repaired fragment file.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from spatacflow.artifacts import channel_qc, correction, fragment_sharing, stripe_detection
from spatacflow.qc.filtering import write_json, write_table
from spatacflow.utils.io import read_fragments
from spatacflow.utils.spots import grid_shape

SPOT_FILE = "spot_artifacts.tsv"
SUMMARY_FILE = "artifact_summary.json"


def _complete_grid(spots: pd.DataFrame) -> bool:
    n_rows, n_cols = grid_shape(spots)
    return len(spots) == n_rows * n_cols and not spots.duplicated(["array_row", "array_col"]).any()


def _layout_from_spots(spots: pd.DataFrame, bc2_len: int | None):
    from spatacflow.spatial.barcode_layout import BarcodeLayout, Spot

    n_rows, n_cols = grid_shape(spots)
    labels = spots["label"].fillna("").astype(str) if "label" in spots.columns else [""] * len(spots)
    items = [Spot(str(b), int(r), int(c), str(lab)) for b, r, c, lab in
             zip(spots["barcode"], spots["array_row"], spots["array_col"], labels)]
    try:
        return BarcodeLayout(items, n_rows, n_cols, source="layout-file", block_len=bc2_len)
    except ValueError:
        return None


def channel_efficiency(spots: pd.DataFrame, out_dir: Path, *, bc2_len: int | None = None,
                       legacy_dir: Path | None = None, plot: bool = True) -> dict:
    """4.1: channel efficiencies with the two-sided median estimator."""
    n_rows, n_cols = grid_shape(spots)
    r = spots["array_row"].to_numpy()
    c = spots["array_col"].to_numpy()
    grid = np.zeros((n_rows, n_cols), dtype=np.int64)
    grid[r, c] = spots["fragments"].fillna(0).to_numpy(dtype=np.int64)
    counts = grid.tolist()
    fit = channel_qc.fit_channels(counts)
    factor, masked = channel_qc.spot_factors(fit)
    factor, masked = np.array(factor), np.array(masked)

    layout = _layout_from_spots(spots, bc2_len)
    records = []
    for axis, key in (("row", "rows"), ("col", "cols")):
        barcodes = None
        if layout is not None:
            barcodes = layout.row_barcodes if axis == "row" else layout.col_barcodes
        for ch in fit[key]:
            part = ch["partial"] or {}
            se = ch["se"] if ch["se"] not in (None, float("inf")) else None
            z = ch.get("z") or 0.0
            records.append({
                "axis": axis, "index": ch["index"],
                "channel_barcode": barcodes[ch["index"]] if barcodes else "",
                "status": ch["status"], "efficiency": ch["efficiency"],
                "effect_log": ch["effect"], "se": se, "z": z,
                "confidence": math.erf(abs(z) / math.sqrt(2.0)) if ch["effect"] is not None else None,
                "sides": ch["sides"], "one_sided": int(ch["one_sided"]),
                "handling": channel_qc._handling(ch),
                "n_spots": ch["n_spots"], "n_evaluated": ch["n_eval"],
                "median_fragments": ch["median_fragments"],
                "total_fragments": ch["total_fragments"],
                "partial_start": part.get("start"), "partial_end": part.get("end"),
                "partial_efficiency": part.get("efficiency"),
            })
    channels = pd.DataFrame(records)
    write_table(out_dir / "channel_qc.tsv", channels)

    rows, cols = fit["rows"], fit["cols"]
    per_spot = spots[["barcode", "array_row", "array_col"]].copy()
    per_spot["fragments"] = grid[r, c]
    per_spot["row_status"] = [rows[i]["status"] for i in r]
    per_spot["col_status"] = [cols[j]["status"] for j in c]
    per_spot["row_efficiency"] = [rows[i]["efficiency"] for i in r]
    per_spot["col_efficiency"] = [cols[j]["efficiency"] for j in c]
    per_spot["size_factor"] = factor[r, c]
    per_spot["masked"] = masked[r, c].astype(int)
    write_table(out_dir / "channel_efficiency.tsv", per_spot)

    flagged = channels[channels["status"].isin(channel_qc.FLAGGED)]
    assessed = int((channels["status"] != "insufficient").sum())
    summary = {
        "channels_total": int(len(channels)), "channels_assessed": assessed,
        "channels_flagged": int(len(flagged)),
        "channels_failed": int((channels["status"] == "failed").sum()),
        "channels_unresolved": int((channels["status"] == "unresolved").sum()),
        "channels_flagged_frac": round(len(flagged) / assessed, 4) if assessed else None,
        "spots_masked": int(masked.sum()),
        "converged": bool(fit["converged"]), "params": fit["params"],
        "flagged": flagged[["axis", "index", "channel_barcode", "status", "efficiency", "z",
                            "sides", "handling", "partial_start", "partial_end",
                            "partial_efficiency"]].to_dict("records"),
    }
    if layout is not None:
        in_tissue = None
        if spots["in_tissue"].notna().any():
            in_tissue = set(spots.loc[spots["in_tissue"] > 0, "barcode"])
        if legacy_dir is not None:
            try:
                channel_qc.write_outputs(Path(legacy_dir), layout, fit, counts, in_tissue,
                                         {"counts_source": "spot table"})
            except Exception as exc:                          # noqa: BLE001 - legacy copy only
                summary["legacy_outputs_error"] = str(exc)
        if plot:
            try:
                channel_qc.plot_channel_qc(out_dir / "channel_artifact_map.png", layout, fit,
                                           counts)
            except Exception as exc:                          # noqa: BLE001 - a picture only
                summary["plot_error"] = str(exc)
    return {"channels": channels, "spots": per_spot, "summary": summary, "fit": fit}


def robust_correction(channels: pd.DataFrame) -> pd.DataFrame:
    """Channel table for correction.spot_factors() from the 4.1 estimates."""
    ch = channels[["axis", "index", "n_spots", "one_sided", "effect_log", "se", "z",
                   "confidence", "efficiency", "handling"]].copy()
    ch["assessed"] = ch["efficiency"].notna().astype(int)
    ch["action"] = ch["handling"]
    ch["applied_efficiency"] = np.where(ch["action"] == "corrected", ch["efficiency"], 1.0)
    return ch.drop(columns=["handling"])


def run_artifacts(fragments: str | Path | None, spots: pd.DataFrame, out_dir: str | Path, *,
                  detect_channels: bool = True, detect_stripes: bool = True,
                  detect_leakage: bool = True, correct: bool = True, method: str = "nb",
                  max_spots_per_site: int = 20, n_basis: int = 6, ridge: float = 1.0,
                  min_confidence: float = 0.95, bc2_len: int | None = None,
                  legacy_dir: str | Path | None = None, frags=None, plot: bool = True,
                  log=print) -> dict:
    """Run the artifact module on one sample.

    spots       spot table with tissue calls (when known) and, ideally, the
                `fragments` column from spot QC; depth is counted from the
                fragment file when it is missing.
    fragments   fragment file (needed for depth when absent and for leakage).
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    spots = spots.sort_values(["array_row", "array_col"], kind="stable").reset_index(drop=True)
    if not _complete_grid(spots):
        raise ValueError(
            "the artifact module needs a complete rows x columns array: the spot table has "
            f"{len(spots)} spots for a {grid_shape(spots)[0]} x {grid_shape(spots)[1]} grid")

    need_frags = detect_leakage or "fragments" not in spots.columns
    if need_frags and frags is None:
        if fragments is None:
            raise ValueError("a fragment file is needed (depth per spot and leakage)")
        frags = read_fragments(fragments, barcodes=list(spots["barcode"]))
    if frags is not None and frags.barcodes != list(spots["barcode"]):
        frags = frags.reorder_barcodes(list(spots["barcode"]))
    if "fragments" not in spots.columns:
        spots["fragments"] = np.bincount(frags.barcode, minlength=len(spots))
    spots["fragments"] = spots["fragments"].fillna(0).astype(np.int64)

    per_spot = spots[["barcode", "array_row", "array_col"]].copy()
    summary: dict = {"spots": int(len(spots)), "fragments": int(spots["fragments"].sum()),
                     "array": list(grid_shape(spots)),
                     "tissue_calls": bool(spots["in_tissue"].notna().any())}
    channel_flag = np.zeros(len(spots), dtype=bool)
    channels_41 = None

    if detect_channels:
        res = channel_efficiency(spots, out_dir, bc2_len=bc2_len,
                                 legacy_dir=Path(legacy_dir) if legacy_dir else None, plot=plot)
        channels_41 = res["channels"]
        cs = res["spots"]
        for col in ("row_status", "col_status", "row_efficiency", "col_efficiency"):
            per_spot[col] = cs[col].to_numpy()
        per_spot["channel_size_factor"] = cs["size_factor"].to_numpy()
        per_spot["channel_masked"] = cs["masked"].to_numpy()
        whole = ("failed", "low", "high")
        channel_flag |= cs["row_status"].isin(whole).to_numpy() \
            | cs["col_status"].isin(whole).to_numpy() | (cs["masked"].to_numpy() > 0)
        summary["channels"] = res["summary"]
        s = res["summary"]
        log(f"channels: {s['channels_flagged']} of {s['channels_assessed']} assessed flagged "
            f"({s['channels_failed']} failed), {s['spots_masked']} spots masked")

    if detect_stripes:
        res = stripe_detection.detect(spots)
        write_table(out_dir / "stripes.tsv", res["stripes"])
        write_table(out_dir / "segments.tsv", res["segments"])
        write_table(out_dir / "local_artifacts.tsv", res["local"])
        ss = res["spots"]
        for col in ("depth_background", "depth_residual", "depth_residual_z", "in_stripe",
                    "in_segment", "local_artifact"):
            per_spot[col] = ss[col].to_numpy()
        channel_flag |= (ss["in_stripe"].to_numpy() > 0) | (ss["in_segment"].to_numpy() > 0) \
            | (ss["local_artifact"].to_numpy() > 0)
        summary["stripes"] = res["summary"]
        s = res["summary"]
        log(f"stripes: {s['stripes_flagged']} channels, {s['segments_flagged']} partial "
            f"stretches, {s['local_artifacts']} local artifacts")

    if detect_leakage:
        res = fragment_sharing.analyse(frags, spots, max_spots_per_site=max_spots_per_site)
        write_table(out_dir / "fragment_sharing_classes.tsv", res["classes"])
        write_table(out_dir / "fragment_sharing_distance.tsv", res["decay"])
        write_table(out_dir / "fragment_sharing_spots.tsv", res["spots"])
        fs = res["spots"]
        for col in ("shared_fragments", "shared_with_related_fraction", "received_from_related",
                    "contamination_score"):
            per_spot[col] = fs[col].to_numpy()
        summary["leakage"] = res["summary"]
        e = res["summary"]["enrichment"]
        log("leakage: shared-fragment enrichment over distant pairs - same row "
            f"{e['same_row']:.2f}, same column {e['same_col']:.2f}, adjacent "
            f"{e['adjacent_same_row']:.2f} / {e['adjacent_same_col']:.2f} / "
            f"{e['adjacent_diagonal']:.2f}")

    if correct:
        model_note = None
        channels = None
        if method == "nb":
            covariates = []
            work = spots.copy()
            if "tissue_overlap" in work.columns and work["tissue_overlap"].notna().all():
                covariates.append("tissue_overlap")
            if "nuclei" in work.columns and work["nuclei"].notna().all():
                work["log_nuclei"] = np.log1p(work["nuclei"].astype(float))
                covariates.append("log_nuclei")
            try:
                fit = correction.fit_channel_model(work, n_basis=n_basis, ridge=ridge,
                                                   covariates=covariates)
                channels = correction.decide(fit["channels"], min_confidence=min_confidence)
                per_spot["model_expected"] = fit["fitted"]
                per_spot["model_pearson_residual"] = fit["pearson_residual"]
                per_spot["model_outlier"] = fit["outlier"]
                summary["model"] = fit["summary"]
            except (ValueError, np.linalg.LinAlgError, FloatingPointError) as exc:
                model_note = (f"the negative-binomial model could not be fitted ({exc}); "
                              f"correction factors come from the robust channel estimates")
                log(f"correction: {model_note}")
        if channels is None:
            if channels_41 is None:
                channels_41 = channel_efficiency(spots, out_dir, bc2_len=bc2_len,
                                                 plot=False)["channels"]
            channels = robust_correction(channels_41)
            method_used = "robust"
        else:
            method_used = "nb"
        write_table(out_dir / "channel_model.tsv", channels)
        factors = correction.spot_factors(spots, channels)
        write_table(out_dir / "correction_factors.tsv", factors)
        per_spot["size_factor"] = factors["size_factor"].to_numpy()
        per_spot["masked"] = factors["masked"].to_numpy()
        per_spot["adjusted_fragments"] = factors["adjusted_fragments"].to_numpy()
        applied = channels[channels["action"] != "none"]
        summary["correction"] = {
            "method": method_used, "note": model_note, "min_confidence": min_confidence,
            "channels_corrected": int((channels["action"] == "corrected").sum()),
            "channels_masked": int((channels["action"] == "masked").sum()),
            "spots_with_factor": int((factors["size_factor"] != 1.0).sum()),
            "spots_masked": int(factors["masked"].sum()),
            "applied": applied[["axis", "index", "efficiency", "confidence", "action"]]
            .to_dict("records"),
        }
        channel_flag |= factors["masked"].to_numpy() > 0
        log(f"correction ({method_used}): {summary['correction']['channels_corrected']} "
            f"channels get a size factor, {summary['correction']['channels_masked']} are masked")

    per_spot["channel_artifact"] = channel_flag.astype(int)
    summary["spots_flagged_channel_artifact"] = int(channel_flag.sum())
    if spots["in_tissue"].notna().any():
        tissue = spots["in_tissue"].fillna(0).to_numpy() > 0
        summary["tissue_spots_flagged_channel_artifact"] = int((channel_flag & tissue).sum())
    write_table(out_dir / SPOT_FILE, per_spot)
    write_json(out_dir / SUMMARY_FILE, summary)
    return {"spots": per_spot, "summary": summary}


def load_summary(out_dir: str | Path) -> dict | None:
    try:
        return json.loads((Path(out_dir) / SUMMARY_FILE).read_text())
    except (OSError, ValueError):
        return None
