"""Interactive run report: outs/web_summary.html.

    python -m spatacflow.reporting.web_summary --outs-dir results/outs [--sample NAME]

One self-contained HTML file with four tabs:

    Overview     headline metrics, sequencing saturation, TSS profile, fragment
                 lengths, alerts
    Spatial QC   per-spot maps (depth, TSS enrichment, FRiP, ...), spot status,
                 flags, the registered image with the spot grid
    Artifacts    channel efficiencies, depth residuals, shared-fragment
                 enrichment and its decay with distance, correction factors,
                 the optional lane repair (measured and repaired depth)
    Analysis     domains on the array and in the embedding, markers, spatially
                 variable peaks, motif activity

The page reads everything from files the pipeline has written; a tab whose
module was not run says so instead of showing empty charts.  plotly.js is
embedded (the file works offline) unless --cdn is given.
"""
from __future__ import annotations

import argparse
import base64
import datetime as _dt
import json
from pathlib import Path

import numpy as np
import pandas as pd

from spatacflow import __version__
from spatacflow.qc import metric_eval

TEMPLATE_DIR = Path(__file__).resolve().parent / "templates"
MAX_CATEGORIES = 8


# ── helpers ───────────────────────────────────────────────────────────────────

def _json(path: Path) -> dict:
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return {}


def _table(path: Path) -> pd.DataFrame | None:
    path = Path(path)
    if not path.exists():
        return None
    try:
        return pd.read_csv(path, sep="\t", na_values=["NA"], dtype={"barcode": str},
                           keep_default_na=True)
    except (OSError, ValueError, pd.errors.EmptyDataError):
        return None


def _clean(obj):
    """JSON-safe: NaN/inf -> None, numpy types -> Python."""
    if isinstance(obj, dict):
        return {str(k): _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _clean(obj.tolist())
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        return float(obj) if np.isfinite(obj) else None
    return obj


def _round(values, digits: int = 4):
    arr = np.asarray(values, dtype=float)
    with np.errstate(invalid="ignore"):
        scale = 10.0 ** digits
        return np.where(np.isfinite(arr), np.round(arr * scale) / scale, np.nan)


def fmt_int(v) -> str:
    return "NA" if v is None else f"{int(round(float(v))):,}"


def fmt_compact(v) -> str:
    if v is None:
        return "NA"
    v = float(v)
    for limit, unit, suffix in ((1e9, 1e9, "B"), (1e6, 1e6, "M"), (1e4, 1e3, "K")):
        if abs(v) >= limit:
            return f"{v / unit:.3g}{suffix}"
    return f"{v:,.0f}"


def fmt_pct(v, digits: int = 1) -> str:
    return "NA" if v is None else f"{float(v) * 100:.{digits}f}%"


def fmt_num(v, digits: int = 2) -> str:
    return "NA" if v is None else f"{float(v):.{digits}f}"


def _grid(spots: pd.DataFrame, values, fill=np.nan, dtype=float) -> np.ndarray:
    n_rows = int(spots["array_row"].max()) + 1
    n_cols = int(spots["array_col"].max()) + 1
    grid = np.full((n_rows, n_cols), fill, dtype=dtype)
    grid[spots["array_row"].to_numpy(dtype=int), spots["array_col"].to_numpy(dtype=int)] = values
    return grid


def _image_uri(path: Path, max_side: int = 1100) -> str | None:
    """A PNG/JPEG as a data URI, downscaled when OpenCV is available."""
    if not path or not Path(path).exists():
        return None
    try:
        import cv2

        img = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if img is not None:
            h, w = img.shape[:2]
            scale = max_side / max(h, w)
            if scale < 1:
                img = cv2.resize(img, (int(w * scale), int(h * scale)),
                                 interpolation=cv2.INTER_AREA)
            ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
            if ok:
                return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode()
    except ImportError:
        pass
    data = Path(path).read_bytes()
    if len(data) > 4_000_000:
        return None
    mime = "image/png" if str(path).lower().endswith(".png") else "image/jpeg"
    return f"data:{mime};base64," + base64.b64encode(data).decode()


# ── sections ──────────────────────────────────────────────────────────────────

def _overview(outs: Path, metrics: dict, alarms: dict, unit: str = "spot") -> dict:
    lib = _json(outs / "qc" / "qc_metrics.json")
    qs = _json(outs / "qc" / "qc_summary.json")
    sat_json = _json(outs / "saturation.json")
    kept = (qs.get("median_over_kept_spots") or {})
    tissue = (qs.get("median_over_tissue_spots") or {})
    med = kept.get("fragments") if kept.get("fragments") is not None else tissue.get("fragments")
    hero = {"label": f"Median unique fragments per kept {unit}"
            if kept.get("fragments") is not None else f"Median unique fragments per {unit}",
            "value": fmt_int(med) if med is not None else "NA",
            "note": (f"{fmt_int(qs.get('kept_spots'))} of {fmt_int(qs.get('spots'))} {unit}s kept "
                     "for analysis") if qs else ""}

    def tile(label, value, note=""):
        return {"label": label, "value": value, "note": note}

    tiles = []
    if metrics.get("total_read_pairs") is not None:
        tiles.append(tile("Read pairs sequenced", fmt_compact(metrics["total_read_pairs"])))
    if metrics.get("unique_fragments") is not None:
        tiles.append(tile("Unique fragments", fmt_compact(metrics["unique_fragments"])))
    if metrics.get("valid_barcode_rate") is not None:
        tiles.append(tile("Valid barcodes", fmt_pct(metrics["valid_barcode_rate"])))
    if metrics.get("mapping_rate") is not None:
        tiles.append(tile("Uniquely mapped", fmt_pct(metrics["mapping_rate"])))
    if metrics.get("sequencing_saturation") is not None:
        tiles.append(tile("Sequencing saturation", fmt_pct(metrics["sequencing_saturation"])))
    elif metrics.get("duplicate_rate") is not None:
        tiles.append(tile("Duplicate rate", fmt_pct(metrics["duplicate_rate"])))
    if metrics.get("tss_enrichment_score") is not None:
        tiles.append(tile("TSS enrichment", fmt_num(metrics["tss_enrichment_score"]),
                          "library-wide"))
    if metrics.get("frip") is not None:
        tiles.append(tile("Fragments in peaks", fmt_pct(metrics["frip"]),
                          f"{metrics.get('frip_source') or lib.get('frip_source') or ''} peaks".strip()))
    if metrics.get("nfr_frac") is not None:
        tiles.append(tile("Nucleosome-free", fmt_pct(metrics["nfr_frac"]), "fragments < 147 bp"))
    if metrics.get("peaks") is not None:
        tiles.append(tile("Peaks", fmt_compact(metrics["peaks"])))

    out = {"hero": hero, "tiles": tiles}
    sat = _table(outs / "saturation.tsv")
    if sat is not None and len(sat):
        obs = sat["extrapolated"].to_numpy() == 0
        out["saturation"] = {
            "read_pairs": sat["read_pairs"].tolist(),
            "saturation": _round(sat["saturation"]).tolist(),
            "unique_fragments": sat["unique_fragments"].round().tolist(),
            "extrapolated": sat["extrapolated"].astype(int).tolist(),
            "observed_read_pairs": float(sat.loc[obs, "read_pairs"].max()) if obs.any() else None,
            "observed_saturation": float(sat.loc[obs, "saturation"].iloc[-1]) if obs.any() else None,
            "library_size": sat_json.get("estimated_library_size"),
            "targets": sat_json.get("read_pairs_for_saturation"),
            "note": sat_json.get("note"),
        }
    tss = _table(outs / "qc" / "tss_profile.tsv")
    if tss is not None and len(tss):
        out["tss_profile"] = {"x": tss["distance"].tolist(),
                              "y": _round(tss["enrichment"], 3).tolist()}
    fl = _table(outs / "qc" / "fragment_lengths.tsv")
    if fl is not None and len(fl):
        fl = fl[fl["length"] <= 800]
        total = max(float(fl["fragments"].sum()), 1.0)
        out["fragment_lengths"] = {"x": fl["length"].tolist(),
                                   "y": _round(fl["fragments"] / total * 100, 4).tolist()}

    groups: dict = {}
    for key, alarm in alarms.items():
        if alarm["level"] in ("MISSING", "NA"):      # NA: does not apply to this library
            continue
        name = alarm["display_name"]
        if unit != "spot":                           # without an array a domain is a cluster
            name = name.replace("Domains", "Clusters")
        groups.setdefault(alarm.get("category") or "Other", []).append({
            "name": name, "value": alarm.get("formatted", ""),
            "level": alarm["level"], "description": alarm.get("description", "")})
    out["metric_groups"] = [{"title": k, "rows": v} for k, v in groups.items()]
    out["not_computed"] = [a["display_name"] for a in alarms.values() if a["level"] == "MISSING"]
    return out


FLAG_LABELS = {"LOW_DEPTH": "Low depth", "LOW_TSS": "Low TSS enrichment", "LOW_FRIP": "Low FRiP",
               "OFF_TISSUE": "Off tissue", "CHANNEL_ARTIFACT": "Channel artifact",
               "CONTAMINATION": "Contamination", "MISSING": "No fragments",
               "HIGH_MITO": "High mitochondrial"}

MAPS = [
    # column, label, kind, transform, digits
    ("fragments", "Unique fragments", "sequential", "log10", 0),
    ("tss_enrichment", "TSS enrichment", "sequential", None, 2),
    ("frip", "Fraction of fragments in peaks", "sequential", None, 3),
    ("duplicate_rate", "Duplicate rate", "sequential", None, 3),
    ("nfr_fraction", "Nucleosome-free fraction", "sequential", None, 3),
    ("tissue_overlap", "Tissue overlap", "sequential", None, 2),
    ("nuclei", "Nuclei per spot", "sequential", None, 0),
    ("local_depth_z", "Depth relative to neighbours (robust z)", "diverging", None, 2),
]


def _maps(table: pd.DataFrame, specs) -> list[dict]:
    out = []
    for col, label, kind, transform, digits in specs:
        if col not in table.columns or not table[col].notna().any():
            continue
        v = table[col].to_numpy(dtype=float)
        shown = v.copy()
        if transform == "log10":
            shown = np.where(v > 0, np.log10(np.maximum(v, 1)), np.nan)
        if transform == "log2":
            shown = np.where(v > 0, np.log2(np.maximum(v, 1e-9)), np.nan)
        finite = shown[np.isfinite(shown)]
        if len(finite) == 0:
            continue
        if kind == "diverging":
            lim = float(np.nanpercentile(np.abs(finite), 99)) or 1.0
            zmin, zmax = -lim, lim
        else:
            zmin = float(np.nanpercentile(finite, 1))
            zmax = float(np.nanpercentile(finite, 99))
            if zmax <= zmin:
                zmin, zmax = float(finite.min()), float(finite.max()) or 1.0
        out.append({"key": col, "label": label, "kind": kind, "transform": transform,
                    "digits": digits, "zmin": zmin, "zmax": zmax,
                    "z": _round(_grid(table, shown), 4).tolist(),
                    "raw": _round(_grid(table, v), 4).tolist()})
    return out


def _spatial(outs: Path, qc: pd.DataFrame | None) -> dict:
    if qc is None or "array_row" not in qc.columns or qc["array_row"].isna().any():
        return {"available": False,
                "reason": "no per-spot QC table with array positions (qc/spot_qc.tsv)"}
    qs = _json(outs / "qc" / "qc_summary.json")
    lib = _json(outs / "qc" / "qc_metrics.json")
    spatial = lib.get("spatial") or {}
    out = {"available": True, "n_rows": int(qc["array_row"].max()) + 1,
           "n_cols": int(qc["array_col"].max()) + 1,
           "barcodes": _grid(qc, qc["barcode"].to_numpy(), fill="", dtype=object).tolist(),
           "maps": _maps(qc, MAPS)}
    if "flags" in qc.columns:
        keep = qc["keep"].to_numpy() > 0 if "keep" in qc.columns else qc["pass"].to_numpy() > 0
        clean = qc["pass"].to_numpy() > 0
        off = np.zeros(len(qc), dtype=bool)
        for col in ("flag_off_tissue", "flag_missing"):
            if col in qc.columns:
                off |= qc[col].to_numpy() > 0
        status = np.where(off, 0, np.where(~keep, 1, np.where(clean, 3, 2)))
        out["status"] = {
            "z": _grid(qc, status, fill=-1, dtype=int).tolist(),
            "flags": _grid(qc, qc["flags"].fillna("").to_numpy(), fill="", dtype=object).tolist(),
            "labels": ["Off tissue or no fragments", "Excluded by QC",
                       "Kept, with an artifact flag", "Kept, no flag"],
            "counts": [int((status == k).sum()) for k in range(4)],
        }
        counts = qs.get("flag_counts") or {}
        out["flag_counts"] = [{"flag": FLAG_LABELS.get(k, k.replace("_", " ").capitalize()),
                               "n": int(v)} for k, v in counts.items() if k != "PASS"]
        out["not_evaluated"] = qs.get("not_evaluated") or []
        out["exclude_flags"] = qs.get("exclude_flags") or []
        out["thresholds"] = qs.get("thresholds") or {}
    frag = qc["fragments"].fillna(0).to_numpy()
    tissue_calls = bool(spatial.get("tissue_calls"))
    in_t = qc["in_tissue"].fillna(0).to_numpy() > 0 if tissue_calls else np.ones(len(qc), bool)

    def ranks(values):
        v = np.sort(values[values > 0])[::-1]
        if len(v) == 0:
            return {"x": [], "y": []}
        pick = np.unique(np.round(np.geomspace(1, len(v), min(len(v), 250))).astype(int)) - 1
        return {"x": (pick + 1).tolist(), "y": v[pick].tolist()}

    out["knee"] = {"tissue_calls": tissue_calls, "tissue": ranks(frag[in_t]),
                   "off": ranks(frag[~in_t]) if tissue_calls else None}
    tiles = []
    if tissue_calls:
        tiles.append({"label": "Spots under tissue", "value": fmt_int(spatial.get("spots_under_tissue")),
                      "note": f"of {fmt_int(spatial.get('spots'))} on the array"})
        if spatial.get("fraction_fragments_under_tissue") is not None:
            tiles.append({"label": "Fragments under tissue",
                          "value": fmt_pct(spatial["fraction_fragments_under_tissue"]), "note": ""})
        if spatial.get("tissue_to_background_ratio") is not None:
            tiles.append({"label": "Tissue / background depth",
                          "value": f"{spatial['tissue_to_background_ratio']:.1f}×", "note": ""})
    if qs.get("kept_spots") is not None:
        tiles.append({"label": "Spots kept for analysis", "value": fmt_int(qs["kept_spots"]),
                      "note": ""})
    depth = spatial.get("morans_i_depth") or {}
    if depth.get("I") is not None:
        tiles.append({"label": "Moran's I of depth", "value": fmt_num(depth["I"]),
                      "note": "spatial autocorrelation of fragments per spot"})
    out["tiles"] = tiles
    reg = _json(outs / "spatial" / "registration.json")
    if reg:
        tr = reg.get("transform") or {}
        rows = [["Mode", str(reg.get("mode", ""))], ["Model", str(reg.get("model", ""))]]
        if tr.get("pixel_size_um") is not None:
            rows.append(["Pixel size", f"{tr['pixel_size_um']:.3f} µm"])
        if tr.get("rotation_deg") is not None:
            rows.append(["Rotation", f"{tr['rotation_deg']:.2f}°"])
        if reg.get("rmse_px") is not None:
            rows.append(["Landmark RMSE", f"{reg['rmse_px']:.2f} px"])
        if reg.get("fallback"):
            rows.append(["Note", str(reg["fallback"])])
        checks = [{"level": c.get("level", "ok"), "message": c.get("message", "")}
                  for c in (reg.get("qa") or {}).get("checks", []) if c.get("level") != "ok"]
        out["registration"] = {"rows": rows, "checks": checks}
    for name in ("grid_overlay.png", "tissue_lowres_image.png", "tissue_hires_image.png"):
        uri = _image_uri(outs / "spatial" / name)
        if uri:
            out["image"] = {"uri": uri, "name": name}
            break
    return out


SHARING_LABELS = {
    "adjacent_same_row": "Adjacent, same row", "adjacent_same_col": "Adjacent, same column",
    "adjacent_diagonal": "Adjacent, diagonal", "same_row": "Same row, not adjacent",
    "same_col": "Same column, not adjacent", "distant": "Unrelated (reference)",
}


def _lane_repair(outs: Path) -> dict | None:
    """The optional lane-repair step: what was filled and the depth of the
    array before and after.  None when the step was not run."""
    from spatacflow.artifacts import lane_repair as lr

    report = lr.load_report(outs)
    if not report:
        return None
    status = report.get("status", "")
    message = str(report.get("message") or "")
    out: dict = {"status": status, "current": bool(report.get("current")),
                 "message": message[:1].upper() + message[1:],
                 "note": str(report.get("note") or ""),
                 "folder": lr.OUT_DIRNAME, "lanes": [], "outlines": []}
    if lr.FRAGMENTS_FILE in (report.get("outputs") or {}):
        out["file"] = f"{lr.OUT_DIRNAME}/{lr.FRAGMENTS_FILE}"
    for lane in report.get("lanes") or []:
        word = "Row" if lane.get("axis") == "row" else "Column"
        stretch = lane.get("start") is not None
        name = f"{word} {lane.get('index')}"
        if stretch:
            name += f", positions {lane['start']}–{lane['end']}"
        if not lane.get("filled"):
            treatment = "Not repaired"
        else:
            treatment = "Filled" if lane.get("need") == "dead" else "Topped up"
        donors = ", ".join(f"{d['index']} ({d['weight']:.2f})" for d in lane.get("donors") or [])
        out["lanes"].append({
            "lane": name, "status": str(lane.get("status") or ""), "treatment": treatment,
            "efficiency": lane.get("efficiency"), "observed": lane.get("observed_efficiency"),
            "donors": f"{word.lower()}s {donors}" if donors else "",
            "filled": lane.get("spots_imputed"), "topped_up": lane.get("spots_topped_up"),
            "as_measured": (lane.get("spots_kept_measured") or 0) + (lane.get("spots_not_repaired") or 0),
            "copied": lane.get("fragments_copied"),
            "reason": str(lane.get("reason") or lane.get("note") or ""),
        })
        out["outlines"].append({"axis": lane.get("axis"), "index": lane.get("index"),
                                "start": lane.get("start"), "end": lane.get("end"),
                                "filled": bool(lane.get("filled"))})
    if status != "repaired":
        return out
    out["tile"] = {
        "label": "Lanes repaired",
        "value": f"{fmt_int(report.get('lanes_repaired', 0))} of "
                 f"{fmt_int(report.get('lanes_selected', 0))}",
        "note": f"in an extra fragment file; {fmt_int(report.get('spots_imputed', 0))} spots "
                f"filled, {fmt_int(report.get('spots_topped_up', 0))} topped up"}
    if not out["current"]:
        return out
    # depth before and after on one scale; the tables describe the same array
    spots = _table(outs / "artifacts" / lr.SPOT_TABLE)
    table = _table(outs / lr.OUT_DIRNAME / lr.TABLE_FILE)
    if (spots is None or table is None or "repaired_fragments" not in table.columns
            or not {"barcode", "array_row", "array_col", "fragments"} <= set(spots.columns)):
        return out
    measured = spots["fragments"].to_numpy(dtype=float)
    after = spots["barcode"].map(table.drop_duplicates("barcode").set_index("barcode")
                                 ["repaired_fragments"]).to_numpy(dtype=float)
    repaired = np.where(np.isfinite(after), after, measured)
    shown = [np.where(v > 0, np.log10(np.maximum(v, 1)), np.nan) for v in (measured, repaired)]
    finite = np.concatenate([s[np.isfinite(s)] for s in shown])
    if len(finite) == 0:
        return out
    zmin, zmax = float(np.percentile(finite, 1)), float(np.percentile(finite, 99))
    if zmax <= zmin:
        zmin, zmax = float(finite.min()), float(finite.max()) or 1.0
    out["maps"] = [
        {"key": key, "label": label, "kind": "sequential", "transform": "log10", "digits": 0,
         "zmin": zmin, "zmax": zmax, "z": _round(_grid(spots, z), 4).tolist(),
         "raw": _round(_grid(spots, raw), 4).tolist()}
        for key, label, z, raw in (("measured", "Measured fragments", shown[0], measured),
                                   ("repaired", "Fragments after lane repair", shown[1], repaired))]
    return out


def _artifacts(outs: Path, qc: pd.DataFrame | None) -> dict:
    adir = outs / "artifacts"
    summary = _json(adir / "artifact_summary.json")
    if not summary:
        return {"available": False, "reason": "the artifact module was not run "
                                               "(artifacts/artifact_summary.json is missing)"}
    out: dict = {"available": True}
    ch = summary.get("channels") or {}
    st = summary.get("stripes") or {}
    lk = summary.get("leakage") or {}
    co = summary.get("correction") or {}
    tiles = []
    if ch:
        tiles.append({"label": "Channels flagged", "value": fmt_int(ch.get("channels_flagged", 0)),
                      "note": f"of {fmt_int(ch.get('channels_assessed', 0))} assessed; "
                              f"{fmt_int(ch.get('channels_failed', 0))} failed"})
    if st:
        tiles.append({"label": "Partly failed channels", "value": fmt_int(st.get("segments_flagged", 0)),
                      "note": f"{fmt_int(st.get('local_artifacts', 0))} local artifacts"})
    if lk.get("excess_fraction_of_fragments") is not None:
        tiles.append({"label": "Excess shared fragments",
                      "value": fmt_pct(lk["excess_fraction_of_fragments"], 2),
                      "note": "of all fragments; candidate leakage"})
    if co:
        tiles.append({"label": "Channels with a correction factor",
                      "value": fmt_int(co.get("channels_corrected", 0)),
                      "note": f"{fmt_int(co.get('channels_masked', 0))} masked; method {co.get('method')}"})
    out["tiles"] = tiles

    cq = _table(adir / "channel_qc.tsv")
    model = _table(adir / "channel_model.tsv")
    if cq is not None and len(cq):
        if model is not None and len(model):
            cq = cq.merge(model[["axis", "index", "efficiency", "confidence", "action"]].rename(
                columns={"efficiency": "model_efficiency", "confidence": "model_confidence"}),
                on=["axis", "index"], how="left")
        channels = {}
        for axis in ("row", "col"):
            part = cq[cq["axis"] == axis].sort_values("index")
            if len(part) == 0:
                continue
            channels[axis] = {
                "index": part["index"].astype(int).tolist(),
                "barcode": part["channel_barcode"].fillna("").astype(str).tolist(),
                "status": part["status"].fillna("").astype(str).tolist(),
                "efficiency": _round(part["efficiency"]).tolist(),
                "median_fragments": _round(part["median_fragments"], 1).tolist(),
                "model_efficiency": _round(part["model_efficiency"]).tolist()
                if "model_efficiency" in part else None,
                "action": part["action"].fillna("").astype(str).tolist()
                if "action" in part else None,
            }
        out["channels"] = channels
        flagged = cq[(cq["status"].fillna("ok") != "ok")
                     | (cq.get("action", pd.Series("none", index=cq.index)).fillna("none") != "none")]
        rows = []
        for r in flagged.sort_values(["axis", "index"]).itertuples():
            rows.append({
                "channel": f"{'Row' if r.axis == 'row' else 'Column'} {int(r.index)}",
                "barcode": "" if pd.isna(r.channel_barcode) else str(r.channel_barcode),
                "status": str(r.status),
                "efficiency": None if pd.isna(r.efficiency) else float(r.efficiency),
                "model_efficiency": None if pd.isna(getattr(r, "model_efficiency", np.nan))
                else float(r.model_efficiency),
                "confidence": None if pd.isna(getattr(r, "model_confidence", np.nan))
                else float(r.model_confidence),
                "action": str(getattr(r, "action", "") or ""),
            })
        out["channel_table"] = rows

    spots = _table(adir / "spot_artifacts.tsv")
    if spots is not None and len(spots) and "array_row" in spots.columns:
        specs = [("depth_residual_z", "Depth residual after removing the smooth background (robust z)",
                  "diverging", None, 2),
                 ("size_factor", "Channel correction factor (log2)", "diverging", "log2", 3),
                 ("contamination_score", "Excess shared fragments per spot (share of its fragments)",
                  "sequential", None, 3)]
        out["maps"] = _maps(spots, specs)
        out["n_rows"] = int(spots["array_row"].max()) + 1
        out["n_cols"] = int(spots["array_col"].max()) + 1

    classes = _table(adir / "fragment_sharing_classes.tsv")
    if classes is not None and len(classes):
        out["sharing"] = [{"class": SHARING_LABELS.get(r["class"], r["class"]),
                           "key": r["class"],
                           "enrichment": None if pd.isna(r["enrichment"]) else float(r["enrichment"]),
                           "ci_low": None if pd.isna(r["ci_low"]) else float(r["ci_low"]),
                           "ci_high": None if pd.isna(r["ci_high"]) else float(r["ci_high"]),
                           "spot_pairs": int(r["spot_pairs"]),
                           "shared": int(r["shared_fragment_pairs"])}
                          for _, r in classes.iterrows()]
    decay = _table(adir / "fragment_sharing_distance.tsv")
    if decay is not None and len(decay):
        out["decay"] = {axis: {"x": part["distance"].astype(int).tolist(),
                               "y": _round(part["enrichment"], 3).tolist()}
                        for axis, part in decay.groupby("axis")}
    rec = lk.get("recurrent_sites") or {}
    out["leakage_summary"] = {
        "fraction_shared": lk.get("fraction_of_fragments_shared"),
        "excess": lk.get("excess_fraction_of_fragments"),
        "recurrent_sites": rec.get("sites"), "recurrent_fragments": rec.get("fragments"),
        "tissue_received": lk.get("tissue_received_fraction"),
        "off_tissue_received": lk.get("off_tissue_received_fraction"),
        "max_spots_per_site": lk.get("max_spots_per_site"),
    }
    mod = summary.get("model") or {}
    out["model"] = {"description": mod.get("model"), "theta": mod.get("theta"),
                    "dispersion": mod.get("pearson_dispersion"),
                    "converged": mod.get("converged"), "spots_used": mod.get("spots_used"),
                    "method": co.get("method"), "note": co.get("note"),
                    "min_confidence": co.get("min_confidence")}
    repair = _lane_repair(outs)
    if repair:
        out["lane_repair"] = repair
        if repair.get("tile") and repair["current"]:
            tiles.append(repair["tile"])
    return out


def _analysis(outs: Path, unit: str = "spot") -> dict:
    adir = outs / "analysis"
    summary = _json(adir / "analysis_summary.json")
    spots = _table(adir / "spots.tsv")
    if not summary or spots is None:
        return {"available": False, "reason": "the analysis module was not run "
                                               "(analysis/analysis_summary.json is missing)"}
    label = summary.get("marker_labels", "domain")
    an = spots[spots["analysed"] > 0].copy()
    an[label] = an[label].astype(str).str.replace(r"\.0$", "", regex=True)
    sizes = an[label].value_counts()
    names = sorted(sizes.index, key=lambda v: (0, int(v)) if v.isdigit() else (1, v))
    shown = names[:MAX_CATEGORIES]
    code = {n: i + 1 for i, n in enumerate(shown)}            # 0 = not analysed, 9 = other
    other = len(names) > MAX_CATEGORIES
    codes = an[label].map(lambda v: code.get(v, MAX_CATEGORIES + 1)).to_numpy()
    out: dict = {"available": True, "label_name": label.replace("_", " "),
                 "labels": shown + (["Other"] if other else []),
                 "n_domains": len(names)}
    has_array = "array_row" in spots.columns and spots["array_row"].notna().all()
    if has_array:
        grid = np.zeros((int(spots["array_row"].max()) + 1, int(spots["array_col"].max()) + 1),
                        dtype=int)
        grid[an["array_row"].to_numpy(dtype=int), an["array_col"].to_numpy(dtype=int)] = codes
        out["grid"] = grid.tolist()
        centroids = []
        for name in shown:
            part = an[an[label] == name]
            if len(part):
                # the spot of the domain nearest its centroid: a label that sits on the domain
                cr, cc = part["array_row"].mean(), part["array_col"].mean()
                k = ((part["array_row"] - cr) ** 2 + (part["array_col"] - cc) ** 2).idxmin()
                centroids.append({"label": name, "row": int(part.loc[k, "array_row"]),
                                  "col": int(part.loc[k, "array_col"])})
        out["centroids"] = centroids
    if {"umap_1", "umap_2"} <= set(an.columns) and an["umap_1"].notna().any():
        out["umap"] = {"x": _round(an["umap_1"], 3).tolist(), "y": _round(an["umap_2"], 3).tolist(),
                       "code": codes.tolist(), "method": summary.get("embedding_method", "umap")}
    mp = _table(adir / "marker_peaks.tsv")
    mg = _table(adir / "marker_genes.tsv")
    n_peaks = summary.get("marker_peaks") or {}
    n_genes = (summary.get("gene_activity") or {}).get("marker_genes") or {}
    rows = []
    for name in names:
        top = ""
        if mg is not None and len(mg):
            part = mg[mg["group"].astype(str) == name]
            top = ", ".join(part["feature"].astype(str).head(6))
        rows.append({"domain": name, "spots": int(sizes[name]),
                     "marker_peaks": n_peaks.get(name), "marker_genes": n_genes.get(name),
                     "top_genes": top})
    out["domains"] = rows
    cl = summary.get("clustering") or {}
    red = summary.get("reduction") or {}
    sv = summary.get("spatial_peaks") or {}
    array = unit == "spot"
    group = "Domains" if array else "Clusters"       # without an array a domain is a cluster
    tiles = [{"label": f"{unit.capitalize()}s analysed",
              "value": fmt_int(summary.get("spots_analysed")),
              "note": str(summary.get("spot_selection", "")).replace("spots", f"{unit}s")},
             {"label": group, "value": fmt_int(len(names)),
              "note": cl.get("domain_method", "") if array else str(cl.get("method") or "")},
             {"label": "Peaks", "value": fmt_compact(summary.get("peaks")),
              "note": f"{fmt_compact(red.get('features_used'))} used for the embedding"}]
    if sv.get("spatially_variable") is not None:
        tiles.append({"label": "Spatially variable peaks", "value": fmt_compact(sv["spatially_variable"]),
                      "note": (f"{fmt_int(sv.get('screened_out', 0))} marked by the artifact screen"
                               if "screened_out" in sv else "")})
    coh = cl.get("domain_coherence") or {}
    support = summary.get("domain_support") or {}
    if (support.get("domains") or 0) > 1:
        # array neighbours share a domain by construction (the array graph is an input), so
        # that share says nothing; whether domains differ in accessibility does
        tiles.append({"label": f"{group} with marker peaks",
                      "value": f"{support.get('domains_with_markers', 0)} of {support['domains']}",
                      "note": f"at least {support.get('min_marker_peaks', 10)} marker peaks"})
    elif coh.get("same_label_fraction") is not None:
        tiles.append({"label": "Neighbours in the same domain",
                      "value": fmt_pct(coh["same_label_fraction"]),
                      "note": f"{fmt_pct(coh.get('expected_by_chance'))} expected by chance"})
    out["tiles"] = tiles
    out["domain_note"] = _domain_note(support, coh, array=array)
    out["clustering"] = {"method": cl.get("method"), "resolution": cl.get("resolution"),
                         "spatial_weight": cl.get("spatial_weight"),
                         "n_clusters": cl.get("n_clusters"),
                         "ari": cl.get("cluster_domain_ari"),
                         "dropped_components": red.get("dropped_components")}
    svt = _table(adir / "spatial_peaks.tsv")
    if svt is not None and len(svt):
        top = svt[svt["spatially_variable"].astype(str).str.lower() == "true"].head(15)
        out["spatial_top"] = [{"feature": r["feature"], "morans_i": float(r["morans_i"]),
                               "padj": float(r["padj"]),
                               "frac_spots": float(r["frac_spots"]),
                               "screen": str(r.get("screen", "") or "")}
                              for _, r in top.iterrows()]
        out["spatial_summary"] = sv
    if mp is not None and len(mp):
        out["marker_top"] = [{"domain": str(r["group"]), "feature": r["feature"],
                              "log2fc": float(r["log2fc"]), "padj": float(r["padj"]),
                              "frac_in": float(r["frac_in"]), "frac_out": float(r["frac_out"])}
                             for _, r in mp.groupby("group", sort=False).head(3).iterrows()]
    motifs = summary.get("motifs") or {}
    mv = _table(adir / "motif_variability.tsv")
    out["motifs"] = {"run": bool(motifs.get("run")), "reason": motifs.get("reason"),
                     "top": [] if mv is None else
                     [{"motif": str(r["motif"]), "variability": float(r["variability"]),
                       "padj": (float(r["padj"]) if "padj" in mv.columns
                                and pd.notna(r["padj"]) else None),
                       "peaks": int(r["peaks_with_motif"])} for _, r in mv.head(12).iterrows()]}
    return out


def _domain_note(support: dict, coherence: dict, *, array: bool = True) -> str:
    """A sentence for the report when the domains are not backed by the chromatin signal."""
    weak = support.get("domains_without_markers") or []
    if not weak or (support.get("domains") or 0) < 2:
        return ""
    names = ", ".join(weak[:-1]) + (" and " if len(weak) > 1 else "") + weak[-1]
    if not array:
        return (f"Cluster{'s' if len(weak) > 1 else ''} {names} "
                f"{'have' if len(weak) > 1 else 'has'} fewer than "
                f"{support.get('min_marker_peaks', 10)} marker peaks: no accessibility difference "
                "separates such a cluster from the other barcodes at these thresholds, so it may "
                "be a split of the clustering resolution and not a distinct chromatin state.")
    text = (f"Domain{'s' if len(weak) > 1 else ''} {names} "
            f"{'have' if len(weak) > 1 else 'has'} fewer than "
            f"{support.get('min_marker_peaks', 10)} marker peaks.")
    text += (" No accessibility difference separates such a domain from the other spots, so "
             "read it as a patch of the section that the array graph held together, not as a "
             "region of distinct chromatin state")
    if coherence.get("same_label_fraction") is not None:
        text += (f" ({fmt_pct(coherence['same_label_fraction'], 0)} of neighbouring spot pairs "
                 "share a domain, which the array graph alone can produce)")
    return text + ". analysis.spatial_weight: 0 shows what the chromatin signal alone supports."


# ── assembling and rendering ──────────────────────────────────────────────────

def collect(outs: str | Path, *, sample_id: str | None = None,
            registry: str | Path | None = None) -> dict:
    """Everything the report shows, as one JSON-safe dictionary."""
    outs = Path(outs)
    info = _json(outs / "run_info.json")
    metrics = metric_eval.collect_metrics(outs)
    alarms = metric_eval.evaluate(metrics, metric_eval.load_registry(registry))
    qc = _table(outs / "qc" / "spot_qc.tsv")
    if qc is None:
        qc = _table(outs / "qc" / "spot_metrics.tsv")
    alerts = [{"level": a["level"], "name": a["display_name"], "message": a["message"],
               "description": a.get("description", "")}
              for a in alarms.values() if a["level"] in ("ERROR", "WARN")]
    alerts.sort(key=lambda a: 0 if a["level"] == "ERROR" else 1)
    # a library without an array (10x mode): barcodes are not spots and the array tabs go
    array = (_json(outs / "qc" / "qc_metrics.json").get("spatial") or {}).get("array") is not False
    unit = "spot" if array else "barcode"
    data = {
        "meta": {"sample_id": sample_id or info.get("sample_id") or outs.resolve().parent.name,
                 "version": __version__,
                 "generated": _dt.datetime.now().strftime("%Y-%m-%d %H:%M"),
                 "chemistry": info.get("chemistry"), "reference": info.get("reference"),
                 "geometry": info.get("geometry"), "stages": info.get("stages"),
                 "array": array, "unit": unit},
        "alerts": alerts,
        "overview": _overview(outs, metrics, alarms, unit),
        "spatial": _spatial(outs, qc),
        "artifacts": _artifacts(outs, qc),
        "analysis": _analysis(outs, unit),
    }
    return _clean(data)


def _plotly_js(cdn: bool) -> tuple[str, str]:
    """(inline script, script src): exactly one of them is non-empty."""
    if not cdn:
        try:
            from plotly.offline import get_plotlyjs

            return get_plotlyjs(), ""
        except ImportError:
            pass
    try:
        from plotly.offline.offline import get_plotlyjs_version

        version = get_plotlyjs_version()
    except ImportError:
        version = "2.35.2"
    return "", f"https://cdn.plot.ly/plotly-{version}.min.js"


def render(data: dict, out_html: str | Path, *, cdn: bool = False) -> Path:
    from jinja2 import Environment, FileSystemLoader, select_autoescape

    env = Environment(loader=FileSystemLoader(str(TEMPLATE_DIR)),
                      autoescape=select_autoescape(["html", "j2"]),
                      trim_blocks=True, lstrip_blocks=True)
    inline, src = _plotly_js(cdn)
    payload = json.dumps(data, separators=(",", ":"), allow_nan=False).replace("</", "<\\/")
    html = env.get_template("web_summary.html.j2").render(
        data=data, payload=payload, plotly_inline=inline, plotly_src=src)
    out_html = Path(out_html)
    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(html, encoding="utf-8")
    return out_html


def build(outs: str | Path, out_html: str | Path | None = None, *, sample_id: str | None = None,
          registry: str | Path | None = None, cdn: bool = False, log=print) -> Path:
    outs = Path(outs)
    data = collect(outs, sample_id=sample_id, registry=registry)
    path = render(data, out_html or outs / "web_summary.html", cdn=cdn)
    log(f"report: {path} ({path.stat().st_size / 1e6:.1f} MB)")
    return path


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--outs-dir", required=True, help="the run's outs/ directory")
    ap.add_argument("--out", default=None, help="output HTML (default: <outs>/web_summary.html)")
    ap.add_argument("--sample", default=None)
    ap.add_argument("--registry", default=None)
    ap.add_argument("--cdn", action="store_true",
                    help="load plotly.js from its CDN instead of embedding it")
    args = ap.parse_args(argv)
    build(args.outs_dir, args.out, sample_id=args.sample, registry=args.registry, cdn=args.cdn)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
