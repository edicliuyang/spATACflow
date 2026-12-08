"""Run-level metrics and alerts.

collect_metrics() gathers one flat {key: value} dictionary from whatever a run
has produced (every source is optional); evaluate() compares it with
qc/metrics_registry.csv and returns an alert per registered metric:

    OK | WARN | ERROR | MISSING | NA

MISSING means the metric could not be computed (the step was not run or an
input such as the image or the TSS annotation was not given); it is not a
failure.  NA means the metric does not apply: the spatial, image and artifact
metrics of a library without an array (10x mode).  Thresholds live in the
registry, one row per metric, and can be replaced with `qc.registry` in the
configuration.

Files written by write_outputs():  summary_metrics.json, alarms.json
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

REGISTRY = Path(__file__).resolve().parent / "metrics_registry.csv"


def _load(path: Path) -> dict:
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return {}


def _put(metrics: dict, key: str, value) -> None:
    if value is None:
        return
    try:
        v = float(value)
    except (TypeError, ValueError):
        return
    if v == v and abs(v) != float("inf"):
        metrics[key] = int(v) if isinstance(value, (int, bool)) and not isinstance(value, float) else v


def collect_metrics(outs: str | Path) -> dict:
    """Flat metric dictionary of a run's outs/ directory."""
    outs = Path(outs)
    m: dict = {}

    bc = _load(outs / "barcode_metrics.json")
    if bc:
        _put(m, "total_read_pairs", bc.get("total_reads"))
        _put(m, "valid_barcode_rate", bc.get("valid_barcode_fraction"))
        _put(m, "corrected_barcode_fraction", bc.get("corrected_fraction"))
        if bc.get("platform") == "10x":              # known before any QC has run
            m["array"] = False
        me = bc.get("me") or {}
        _put(m, "me_found_fraction", me.get("found_fraction"))
        _put(m, "suspected_missing_whitelist_blocks",
             len(bc.get("suspected_missing_whitelist_blocks") or []))
        _put(m, "silent_whitelist_blocks",
             len(bc.get("silent_bc2_blocks") or []) + len(bc.get("silent_bc1_blocks") or []))

    al = _load(outs / "alignment_metrics.json")
    stats = al.get("chromap_stats") or {}
    if stats.get("reads"):
        if stats.get("uniquely_mapped_reads") is not None:
            _put(m, "mapping_rate", stats["uniquely_mapped_reads"] / stats["reads"])
        if stats.get("mapped_reads") is not None:
            _put(m, "mapped_rate_any", stats["mapped_reads"] / stats["reads"])

    fr = _load(outs / "fragment_metrics.json")
    if fr:
        pairs = fr.get("pairs_attempted")
        if pairs:
            if fr.get("filtered_mapq") is not None:
                _put(m, "mapq_pass_rate", 1.0 - fr["filtered_mapq"] / pairs)
        _put(m, "mito_frac", fr.get("mito_fraction"))
        _put(m, "duplicate_rate", fr.get("duplicate_rate"))
        _put(m, "unique_fragments", fr.get("output_rows_collapsed"))
        _put(m, "read_pairs_in_fragments", fr.get("effective_fragments"))

    sat = _load(outs / "saturation.json")
    if sat:
        _put(m, "sequencing_saturation", sat.get("sequencing_saturation"))
        _put(m, "estimated_library_size", sat.get("estimated_library_size"))

    lib = _load(outs / "qc" / "qc_metrics.json")
    if lib:
        m.setdefault("unique_fragments", lib.get("fragments"))
        if "duplicate_rate" not in m:
            _put(m, "duplicate_rate", lib.get("duplicate_rate"))
        _put(m, "tss_enrichment_score", lib.get("tss_enrichment_score"))
        _put(m, "nfr_frac", lib.get("nfr_fraction"))
        _put(m, "frip", lib.get("frip"))
        if lib.get("frip_source"):
            m["frip_source"] = lib["frip_source"]
        _put(m, "blacklist_fraction", lib.get("blacklist_fraction"))
        sp = lib.get("spatial") or {}
        if sp.get("array") is False:                 # a library without an array (10x mode)
            m["array"] = False
        if sp.get("tissue_calls"):
            _put(m, "frac_in_tissue", sp.get("fraction_fragments_under_tissue"))
            _put(m, "spot_coverage", sp.get("spot_coverage"))
            _put(m, "tissue_to_background_ratio", sp.get("tissue_to_background_ratio"))
            _put(m, "n_tissue_spots", sp.get("spots_under_tissue"))
            _put(m, "median_frags_per_spot", sp.get("median_fragments_under_tissue"))
        depth = sp.get("morans_i_depth") or {}
        _put(m, "morans_i_depth", depth.get("I"))

    qs = _load(outs / "qc" / "qc_summary.json")
    if qs:
        _put(m, "spots_total", qs.get("spots"))
        _put(m, "spots_kept", qs.get("kept_spots"))
        if qs.get("frip_library") is not None:       # FRiP recomputed with the final peaks
            m["frip"] = qs["frip_library"]
            m["frip_source"] = qs.get("frip_source") or "final"
        if qs.get("spots") and qs.get("kept_spots") is not None:
            tissue = (lib.get("spatial") or {}).get("spots_under_tissue") or qs["spots"]
            _put(m, "kept_fraction_of_tissue_spots", min(qs["kept_spots"] / max(tissue, 1), 1.0))
        med = qs.get("median_over_kept_spots") or {}
        _put(m, "median_frags_per_kept_spot", med.get("fragments"))
        _put(m, "median_tss_per_kept_spot", med.get("tss_enrichment"))
        _put(m, "median_frip_per_kept_spot", med.get("frip"))
        if "median_frags_per_spot" not in m and m.get("array") is not False:
            _put(m, "median_frags_per_spot", (qs.get("median_over_tissue_spots") or {}).get(
                "fragments"))

    art = _load(outs / "artifacts" / "artifact_summary.json")
    if art:
        ch = art.get("channels") or {}
        _put(m, "channels_failed", ch.get("channels_failed"))
        _put(m, "channels_flagged_frac", ch.get("channels_flagged_frac"))
        st = art.get("stripes") or {}
        _put(m, "stripes_flagged", st.get("stripes_flagged"))
        _put(m, "partial_channels", st.get("segments_flagged"))
        lk = art.get("leakage") or {}
        _put(m, "shared_fragment_excess", lk.get("excess_fraction_of_fragments"))
        enr = lk.get("enrichment") or {}
        for key, name in (("same_row", "sharing_enrichment_same_row"),
                          ("same_col", "sharing_enrichment_same_col")):
            _put(m, name, enr.get(key))
        co = art.get("correction") or {}
        _put(m, "channels_corrected", co.get("channels_corrected"))
        _put(m, "channels_masked", co.get("channels_masked"))

    # The optional lane repair: recorded when it was run and still describes the
    # channel calls.  No registry rows, so a run without it reports nothing missing.
    from spatacflow.artifacts import lane_repair

    rep = lane_repair.load_report(outs) or {}
    if rep.get("status") == "repaired" and rep.get("current"):
        _put(m, "lane_repair_lanes_repaired", rep.get("lanes_repaired"))
        _put(m, "lane_repair_lanes_not_repaired", rep.get("lanes_not_repaired"))
        _put(m, "lane_repair_spots_filled", rep.get("spots_imputed"))
        _put(m, "lane_repair_spots_topped_up", rep.get("spots_topped_up"))
        _put(m, "lane_repair_copied_fraction", rep.get("copied_fraction"))

    reg = _load(outs / "spatial" / "registration.json")
    if reg:
        _put(m, "registration_rmse_px", reg.get("rmse_px"))
        _put(m, "um_per_px", (reg.get("transform") or {}).get("pixel_size_um"))

    img = _load(outs / "image_metrics.json")
    for key in ("mean_spot_overlap", "strict_loose_concordance", "artifact_fraction",
                "image_contrast_std", "layout_orientation_gain",
                "image_orientation_unconfirmed"):
        _put(m, key, img.get(key))

    pk = _load(outs / "features" / "features_summary.json")
    if pk:
        _put(m, "peaks", (pk.get("peaks") or {}).get("peaks"))

    an = _load(outs / "analysis" / "analysis_summary.json")
    if an:
        _put(m, "spots_analysed", an.get("spots_analysed"))
        _put(m, "domains", (an.get("clustering") or {}).get("n_domains"))
        support = an.get("domain_support") or {}
        if (support.get("domains") or 0) > 1:        # one domain has nothing to be told from
            _put(m, "domains_with_markers_frac", support.get("fraction_with_markers"))
            _put(m, "domain_chromatin_enrichment", support.get("chromatin_enrichment"))
        sv = an.get("spatial_peaks") or {}
        _put(m, "spatially_variable_peaks", sv.get("spatially_variable"))
        _put(m, "spatially_variable_peaks_passing", sv.get("passing"))
    return {k: v for k, v in m.items() if v is not None}


# ── registry and evaluation ───────────────────────────────────────────────────

def load_registry(path: str | Path | None = None) -> list[dict]:
    with open(path or REGISTRY, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _num(text: str) -> float | None:
    text = (text or "").strip()
    return float(text) if text else None


def format_value(value, unit: str) -> str:
    if value is None:
        return "NA"
    if unit == "%":
        return f"{value * 100:.1f}%"
    if unit == "count":
        return f"{int(round(value)):,}"
    if unit == "fold":
        return f"{value:.1f}×" if value < 100 else f"{value:,.0f}×"
    if unit == "score":
        return f"{value:.2f}"
    return f"{value:.4g}"


ARRAY_CATEGORIES = ("Spatial", "Image", "Artifacts")    # metrics that need an array of spots
# Sequencing metrics of the DBiT read structure: the mosaic end in the barcode
# read, and whitelist blocks that are channels of a chip.  A list of cell
# barcodes is mostly unused by design.
ARRAY_KEYS = ("me_found_fraction", "suspected_missing_whitelist_blocks",
              "silent_whitelist_blocks")


def evaluate(metrics: dict, registry: list[dict]) -> dict:
    """Alert for every registry metric: key -> {value, level, display_name, message, ...}."""
    alarms = {}
    no_array = metrics.get("array") is False
    for row in registry:
        key, unit, name = row["key"], row["unit"], row["display_name"]
        value = metrics.get(key)
        entry = {"value": value, "display_name": name, "category": row.get("category", ""),
                 "unit": unit, "description": row.get("description", ""), "level": "OK"}
        if no_array and (entry["category"] in ARRAY_CATEGORIES or key in ARRAY_KEYS):
            entry.update(value=None, level="NA",
                         message=f"{name} does not apply to a library without an array.")
            alarms[key] = entry
            continue
        if value is None:
            entry.update(level="MISSING", message=f"{name} was not computed.")
            alarms[key] = entry
            continue
        shown = format_value(value, unit)
        entry["formatted"] = shown
        wl, wh = _num(row["warn_low"]), _num(row["warn_high"])
        el, eh = _num(row["error_low"]), _num(row["error_high"])
        kind = row["eval_type"]
        level, message = "OK", f"{name} is {shown}."
        low = kind in ("low_is_bad", "range")
        high = kind in ("high_is_bad", "range")
        if low and el is not None and value < el:
            level, message = "ERROR", f"{name} is {shown}, below {format_value(el, unit)}."
        elif high and eh is not None and value > eh:
            level, message = "ERROR", f"{name} is {shown}, above {format_value(eh, unit)}."
        elif low and wl is not None and value < wl:
            level, message = "WARN", f"{name} is {shown}, below {format_value(wl, unit)}."
        elif high and wh is not None and value > wh:
            level, message = "WARN", f"{name} is {shown}, above {format_value(wh, unit)}."
        entry.update(level=level, message=message)
        alarms[key] = entry
    return alarms


def write_outputs(outs: str | Path, metrics: dict, alarms: dict) -> None:
    outs = Path(outs)
    outs.mkdir(parents=True, exist_ok=True)
    (outs / "summary_metrics.json").write_text(json.dumps(
        {k: (round(v, 6) if isinstance(v, float) else v) for k, v in metrics.items()},
        indent=2) + "\n")
    (outs / "alarms.json").write_text(json.dumps(alarms, indent=2) + "\n")


def run(outs: str | Path, registry: str | Path | None = None, *, log=print) -> tuple[dict, dict]:
    metrics = collect_metrics(outs)
    alarms = evaluate(metrics, load_registry(registry))
    write_outputs(outs, metrics, alarms)
    counts = {lv: sum(1 for a in alarms.values() if a["level"] == lv)
              for lv in ("ERROR", "WARN", "MISSING", "NA")}
    log(f"metrics: {len(metrics)} collected; alerts: {counts['ERROR']} error, "
        f"{counts['WARN']} warning ({counts['MISSING']} not computed"
        + (f", {counts['NA']} not applicable without an array" if counts["NA"] else "") + ")")
    for alarm in alarms.values():
        if alarm["level"] in ("ERROR", "WARN"):
            log(f"  [{alarm['level']}] {alarm['message']}")
    return metrics, alarms


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--outs-dir", required=True, help="the run's outs/ directory")
    ap.add_argument("--registry", default=None, help="alternative metrics_registry.csv")
    args = ap.parse_args(argv)
    run(args.outs_dir, args.registry)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
