#!/usr/bin/env python3
"""
spatacflow.spatial.image_metrics — Image-track QC metrics and diagnostic plots.

Reads (all from tissue-dir unless noted):
  cell_diagnostics.json       grid geometry, overlap stats, tissue spot counts
  detector_diagnostics.json   per-detector signal means
  seed_diagnostics.json       artifact coverage, foreground class counts
  preprocess_diagnostics.json image contrast stats
  overlap_fraction.npy        (N, N) per-spot tissue pixel fraction
  in_tissue_strict.npy        (N, N) bool strict mask       (optional)
  in_tissue_loose.npy         (N, N) bool loose mask        (optional)
  <outs>/barcode_counts.tsv or <outs>/fragments.tsv.gz
                                        (optional, for concordance scatter)
  tissue_positions.csv        per-spot in_tissue and array position
                                        (optional, for the orientation check)
  <whitelist> [+ layout file]           (optional, for barcode → spot mapping)

Writes:
  <outs>/image_metrics.json       computed image QC metrics (machine-readable),
                                  including the orientation check
  <outs>/overlap_histogram.png    per-spot overlap fraction histogram
  <outs>/concordance_scatter.png  overlap_fraction vs. fragments/spot

Orientation check
-----------------
The image says which array positions are under tissue; the sequencing says
which barcodes have many fragments.  If the image shows the chip the way the
barcode layout describes it, the two agree.  Step 4 (tissue detection, see
spatial/orientation.py) measures that agreement before it assigns barcodes and
uses the image turned or mirrored when that clearly fits better; what it did is
in <tissue-dir>/orientation.json and is copied into image_metrics.json
(orientation_decision, image_orientation_unconfirmed).

check_orientation() repeats the measurement on the finished tissue table
(Pearson r between in_tissue and log(1 + unique fragments) over all spots, for
the table as it is and for every other way the image could be turned).  After
an automatic re-orientation it confirms the result; with --orientation fixed,
or for a tissue detection made by an earlier version, a clearly better fit
under another orientation is reported as a mismatch, with what to rerun.  A
symmetric tissue section cannot tell some orientations apart; those are listed
as not distinguishable.  Spots in failed channels (channel QC,
channel_factors.csv) are left out: a dead channel has no fragments whatever
lies under it.  The thresholds (ORIENT_*) are provisional.

<outs> is --outs-dir (default <run_dir>/outs).  Barcode positions come from
spatial/barcode_layout.py (the whitelist's labels or order, or --layout), so any
array shape works as long as it matches overlap_fraction.npy.

Usage:
  python -m spatacflow.spatial.image_metrics \\
    --tissue-dir <TISSUE_OUT> \\
    --run-dir    <run_dir> \\
    [--outs-dir  <outs_dir>] \\
    [--whitelist <whitelist.txt>] [--layout <layout.csv>]
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path


from spatacflow.spatial.barcode_layout import (  # noqa: E402
    compare_tissue_positions, load_layout, read_tissue_positions,
)
from spatacflow.preprocessing.fragment_counts import load_barcode_counts  # noqa: E402
from spatacflow.spatial.orientation import (  # noqa: E402,F401  (re-exported: the measurement lives there)
    ORIENT_MIN_R, ORIENT_MIN_SPOTS, ORIENT_MISMATCH_GAIN, ORIENT_TIE, ORIENTATIONS,
    compose_keys, operation_name, operation_text, orientation_flags, read_decision,
    score_orientations, unconfirmed_level,
)

# matplotlib and numpy are imported lazily inside plot functions so that
# compute_metrics() (and its unit tests) can run without these heavy deps.


# ── metric computation ────────────────────────────────────────────────────────

def compute_metrics(tissue_dir: Path) -> dict:
    """
    Read diagnostic JSONs and derive the 7 image QC metric values.
    Returns a dict with only the keys that could be computed (missing sources omitted).
    """
    metrics: dict = {}

    # cell_diagnostics ─────────────────────────────────────────────────────────
    p = tissue_dir / "cell_diagnostics.json"
    if p.exists():
        try:
            d = json.loads(p.read_text())
            n_strict = d.get("n_tissue_strict")
            n_loose  = d.get("n_tissue_loose")
            n_total  = d.get("n_total_spots", 2500)
            mean_ov  = d.get("mean_overlap")

            if n_strict is not None:
                metrics["n_tissue_spots_strict"] = int(n_strict)
            if n_strict is not None and n_total:
                metrics["tissue_fraction_of_grid"] = round(n_strict / n_total, 4)
            if mean_ov is not None:
                metrics["mean_spot_overlap"] = round(float(mean_ov), 4)
            if n_strict is not None and n_loose and n_loose > 0:
                metrics["strict_loose_concordance"] = round(n_strict / n_loose, 4)
        except Exception as e:
            print(f"[image_qc] Warning: could not parse cell_diagnostics.json: {e}",
                  file=sys.stderr)

    # seed_diagnostics ─────────────────────────────────────────────────────────
    p = tissue_dir / "seed_diagnostics.json"
    if p.exists():
        try:
            d = json.loads(p.read_text())
            af = d.get("artifact_frac")
            if af is not None:
                metrics["artifact_fraction"] = round(float(af), 4)
        except Exception as e:
            print(f"[image_qc] Warning: could not parse seed_diagnostics.json: {e}",
                  file=sys.stderr)

    # preprocess_diagnostics ───────────────────────────────────────────────────
    p = tissue_dir / "preprocess_diagnostics.json"
    if p.exists():
        try:
            d = json.loads(p.read_text())
            std = d.get("final_std")
            if std is not None:
                metrics["image_contrast_std"] = round(float(std), 4)
        except Exception as e:
            print(f"[image_qc] Warning: could not parse preprocess_diagnostics.json: {e}",
                  file=sys.stderr)

    # detector_diagnostics ─────────────────────────────────────────────────────
    # combined_mean is on a [0, 3] scale (sum of three [0,1] detectors)
    p = tissue_dir / "detector_diagnostics.json"
    if p.exists():
        try:
            d = json.loads(p.read_text())
            cm = d.get("combined_mean")
            if cm is not None:
                metrics["detector_combined_mean"] = round(float(cm), 4)
        except Exception as e:
            print(f"[image_qc] Warning: could not parse detector_diagnostics.json: {e}",
                  file=sys.stderr)

    return metrics


# ── overlap histogram ─────────────────────────────────────────────────────────

def plot_overlap_histogram(tissue_dir: Path, out_path: Path) -> bool:
    """
    Histogram of per-spot overlap fractions, coloured by threshold zone.
    Returns True on success, False if overlap_fraction.npy is absent.
    """
    npy_path = tissue_dir / "overlap_fraction.npy"
    if not npy_path.exists():
        return False

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    try:
        overlap = np.load(npy_path).flatten()   # (N*N,)
    except Exception as e:
        print(f"[image_qc] Cannot load overlap_fraction.npy: {e}", file=sys.stderr)
        return False

    # Read thresholds from cell_diagnostics if available
    loose_t  = 0.20
    strict_t = 0.40
    p = tissue_dir / "cell_diagnostics.json"
    if p.exists():
        try:
            d = json.loads(p.read_text())
            loose_t  = d.get("loose_threshold",  loose_t)
            strict_t = d.get("strict_threshold", strict_t)
        except Exception:
            pass

    bins = np.linspace(0, 1, 21)   # 20 bins

    fig, ax = plt.subplots(figsize=(6, 4))

    # Split and colour by zone: background / loose-only / strict
    colors   = ["#9e9e9e", "#ff9f0a", "#34c759"]
    labels   = ["Not in tissue", "Loose only", "Strict tissue"]
    masks    = [
        overlap < loose_t,
        (overlap >= loose_t) & (overlap < strict_t),
        overlap >= strict_t,
    ]

    bottoms = np.zeros(len(bins) - 1)
    bar_handles = []
    for mask, color, label in zip(masks, colors, labels):
        vals = overlap[mask]
        counts, _ = np.histogram(vals, bins=bins)
        bars = ax.bar(
            bins[:-1], counts, width=np.diff(bins),
            align="edge", color=color, alpha=0.85,
            label=f"{label} (n={mask.sum():,})",
            bottom=bottoms,
        )
        bar_handles.append(bars)
        bottoms = bottoms + counts

    # Threshold lines
    ax.axvline(loose_t,  color="#ff9f0a", linewidth=1.6,
               linestyle="--", label=f"Loose  = {loose_t:.2f}")
    ax.axvline(strict_t, color="#34c759", linewidth=1.6,
               linestyle="--", label=f"Strict = {strict_t:.2f}")

    ax.set_xlabel("Overlap fraction (tissue pixels / spot area)", fontsize=9)
    ax.set_ylabel("Number of spots",                             fontsize=9)
    ax.set_title("Per-Spot Overlap Fraction Distribution",       fontsize=10, fontweight="bold")
    ax.set_xlim(0, 1)
    ax.legend(fontsize=7.5, loc="upper center", framealpha=0.8)
    ax.tick_params(labelsize=8)

    n_strict = int((overlap >= strict_t).sum())
    n_total  = len(overlap)
    ax.text(0.98, 0.97,
            f"Strict in-tissue: {n_strict:,} / {n_total:,} ({n_strict/n_total*100:.1f}%)",
            transform=ax.transAxes, ha="right", va="top",
            fontsize=7.5, color="#1d1d1f",
            bbox=dict(facecolor="white", alpha=0.7, edgecolor="none", pad=3))

    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[image_qc] overlap_histogram.png written to {out_path}")
    return True


# ── concordance scatter ───────────────────────────────────────────────────────

def plot_concordance_scatter(
    tissue_dir:    Path,
    outs_dir:      Path,
    whitelist_path: Path | None,
    out_path:      Path,
    layout_path:   Path | None = None,
) -> bool:
    """
    Scatter plot: per-spot overlap fraction (image) vs. log10(unique fragments + 1)
    (sequencing).  Returns True on success, False if prerequisites are absent.
    """
    npy_path = tissue_dir / "overlap_fraction.npy"

    if not npy_path.exists() or whitelist_path is None:
        return False
    if not whitelist_path.exists():
        return False

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    import numpy as np

    try:
        overlap = np.load(npy_path)   # (N, N)
    except Exception as e:
        print(f"[image_qc] Cannot load overlap_fraction.npy: {e}", file=sys.stderr)
        return False

    if overlap.ndim != 2:
        print(f"[image_qc] overlap_fraction.npy is not a 2-D grid "
              f"(shape={overlap.shape}) — skipping concordance scatter", file=sys.stderr)
        return False

    # Optional: strict/loose masks for colour coding
    strict_mask = np.zeros(overlap.shape, dtype=bool)
    loose_mask  = np.zeros(overlap.shape, dtype=bool)
    for fname, arr in [("in_tissue_strict.npy", strict_mask),
                       ("in_tissue_loose.npy",  loose_mask)]:
        p = tissue_dir / fname
        if p.exists():
            try:
                loaded = np.load(p)
                arr[:] = loaded.astype(bool)
            except Exception:
                pass

    try:
        layout = load_layout(whitelist_path, layout_path)
    except Exception as e:
        print(f"[image_qc] Cannot load barcode layout: {e}", file=sys.stderr)
        return False
    if layout.shape != tuple(overlap.shape):
        print(f"[image_qc] barcode layout is {layout.n_rows}×{layout.n_cols} but "
              f"overlap_fraction.npy is {overlap.shape[0]}×{overlap.shape[1]} — "
              f"skipping concordance scatter", file=sys.stderr)
        return False
    bc_map = layout.positions()

    try:
        barcode_counts, source = load_barcode_counts(outs_dir)
    except Exception as e:
        print(f"[image_qc] Cannot read fragment counts: {e}", file=sys.stderr)
        return False
    if not barcode_counts:
        return False
    print(f"[image_qc] Fragments per barcode read from {source}")
    frag_counts = {bc: unique for bc, (unique, _reads) in barcode_counts.items()}

    # Build arrays: one point per whitelist barcode
    ov_vals: list[float] = []
    fc_vals: list[float] = []
    color_codes: list[str] = []

    for bc, (r, c) in bc_map.items():
        ov = float(overlap[r, c])
        fc = frag_counts.get(bc, 0)
        ov_vals.append(ov)
        fc_vals.append(float(np.log10(fc + 1)))
        if strict_mask[r, c]:
            color_codes.append("#34c759")     # green: strict tissue
        elif loose_mask[r, c]:
            color_codes.append("#ff9f0a")     # orange: loose only
        else:
            color_codes.append("#9e9e9e")     # grey: not tissue

    ov_arr = np.array(ov_vals)
    fc_arr = np.array(fc_vals)

    # Pearson r for strict-tissue spots only
    strict_idx = np.array([i for i, c in enumerate(color_codes) if c == "#34c759"])
    r_text = ""
    if len(strict_idx) >= 10:
        ov_s = ov_arr[strict_idx]
        fc_s = fc_arr[strict_idx]
        if ov_s.std() > 0 and fc_s.std() > 0:
            r_val = float(np.corrcoef(ov_s, fc_s)[0, 1])
            r_text = f"r = {r_val:.3f} (strict tissue, n={len(strict_idx):,})"

    # ── plot ──────────────────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(6, 5))

    # Draw grey and orange first (background), then green on top
    for color, zorder, size in [("#9e9e9e", 1, 8), ("#ff9f0a", 2, 10), ("#34c759", 3, 10)]:
        idx = [i for i, c in enumerate(color_codes) if c == color]
        if idx:
            ax.scatter(ov_arr[idx], fc_arr[idx],
                       c=color, s=size, alpha=0.55, linewidths=0, zorder=zorder)

    # Legend proxies
    patches = [
        mpatches.Patch(color="#34c759", label="Strict tissue"),
        mpatches.Patch(color="#ff9f0a", label="Loose only"),
        mpatches.Patch(color="#9e9e9e", label="Not in tissue"),
    ]
    ax.legend(handles=patches, fontsize=7.5, loc="upper left", framealpha=0.8)

    if r_text:
        ax.text(0.98, 0.04, r_text,
                transform=ax.transAxes, ha="right", va="bottom",
                fontsize=7.5, color="#1d1d1f",
                bbox=dict(facecolor="white", alpha=0.75, edgecolor="none", pad=3))

    ax.set_xlabel("Overlap fraction (image signal)",         fontsize=9)
    ax.set_ylabel("log₁₀(unique fragments + 1) per spot",   fontsize=9)
    ax.set_title("Image–Sequencing Concordance per Spot",   fontsize=10, fontweight="bold")
    ax.set_xlim(-0.02, 1.02)
    ax.tick_params(labelsize=8)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[image_qc] concordance_scatter.png written to {out_path}")
    return True


# ── orientation check ─────────────────────────────────────────────────────────

# The measurement itself (ORIENTATIONS, score_orientations, the thresholds)
# lives in spatial/orientation.py, which step 4 uses to decide how the image
# is used.  What follows is the report on the finished tissue table.


def failed_channel_barcodes(outs_dir: Path) -> set[str]:
    """Barcodes of the spots in failed (dead) channels, from channel QC.

    Read from <outs>/channel_factors.csv; empty when that file is missing.
    Channel QC works from the fragment counts alone, so this set does not depend
    on where the barcodes are placed on the image.
    """
    path = Path(outs_dir) / "channel_factors.csv"
    if not path.exists():
        return set()
    try:
        with open(path, newline="") as fh:
            return {rec["barcode"] for rec in csv.DictReader(fh)
                    if "failed" in (rec.get("row_status"), rec.get("col_status"))}
    except (OSError, KeyError, csv.Error):
        return set()


def check_orientation(tissue_dir: Path, outs_dir: Path, whitelist_path: Path | None,
                      layout_path: Path | None = None) -> dict:
    """Compare the tissue mask with the fragment map (see the module docstring).

    Returns a report with
      status   "supported"      the configured layout fits best, by a clear margin
               "inconclusive"   another orientation fits about as well (symmetric
                                tissue, or weak signal); see not_distinguishable
               "mismatch"       another orientation fits clearly better
               "not_assessed"   inputs missing or too few spots; see reason
      r_as_configured, best_alternative, best_alternative_r,
      best_alternative_flags, gain, not_distinguishable, orientations
      spots_excluded            spots in failed channels, left out of every r
      positions_match_layout    False when tissue_positions.csv was written with
                                another barcode layout than the one given here
    """
    positions_path = tissue_dir / "tissue_positions.csv"
    if whitelist_path is None or not Path(whitelist_path).exists():
        return {"status": "not_assessed", "reason": "no whitelist given"}
    if not positions_path.exists():
        return {"status": "not_assessed", "reason": "tissue_positions.csv not found"}
    try:
        layout = load_layout(whitelist_path, layout_path)
        positions = read_tissue_positions(positions_path)
        barcode_counts, _source = load_barcode_counts(outs_dir)
    except Exception as exc:
        return {"status": "not_assessed", "reason": f"could not read the inputs: {exc}"}
    if not barcode_counts:
        return {"status": "not_assessed", "reason": "no fragment counts found"}

    n_rows, n_cols = layout.shape
    tissue = [[0] * n_cols for _ in range(n_rows)]
    seen = 0
    for rec in positions.values():
        r, c = rec.get("array_row"), rec.get("array_col")
        if r is None or c is None or not (0 <= r < n_rows and 0 <= c < n_cols):
            continue
        seen += 1
        tissue[r][c] = 1 if rec.get("in_tissue") == "1" else 0
    if seen != n_rows * n_cols:
        return {"status": "not_assessed",
                "reason": f"tissue_positions.csv places {seen:,} spots on a "
                          f"{n_rows}x{n_cols} layout ({n_rows * n_cols:,} spots)"}

    counts = {bc: unique for bc, (unique, _reads) in barcode_counts.items()}
    report = score_orientations(layout, tissue, counts,
                                exclude=failed_channel_barcodes(outs_dir))
    alt = report.get("best_alternative")
    if alt:      # the same orientation, said as what would be done to the image
        report["best_alternative_image_op"] = operation_name(alt)
        report["best_alternative_image_text"] = operation_text(alt)
    diff = compare_tissue_positions(layout, positions)
    report["positions_match_layout"] = diff["n_different"] == 0
    if diff["n_different"]:
        report["positions_mismatch_example"] = diff["example"]
    return report


def describe_alternative(key: str, decision: dict | None) -> tuple[str, str]:
    """An orientation the check found, said for the image as SUPPLIED.

    The check compares orientations of the image as the run USED it, and
    --orientation refers to the image as supplied.  The two differ when step 4
    turned the image.  Returns (value for --orientation, phrase for a message).
    """
    used_key = (decision or {}).get("orientation_key") or "as_configured"
    if used_key == "as_configured":
        return operation_name(key), f"the image {operation_text(key)}"
    key = compose_keys(used_key, key)
    if key == "as_configured":
        return "fixed", "the image as supplied"
    return operation_name(key), f"the supplied image {operation_text(key)}"


def print_orientation(report: dict, decision: dict | None = None) -> None:
    """Log the check.  `decision` is what step 4 did with the image (None for a
    tissue detection made before the image was checked against the fragments)."""
    status = report.get("status")
    if decision:
        print(f"[image_qc] image orientation (step 4): {decision.get('message')}")
    if report.get("positions_match_layout") is False:
        print("[image_qc] WARNING: tissue_positions.csv was written with a different "
              "barcode layout than this run uses "
              f"({report.get('positions_mismatch_example', '')}). The tissue barcode "
              "list is out of date: rerun with --start-from 4.", file=sys.stderr)
    if status == "not_assessed":
        print(f"[image_qc] orientation check not run: {report.get('reason')}")
        return
    r_cfg = report["r_as_configured"]
    alt = report.get("best_alternative")
    op, alt_desc = describe_alternative(alt, decision) if alt else ("", "")
    alt_txt = (f"; best other orientation: {alt_desc} "
               f"(r = {report['best_alternative_r']:.3f})" if alt else "")
    left_out = report.get("spots_excluded") or 0
    left_txt = f" ({left_out:,} spots in failed channels left out)" if left_out else ""
    print(f"[image_qc] orientation check: tissue table vs fragment map, r = {r_cfg:.3f} "
          f"with the image as used{alt_txt}{left_txt}")
    if status == "supported":
        print("[image_qc] orientation check: the image as used fits best")
    elif status == "inconclusive":
        tied = "; ".join(describe_alternative(k, decision)[1]
                         for k in report.get("not_distinguishable", []))
        best_r = max([v for v in (report.get("orientations") or {}).values()
                      if v is not None] or [r_cfg])
        why = (f"the image as used cannot be told apart from: {tied}"
               if tied and best_r >= ORIENT_MIN_R
               else "the tissue spot table and the fragment map barely agree in any "
                    f"orientation (best r = {best_r:.3f})")
        print(f"[image_qc] orientation check inconclusive: {why}")
    else:
        print("[image_qc] WARNING: the fragment map fits the tissue image better with "
              f"{alt_desc} (r = {report['best_alternative_r']:.3f}) than with the image "
              f"as this run used it (r = {r_cfg:.3f}). The image is probably not the way "
              "round the barcode layout describes the chip, so the tissue barcodes are "
              "not the spots under the tissue.", file=sys.stderr)
        outcome = (decision or {}).get("outcome")
        if outcome == "suspected":
            print("[image_qc]   Step 4 did not turn the image: the difference is below "
                  "the thresholds for acting. Look at orientation_maps.png in the tissue "
                  f"directory; to use the image turned, rerun with --orientation {op} "
                  "--start-from 4", file=sys.stderr)
        elif decision:
            print(f"[image_qc]   This run used --orientation {decision.get('requested')}. "
                  f"Rerun with --orientation auto (or {op}) --start-from 4",
                  file=sys.stderr)
        else:
            print("[image_qc]   Rerun with --start-from 4: the image is then checked "
                  "against the fragment map and turned (--orientation auto, the default)",
                  file=sys.stderr)
        print("[image_qc]   If the image is right and the chip is laid out differently, "
              "describe the chip instead: python spatial/barcode_layout.py --whitelist "
              "<whitelist> [--layout <current layout>] --make-layout layout.csv "
              f"{report['best_alternative_flags']}, then rerun with --layout layout.csv "
              "--start-from 4", file=sys.stderr)


# ── entry point ───────────────────────────────────────────────────────────────

def run(tissue_dir: Path, run_dir: Path, whitelist_path: Path | None,
        outs_dir: Path | None = None, layout_path: Path | None = None) -> dict:
    if outs_dir is None:
        outs_dir = run_dir / "outs"
    outs_dir.mkdir(parents=True, exist_ok=True)

    # Compute metrics ──────────────────────────────────────────────────────────
    metrics = compute_metrics(tissue_dir)

    if not metrics:
        print("[image_qc] Warning: no diagnostic JSONs found — image_metrics.json will be empty",
              file=sys.stderr)

    # Orientation check ────────────────────────────────────────────────────────
    orientation = check_orientation(tissue_dir, outs_dir, whitelist_path, layout_path)
    metrics["orientation_check"] = orientation
    if orientation.get("status") != "not_assessed":
        # How much better another orientation fits; 0 when none does.
        metrics["layout_orientation_gain"] = (
            max(0.0, orientation["gain"])
            if (orientation.get("best_alternative_r") or 0) >= ORIENT_MIN_R else 0.0)

    # What step 4 did with the image, and how sure the run is of it:
    # 0 settled, 1 not confirmed, 2 re-oriented although two orientations fit.
    decision = read_decision(tissue_dir)
    if orientation.get("best_alternative"):
        # The best other orientation, said for the image as supplied (the report
        # and --orientation refer to that one, the check to the image as used).
        op, phrase = describe_alternative(orientation["best_alternative"], decision)
        orientation["best_alternative_supplied_op"] = op
        orientation["best_alternative_described"] = phrase
    if decision is not None:
        metrics["orientation_decision"] = decision
        metrics["image_orientation_unconfirmed"] = unconfirmed_level(decision)
    else:
        metrics["image_orientation_unconfirmed"] = int(
            orientation.get("status") in ("inconclusive", "not_assessed"))

    out_json = outs_dir / "image_metrics.json"
    out_json.write_text(json.dumps(metrics, indent=2))
    print(f"[image_qc] image_metrics.json written to {out_json}")
    for k, v in metrics.items():
        if k not in ("orientation_check", "orientation_decision"):
            print(f"[image_qc]   {k}: {v}")
    print_orientation(orientation, decision)

    # Overlap histogram ────────────────────────────────────────────────────────
    plot_overlap_histogram(tissue_dir, outs_dir / "overlap_histogram.png")

    # Concordance scatter ──────────────────────────────────────────────────────
    plot_concordance_scatter(
        tissue_dir    = tissue_dir,
        outs_dir      = outs_dir,
        whitelist_path = whitelist_path,
        out_path      = outs_dir / "concordance_scatter.png",
        layout_path   = layout_path,
    )

    return metrics


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--tissue-dir", required=True,
                    help="Tissue detection output directory (TISSUE_OUT)")
    ap.add_argument("--run-dir",    required=True,
                    help="Per-run directory (containing outs/ by default)")
    ap.add_argument("--outs-dir",   default=None,
                    help="Sequencing output directory (default: <run-dir>/outs)")
    ap.add_argument("--whitelist",  default=None,
                    help="Barcode whitelist (as given to the run): barcode positions for the "
                         "concordance scatter and the orientation check")
    ap.add_argument("--layout",     default=None,
                    help="Explicit layout file (barcode,row,col), if the run used one")
    args = ap.parse_args()

    tissue_dir     = Path(args.tissue_dir)
    run_dir        = Path(args.run_dir)
    outs_dir       = Path(args.outs_dir) if args.outs_dir else None
    whitelist_path = Path(args.whitelist) if args.whitelist else None

    if not tissue_dir.exists():
        print(f"[image_qc] tissue-dir not found: {tissue_dir}", file=sys.stderr)
        sys.exit(1)

    run(tissue_dir, run_dir, whitelist_path, outs_dir,
        Path(args.layout) if args.layout else None)


if __name__ == "__main__":
    main()
