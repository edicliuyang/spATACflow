"""Step 12 — Manual override of tissue spot calls.

Allows adding or removing individual spots from the tissue mask after
automatic detection (step7).  The override is specified in a plain CSV
file — no GUI needed.

Override file format  (overrides.csv)
--------------------------------------
    row,col,action
    5,10,remove
    12,3,add
    0,49,remove

  action = "add"    : force spot (row, col) to in-tissue
  action = "remove" : force spot (row, col) to out-of-tissue

  - Rows or cols outside the array raise an error.
  - Duplicate entries for the same spot: last entry wins.
  - "add" for an already-in-tissue spot is a no-op (and vice versa).

After applying overrides the script:
  1. Saves updated in_tissue_strict.npy / in_tissue_loose.npy
  2. Rewrites tissue_positions.csv and tissue_barcodes.txt
     (using the stored overlap_fraction — manually added spots keep
      their computed overlap value even if it was below the threshold)
  3. Writes overrides_applied.json — a log of every change made
  4. Re-runs step11 to regenerate dotmap_overlay / standalone / heatmap

Input
-----
--tissue-dir     : directory with in_tissue_*.npy + overlap_fraction.npy
                   + cell_diagnostics.json + tissue_positions.csv
--overrides      : override CSV file (row, col, action)
--image          : slide image (forwarded to step11); image_oriented.png of
                   the tissue directory when the run used the image turned
--final-mode     : which mask to update and re-export (strict | loose)
                   default: strict
--out-dir        : output directory (default: same as --tissue-dir)

Output
------
<out-dir>/in_tissue_strict.npy     (or in_tissue_loose.npy) — updated
<out-dir>/tissue_positions.csv     — re-written
<out-dir>/tissue_barcodes.txt      — re-written
<out-dir>/overrides_applied.json   — change log
<out-dir>/dotmap_overlay.png       — re-rendered by step11
<out-dir>/dotmap_standalone.png    — re-rendered by step11
<out-dir>/heatmap_overlay.png      — re-rendered by step11
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from spatacflow.spatial.barcode_layout import load_layout
from spatacflow.spatial.orientation import DECISION_FILE, ORIENTED_IMAGE_FILE, read_decision
from spatacflow.spatial.export_spots import export_under_tissue
from spatacflow.spatial.overlay import plot_filtered_grid

FINAL_MODES = ("strict", "loose")


# ---------------------------------------------------------------------------
# Override loader
# ---------------------------------------------------------------------------

def _load_overrides(override_path: Path, n_rows: int, n_cols: int) -> list[dict]:
    """Parse override CSV.  Returns list of {row, col, action} dicts."""
    overrides = []
    with open(override_path, newline="") as fh:
        reader = csv.DictReader(fh)
        required = {"row", "col", "action"}
        if not required.issubset(set(reader.fieldnames or [])):
            raise ValueError(
                f"Override CSV must have columns: {required}. "
                f"Found: {reader.fieldnames}"
            )
        for i, row in enumerate(reader, start=2):
            r = int(row["row"])
            c = int(row["col"])
            a = row["action"].strip().lower()
            if not (0 <= r < n_rows and 0 <= c < n_cols):
                raise ValueError(
                    f"Line {i}: row={r}, col={c} out of range "
                    f"(rows 0-{n_rows - 1}, cols 0-{n_cols - 1})"
                )
            if a not in ("add", "remove"):
                raise ValueError(f"Line {i}: action must be 'add' or 'remove', got '{a}'")
            overrides.append({"row": r, "col": c, "action": a})
    return overrides


# ---------------------------------------------------------------------------
# Apply overrides
# ---------------------------------------------------------------------------

def apply_overrides(
    tissue_dir:  Path,
    overrides:   list[dict],
    final_mode:  str,
    out_dir:     Path,
    whitelist:   list[str],
    image_h:     int = 0,
    image_w:     int = 0,
) -> dict:
    """Mutate the tissue mask and rewrite spot files.

    Returns a change-log dict.
    """
    npy_name  = f"in_tissue_{final_mode}.npy"
    mask      = np.load(tissue_dir / npy_name).copy()   # bool (50, 50)
    overlap   = np.load(tissue_dir / "overlap_fraction.npy")

    changes   = []
    no_ops    = []

    for ov in overrides:
        r, c, action = ov["row"], ov["col"], ov["action"]
        current = bool(mask[r, c])
        want    = (action == "add")

        if current == want:
            no_ops.append({"row": r, "col": c, "action": action, "status": "no-op"})
            continue

        mask[r, c] = want
        changes.append({
            "row":    r,
            "col":    c,
            "action": action,
            "overlap_fraction": float(overlap[r, c]),
        })

    print(f"[step12] Overrides applied: {len(changes)} changed, {len(no_ops)} no-ops.")

    # Save updated mask
    np.save(str(out_dir / npy_name), mask)

    # Re-export spot files via step9
    export_under_tissue(
        tissue_dir=out_dir,
        whitelist=whitelist,
        out_dir=out_dir,
        final_mode=final_mode,
        image_h=image_h,
        image_w=image_w,
    )

    # Write change log
    log = {
        "final_mode":    final_mode,
        "n_changed":     len(changes),
        "n_no_ops":      len(no_ops),
        "changes":       changes,
        "no_ops":        no_ops,
    }
    log_path = out_dir / "overrides_applied.json"
    with open(log_path, "w") as fh:
        json.dump(log, fh, indent=2)
    print(f"[step12] Change log: {log_path}")

    return log


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--tissue-dir",  required=True,
                    help="Directory with .npy arrays and cell_diagnostics.json")
    ap.add_argument("--overrides",   required=True,
                    help="Override CSV file (row, col, action)")
    ap.add_argument("--whitelist",   required=True,
                    help="Barcode whitelist (BC2+BC1 per line; optional ',XxY' position labels)")
    ap.add_argument("--layout",      default=None,
                    help="Explicit layout file (barcode,row,col), if the run used one")
    ap.add_argument("--image",       required=True,
                    help="Original slide image (forwarded to step11 for re-render)")
    ap.add_argument("--final-mode",  default="strict", choices=FINAL_MODES,
                    help="Which mask to update (default: strict)")
    ap.add_argument("--out-dir",     default=None,
                    help="Output directory (default: same as --tissue-dir)")
    return ap.parse_args()


def main():
    args       = parse_args()
    tissue_dir = Path(args.tissue_dir)
    out_dir    = Path(args.out_dir) if args.out_dir else tissue_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    # Copy unchanged .npy files to out_dir if out_dir != tissue_dir, and the
    # record of how the image was used (the tables keep that frame).
    if out_dir != tissue_dir:
        for fname in ("overlap_fraction.npy", "in_tissue_loose.npy",
                      "in_tissue_strict.npy", "cell_diagnostics.json", DECISION_FILE):
            src = tissue_dir / fname
            dst = out_dir / fname
            if src.exists() and not dst.exists():
                dst.write_bytes(src.read_bytes())

    mask_shape = np.load(tissue_dir / f"in_tissue_{args.final_mode}.npy", mmap_mode="r").shape
    if len(mask_shape) != 2:
        raise ValueError(f"Expected a 2-D tissue mask, got shape {mask_shape}")
    n_rows, n_cols = int(mask_shape[0]), int(mask_shape[1])

    layout = load_layout(args.whitelist, args.layout)
    if layout.shape != (n_rows, n_cols):
        raise ValueError(
            f"Tissue mask is {n_rows}×{n_cols} but the barcode layout is "
            f"{layout.n_rows}×{layout.n_cols}")
    whitelist = layout.barcodes_row_major()

    overrides = _load_overrides(Path(args.overrides), n_rows, n_cols)
    print(f"[step12] Loaded {len(overrides)} override(s) from {args.overrides}")

    import cv2
    image = cv2.imread(str(args.image))
    if image is None:
        raise FileNotFoundError(f"Cannot read image: {args.image}")
    image_h, image_w = image.shape[:2]

    # A run that used the image turned or mirrored wrote its tables for that
    # frame: the image to give here is its image_oriented.png.
    decision = read_decision(tissue_dir) or {}
    oriented = tissue_dir / ORIENTED_IMAGE_FILE
    if decision.get("reoriented") and Path(args.image).resolve() != oriented.resolve():
        print(f"[step12] WARNING: tissue detection used the image "
              f"{decision.get('operation_text')}; the spot positions refer to "
              f"{oriented}, not to {args.image}. Pass that file as --image.")

    apply_overrides(
        tissue_dir=tissue_dir,
        overrides=overrides,
        final_mode=args.final_mode,
        out_dir=out_dir,
        whitelist=whitelist,
        image_h=image_h,
        image_w=image_w,
    )

    # Re-render dotmap with updated spots
    print("\n[step12] Re-rendering dotmap via step11 ...")
    plot_filtered_grid(
        image_path=Path(args.image),
        spots_csv=out_dir / "tissue_positions.csv",
        tissue_dir=out_dir,
        out_dir=out_dir,
    )

    print("\n[step12] Done.")


if __name__ == "__main__":
    main()
