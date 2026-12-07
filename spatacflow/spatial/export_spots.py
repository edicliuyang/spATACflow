"""Step 9 — Export tissue positions in SpaceRanger-compatible format.

Reads the cell-assignment arrays produced by spatacflow.spatial.assign_spots and a
barcode whitelist, then writes:

  tissue_positions.csv
      SpaceRanger-exact columns (compatible with Seurat, Squidpy, Scanpy):
        barcode, in_tissue, array_row, array_col,
        pxl_row_in_fullres, pxl_col_in_fullres
      ALL 2500 spots are written (in_tissue = 0 or 1).
      Pixel coordinates are the centre of each spot tile in the original image.

  tissue_barcodes.txt
      One barcode per line (no header), tissue spots only (selected by
      final_mode).  Used internally by spatacflow.spatial.filter_fragments for fragment filtering.

Barcode order
-------------
`whitelist` is the list of barcodes in row-major array order: index
row * n_cols + col (row 0 = top of the image, col 0 = left).  It comes from
barcode_layout.load_layout(), which takes each barcode's position from a
layout file (--layout), else the whitelist's XxY labels, else the whitelist
order; the list is in array order whatever the order of the whitelist file.

Pixel coordinate formula
------------------------
A DBiT axis with n spots is 2n − 1 equal units (spots on the even units, gaps
on the odd ones), so spot r covers units [2r, 2r + 1] and its centre in
full-resolution image pixels is

  pxl_row = (2r + 0.5) × image_h / (2·n_rows − 1)
  pxl_col = (2c + 0.5) × image_w / (2·n_cols − 1)

This is the centre of exactly the pixel block step 6 (spatacflow.spatial.assign_spots)
measures the tissue overlap in.  (spATACpipe versions up to 0.3.0 exported
(2r + 1) × image_h / (2·n_rows) instead, which is up to half a spot away from
that block at the array edges.)

Usage
-----
  python -m spatacflow.spatial.export_spots \\
      --tissue-dir   outs/spatial/ \\
      --whitelist    whitelist.txt \\
      --out-dir      outs/spatial/ \\
      --final-mode   strict \\
      --image-height 10000 \\
      --image-width  10000
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from spatacflow.spatial.barcode_layout import load_layout, spot_center

FINAL_MODES = ("strict", "loose")


def export_under_tissue(
    tissue_dir:   Path,
    whitelist:    list[str],
    out_dir:      Path,
    final_mode:   str = "strict",
    image_h:      int = 0,
    image_w:      int = 0,
) -> dict:
    """Write tissue_positions.csv (all spots) and tissue_barcodes.txt (tissue only).

    Parameters
    ----------
    tissue_dir  : directory containing overlap_fraction.npy,
                  in_tissue_loose.npy, in_tissue_strict.npy
    whitelist   : list of barcodes in row-major array order (n_rows × n_cols)
    out_dir     : directory to write output files
    final_mode  : "strict" or "loose" — which mask defines in_tissue = 1
    image_h     : full-resolution image height in pixels (for pixel coords)
    image_w     : full-resolution image width in pixels (for pixel coords)

    Returns
    -------
    dict with summary statistics.
    """
    if final_mode not in FINAL_MODES:
        raise ValueError(f"final_mode must be one of {FINAL_MODES}, got '{final_mode}'")

    overlap = np.load(tissue_dir / "overlap_fraction.npy")
    loose   = np.load(tissue_dir / "in_tissue_loose.npy")
    strict  = np.load(tissue_dir / "in_tissue_strict.npy")

    # Array shape is taken from the saved arrays (set by step7_assign_cells).
    n_rows, n_cols = overlap.shape
    expected  = n_rows * n_cols
    if len(whitelist) != expected:
        raise ValueError(
            f"Layout has {len(whitelist)} barcodes but the {n_rows}×{n_cols} "
            f"tissue arrays need {expected}."
        )

    selected = strict if final_mode == "strict" else loose

    csv_path = out_dir / "tissue_positions.csv"
    txt_path = out_dir / "tissue_barcodes.txt"

    n_in_tissue = 0
    with open(csv_path, "w", newline="") as csv_fh, \
         open(txt_path, "w") as txt_fh:

        writer = csv.writer(csv_fh, lineterminator="\n")
        # SpaceRanger-exact header
        writer.writerow([
            "barcode", "in_tissue",
            "array_row", "array_col",
            "pxl_row_in_fullres", "pxl_col_in_fullres",
        ])

        for row in range(n_rows):
            for col in range(n_cols):
                barcode    = whitelist[row * n_cols + col]
                in_tissue  = int(selected[row, col])

                # Pixel centre of the spot in the full-resolution image: the
                # middle of the block of pixels step 6 measured (see docstring).
                if image_h > 0 and image_w > 0:
                    pxl_row = round(spot_center(row, n_rows, image_h), 2)
                    pxl_col = round(spot_center(col, n_cols, image_w), 2)
                else:
                    pxl_row = pxl_col = 0.0

                writer.writerow([barcode, in_tissue, row, col, pxl_row, pxl_col])

                if in_tissue:
                    txt_fh.write(barcode + "\n")
                    n_in_tissue += 1

    print(f"[step9] tissue_positions.csv: {n_rows}×{n_cols} grid, "
          f"{expected} spots total, {n_in_tissue} in-tissue ({final_mode} mode)")
    print(f"[step9] CSV : {csv_path}")
    print(f"[step9] TXT : {txt_path}")

    return {
        "final_mode":   final_mode,
        "n_in_tissue":  n_in_tissue,
        "n_total":      expected,
        "csv_path":     str(csv_path),
        "txt_path":     str(txt_path),
    }


def parse_args():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--tissue-dir",    required=True,
                    help="Directory with overlap_fraction.npy / in_tissue_*.npy")
    ap.add_argument("--whitelist",     required=True,
                    help="Barcode whitelist (BC2+BC1 per line; optional ',XxY' position labels)")
    ap.add_argument("--layout",        default=None,
                    help="Explicit layout file (barcode,row,col); overrides the "
                         "whitelist's labels and order")
    ap.add_argument("--out-dir",       default=None,
                    help="Output directory (default: same as --tissue-dir)")
    ap.add_argument("--final-mode",    default="strict", choices=FINAL_MODES,
                    help="Which mask defines in_tissue=1 (default: strict)")
    ap.add_argument("--image-height",  type=int, default=0,
                    help="Full-resolution image height in pixels (for pixel coords)")
    ap.add_argument("--image-width",   type=int, default=0,
                    help="Full-resolution image width in pixels (for pixel coords)")
    return ap.parse_args()


def main():
    args       = parse_args()
    tissue_dir = Path(args.tissue_dir)
    out_dir    = Path(args.out_dir) if args.out_dir else tissue_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    whitelist = load_layout(args.whitelist, args.layout).barcodes_row_major()

    export_under_tissue(
        tissue_dir = tissue_dir,
        whitelist  = whitelist,
        out_dir    = out_dir,
        final_mode = args.final_mode,
        image_h    = args.image_height,
        image_w    = args.image_width,
    )


if __name__ == "__main__":
    main()
