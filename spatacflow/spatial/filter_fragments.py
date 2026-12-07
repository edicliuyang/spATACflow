#!/usr/bin/env python3
"""Step 8 — Join: filter fragments to tissue barcodes.

Reads the cell-assignment arrays saved by spatacflow.spatial.tissue_detection and
the full fragment file, then writes fragments_tissue.tsv.gz containing only
fragments whose barcode is under tissue.

Usage
-----
  python -m spatacflow.spatial.filter_fragments \\
      --tissue-dir  outs/spatial/ \\
      --whitelist   whitelist.txt \\
      --fragments   outs/fragments.tsv.gz \\
      --out-dir     outs/
"""

from __future__ import annotations

import argparse
import gzip
from pathlib import Path

import numpy as np

from spatacflow.spatial.barcode_layout import load_layout


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tissue-dir",  required=True,
                    help="Directory written by spatacflow.spatial.tissue_detection "
                         "(contains overlap_fraction.npy, in_tissue_*.npy, "
                         "tissue_barcodes.txt)")
    ap.add_argument("--whitelist",   required=True,
                    help="Barcode whitelist (BC2+BC1 per line; optional ',XxY' position labels)")
    ap.add_argument("--layout",      default=None,
                    help="Explicit layout file (barcode,row,col); overrides the "
                         "whitelist's labels and order")
    ap.add_argument("--fragments",   required=True,
                    help="outs/fragments.tsv.gz from spatacflow.preprocessing.fragments")
    ap.add_argument("--out-dir",     default=None,
                    help="Output directory for fragments_tissue.tsv.gz "
                         "(default: same as --tissue-dir)")
    ap.add_argument("--use-strict",  action="store_true",
                    help="Filter to strict-threshold spots instead of loose")
    return ap.parse_args()


def filter_fragments(
    tissue_dir:   Path,
    whitelist_path: Path,
    fragments_gz: Path,
    out_dir:      Path,
    *,
    use_strict: bool = False,
    layout_path: Path | None = None,
) -> dict:
    """Stream-filter fragments to tissue barcodes; never loads all fragments into RAM.

    Prefers reading tissue_barcodes.txt written by step9 when available (fastest).
    Falls back to rebuilding the barcode set from numpy arrays + whitelist.

    Returns a dict of summary statistics.
    """
    # ── Build tissue barcode set ──────────────────────────────────────────────
    barcodes_txt = tissue_dir / "tissue_barcodes.txt"
    if barcodes_txt.exists():
        tissue_bcs = set(barcodes_txt.read_text().splitlines())
        tissue_bcs.discard("")
        print(f"[step8] Loaded {len(tissue_bcs)} tissue barcodes from {barcodes_txt}")
    else:
        # Fallback: reconstruct from numpy arrays + barcode layout
        mask_file = "in_tissue_strict.npy" if use_strict else "in_tissue_loose.npy"
        mask = np.load(tissue_dir / mask_file)
        layout = load_layout(whitelist_path, layout_path)
        if mask.shape != layout.shape:
            raise ValueError(
                f"{mask_file} is {mask.shape[0]}×{mask.shape[1]} but the barcode "
                f"layout is {layout.n_rows}×{layout.n_cols}")
        tissue_bcs = {
            layout.barcode_at(r, c)
            for r in range(layout.n_rows)
            for c in range(layout.n_cols)
            if mask[r, c]
        }
        print(f"[step8] Built tissue barcode set: {len(tissue_bcs)} barcodes "
              f"({'strict' if use_strict else 'loose'} mask)")

    # ── Stream-filter fragments ───────────────────────────────────────────────
    out_path = out_dir / "fragments_tissue.tsv.gz"
    n_total = n_written = 0

    with gzip.open(fragments_gz, "rt") as fin, \
         gzip.open(out_path, "wt") as fout:
        for line in fin:
            if line.startswith("#"):          # pass through header/comment lines
                fout.write(line)
                continue
            n_total += 1
            fields = line.split("\t")
            if len(fields) >= 4 and fields[3] in tissue_bcs:
                fout.write(line)
                n_written += 1

    frac = n_written / n_total if n_total else 0.0
    print(f"[step8] Fragments: {n_written:,} / {n_total:,} kept "
          f"({frac:.1%} in tissue) → {out_path}")

    return {
        "fragments_total":   n_total,
        "fragments_tissue":  n_written,
        "frac_in_tissue":    round(frac, 4),
        "tissue_barcodes":   len(tissue_bcs),
        "output":            str(out_path),
    }


def main():
    args       = parse_args()
    tissue_dir = Path(args.tissue_dir)
    out_dir    = Path(args.out_dir) if args.out_dir else tissue_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    stats = filter_fragments(
        tissue_dir    = tissue_dir,
        whitelist_path= Path(args.whitelist),
        fragments_gz  = Path(args.fragments),
        out_dir       = out_dir,
        use_strict    = args.use_strict,
        layout_path   = Path(args.layout) if args.layout else None,
    )

    print("[step8] Complete.")
    return stats


if __name__ == "__main__":
    main()
