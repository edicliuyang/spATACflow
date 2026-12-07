#!/usr/bin/env python3
"""Step 10 — Filter raw count matrix to under-tissue spots.

Reads the raw peak × barcode count matrix (10x MEX or CSV) and filters
columns to only those barcodes present in tissue_barcodes.txt.

Input
-----
--under-tissue   : tissue_barcodes.txt produced by step9
--matrix         : raw matrix — either:
                     MEX directory  (contains matrix.mtx, barcodes.tsv, features.tsv)
                     CSV file       (rows=features, cols=barcodes; header row = barcode IDs,
                                     first column = feature IDs)
--out-dir        : output directory (default: tissue_output)

Output
------
<out-dir>/filtered_matrix.csv
    Dense wide matrix: rows = features, columns = tissue barcodes.
    First column header is "feature".

<out-dir>/filtered_mex/
    matrix.mtx    — sparse MEX matrix (features × tissue barcodes)
    barcodes.tsv  — tissue barcodes, one per line
    features.tsv  — tab-separated feature table (id, name, type)
                    preserved from input; compatible with ArchR / Seurat.

Notes
-----
- The raw matrix can come from any producer (CellRanger, ArchR, snapATAC,
  custom peak-counting) as long as its barcode IDs match the whitelist
  used in step9 exactly.
- Tissue barcodes not found in the raw matrix trigger a warning but do not
  abort the run; missing barcodes are simply skipped.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import scipy.io
import scipy.sparse


# ---------------------------------------------------------------------------
# Loaders
# ---------------------------------------------------------------------------

def _load_mex(matrix_dir: Path):
    """Load a 10x MEX directory.

    Returns
    -------
    mat       : scipy.sparse.csc_matrix, shape (n_features, n_barcodes)
    barcodes  : list[str]
    features  : list[list[str]]  — each inner list is one tab-split row
    """
    mtx_path      = matrix_dir / "matrix.mtx"
    barcodes_path = matrix_dir / "barcodes.tsv"
    features_path = matrix_dir / "features.tsv"

    for p in (mtx_path, barcodes_path, features_path):
        if not p.exists():
            raise FileNotFoundError(f"MEX file not found: {p}")

    mat = scipy.io.mmread(str(mtx_path)).tocsc()   # features × barcodes

    barcodes = [b.strip() for b in barcodes_path.read_text().splitlines() if b.strip()]

    features = []
    for line in features_path.read_text().splitlines():
        if line.strip():
            features.append(line.strip().split("\t"))

    if mat.shape != (len(features), len(barcodes)):
        raise ValueError(
            f"MEX shape mismatch: matrix={mat.shape}, "
            f"features={len(features)}, barcodes={len(barcodes)}"
        )

    print(f"[step10] Loaded MEX: {mat.shape[0]} features × {mat.shape[1]} barcodes "
          f"({mat.nnz:,} non-zeros)")
    return mat, barcodes, features


def _load_csv(csv_path: Path):
    """Load a dense CSV (header row = barcodes, first col = feature IDs).

    Returns
    -------
    mat       : scipy.sparse.csc_matrix
    barcodes  : list[str]
    features  : list[list[str]]  — [[feature_id, feature_id, "Peaks"], ...]
    """
    with open(csv_path, newline="") as fh:
        reader   = csv.reader(fh)
        header   = next(reader)
        barcodes = header[1:]   # skip feature-name column header
        feature_ids = []
        rows = []
        for row in reader:
            feature_ids.append(row[0])
            rows.append([float(v) for v in row[1:]])

    mat      = scipy.sparse.csc_matrix(np.array(rows, dtype=np.float32))
    features = [[fid, fid, "Peaks"] for fid in feature_ids]

    print(f"[step10] Loaded CSV: {mat.shape[0]} features × {mat.shape[1]} barcodes")
    return mat, barcodes, features


# ---------------------------------------------------------------------------
# Main filter function
# ---------------------------------------------------------------------------

def filter_matrix(
    under_tissue_path: Path,
    matrix_path:       Path,
    out_dir:           Path,
) -> dict:
    """Filter matrix columns to under-tissue barcodes and write outputs.

    Parameters
    ----------
    under_tissue_path : path to tissue_barcodes.txt (one barcode per line)
    matrix_path       : MEX directory or .csv file
    out_dir           : directory to receive filtered_matrix.csv and filtered_mex/

    Returns
    -------
    dict with summary statistics.
    """
    # Load tissue barcode list (order preserved from step9)
    tissue_barcodes = [b.strip()
                       for b in under_tissue_path.read_text().splitlines()
                       if b.strip()]
    tissue_set = set(tissue_barcodes)
    print(f"[step10] Under-tissue barcodes: {len(tissue_barcodes)}")

    # Load raw matrix
    if matrix_path.is_dir():
        mat, raw_barcodes, features = _load_mex(matrix_path)
    elif matrix_path.suffix.lower() == ".csv":
        mat, raw_barcodes, features = _load_csv(matrix_path)
    else:
        raise ValueError(
            f"--matrix must be a MEX directory or a .csv file, got: {matrix_path}"
        )

    # Map raw barcodes to column indices
    bc_to_col = {bc: i for i, bc in enumerate(raw_barcodes)}

    missing = tissue_set - bc_to_col.keys()
    if missing:
        print(f"[step10] WARNING: {len(missing)} tissue barcodes absent from raw matrix "
              f"(first 5: {sorted(missing)[:5]})")

    # Select columns in tissue-barcode order (skip any not in raw matrix)
    keep_cols     = [bc_to_col[bc] for bc in tissue_barcodes if bc in bc_to_col]
    keep_barcodes = [bc             for bc in tissue_barcodes if bc in bc_to_col]

    if not keep_cols:
        raise RuntimeError(
            "No tissue barcodes found in the raw matrix. "
            "Verify that barcode IDs match the whitelist exactly."
        )

    filtered = mat[:, keep_cols]   # csc, features × tissue_barcodes
    print(f"[step10] Filtered matrix: {filtered.shape[0]} features × "
          f"{filtered.shape[1]} barcodes ({filtered.nnz:,} non-zeros)")

    feature_ids = [f[0] for f in features]

    # ------------------------------------------------------------------
    # Output 1 — filtered_matrix.csv  (dense wide)
    # ------------------------------------------------------------------
    csv_path = out_dir / "filtered_matrix.csv"
    dense    = filtered.toarray()

    with open(csv_path, "w", newline="") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(["feature"] + keep_barcodes)
        for feat_id, row in zip(feature_ids, dense):
            writer.writerow([feat_id] + [int(v) if v == int(v) else v for v in row])

    print(f"[step10] Dense CSV:  {csv_path}")

    # ------------------------------------------------------------------
    # Output 2 — filtered_mex/  (MEX directory)
    # ------------------------------------------------------------------
    mex_dir = out_dir / "filtered_mex"
    mex_dir.mkdir(parents=True, exist_ok=True)

    scipy.io.mmwrite(str(mex_dir / "matrix.mtx"), filtered.astype(np.int32))

    (mex_dir / "barcodes.tsv").write_text("\n".join(keep_barcodes) + "\n")

    with open(mex_dir / "features.tsv", "w", newline="") as fh:
        writer = csv.writer(fh, delimiter="\t", lineterminator="\n")
        for feat in features:
            if len(feat) >= 3:
                writer.writerow(feat)
            elif len(feat) == 2:
                writer.writerow(feat + ["Peaks"])
            else:
                writer.writerow([feat[0], feat[0], "Peaks"])

    print(f"[step10] MEX output: {mex_dir}/")

    return {
        "n_features":         filtered.shape[0],
        "n_tissue_barcodes":  filtered.shape[1],
        "n_nonzeros":         filtered.nnz,
        "n_missing_barcodes": len(missing),
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--under-tissue", required=True,
                    help="tissue_barcodes.txt from step9")
    ap.add_argument("--matrix",       required=True,
                    help="Raw count matrix: MEX directory or .csv file")
    ap.add_argument("--out-dir",      default="tissue_output",
                    help="Output directory (default: tissue_output)")
    return ap.parse_args()


def main():
    args    = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    stats = filter_matrix(
        under_tissue_path=Path(args.under_tissue),
        matrix_path=Path(args.matrix),
        out_dir=out_dir,
    )

    print(f"\n[step10] Summary")
    print(f"  Features:        {stats['n_features']}")
    print(f"  Tissue barcodes: {stats['n_tissue_barcodes']}")
    print(f"  Non-zeros:       {stats['n_nonzeros']:,}")
    if stats["n_missing_barcodes"]:
        print(f"  WARNING: {stats['n_missing_barcodes']} tissue barcodes missing from raw matrix")
    print("[step10] Done.")


if __name__ == "__main__":
    main()
