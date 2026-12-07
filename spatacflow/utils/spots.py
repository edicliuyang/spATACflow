"""The per-spot table every spatial module works on.

One row per spot of the array, in row-major order:

    barcode  array_row  array_col  in_tissue  tissue_overlap  x_um  y_um
    pxl_row  pxl_col

It is read from whichever of these exists (first match wins):

  * a spatacflow layout table      outs/barcode_layout.csv
  * a tissue spot table            spatial/tissue_positions.csv (SpaceRanger columns)
  * an explicit layout file        barcode,row,col[,x_um,y_um]   (configuration `input.layout`)
  * a whitelist                    via spatial.barcode_layout (labels or file order)

`in_tissue` is NaN when no image was used; code that needs a tissue mask calls
tissue_mask(), which then treats every spot as tissue and says so.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

COLUMNS = ["barcode", "array_row", "array_col", "in_tissue", "tissue_overlap",
           "x_um", "y_um", "pxl_row", "pxl_col"]

_ALIASES = {
    "row": "array_row", "col": "array_col",
    "pxl_row_in_fullres": "pxl_row", "pxl_col_in_fullres": "pxl_col",
    "overlap": "tissue_overlap", "overlap_fraction": "tissue_overlap",
}


def _normalise(df: pd.DataFrame) -> pd.DataFrame:
    df = df.rename(columns={c: c.strip() for c in df.columns})
    df = df.rename(columns={c: _ALIASES[c.lower()] for c in df.columns if c.lower() in _ALIASES})
    lower = {c.lower(): c for c in df.columns}
    if "barcode" not in lower:
        raise ValueError(f"spot table has no 'barcode' column (found: {list(df.columns)})")
    df = df.rename(columns={lower["barcode"]: "barcode"})
    for col in ("array_row", "array_col"):
        if col not in df.columns:
            raise ValueError(f"spot table has no '{col}' (or row/col) column "
                             f"(found: {list(df.columns)})")
    out = pd.DataFrame({"barcode": df["barcode"].astype(str).str.strip().str.replace(
        r"-\d+$", "", regex=True)})
    out["array_row"] = pd.to_numeric(df["array_row"], errors="raise").astype(int)
    out["array_col"] = pd.to_numeric(df["array_col"], errors="raise").astype(int)
    for col in ("in_tissue", "tissue_overlap", "x_um", "y_um", "pxl_row", "pxl_col"):
        out[col] = pd.to_numeric(df[col], errors="coerce") if col in df.columns else np.nan
    extra = [c for c in df.columns if c not in out.columns and c not in ("row", "col")]
    for c in extra:                       # carried through (bc2, bc1, label, ...)
        out[c] = df[c].to_numpy()
    out = out.sort_values(["array_row", "array_col"], kind="stable").reset_index(drop=True)
    if out["barcode"].duplicated().any():
        dup = out.loc[out["barcode"].duplicated(), "barcode"].iloc[0]
        raise ValueError(f"spot table lists barcode {dup} more than once")
    return out


def read_spot_table(path: str | Path) -> pd.DataFrame:
    """Read a layout / tissue-position table in any of the accepted layouts."""
    path = Path(path)
    sep = "\t" if path.suffix.lower() in (".tsv", ".txt") else ","
    df = pd.read_csv(path, sep=sep, dtype=str, keep_default_na=False)
    if df.shape[1] == 1 and sep == ",":            # a TSV with a .csv name
        df = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)
    return _normalise(df)


def spots_from_layout(layout, *, spot_um: float | None = None,
                      pitch_um: float | None = None) -> pd.DataFrame:
    """Spot table from a spatial.barcode_layout.BarcodeLayout (no tissue calls)."""
    rows = []
    if spot_um and not pitch_um:
        pitch_um = 2.0 * spot_um
    for s in layout.spots():
        bc2, bc1 = layout.blocks(s.barcode)
        rows.append({
            "barcode": s.barcode, "array_row": s.row, "array_col": s.col,
            "in_tissue": np.nan, "tissue_overlap": np.nan,
            "x_um": s.col * pitch_um + 0.5 * spot_um if spot_um else np.nan,
            "y_um": s.row * pitch_um + 0.5 * spot_um if spot_um else np.nan,
            "pxl_row": np.nan, "pxl_col": np.nan,
            "bc2": bc2, "bc1": bc1, "label": s.label,
        })
    return pd.DataFrame(rows)


def load_spots(*, positions: str | Path | None = None, layout: str | Path | None = None,
               whitelist: str | Path | None = None, bc2_len: int | None = None,
               spot_um: float | None = None, pitch_um: float | None = None,
               overlap_npy: str | Path | None = None) -> pd.DataFrame:
    """Build the spot table from the inputs that are available.

    positions   a table that already has tissue calls (barcode_layout.csv or
                tissue_positions.csv); wins when it exists.
    layout      explicit layout file; whitelist the barcode whitelist.
    overlap_npy tissue detection's overlap_fraction.npy (n_rows × n_cols), used
                to fill `tissue_overlap` when the table has none.
    """
    from spatacflow.spatial.barcode_layout import load_layout

    table = None
    if positions and Path(positions).exists():
        table = read_spot_table(positions)
    if table is None or table["x_um"].isna().all():
        base = None
        if layout and Path(layout).exists():
            try:
                base = read_spot_table(layout)
            except ValueError:
                base = None
        if base is None and (whitelist or layout):
            lay = load_layout(whitelist if whitelist else None,
                              layout if layout else None, bc2_len)
            base = spots_from_layout(lay, spot_um=spot_um, pitch_um=pitch_um)
        if table is None:
            table = base
        elif base is not None:
            add = base.set_index("barcode")
            for col in ("x_um", "y_um", "bc2", "bc1", "label"):
                if col in add.columns and (col not in table.columns
                                           or table[col].isna().all()
                                           or (table[col].astype(str) == "").all()):
                    table[col] = table["barcode"].map(add[col])
    if table is None:
        raise ValueError("no spot positions: give a positions table, a layout file "
                         "or a whitelist")
    if spot_um and table["x_um"].isna().all():
        pitch = pitch_um or 2.0 * spot_um
        table["x_um"] = table["array_col"] * pitch + 0.5 * spot_um
        table["y_um"] = table["array_row"] * pitch + 0.5 * spot_um
    if overlap_npy and Path(overlap_npy).exists() and table["tissue_overlap"].isna().all():
        overlap = np.load(overlap_npy)
        r, c = table["array_row"].to_numpy(), table["array_col"].to_numpy()
        ok = (r < overlap.shape[0]) & (c < overlap.shape[1])
        values = np.full(len(table), np.nan)
        values[ok] = overlap[r[ok], c[ok]]
        table["tissue_overlap"] = values
    return table


def grid_shape(spots: pd.DataFrame) -> tuple[int, int]:
    return int(spots["array_row"].max()) + 1, int(spots["array_col"].max()) + 1


def to_grid(spots: pd.DataFrame, values, fill=np.nan, dtype=float) -> np.ndarray:
    """Per-spot values (aligned with the table) as an n_rows × n_cols array."""
    n_rows, n_cols = grid_shape(spots)
    grid = np.full((n_rows, n_cols), fill, dtype=dtype)
    grid[spots["array_row"].to_numpy(), spots["array_col"].to_numpy()] = np.asarray(values)
    return grid


def from_grid(spots: pd.DataFrame, grid: np.ndarray) -> np.ndarray:
    """Values of an n_rows × n_cols array in the order of the spot table."""
    return np.asarray(grid)[spots["array_row"].to_numpy(), spots["array_col"].to_numpy()]


def has_tissue_calls(spots: pd.DataFrame) -> bool:
    return bool(spots["in_tissue"].notna().any())


def tissue_mask(spots: pd.DataFrame) -> np.ndarray:
    """Boolean in-tissue mask; every spot when there are no tissue calls."""
    if not has_tissue_calls(spots):
        return np.ones(len(spots), dtype=bool)
    return (spots["in_tissue"].fillna(0).to_numpy() > 0)


def neighbour_pairs(spots: pd.DataFrame, *, diagonal: bool = True) -> np.ndarray:
    """Index pairs (i, j), i < j, of spots that touch on the array (8- or 4-neighbourhood)."""
    n_rows, n_cols = grid_shape(spots)
    index = np.full((n_rows, n_cols), -1, dtype=np.int64)
    index[spots["array_row"].to_numpy(), spots["array_col"].to_numpy()] = np.arange(len(spots))
    steps = [(0, 1), (1, 0)] + ([(1, 1), (1, -1)] if diagonal else [])
    pairs = []
    for dr, dc in steps:                       # dr >= 0 in every step
        if dc < 0:
            a = index[:n_rows - dr, -dc:]
            b = index[dr:, :n_cols + dc]
        else:
            a = index[:n_rows - dr, :n_cols - dc]
            b = index[dr:, dc:]
        ok = (a >= 0) & (b >= 0)
        pairs.append(np.stack([a[ok], b[ok]], axis=1))
    out = np.concatenate(pairs) if pairs else np.zeros((0, 2), dtype=np.int64)
    out.sort(axis=1)
    return out


def adjacency(spots: pd.DataFrame, *, diagonal: bool = True, mask: np.ndarray | None = None):
    """Symmetric 0/1 sparse adjacency of the spot grid (optionally within a mask)."""
    from scipy import sparse

    pairs = neighbour_pairs(spots, diagonal=diagonal)
    if mask is not None:
        keep = mask[pairs[:, 0]] & mask[pairs[:, 1]]
        pairs = pairs[keep]
    n = len(spots)
    data = np.ones(len(pairs), dtype=np.float64)
    a = sparse.coo_matrix((data, (pairs[:, 0], pairs[:, 1])), shape=(n, n))
    return (a + a.T).tocsr()
