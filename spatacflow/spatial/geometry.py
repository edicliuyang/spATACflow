#!/usr/bin/env python3
"""Barcode-array geometry: where every barcoded spot sits on the chip.

A microfluidic deterministic-barcoding chip crosses two sets of parallel
channels.  Barcode A flows one way, barcode B the perpendicular way, and a spot
is where a channel of each crosses.  Three numbers describe the array:

    rows x columns     number of channels in each direction
    spot_width_um      channel width = side of a spot
    pitch_um           centre-to-centre distance of neighbouring channels
                       (channel width + gap; 2 x the width on the classic chips)

Nothing else in spATACflow assumes a 50 x 50 array of 50 um spots: positions
come from the layout, distances from this module.  Physical coordinates are in
micrometres with the origin at the outer corner of spot (row 0, column 0),
x along columns and y along rows:

    x_um = col * pitch_um + spot_width_um / 2          (spot centre)
    y_um = row * pitch_um + spot_width_um / 2

The explicit layout file this module writes (and every command reads) is

    barcode,barcode_A,barcode_B,row,col,x_um,y_um

`barcode` is the sequence found in the fragment file (BC2 followed by BC1, the
order in which the barcode step writes them), `barcode_A` the first-ligation
barcode (BC1, R2[70:78] in the standard design) and `barcode_B` the second
(BC2, R2[32:40]).  Which of the two runs along rows is a property of the chip
and how it was mounted, so it is stated when the layout is built
(--rows-from).

Examples

    # the bundled 50 x 50 whitelist as an explicit layout, 50 um spots, 100 um pitch
    python -m spatacflow.spatial.geometry --whitelist whitelist.csv \\
        --spot-um 50 --pitch-um 100 --out layout.csv

    # a 100 x 100 array of 20 um spots from two barcode lists
    python -m spatacflow.spatial.geometry --barcodes-a A100.txt --barcodes-b B100.txt \\
        --rows-from B --spot-um 20 --pitch-um 40 --out layout.csv --out-whitelist wl.csv
"""
from __future__ import annotations

import argparse
import csv
import re
import sys
from dataclasses import dataclass
from pathlib import Path

LAYOUT_COLUMNS = ["barcode", "barcode_A", "barcode_B", "row", "col", "x_um", "y_um"]


@dataclass(frozen=True)
class ArrayGeometry:
    """Size of the array and of its spots, in micrometres."""

    n_rows: int
    n_cols: int
    spot_um: float
    pitch_um: float

    def __post_init__(self):
        if self.n_rows < 1 or self.n_cols < 1:
            raise ValueError("an array needs at least one row and one column")
        if not (0 < self.spot_um <= self.pitch_um):
            raise ValueError(
                f"spot width ({self.spot_um} um) must be positive and no larger than the "
                f"pitch ({self.pitch_um} um)")

    @property
    def fill(self) -> float:
        """Spot width / pitch: the share of each pitch covered by the channel."""
        return self.spot_um / self.pitch_um

    @property
    def width_um(self) -> float:
        """Extent along x (columns), outer edge to outer edge."""
        return (self.n_cols - 1) * self.pitch_um + self.spot_um

    @property
    def height_um(self) -> float:
        return (self.n_rows - 1) * self.pitch_um + self.spot_um

    def center_um(self, row: float, col: float) -> tuple[float, float]:
        """(x, y) of a spot centre; fractional indices are allowed."""
        return col * self.pitch_um + self.spot_um / 2.0, row * self.pitch_um + self.spot_um / 2.0

    def corner_um(self, row: float, col: float) -> tuple[float, float]:
        """(x, y) of the top-left corner of a spot."""
        return col * self.pitch_um, row * self.pitch_um

    def bounds_um(self, row: int, col: int) -> tuple[float, float, float, float]:
        """(x0, y0, x1, y1) of a spot."""
        x0, y0 = self.corner_um(row, col)
        return x0, y0, x0 + self.spot_um, y0 + self.spot_um

    def outline_um(self) -> list[tuple[float, float]]:
        """Corners of the whole array: top-left, top-right, bottom-right, bottom-left."""
        return [(0.0, 0.0), (self.width_um, 0.0), (self.width_um, self.height_um),
                (0.0, self.height_um)]

    def spot_at_um(self, x: float, y: float) -> tuple[int, int] | None:
        """(row, col) of the spot containing a point, or None when it lies in a gap."""
        col, cx = divmod(x, self.pitch_um)
        row, cy = divmod(y, self.pitch_um)
        if cx > self.spot_um or cy > self.spot_um:
            return None
        row, col = int(row), int(col)
        if 0 <= row < self.n_rows and 0 <= col < self.n_cols:
            return row, col
        return None

    def as_dict(self) -> dict:
        return {"n_rows": self.n_rows, "n_cols": self.n_cols, "spot_um": self.spot_um,
                "pitch_um": self.pitch_um, "fill": round(self.fill, 6),
                "width_um": self.width_um, "height_um": self.height_um}


_PRESET = re.compile(r"^(\d+(?:\.\d+)?)um_(\d+)x(\d+)$")


def preset(name: str) -> ArrayGeometry:
    """Geometry of a chip named '<spot>um_<rows>x<cols>' with gaps as wide as the spots.

    e.g. 50um_50x50, 20um_100x100, 10um_200x200.
    """
    m = _PRESET.match(name.strip().lower())
    if not m:
        raise ValueError(f"unknown geometry preset {name!r}: use e.g. 50um_50x50, 20um_100x100")
    spot = float(m.group(1))
    return ArrayGeometry(int(m.group(2)), int(m.group(3)), spot, 2.0 * spot)


def geometry_for(n_rows: int, n_cols: int, spot_um: float | None, pitch_um: float | None,
                 cfg_rows: int | None = None, cfg_cols: int | None = None) -> ArrayGeometry:
    """Geometry of a loaded layout; checks it against the configured array size."""
    if cfg_rows and cfg_rows != n_rows or cfg_cols and cfg_cols != n_cols:
        raise ValueError(
            f"geometry.rows x geometry.columns is {cfg_rows} x {cfg_cols}, but the "
            f"whitelist / layout describes a {n_rows} x {n_cols} array")
    spot = float(spot_um) if spot_um else 50.0
    pitch = float(pitch_um) if pitch_um else 2.0 * spot
    return ArrayGeometry(n_rows, n_cols, spot, pitch)


def geometry_from_config(cfg, layout) -> ArrayGeometry:
    n_rows, n_cols = layout.shape
    return geometry_for(n_rows, n_cols, cfg.geometry.spot_width_um, cfg.geometry.pitch_um,
                        cfg.geometry.rows, cfg.geometry.columns)


# ── explicit layout files ─────────────────────────────────────────────────────

def read_barcode_list(path: str | Path) -> list[str]:
    out = []
    with open(path) as fh:
        for line in fh:
            token = line.strip().replace("\t", ",").split(",")[0].strip().upper()
            if not token or token.lower() in ("barcode", "sequence") or token.startswith("#"):
                continue
            if not set(token) <= set("ACGTN"):
                raise ValueError(f"{path}: not a DNA barcode: {token!r}")
            out.append(token)
    if len(set(out)) != len(out):
        raise ValueError(f"{path}: barcode listed more than once")
    if not out:
        raise ValueError(f"{path}: no barcodes")
    return out


def build_layout_rows(barcodes_a: list[str], barcodes_b: list[str], geometry: ArrayGeometry,
                      *, rows_from: str = "B", reverse_rows: bool = False,
                      reverse_cols: bool = False) -> list[dict]:
    """One record per spot for an array built from two channel barcode lists.

    rows_from     which barcode set runs along rows ("A" or "B"); the other runs
                  along columns.  Channel i of a list is row/column i, unless
                  reversed (reverse_rows / reverse_cols).
    The combined barcode is barcode_B + barcode_A (BC2 then BC1).
    """
    rows_from = rows_from.upper()
    if rows_from not in ("A", "B"):
        raise ValueError("rows_from must be 'A' or 'B'")
    row_list, col_list = (barcodes_a, barcodes_b) if rows_from == "A" else (barcodes_b, barcodes_a)
    if len(row_list) != geometry.n_rows or len(col_list) != geometry.n_cols:
        raise ValueError(
            f"{len(row_list)} row barcodes x {len(col_list)} column barcodes do not make a "
            f"{geometry.n_rows} x {geometry.n_cols} array")
    if reverse_rows:
        row_list = row_list[::-1]
    if reverse_cols:
        col_list = col_list[::-1]
    records = []
    for r, row_bc in enumerate(row_list):
        for c, col_bc in enumerate(col_list):
            a, b = (row_bc, col_bc) if rows_from == "A" else (col_bc, row_bc)
            x, y = geometry.center_um(r, c)
            records.append({"barcode": b + a, "barcode_A": a, "barcode_B": b,
                            "row": r, "col": c, "x_um": round(x, 3), "y_um": round(y, 3)})
    return records


def layout_rows_from_layout(layout, geometry: ArrayGeometry) -> list[dict]:
    """Explicit records of a spatial.barcode_layout.BarcodeLayout."""
    records = []
    for s in layout.spots():
        bc2, bc1 = layout.blocks(s.barcode)
        x, y = geometry.center_um(s.row, s.col)
        records.append({"barcode": s.barcode, "barcode_A": bc1, "barcode_B": bc2,
                        "row": s.row, "col": s.col, "x_um": round(x, 3), "y_um": round(y, 3)})
    return records


def write_layout(path: str | Path, records: list[dict]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=LAYOUT_COLUMNS, lineterminator="\n",
                           extrasaction="ignore")
        w.writeheader()
        w.writerows(records)


def infer_geometry(records: list[dict]) -> ArrayGeometry | None:
    """Geometry implied by the x_um / y_um of a layout table, when it has them."""
    try:
        by_pos = {(int(r["row"]), int(r["col"])): (float(r["x_um"]), float(r["y_um"]))
                  for r in records}
    except (KeyError, TypeError, ValueError):
        return None
    n_rows = max(r for r, _ in by_pos) + 1
    n_cols = max(c for _, c in by_pos) + 1
    x0, y0 = by_pos.get((0, 0), (None, None))
    if x0 is None:
        return None
    pitch = None
    if n_cols > 1 and (0, 1) in by_pos:
        pitch = by_pos[(0, 1)][0] - x0
    elif n_rows > 1 and (1, 0) in by_pos:
        pitch = by_pos[(1, 0)][1] - y0
    spot = 2.0 * x0
    if not pitch or pitch <= 0 or spot <= 0 or spot > pitch:
        return None
    return ArrayGeometry(n_rows, n_cols, spot, pitch)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--whitelist", default=None, help="existing whitelist (XxY labels or order)")
    ap.add_argument("--layout", default=None, help="existing layout file to rewrite")
    ap.add_argument("--barcodes-a", default=None, help="barcode A list, in channel order")
    ap.add_argument("--barcodes-b", default=None, help="barcode B list, in channel order")
    ap.add_argument("--rows-from", default="B", choices=("A", "B", "a", "b"),
                    help="barcode set that runs along rows (default: B)")
    ap.add_argument("--reverse-rows", action="store_true")
    ap.add_argument("--reverse-cols", action="store_true")
    ap.add_argument("--preset", default=None, help="e.g. 20um_100x100")
    ap.add_argument("--spot-um", type=float, default=None)
    ap.add_argument("--pitch-um", type=float, default=None)
    ap.add_argument("--bc2-len", type=int, default=None)
    ap.add_argument("--out", required=True, help="layout file to write")
    ap.add_argument("--out-whitelist", default=None,
                    help="also write a whitelist (barcode,label) for the barcode step")
    args = ap.parse_args(argv)

    try:
        if args.barcodes_a and args.barcodes_b:
            a = read_barcode_list(args.barcodes_a)
            b = read_barcode_list(args.barcodes_b)
            rows_from = args.rows_from.upper()
            n_rows, n_cols = (len(a), len(b)) if rows_from == "A" else (len(b), len(a))
            if args.preset:
                geometry = preset(args.preset)
            else:
                geometry = geometry_for(n_rows, n_cols, args.spot_um, args.pitch_um)
            records = build_layout_rows(a, b, geometry, rows_from=rows_from,
                                        reverse_rows=args.reverse_rows,
                                        reverse_cols=args.reverse_cols)
        elif args.whitelist or args.layout:
            from spatacflow.spatial.barcode_layout import load_layout
            layout = load_layout(args.whitelist, args.layout, args.bc2_len)
            if args.reverse_rows or args.reverse_cols:
                layout = layout.transformed(flip_rows=args.reverse_rows,
                                            flip_cols=args.reverse_cols)
            n_rows, n_cols = layout.shape
            geometry = preset(args.preset) if args.preset else geometry_for(
                n_rows, n_cols, args.spot_um, args.pitch_um)
            if (geometry.n_rows, geometry.n_cols) != (n_rows, n_cols):
                raise ValueError(f"preset {args.preset} is {geometry.n_rows} x {geometry.n_cols}, "
                                 f"the barcodes make {n_rows} x {n_cols}")
            records = layout_rows_from_layout(layout, geometry)
        else:
            ap.error("give --barcodes-a and --barcodes-b, or --whitelist, or --layout")
    except ValueError as exc:
        print(f"[geometry] error: {exc}", file=sys.stderr)
        return 2

    write_layout(args.out, records)
    if args.out_whitelist:
        with open(args.out_whitelist, "w", newline="") as fh:
            for r in records:
                # label XxY: X counts rows from the bottom, Y columns from the left
                fh.write(f"{r['barcode']},{geometry.n_rows - r['row']}x{r['col'] + 1}\n")
    print(f"[geometry] {geometry.n_rows} x {geometry.n_cols} spots of {geometry.spot_um:g} um, "
          f"pitch {geometry.pitch_um:g} um, array {geometry.width_um:g} x "
          f"{geometry.height_um:g} um -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
