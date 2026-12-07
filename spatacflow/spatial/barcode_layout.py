#!/usr/bin/env python3
"""
spatial/barcode_layout.py — barcode → array position, in one place.

Every part of the pipeline that needs to know where a barcode sits on the chip
(tissue detection, tissue_positions.csv, image QC, channel QC) gets that from a
BarcodeLayout built here, instead of each script working it out for itself.

Array coordinates are those of the image: row 0 is the top row of spots, column
0 the left-most column.

Three sources, tried in this order
----------------------------------
1. A layout file (--layout): a CSV (or TSV) with a header and one line per
   spot:

       barcode,row,col
       AACGTGATAACGTGAT,0,0
       ...

   `row` and `col` are 0-based array indices (array_row / array_col are
   accepted as column names too).  An optional `label` column is carried
   through.  The file must describe a complete n_rows × n_cols array and, when
   a whitelist is given, contain exactly the whitelist's barcodes.  Use it for
   any chip that does not follow the conventions below.

2. Position labels in the whitelist: a second column of the form XxY, as in
   the bundled whitelist ("AACGTGATAACGTGAT,50x1").  X counts the rows from
   the BOTTOM edge of the image and Y counts the columns from the left, both
   from 1:

       row = n_rows − X        col = Y − 1

   so on a 50×50 chip 50x1 is the top-left spot, 50x50 the top-right, 1x1 the
   bottom-left and 1x50 the bottom-right.  The labels must cover a complete
   array (every X in 1..n_rows with every Y in 1..n_cols).  The order of the
   lines does not matter.

3. The whitelist order, when there are no labels: the file is read row by
   row, top to bottom, each row left to right.  Line i (0-based) is

       row = i // n_cols       col = i % n_cols

   The shape is read from the barcodes: a DBiT whitelist is every combination
   of the two barcode blocks (BC2 + BC1), so the block that stays constant
   along the first lines defines the rows and its run length is n_cols.
   That handles 50×50, 100×100, 200×200 and rectangular chips.  If the
   whitelist is not such a product, a square N×N array is assumed (N² barcodes
   required).  This is the order of the bundled whitelist, so its barcodes get
   the same positions with or without the label column.

Spot geometry
-------------
A DBiT array is n spots separated by n − 1 gaps of the same width, so one image
axis of `extent` pixels is 2n − 1 equal units and spot i covers units
[2i, 2i + 1].  spot_interval() / spot_center() are the only place this is
written down; tissue assignment, the QC overlay, tissue_positions.csv and the
dot-map plots all call them.

Stdlib only, so it can be imported anywhere (including preflight).

Command line
------------
Write the layout as a table (and a small JSON describing it):

  python spatial/barcode_layout.py --whitelist whitelist.csv \\
      --out outs/barcode_layout.csv [--layout layout.csv] \\
      [--positions <tissue-dir>/tissue_positions.csv] [--spot-um 50]

Make an explicit layout file from a whitelist, optionally re-oriented, to edit
or to pass back with --layout:

  python spatial/barcode_layout.py --whitelist whitelist.csv \\
      --make-layout layout.csv [--flip-rows] [--flip-cols] [--transpose]
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path

_BASES = set("ACGT")


# ── spot geometry (shared by every image-side script) ─────────────────────────

#
# An axis holds n spots at a constant pitch; a spot is `fill` × pitch wide
# (fill = spot width / pitch).  The classic DBiT chip has gaps as wide as its
# channels, so fill = 0.5 and the axis is 2n − 1 equal units (the definition up
# to version 0.6.0).  Other chips set it through geometry.spot_width_um and
# geometry.pitch_um in the run configuration; the workflow passes it to every
# step in the environment variable SPATACFLOW_SPOT_FILL, so that all image-side
# code keeps using these functions and nothing else.

SPOT_FILL_ENV = "SPATACFLOW_SPOT_FILL"
DEFAULT_SPOT_FILL = 0.5
_spot_fill_override: float | None = None


def set_spot_fill(fill: float | None) -> None:
    """Set spot width / pitch for this process (None: back to the environment/default)."""
    global _spot_fill_override
    if fill is not None and not 0.0 < float(fill) <= 1.0:
        raise ValueError(f"spot fill (spot width / pitch) must be in (0, 1], got {fill}")
    _spot_fill_override = None if fill is None else float(fill)


def spot_fill() -> float:
    """Spot width as a fraction of the spot-to-spot pitch (0.5 for the classic chip)."""
    if _spot_fill_override is not None:
        return _spot_fill_override
    raw = os.environ.get(SPOT_FILL_ENV, "").strip()
    if raw:
        try:
            value = float(raw)
        except ValueError:
            raise ValueError(f"{SPOT_FILL_ENV} must be a number in (0, 1], got {raw!r}") from None
        if not 0.0 < value <= 1.0:
            raise ValueError(f"{SPOT_FILL_ENV} must be in (0, 1], got {raw!r}")
        return value
    return DEFAULT_SPOT_FILL


def spot_pitch(n: int, extent: float) -> float:
    """Centre-to-centre distance of neighbouring spots along an axis of `extent` px."""
    return extent / (n - 1 + spot_fill())


def spot_size(n: int, extent: float) -> float:
    """Width of one spot along an axis of `extent` px holding n spots."""
    return spot_fill() * spot_pitch(n, extent)


def spot_interval(index: int, n: int, extent: float) -> tuple[float, float]:
    """(start, end) of spot `index` along an axis of `extent` px holding n spots."""
    pitch = spot_pitch(n, extent)
    return index * pitch, (index + spot_fill()) * pitch


def spot_center(index: int, n: int, extent: float) -> float:
    """Centre of spot `index` along an axis of `extent` px holding n spots."""
    return (index + spot_fill() / 2.0) * spot_pitch(n, extent)


# ── layout ────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class Spot:
    barcode: str
    row: int
    col: int
    label: str = ""


class BarcodeLayout:
    """A complete n_rows × n_cols array of barcoded spots."""

    def __init__(self, spots: list[Spot], n_rows: int, n_cols: int, *,
                 source: str, block_len: int | None = None,
                 notes: list[str] | None = None):
        self.n_rows = n_rows
        self.n_cols = n_cols
        self.source = source   # "layout-file" | "whitelist-labels" | "whitelist-order"
        self.notes = list(notes or [])  # human-readable remarks (e.g. fallbacks)
        self._by_barcode = {s.barcode: s for s in spots}
        self._grid: list[list[Spot | None]] = [[None] * n_cols for _ in range(n_rows)]

        if len(self._by_barcode) != len(spots):
            seen, dups = set(), []
            for s in spots:
                if s.barcode in seen:
                    dups.append(s.barcode)
                seen.add(s.barcode)
            raise ValueError(f"layout has duplicate barcodes, e.g. {dups[:3]}")
        if len(spots) != n_rows * n_cols:
            raise ValueError(
                f"layout has {len(spots)} spots but a {n_rows}x{n_cols} array "
                f"needs {n_rows * n_cols}")
        for s in spots:
            if not (0 <= s.row < n_rows and 0 <= s.col < n_cols):
                raise ValueError(
                    f"spot {s.barcode} at (row {s.row}, col {s.col}) is outside "
                    f"the {n_rows}x{n_cols} array")
            if self._grid[s.row][s.col] is not None:
                other = self._grid[s.row][s.col].barcode
                raise ValueError(
                    f"two barcodes share array position (row {s.row}, col {s.col}): "
                    f"{other} and {s.barcode}")
            self._grid[s.row][s.col] = s

        # Which barcode block defines each axis (None when neither does).
        lengths = {len(s.barcode) for s in spots}
        self.barcode_len = lengths.pop() if len(lengths) == 1 else None
        self.block_len = None
        self.row_block = self.col_block = None       # "bc2" | "bc1" | None
        self.row_barcodes = [""] * n_rows            # channel barcode per row
        self.col_barcodes = [""] * n_cols            # channel barcode per column
        if self.barcode_len:
            k = block_len if block_len else self.barcode_len // 2
            if 0 < k < self.barcode_len:
                self.block_len = k
                self._find_channel_blocks(k)

    # -- construction helpers --------------------------------------------------

    def _find_channel_blocks(self, k: int) -> None:
        def block(s: Spot, name: str) -> str:
            return s.barcode[:k] if name == "bc2" else s.barcode[k:]

        def constant_along(lines: list[list[Spot]], name: str) -> list[str] | None:
            values = []
            for line in lines:
                found = {block(s, name) for s in line}
                if len(found) != 1:
                    return None
                values.append(found.pop())
            return values if len(set(values)) == len(values) else None

        rows = self._grid
        cols = [[self._grid[r][c] for r in range(self.n_rows)] for c in range(self.n_cols)]
        for row_name, col_name in (("bc2", "bc1"), ("bc1", "bc2")):
            row_vals = constant_along(rows, row_name)
            col_vals = constant_along(cols, col_name)
            if row_vals is not None and col_vals is not None:
                self.row_block, self.col_block = row_name, col_name
                self.row_barcodes, self.col_barcodes = row_vals, col_vals
                return

    # -- queries ---------------------------------------------------------------

    def __len__(self) -> int:
        return self.n_rows * self.n_cols

    @property
    def shape(self) -> tuple[int, int]:
        return self.n_rows, self.n_cols

    def spot(self, barcode: str) -> Spot | None:
        return self._by_barcode.get(barcode)

    def position(self, barcode: str) -> tuple[int, int] | None:
        s = self._by_barcode.get(barcode)
        return (s.row, s.col) if s else None

    def at(self, row: int, col: int) -> Spot:
        return self._grid[row][col]

    def barcode_at(self, row: int, col: int) -> str:
        return self._grid[row][col].barcode

    def spots(self) -> list[Spot]:
        """All spots in row-major order."""
        return [s for line in self._grid for s in line]

    def barcodes_row_major(self) -> list[str]:
        """Barcodes with index row * n_cols + col."""
        return [s.barcode for s in self.spots()]

    def positions(self) -> dict[str, tuple[int, int]]:
        return {b: (s.row, s.col) for b, s in self._by_barcode.items()}

    def blocks(self, barcode: str) -> tuple[str, str]:
        """(BC2, BC1) blocks of a barcode, or ("", "") when the split is unknown."""
        if not self.block_len:
            return "", ""
        return barcode[:self.block_len], barcode[self.block_len:]

    def describe(self) -> str:
        # ASCII only: this line is printed to logs under any locale.
        axes = (f"rows = {self.row_block.upper()}, columns = {self.col_block.upper()}"
                if self.row_block else "rows/columns not tied to one barcode block")
        return (f"{self.n_rows} rows x {self.n_cols} columns from {self.source} ({axes})")

    def corners(self) -> dict[str, str]:
        """The four corner spots as seen on the image: label, or barcode if unlabelled."""
        def name(r: int, c: int) -> str:
            s = self._grid[r][c]
            return s.label or s.barcode
        last_r, last_c = self.n_rows - 1, self.n_cols - 1
        return {"top_left": name(0, 0), "top_right": name(0, last_c),
                "bottom_left": name(last_r, 0), "bottom_right": name(last_r, last_c)}

    def describe_corners(self) -> str:
        c = self.corners()
        return (f"top-left {c['top_left']}, top-right {c['top_right']}, "
                f"bottom-left {c['bottom_left']}, bottom-right {c['bottom_right']}")

    def summary(self) -> dict:
        return {
            "n_rows":          self.n_rows,
            "n_cols":          self.n_cols,
            "n_spots":         len(self),
            "source":          self.source,
            "barcode_len":     self.barcode_len,
            "bc2_len":         self.block_len,
            "rows_defined_by": self.row_block,
            "cols_defined_by": self.col_block,
            "row_barcodes":    self.row_barcodes,
            "col_barcodes":    self.col_barcodes,
            "corners":         self.corners(),
            "notes":           self.notes,
        }

    # -- output ----------------------------------------------------------------

    def write_csv(self, path: Path, *, positions: dict[str, dict] | None = None,
                  spot_um: float | None = None,
                  pitch_um: float | None = None) -> None:
        """Write one line per spot (row-major).

        positions  optional {barcode: {"in_tissue", "pxl_row_in_fullres",
                   "pxl_col_in_fullres"}} taken from tissue_positions.csv.
        spot_um    spot (channel) width in µm; when given, x_um / y_um are the
                   spot centres on the chip, measured from the outer edge of
                   column 0 / row 0.
        pitch_um   centre-to-centre distance of neighbouring spots in µm
                   (default: 2 × spot_um, gaps as wide as the spots).
        """
        positions = positions or {}
        if spot_um and not pitch_um:
            pitch_um = 2.0 * spot_um
        with open(path, "w", newline="") as fh:
            w = csv.writer(fh, lineterminator="\n")
            w.writerow(["barcode", "array_row", "array_col", "bc2", "bc1", "label",
                        "x_um", "y_um", "in_tissue",
                        "pxl_row_in_fullres", "pxl_col_in_fullres"])
            for s in self.spots():
                bc2, bc1 = self.blocks(s.barcode)
                if spot_um:
                    x_um = round(s.col * pitch_um + 0.5 * spot_um, 3)
                    y_um = round(s.row * pitch_um + 0.5 * spot_um, 3)
                else:
                    x_um = y_um = ""
                pos = positions.get(s.barcode, {})
                w.writerow([s.barcode, s.row, s.col, bc2, bc1, s.label, x_um, y_um,
                            pos.get("in_tissue", ""),
                            pos.get("pxl_row_in_fullres", ""),
                            pos.get("pxl_col_in_fullres", "")])

    def write_layout_file(self, path: Path) -> None:
        """Write an explicit layout file that load_layout(layout_path=...) accepts."""
        with open(path, "w", newline="") as fh:
            w = csv.writer(fh, lineterminator="\n")
            w.writerow(["barcode", "row", "col", "label"])
            for s in self.spots():
                w.writerow([s.barcode, s.row, s.col, s.label])

    def transformed(self, *, flip_rows: bool = False, flip_cols: bool = False,
                    transpose: bool = False) -> "BarcodeLayout":
        """Re-oriented copy.  Transpose is applied first, then the flips."""
        n_rows, n_cols = (self.n_cols, self.n_rows) if transpose else self.shape
        spots = []
        for s in self.spots():
            r, c = (s.col, s.row) if transpose else (s.row, s.col)
            if flip_rows:
                r = n_rows - 1 - r
            if flip_cols:
                c = n_cols - 1 - c
            spots.append(Spot(s.barcode, r, c, s.label))
        return BarcodeLayout(spots, n_rows, n_cols, source=self.source,
                             block_len=self.block_len, notes=self.notes)


# ── readers ───────────────────────────────────────────────────────────────────

def _split(line: str) -> list[str]:
    return [t.strip() for t in line.replace("\t", ",").split(",")]


def read_whitelist(path: str | Path) -> list[tuple[str, str]]:
    """Return [(barcode, label)] in file order.  Label is the 2nd column or ""."""
    entries = []
    for n, line in enumerate(Path(path).read_text().splitlines(), start=1):
        if not line.strip():
            continue
        tokens = _split(line)
        bc = tokens[0].upper()
        if not bc or not set(bc) <= _BASES:
            raise ValueError(
                f"{path}: line {n} does not start with an ACGT barcode: {line.strip()[:40]!r}")
        entries.append((bc, tokens[1] if len(tokens) > 1 else ""))
    if not entries:
        raise ValueError(f"{path}: whitelist is empty")
    return entries


_XY_LABEL = re.compile(r"^(\d+)\s*[xX]\s*(\d+)$")


def _spots_from_labels(entries: list[tuple[str, str]]) -> tuple[list[Spot], int, int] | None:
    """Positions from XxY whitelist labels: (spots, n_rows, n_cols), or None.

    X counts rows from the bottom edge of the image, Y counts columns from the
    left, both starting at 1 (see the module docstring).  Returns None when no
    line carries such a label; raises ValueError when only some lines do, or
    when the labels do not cover a complete array.
    """
    parsed = [_XY_LABEL.match(label.strip()) for _, label in entries]
    n_ok = sum(m is not None for m in parsed)
    if n_ok == 0:
        return None
    if n_ok != len(entries):
        i = next(k for k, m in enumerate(parsed) if m is None)
        raise ValueError(
            f"{n_ok:,} of {len(entries):,} whitelist barcodes carry an XxY position "
            f"label and the rest do not (first without: {entries[i][0]}, entry {i + 1}). "
            f"Label every barcode, or none (positions then follow the file order), "
            f"or give the positions in a layout file (barcode,row,col).")
    xy = [(int(m.group(1)), int(m.group(2))) for m in parsed]
    xs, ys = {x for x, _ in xy}, {y for _, y in xy}
    n_rows, n_cols = max(xs), max(ys)
    if (min(xs) < 1 or min(ys) < 1 or len(set(xy)) != len(xy)
            or n_rows * n_cols != len(xy)):
        dup = len(xy) - len(set(xy))
        raise ValueError(
            f"the XxY labels in the whitelist do not describe a complete array: "
            f"X runs {min(xs)}..{max(xs)} ({len(xs)} values), Y runs {min(ys)}..{max(ys)} "
            f"({len(ys)} values), {len(xy):,} labelled barcodes"
            + (f", {dup} label(s) used twice" if dup else "")
            + f"; a {n_rows}x{n_cols} array needs {n_rows * n_cols:,} barcodes labelled "
            f"1x1 to {n_rows}x{n_cols}.  Whitelist lines are probably missing.")
    spots = [Spot(bc, n_rows - x, y - 1, label.strip())
             for (bc, label), (x, y) in zip(entries, xy)]
    return spots, n_rows, n_cols


def _implicit_shape(barcodes: list[str], block_len: int | None) -> tuple[int, int, str | None]:
    """Array shape implied by the whitelist order: (n_rows, n_cols, note).

    The file is read row by row: the block that stays constant along the first
    lines names the row, and its run length is the number of columns.
    """
    n = len(barcodes)
    lengths = {len(b) for b in barcodes}
    if len(lengths) == 1:
        length = lengths.pop()
        # Split point between the two blocks: the given length, else half the
        # barcode, else any split that gives a product (unequal block lengths;
        # the array shape is the same whichever such split is found).
        splits = [block_len] if block_len else (
            [length // 2] + [k for k in range(1, length) if k != length // 2])
        for k in splits:
            if not 0 < k < length:
                continue
            blocks = {"bc2": [b[:k] for b in barcodes], "bc1": [b[k:] for b in barcodes]}
            for row_name, col_name in (("bc2", "bc1"), ("bc1", "bc2")):
                row_blk, col_blk = blocks[row_name], blocks[col_name]
                n_cols = 1
                while n_cols < n and row_blk[n_cols] == row_blk[0]:
                    n_cols += 1
                if n % n_cols:
                    continue
                n_rows = n // n_cols
                if n_rows > 1 and n_cols == 1:
                    continue        # this block changes every line: try the other
                is_product = (
                    all(row_blk[i] == row_blk[(i // n_cols) * n_cols] for i in range(n))
                    and all(col_blk[i] == col_blk[i % n_cols] for i in range(n))
                    and len(set(row_blk[::n_cols])) == n_rows
                    and len(set(col_blk[:n_cols])) == n_cols
                )
                if is_product:
                    return n_rows, n_cols, None

    side = math.isqrt(n)
    if side * side == n:
        return side, side, (
            "whitelist is not a row-by-row product of two barcode blocks; "
            f"assumed a square {side}x{side} array listed row by row")
    raise ValueError(
        f"cannot work out the array shape from {n} whitelist barcodes: they are "
        f"not a row-by-row product of two barcode blocks and {n} is not a "
        f"perfect square.  Give the positions explicitly with a layout file "
        f"(barcode,row,col).")


def _read_layout_file(path: Path) -> list[Spot]:
    with open(path, newline="") as fh:
        first = fh.readline()
        delimiter = "\t" if "\t" in first and "," not in first else ","
        fh.seek(0)
        reader = csv.DictReader(fh, delimiter=delimiter)
        fields = {(f or "").strip().lower(): f for f in (reader.fieldnames or [])}
        bc_key = fields.get("barcode")
        row_key = fields.get("row", fields.get("array_row"))
        col_key = fields.get("col", fields.get("array_col"))
        label_key = fields.get("label")
        if bc_key is None or row_key is None or col_key is None:
            raise ValueError(
                f"{path}: layout file needs a header with the columns barcode, row, col "
                f"(found: {reader.fieldnames})")
        spots = []
        for n, rec in enumerate(reader, start=2):
            bc = (rec.get(bc_key) or "").strip().upper()
            if not bc:
                continue
            if not set(bc) <= _BASES:
                raise ValueError(f"{path}: line {n}: barcode is not ACGT: {bc!r}")
            try:
                row, col = int(rec[row_key]), int(rec[col_key])
            except (TypeError, ValueError):
                raise ValueError(
                    f"{path}: line {n}: row/col must be integers "
                    f"(got {rec.get(row_key)!r}, {rec.get(col_key)!r})") from None
            if row < 0 or col < 0:
                raise ValueError(f"{path}: line {n}: row/col are 0-based and cannot be negative")
            label = (rec.get(label_key) or "").strip() if label_key else ""
            spots.append(Spot(bc, row, col, label))
    if not spots:
        raise ValueError(f"{path}: layout file has no spots")
    return spots


def load_layout(whitelist_path: str | Path | None = None,
                layout_path: str | Path | None = None,
                bc2_len: int | None = None) -> BarcodeLayout:
    """Build the layout from a layout file, else the whitelist's XxY labels,
    else the whitelist order (see the module docstring for the conventions).

    bc2_len  length of the first barcode block (default: half the barcode).
    Raises ValueError with a message meant for the user when the inputs do not
    describe a complete array.
    """
    if layout_path:
        layout_path = Path(layout_path)
        spots = _read_layout_file(layout_path)
        n_rows = max(s.row for s in spots) + 1
        n_cols = max(s.col for s in spots) + 1
        try:
            layout = BarcodeLayout(spots, n_rows, n_cols, source="layout-file",
                                   block_len=bc2_len)
        except ValueError as exc:
            raise ValueError(f"{layout_path}: {exc}") from None
        if whitelist_path:
            wl = {bc for bc, _ in read_whitelist(whitelist_path)}
            have = set(layout.positions())
            missing, extra = sorted(wl - have), sorted(have - wl)
            if missing or extra:
                parts = []
                if missing:
                    parts.append(f"{len(missing)} whitelist barcode(s) have no position "
                                 f"(e.g. {missing[:3]})")
                if extra:
                    parts.append(f"{len(extra)} layout barcode(s) are not in the whitelist "
                                 f"(e.g. {extra[:3]})")
                raise ValueError(f"{layout_path} does not match the whitelist: "
                                 + "; ".join(parts))
        return layout

    if not whitelist_path:
        raise ValueError("load_layout needs a whitelist or a layout file")
    entries = read_whitelist(whitelist_path)
    try:
        labelled = _spots_from_labels(entries)
        if labelled is not None:
            spots, n_rows, n_cols = labelled
            return BarcodeLayout(spots, n_rows, n_cols, source="whitelist-labels",
                                 block_len=bc2_len)
        n_rows, n_cols, note = _implicit_shape([bc for bc, _ in entries], bc2_len)
        spots = [Spot(bc, i // n_cols, i % n_cols, label)
                 for i, (bc, label) in enumerate(entries)]
        return BarcodeLayout(spots, n_rows, n_cols, source="whitelist-order",
                             block_len=bc2_len, notes=[note] if note else [])
    except ValueError as exc:
        raise ValueError(f"{whitelist_path}: {exc}") from None


def read_tissue_positions(path: str | Path) -> dict[str, dict]:
    """Read tissue_positions.csv → {barcode: {in_tissue, array_row, array_col,
    pxl_row_in_fullres, pxl_col_in_fullres}}.  array_row / array_col are ints
    (None when absent or unreadable); the other values are kept as text."""
    def as_int(text: str | None) -> int | None:
        try:
            return int((text or "").strip())
        except ValueError:
            return None

    out: dict[str, dict] = {}
    with open(path, newline="") as fh:
        for rec in csv.DictReader(fh):
            bc = (rec.get("barcode") or "").strip()
            if bc:
                out[bc] = {
                    "in_tissue":          (rec.get("in_tissue") or "").strip(),
                    "array_row":          as_int(rec.get("array_row")),
                    "array_col":          as_int(rec.get("array_col")),
                    "pxl_row_in_fullres": (rec.get("pxl_row_in_fullres") or "").strip(),
                    "pxl_col_in_fullres": (rec.get("pxl_col_in_fullres") or "").strip(),
                }
    return out


def compare_tissue_positions(layout: BarcodeLayout, positions: dict[str, dict]) -> dict:
    """Was a tissue_positions.csv written with this layout?

    `positions` is what read_tissue_positions() returns.  A spot of the table
    differs when the layout puts another barcode (or none) at its
    (array_row, array_col).  Returns {"n_spots", "n_different", "example"};
    `example` is a sentence about the first differing spot, or "".
    """
    n_spots = n_different = 0
    example = ""
    for bc, rec in positions.items():
        r, c = rec.get("array_row"), rec.get("array_col")
        if r is None or c is None:
            continue
        n_spots += 1
        inside = 0 <= r < layout.n_rows and 0 <= c < layout.n_cols
        expected = layout.barcode_at(r, c) if inside else None
        if expected != bc:
            n_different += 1
            if not example:
                example = (f"row {r}, column {c}: the table has {bc}, the layout has "
                           f"{expected if expected else 'no such spot'}")
    return {"n_spots": n_spots, "n_different": n_different, "example": example}


# ── command line ──────────────────────────────────────────────────────────────

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--whitelist", default=None,
                    help="Barcode whitelist (BC2+BC1 per line, optionally ',XxY' position labels)")
    ap.add_argument("--layout", default=None,
                    help="Explicit layout file (barcode,row,col); overrides the whitelist's "
                         "labels and order")
    ap.add_argument("--bc2-len", type=int, default=None,
                    help="Length of the first barcode block (default: half the barcode)")
    ap.add_argument("--out", default=None,
                    help="Write the layout table here (a .json summary is written next to it)")
    ap.add_argument("--positions", default=None,
                    help="tissue_positions.csv to copy in_tissue and pixel centres from")
    ap.add_argument("--spot-um", type=float, default=None,
                    help="Spot (channel) width in µm; adds physical centres x_um / y_um")
    ap.add_argument("--pitch-um", type=float, default=None,
                    help="Spot-to-spot pitch in µm (default: twice the spot width)")
    ap.add_argument("--make-layout", default=None, metavar="LAYOUT.csv",
                    help="Write an explicit layout file (barcode,row,col,label)")
    ap.add_argument("--transpose", action="store_true",
                    help="With --make-layout: swap rows and columns (applied first)")
    ap.add_argument("--flip-rows", action="store_true",
                    help="With --make-layout: reverse the row order (top <-> bottom)")
    ap.add_argument("--flip-cols", action="store_true",
                    help="With --make-layout: reverse the column order (left <-> right)")
    args = ap.parse_args()

    if not args.whitelist and not args.layout:
        ap.error("give --whitelist and/or --layout")
    try:
        layout = load_layout(args.whitelist, args.layout, args.bc2_len)
    except (ValueError, OSError) as exc:
        print(f"[layout] error: {exc}", file=sys.stderr)
        return 1
    print(f"[layout] {layout.describe()}")
    print(f"[layout] corners on the image: {layout.describe_corners()}")
    for note in layout.notes:
        print(f"[layout] note: {note}")

    if args.make_layout:
        out = layout.transformed(flip_rows=args.flip_rows, flip_cols=args.flip_cols,
                                 transpose=args.transpose)
        out.write_layout_file(Path(args.make_layout))
        print(f"[layout] layout file written to {args.make_layout} "
              f"({out.n_rows}x{out.n_cols})")

    if args.out:
        positions = None
        if args.positions:
            if Path(args.positions).exists():
                positions = read_tissue_positions(args.positions)
            else:
                print(f"[layout] {args.positions} not found — pixel columns left empty")
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        layout.write_csv(out_path, positions=positions, spot_um=args.spot_um,
                         pitch_um=args.pitch_um)
        info = layout.summary()
        info["spot_um"] = args.spot_um
        info["pitch_um"] = args.pitch_um or (2.0 * args.spot_um if args.spot_um else None)
        info["spot_fill"] = spot_fill()
        info["has_image_positions"] = bool(positions)
        out_path.with_suffix(".json").write_text(json.dumps(info, indent=2) + "\n")
        print(f"[layout] {out_path} written ({len(layout):,} spots)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
