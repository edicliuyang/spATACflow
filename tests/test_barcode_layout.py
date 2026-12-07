"""Barcode layout: whitelist labels and order, layout files, spot geometry (stdlib only).

Run from the repo root:
    python -m pytest tests
"""

from __future__ import annotations

import csv
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from spatacflow.spatial.barcode_layout import (  # noqa: E402
    load_layout, read_tissue_positions, spot_center, spot_interval, spot_size,
)

WHITELIST = REPO / "spatacflow" / "data" / "whitelists" / "dbit_50x50.csv"
A = ["AAAA", "CCCC", "GGGG"]            # outer block (BC2): one per row
B = ["ACAC", "CACA", "GTGT", "TGTG"]    # inner block (BC1): one per column


class Tmp(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def write(self, name: str, text: str) -> Path:
        path = self.dir / name
        path.write_text(text)
        return path


class BundledWhitelist(Tmp):
    """whitelist/whitelist.csv: 'BC2+BC1,XxY'.  On the image 50x1 is the top-left
    spot and 1x1 the bottom-left (X counts rows from the bottom, Y columns from the left)."""

    def setUp(self):
        super().setUp()
        self.layout = load_layout(WHITELIST)
        self.lines = [ln.split(",") for ln in WHITELIST.read_text().split()]
        self.by_label = {label: bc for bc, label in self.lines}

    def test_shape_and_axes(self):
        self.assertEqual(self.layout.shape, (50, 50))
        self.assertEqual(self.layout.source, "whitelist-labels")
        # BC2 (first block, the X of the label) names the row, BC1 the column
        self.assertEqual((self.layout.row_block, self.layout.col_block), ("bc2", "bc1"))
        self.assertEqual(self.layout.notes, [])

    def test_corners(self):
        self.assertEqual(self.layout.corners(), {
            "top_left": "50x1", "top_right": "50x50",
            "bottom_left": "1x1", "bottom_right": "1x50"})
        for label, pos in {"50x1": (0, 0), "1x1": (49, 0), "50x50": (0, 49),
                           "1x50": (49, 49), "49x1": (1, 0), "50x2": (0, 1),
                           "7x31": (43, 30)}.items():
            self.assertEqual(self.layout.position(self.by_label[label]), pos, label)

    def test_file_is_listed_row_by_row(self):
        self.assertEqual(self.layout.position(self.lines[0][0]), (0, 0))
        self.assertEqual(self.layout.position(self.lines[49][0]), (0, 49))
        self.assertEqual(self.layout.position(self.lines[50][0]), (1, 0))
        self.assertEqual(self.layout.position(self.lines[2499][0]), (49, 49))

    def test_channel_barcodes_and_labels(self):
        first = self.lines[0][0]
        self.assertEqual(self.layout.row_barcodes[0], first[:8])
        self.assertEqual(self.layout.col_barcodes[0], first[8:])
        self.assertEqual(len(set(self.layout.row_barcodes)), 50)
        self.assertEqual(len(set(self.layout.col_barcodes)), 50)
        self.assertEqual(self.layout.at(0, 0).label, self.lines[0][1])

    def test_same_positions_without_the_label_column(self):
        plain = self.write("wl.txt", "\n".join(bc for bc, _ in self.lines) + "\n")
        layout = load_layout(plain)
        self.assertEqual(layout.source, "whitelist-order")
        self.assertEqual(layout.positions(), self.layout.positions())

    def test_labels_decide_whatever_the_line_order(self):
        shuffled = self.write("wl.csv", "\n".join(
            ",".join(ln) for ln in sorted(self.lines)) + "\n")
        self.assertEqual(load_layout(shuffled).positions(), self.layout.positions())


class WhitelistLabels(Tmp):
    def labelled(self, n_x: int, n_y: int) -> list[str]:
        # row X of the label is A[n_x - x] ... any consistent naming will do
        return [f"{A[n_x - x]}{B[y - 1]},{x}x{y}"
                for x in range(n_x, 0, -1) for y in range(1, n_y + 1)]

    def test_rectangular_labelled_array(self):
        layout = load_layout(self.write("wl.csv", "\n".join(self.labelled(3, 4)) + "\n"))
        self.assertEqual(layout.shape, (3, 4))          # X = 1..3 rows, Y = 1..4 columns
        self.assertEqual(layout.corners(), {
            "top_left": "3x1", "top_right": "3x4",
            "bottom_left": "1x1", "bottom_right": "1x4"})

    def test_missing_lines_are_an_error(self):
        lines = self.labelled(3, 4)[:8]                  # the X = 1 row is gone
        with self.assertRaisesRegex(ValueError, "do not describe a complete array"):
            load_layout(self.write("wl.csv", "\n".join(lines) + "\n"))

    def test_repeated_label_is_an_error(self):
        lines = self.labelled(3, 4)
        lines[5] = lines[5].split(",")[0] + ",3x1"
        with self.assertRaisesRegex(ValueError, "used twice"):
            load_layout(self.write("wl.csv", "\n".join(lines) + "\n"))

    def test_partly_labelled_file_is_an_error(self):
        lines = self.labelled(3, 4)
        lines[7] = lines[7].split(",")[0]
        with self.assertRaisesRegex(ValueError, "11 of 12"):
            load_layout(self.write("wl.csv", "\n".join(lines) + "\n"))

    def test_other_second_columns_are_not_positions(self):
        lines = [f"{a + b},spot{i}" for i, (a, b) in
                 enumerate((a, b) for a in A for b in B)]
        layout = load_layout(self.write("wl.csv", "\n".join(lines) + "\n"))
        self.assertEqual(layout.source, "whitelist-order")
        self.assertEqual(layout.at(0, 0).label, "spot0")


class ImplicitShapes(Tmp):
    def test_rectangular_product(self):
        # A outer, B inner: three rows of four spots
        path = self.write("wl.txt", "\n".join(a + b for a in A for b in B) + "\n")
        layout = load_layout(path)
        self.assertEqual(layout.shape, (3, 4))
        self.assertEqual(layout.row_barcodes, A)
        self.assertEqual(layout.col_barcodes, B)
        self.assertEqual(layout.position(A[0] + B[3]), (0, 3))
        self.assertEqual(layout.position(A[2] + B[0]), (2, 0))

    def test_rows_defined_by_the_second_block(self):
        path = self.write("wl.txt", "\n".join(b + a for a in A for b in B) + "\n")
        layout = load_layout(path)
        self.assertEqual(layout.shape, (3, 4))
        self.assertEqual((layout.row_block, layout.col_block), ("bc1", "bc2"))

    def test_unequal_block_lengths(self):
        path = self.write("wl.txt", "\n".join(a + b + "T" for a in A for b in B) + "\n")
        layout = load_layout(path, bc2_len=4)
        self.assertEqual(layout.shape, (3, 4))
        self.assertEqual(layout.blocks(A[1] + B[2] + "T"), (A[1], B[2] + "T"))

    def test_non_product_square_falls_back_with_a_note(self):
        bcs = ["AAAC", "AACA", "ACAA", "CAAA", "AAGG", "AGAG", "GAAG", "GGAA", "TTTT"]
        layout = load_layout(self.write("wl.txt", "\n".join(bcs) + "\n"))
        self.assertEqual(layout.shape, (3, 3))
        self.assertIsNone(layout.row_block)
        self.assertEqual(len(layout.notes), 1)
        self.assertEqual(layout.position("AACA"), (0, 1))     # 2nd line: row 0, column 1
        self.assertEqual(layout.position("CAAA"), (1, 0))

    def test_non_product_non_square_is_an_error(self):
        bcs = ["AAAC", "AACA", "ACAA", "CAAA", "AAGG", "AGAG", "GAAG"]
        with self.assertRaisesRegex(ValueError, "layout file"):
            load_layout(self.write("wl.txt", "\n".join(bcs) + "\n"))

    def test_header_or_junk_line_is_an_error(self):
        with self.assertRaisesRegex(ValueError, "line 1"):
            load_layout(self.write("wl.txt", "barcode\nAAAA\n"))


class ExplicitLayout(Tmp):
    def setUp(self):
        super().setUp()
        self.wl = self.write("wl.txt", "\n".join(a + b for a in A for b in B) + "\n")

    def test_layout_file_overrides_the_order(self):
        # a chip whose first whitelist line is the bottom row, not the top one
        lines = ["barcode,row,col"]
        for r, a in enumerate(A):
            for c, b in enumerate(B):
                lines.append(f"{a + b},{len(A) - 1 - r},{c}")
        layout = load_layout(self.wl, self.write("layout.csv", "\n".join(lines) + "\n"))
        self.assertEqual(layout.source, "layout-file")
        self.assertEqual(layout.shape, (3, 4))
        self.assertEqual(layout.position(A[0] + B[0]), (2, 0))
        self.assertEqual(layout.row_barcodes, A[::-1])

    def test_layout_file_overrides_the_labels(self):
        labelled = self.write("wl.csv", "\n".join(
            f"{a + b},{len(A) - i}x{j + 1}"
            for i, a in enumerate(A) for j, b in enumerate(B)) + "\n")
        self.assertEqual(load_layout(labelled).position(A[0] + B[0]), (0, 0))
        self.assertEqual(load_layout(labelled).position(A[2] + B[1]), (2, 1))
        # the layout file puts the first block along the columns instead
        lines = ["barcode,row,col"] + [f"{a + b},{r},{c}"
                                       for c, a in enumerate(A) for r, b in enumerate(B)]
        layout = load_layout(labelled, self.write("layout.csv", "\n".join(lines) + "\n"))
        self.assertEqual((layout.source, layout.shape), ("layout-file", (4, 3)))
        self.assertEqual(layout.position(A[2] + B[1]), (1, 2))

    def test_generated_layout_round_trips(self):
        base = load_layout(self.wl)                     # 3 rows (A) x 4 columns (B)
        out = self.dir / "made.csv"
        base.transformed(flip_rows=True, transpose=True).write_layout_file(out)
        again = load_layout(self.wl, out)
        self.assertEqual(again.shape, (4, 3))
        # A[1]+B[3] is at (1, 3); transpose: (3, 1); flip rows: row -> 3 - row
        self.assertEqual(again.position(A[1] + B[3]), (0, 1))
        self.assertEqual((again.row_block, again.col_block), ("bc1", "bc2"))

    def test_tsv_and_array_column_names(self):
        lines = ["barcode\tarray_row\tarray_col"]
        lines += [f"{a + b}\t{r}\t{c}" for r, a in enumerate(A) for c, b in enumerate(B)]
        layout = load_layout(self.wl, self.write("layout.tsv", "\n".join(lines) + "\n"))
        self.assertEqual(layout.shape, (3, 4))
        self.assertEqual(layout.corners()["top_right"], A[0] + B[3])    # unlabelled: barcodes

    def test_problems_are_reported(self):
        good = [f"{a + b},{r},{c}" for r, a in enumerate(A) for c, b in enumerate(B)]
        cases = {
            "duplicate position": good[:-1] + [f"{A[2] + B[3]},0,0"],
            "missing barcode":    good[:-1] + ["TTTTTTTT,2,3"],
            "incomplete array":   good[:-1],
            "duplicate barcode":  good[:-1] + [good[0].split(",")[0] + ",2,3"],
        }
        for name, body in cases.items():
            path = self.write("bad.csv", "barcode,row,col\n" + "\n".join(body) + "\n")
            with self.assertRaises(ValueError, msg=name):
                load_layout(self.wl, path)
        with self.assertRaisesRegex(ValueError, "header"):
            load_layout(self.wl, self.write("nohdr.csv", "\n".join(good) + "\n"))


class Geometry(unittest.TestCase):
    def test_spots_tile_a_2n_minus_1_unit_axis(self):
        n, extent = 50, 9900.0                  # 99 units of 100 px
        self.assertEqual(spot_size(n, extent), 100.0)
        self.assertEqual(spot_interval(0, n, extent), (0.0, 100.0))
        self.assertEqual(spot_interval(49, n, extent), (9800.0, 9900.0))
        self.assertEqual(spot_center(0, n, extent), 50.0)
        self.assertEqual(spot_center(49, n, extent), 9850.0)
        # centre is the middle of the interval for every spot
        for i in range(n):
            lo, hi = spot_interval(i, n, extent)
            self.assertAlmostEqual(spot_center(i, n, extent), (lo + hi) / 2)

    def test_single_spot_axis(self):
        self.assertEqual(spot_interval(0, 1, 80.0), (0.0, 80.0))


class TableOutput(Tmp):
    def test_layout_table_with_positions_and_physical_coordinates(self):
        wl = self.write("wl.txt", "\n".join(a + b for a in A for b in B) + "\n")
        layout = load_layout(wl)
        pos = self.write("tissue_positions.csv",
                         "barcode,in_tissue,array_row,array_col,"
                         "pxl_row_in_fullres,pxl_col_in_fullres\n"
                         f"{A[1] + B[2]},1,1,2,150.5,250.5\n")
        out = self.dir / "barcode_layout.csv"
        layout.write_csv(out, positions=read_tissue_positions(pos), spot_um=50)
        with open(out, newline="") as fh:
            rows = {r["barcode"]: r for r in csv.DictReader(fh)}
        self.assertEqual(len(rows), 12)
        rec = rows[A[1] + B[2]]
        self.assertEqual((rec["array_row"], rec["array_col"]), ("1", "2"))
        self.assertEqual((rec["bc2"], rec["bc1"]), (A[1], B[2]))
        self.assertEqual((rec["x_um"], rec["y_um"]), ("225.0", "125.0"))
        self.assertEqual((rec["in_tissue"], rec["pxl_row_in_fullres"]), ("1", "150.5"))
        self.assertEqual(rows[A[0] + B[0]]["in_tissue"], "")
        # plain "\n" line ends, also for the layout file (csv's default is "\r\n")
        made = self.dir / "layout.csv"
        layout.write_layout_file(made)
        for path in (out, made):
            self.assertNotIn(b"\r", path.read_bytes(), path.name)


if __name__ == "__main__":
    unittest.main()
