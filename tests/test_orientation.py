"""Orientation check: tissue mask against fragment map (stdlib only).

Run from the repo root:
    python -m pytest tests
"""

from __future__ import annotations

import csv
import math
import random
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from spatacflow.spatial import image_metrics as iq  # noqa: E402
from spatacflow.spatial.barcode_layout import (  # noqa: E402
    compare_tissue_positions, load_layout, read_tissue_positions,
)
from spatacflow.preprocessing.fragment_counts import write_barcode_counts  # noqa: E402

WHITELIST = REPO / "spatacflow" / "data" / "whitelists" / "dbit_50x50.csv"


def tissue_mask(n_rows: int, n_cols: int, shape: str) -> list[list[int]]:
    """0/1 grid in image coordinates.

    "lopsided"   off-centre blob with a corner cut off: no symmetry
    "disc"       centred disc: every orientation looks the same
    "left_right" mirror-symmetric left to right only
    """
    grid = []
    for r in range(n_rows):
        line = []
        for c in range(n_cols):
            y, x = (r + 0.5) / n_rows, (c + 0.5) / n_cols
            if shape == "disc":
                inside = (x - 0.5) ** 2 + (y - 0.5) ** 2 <= 0.3 ** 2
            elif shape == "left_right":
                inside = abs(x - 0.5) <= 0.1 + 0.3 * y and 0.15 <= y <= 0.8
            else:
                inside = (((x - 0.38) / 0.30) ** 2 + ((y - 0.60) / 0.22) ** 2 <= 1.0
                          and not (x < 0.25 and y > 0.65))
            line.append(1 if inside else 0)
        grid.append(line)
    return grid


def counts_for(layout, tissue, seed: int = 0, on: float = 400.0, off: float = 12.0) -> dict:
    """Fragment counts a chip with this (true) layout would give."""
    rng = random.Random(seed)
    counts = {}
    for r in range(layout.n_rows):
        for c in range(layout.n_cols):
            mean = (on if tissue[r][c] else off) * math.exp(rng.gauss(0.0, 0.35))
            counts[layout.barcode_at(r, c)] = max(0, round(rng.gauss(mean, math.sqrt(mean))))
    return counts


def flags_to_kwargs(flags: str) -> dict:
    return {"transpose": "--transpose" in flags, "flip_rows": "--flip-rows" in flags,
            "flip_cols": "--flip-cols" in flags}


class ScoreOrientations(unittest.TestCase):
    def setUp(self):
        self.truth = load_layout(WHITELIST)
        self.tissue = tissue_mask(50, 50, "lopsided")
        self.counts = counts_for(self.truth, self.tissue)

    def test_correct_layout_is_supported(self):
        rep = iq.score_orientations(self.truth, self.tissue, self.counts)
        self.assertEqual(rep["status"], "supported")
        self.assertGreater(rep["r_as_configured"], 0.8)
        self.assertEqual(rep["not_distinguishable"], [])
        self.assertEqual(len(rep["orientations"]), 8)
        self.assertLess(rep["gain"], 0)

    def test_every_wrong_orientation_is_found_and_the_advice_undoes_it(self):
        for key, transpose, flip_rows, flip_cols, _ in iq.ORIENTATIONS[1:]:
            wrong = self.truth.transformed(transpose=transpose, flip_rows=flip_rows,
                                           flip_cols=flip_cols)
            rep = iq.score_orientations(wrong, self.tissue, self.counts)
            self.assertEqual(rep["status"], "mismatch", key)
            self.assertGreaterEqual(rep["gain"], iq.ORIENT_MISMATCH_GAIN, key)
            fixed = wrong.transformed(**flags_to_kwargs(rep["best_alternative_flags"]))
            self.assertEqual(fixed.positions(), self.truth.positions(), key)

    def test_a_column_by_column_reading_of_the_whitelist_is_a_mismatch(self):
        # the whitelist read the other way round (1x1 top-right):
        # line i -> row i % 50, column i // 50
        lines = [ln.split(",")[0] for ln in WHITELIST.read_text().split()]
        with tempfile.TemporaryDirectory() as tmp:
            other = Path(tmp) / "layout.csv"
            other.write_text("barcode,row,col\n" + "".join(
                f"{bc},{i % 50},{i // 50}\n" for i, bc in enumerate(lines)))
            rep = iq.score_orientations(load_layout(WHITELIST, other), self.tissue,
                                        self.counts)
        self.assertEqual(rep["status"], "mismatch")
        self.assertEqual(rep["best_alternative"], "transpose")
        self.assertEqual(rep["best_alternative_flags"], "--transpose")

    def test_symmetric_tissue_is_inconclusive(self):
        tissue = tissue_mask(50, 50, "disc")
        rep = iq.score_orientations(self.truth, tissue, counts_for(self.truth, tissue))
        self.assertEqual(rep["status"], "inconclusive")
        self.assertEqual(len(rep["not_distinguishable"]), 7)

    def test_mirror_symmetric_tissue_names_what_it_cannot_tell_apart(self):
        tissue = tissue_mask(50, 50, "left_right")
        rep = iq.score_orientations(self.truth, tissue, counts_for(self.truth, tissue))
        self.assertEqual(rep["status"], "inconclusive")
        self.assertEqual(rep["not_distinguishable"], ["flip_cols"])

    def test_too_little_tissue_is_not_assessed(self):
        tissue = [[0] * 50 for _ in range(50)]
        tissue[3][4] = 1
        rep = iq.score_orientations(self.truth, tissue, self.counts)
        self.assertEqual(rep["status"], "not_assessed")
        self.assertIn("at least", rep["reason"])

    def test_rectangular_array_only_tries_orientations_that_fit(self):
        a = ["".join(p) for p in __import__("itertools").product("ACGT", repeat=3)][:30]
        b = ["".join(p) for p in __import__("itertools").product("ACGT", repeat=3)][:60]
        with tempfile.TemporaryDirectory() as tmp:
            wl = Path(tmp) / "wl.txt"                       # 30 rows of 60 spots
            wl.write_text("\n".join(x + y for x in a for y in b) + "\n")
            layout = load_layout(wl)
        self.assertEqual(layout.shape, (30, 60))
        tissue = tissue_mask(30, 60, "lopsided")
        rep = iq.score_orientations(layout, tissue, counts_for(layout, tissue))
        self.assertEqual(rep["status"], "supported")
        self.assertEqual(sorted(rep["orientations"]),
                         ["as_configured", "flip_cols", "flip_rows", "flip_rows_flip_cols"])

    def test_flags(self):
        self.assertEqual(iq.orientation_flags("as_configured"), "")
        self.assertEqual(iq.orientation_flags("transpose_flip_rows"), "--transpose --flip-rows")


class DeadChannels(unittest.TestCase):
    """Spots in failed channels are empty whatever lies under them."""

    DEAD_COLS = (1, 3, 10, 11, 38)

    def setUp(self):
        self.truth = load_layout(WHITELIST)
        self.tissue = tissue_mask(50, 50, "lopsided")
        self.counts = counts_for(self.truth, self.tissue)
        self.dead = {self.truth.barcode_at(r, c) for c in self.DEAD_COLS for r in range(50)}
        for bc in self.dead:
            self.counts[bc] = 0

    def test_leaving_them_out_raises_the_agreement(self):
        with_dead = iq.score_orientations(self.truth, self.tissue, self.counts)
        without = iq.score_orientations(self.truth, self.tissue, self.counts,
                                        exclude=self.dead)
        self.assertEqual((with_dead["spots_excluded"], without["spots_excluded"]), (0, 250))
        self.assertGreater(without["r_as_configured"], with_dead["r_as_configured"] + 0.05)
        self.assertEqual(without["status"], "supported")

    def test_a_wrong_orientation_is_still_found(self):
        wrong = self.truth.transformed(transpose=True, flip_rows=True)
        rep = iq.score_orientations(wrong, self.tissue, self.counts, exclude=self.dead)
        self.assertEqual(rep["status"], "mismatch")
        fixed = wrong.transformed(**flags_to_kwargs(rep["best_alternative_flags"]))
        self.assertEqual(fixed.positions(), self.truth.positions())

    def test_barcodes_outside_the_layout_are_ignored(self):
        rep = iq.score_orientations(self.truth, self.tissue, self.counts,
                                    exclude={"TTTTTTTTTTTTTTTT"})
        self.assertEqual(rep["spots_excluded"], 0)


class CheckOrientationFiles(unittest.TestCase):
    """check_orientation(): tissue_positions.csv + barcode_counts.tsv on disk."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tissue_dir = Path(self._tmp.name) / "tissue"
        self.outs = Path(self._tmp.name) / "outs"
        self.tissue_dir.mkdir()
        self.outs.mkdir()
        self.truth = load_layout(WHITELIST)
        self.tissue = tissue_mask(50, 50, "lopsided")
        counts = counts_for(self.truth, self.tissue)
        write_barcode_counts(self.outs / "barcode_counts.tsv",
                             {bc: [n, n] for bc, n in counts.items()})

    def tearDown(self):
        self._tmp.cleanup()

    def write_positions(self, layout) -> Path:
        path = self.tissue_dir / "tissue_positions.csv"
        with open(path, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["barcode", "in_tissue", "array_row", "array_col",
                        "pxl_row_in_fullres", "pxl_col_in_fullres"])
            for r in range(50):
                for c in range(50):
                    w.writerow([layout.barcode_at(r, c), self.tissue[r][c], r, c,
                                10 + 40 * r, 10 + 40 * c])
        return path

    def test_consistent_run(self):
        self.write_positions(self.truth)
        rep = iq.check_orientation(self.tissue_dir, self.outs, WHITELIST)
        self.assertEqual(rep["status"], "supported")
        self.assertTrue(rep["positions_match_layout"])
        self.assertEqual((rep["tissue_spots"], rep["off_tissue_spots"]),
                         (sum(map(sum, self.tissue)), 2500 - sum(map(sum, self.tissue))))

    def test_positions_written_with_another_layout(self):
        path = self.write_positions(self.truth.transformed(transpose=True))
        rep = iq.check_orientation(self.tissue_dir, self.outs, WHITELIST)
        # the image side (which positions are tissue) is unchanged, so the
        # configured layout is still the one that fits ...
        self.assertEqual(rep["status"], "supported")
        # ... but the table's barcodes are not the layout's
        self.assertFalse(rep["positions_match_layout"])
        self.assertIn("row 0, column 1", rep["positions_mismatch_example"])
        diff = compare_tissue_positions(self.truth, read_tissue_positions(path))
        self.assertEqual((diff["n_spots"], diff["n_different"]), (2500, 2450))

    def test_failed_channels_come_from_channel_qc(self):
        self.write_positions(self.truth)
        self.assertEqual(iq.check_orientation(self.tissue_dir, self.outs,
                                              WHITELIST)["spots_excluded"], 0)
        dead_cols = (10, 11)
        with open(self.outs / "channel_factors.csv", "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["barcode", "array_row", "array_col", "unique_fragments",
                        "row_status", "col_status", "size_factor", "masked"])
            for r in range(50):
                for c in range(50):
                    dead = c in dead_cols
                    w.writerow([self.truth.barcode_at(r, c), r, c, 0, "ok",
                                "failed" if dead else "high", 1.0, int(dead)])
        rep = iq.check_orientation(self.tissue_dir, self.outs, WHITELIST)
        self.assertEqual(rep["spots_excluded"], 100)      # failed only, not "high"
        self.assertEqual(rep["status"], "supported")
        self.assertEqual(iq.failed_channel_barcodes(self.outs / "nowhere"), set())

    def test_missing_inputs(self):
        rep = iq.check_orientation(self.tissue_dir, self.outs, WHITELIST)
        self.assertEqual(rep["status"], "not_assessed")
        self.assertIn("tissue_positions.csv", rep["reason"])
        self.assertEqual(iq.check_orientation(self.tissue_dir, self.outs, None)["status"],
                         "not_assessed")


if __name__ == "__main__":
    unittest.main()
