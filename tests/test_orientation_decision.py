"""Image orientation decision of tissue detection (stdlib only).

spatacflow/spatial/orientation.py: choose_orientation() and the helpers around it.  The
measurement itself (score_orientations) is covered by test_orientation.py.

Run from the repo root:
    python -m pytest tests
"""

from __future__ import annotations

import itertools
import json
import random
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from spatacflow.spatial import orientation as ori  # noqa: E402
from spatacflow.spatial import image_metrics as iq  # noqa: E402
from spatacflow.spatial.barcode_layout import load_layout  # noqa: E402
from test_orientation import WHITELIST, counts_for, tissue_mask  # noqa: E402

TURNED = [key for key, *_ in ori.ORIENTATIONS[1:]]      # the 7 ways to be wrong


def supplied_grid(truth, tissue, key: str) -> list[list[int]]:
    """Tissue per spot as seen on an image that is turned by `key`.

    `tissue` is where the tissue really lies on the chip (rows and columns of
    the configured layout).  The photograph is turned so that the layout
    transformed by `key` is the one that fits it.  Built from the layout alone,
    not with orient_grid(), so that the two check each other.
    """
    transpose, flip_rows, flip_cols = ori._flags(key)
    fits = truth.transformed(transpose=transpose, flip_rows=flip_rows, flip_cols=flip_cols)
    on_tissue = {truth.barcode_at(r, c)
                 for r in range(truth.n_rows) for c in range(truth.n_cols) if tissue[r][c]}
    return [[int(fits.barcode_at(r, c) in on_tissue) for c in range(fits.n_cols)]
            for r in range(fits.n_rows)]


def rectangular_layout(tmp: str):
    """30 rows of 60 spots (no labels: the whitelist order)."""
    a = ["".join(p) for p in itertools.product("ACGT", repeat=3)][:30]
    b = ["".join(p) for p in itertools.product("ACGT", repeat=3)][:60]
    wl = Path(tmp) / "wl.txt"
    wl.write_text("\n".join(x + y for x in a for y in b) + "\n")
    return load_layout(wl)


class ImageOperations(unittest.TestCase):
    """What each operation does to an image, on a grid small enough to read."""

    GRID = [[1, 2, 3],
            [4, 5, 6]]
    EXPECTED = {
        "flip_tb":       [[4, 5, 6], [1, 2, 3]],
        "flip_lr":       [[3, 2, 1], [6, 5, 4]],
        "rot180":        [[6, 5, 4], [3, 2, 1]],
        "transpose":     [[1, 4], [2, 5], [3, 6]],
        "rot90cw":       [[4, 1], [5, 2], [6, 3]],
        "rot90ccw":      [[3, 6], [2, 5], [1, 4]],
        "antitranspose": [[6, 3], [5, 2], [4, 1]],
    }

    def test_each_operation_does_what_its_name_says(self):
        self.assertEqual(sorted(self.EXPECTED), sorted(ori.OPERATIONS))
        for name, expected in self.EXPECTED.items():
            key = ori.key_of_operation(name)
            self.assertEqual(ori.orient_grid(self.GRID, key), expected, name)
            self.assertEqual(ori.swaps_axes(key), len(expected) == 3, name)
        self.assertEqual(ori.orient_grid(self.GRID, "as_configured"), self.GRID)

    def test_names(self):
        self.assertEqual(ori.REQUESTS[:2], ("auto", "fixed"))
        self.assertEqual(len(set(ori.OPERATIONS)), 7)
        for key, *_ in ori.ORIENTATIONS:
            self.assertEqual(ori.key_of_operation(ori.operation_name(key)), key)
            self.assertTrue(ori.operation_text(key), key)
        self.assertEqual(ori.key_of_operation("fixed"), "as_configured")
        with self.assertRaises(ValueError):
            ori.key_of_operation("sideways")

    def test_one_operation_after_another(self):
        probe = [[4 * r + c for c in range(4)] for r in range(4)]
        keys = [key for key, *_ in ori.ORIENTATIONS]
        for first, then in itertools.product(keys, keys):
            both = ori.compose_keys(first, then)
            self.assertEqual(ori.orient_grid(ori.orient_grid(probe, first), then),
                             ori.orient_grid(probe, both), (first, then))
        cw, ccw = ori.key_of_operation("rot90cw"), ori.key_of_operation("rot90ccw")
        self.assertEqual(ori.compose_keys(cw, ccw), "as_configured")
        self.assertEqual(ori.compose_keys(cw, cw), ori.key_of_operation("rot180"))
        for name in ("flip_tb", "flip_lr", "rot180", "transpose", "antitranspose"):
            key = ori.key_of_operation(name)
            self.assertEqual(ori.compose_keys(key, key), "as_configured", name)


class TurnedImage(unittest.TestCase):
    def setUp(self):
        self.truth = load_layout(WHITELIST)
        self.tissue = tissue_mask(50, 50, "lopsided")
        self.counts = counts_for(self.truth, self.tissue)

    def test_the_image_as_the_chip_lies_is_kept(self):
        d = ori.choose_orientation(self.truth, self.tissue, self.counts)
        self.assertEqual((d["outcome"], d["operation"], d["reoriented"]),
                         ("confirmed", "as_supplied", False))
        self.assertGreater(d["r_as_supplied"], 0.8)
        self.assertEqual(d["r_used"], d["r_as_supplied"])
        self.assertEqual(len(d["scores"]), 8)
        self.assertEqual(ori.unconfirmed_level(d), 0)
        self.assertIn("fits the sequencing data as supplied", d["message"])

    def test_every_turned_image_is_brought_back(self):
        for key in TURNED:
            supplied = supplied_grid(self.truth, self.tissue, key)
            d = ori.choose_orientation(self.truth, supplied, self.counts)
            self.assertEqual(d["outcome"], "reoriented", key)
            self.assertEqual((d["orientation_key"], d["operation"]),
                             (key, ori.operation_name(key)))
            self.assertTrue(d["reoriented"], key)
            self.assertEqual(d["tied_with"], [], key)
            self.assertGreater(d["r_used"], 0.8, key)
            self.assertGreaterEqual(d["r_used"] - d["r_as_supplied"],
                                    ori.ORIENT_APPLY_GAIN, key)
            # the operation gives back exactly where the tissue lies on the chip
            self.assertEqual(ori.orient_grid(supplied, d["orientation_key"]),
                             self.tissue, key)
            self.assertEqual(ori.unconfirmed_level(d), 0, key)
            self.assertIn(ori.operation_text(key), d["message"], key)

    def test_fixed_keeps_the_image_and_says_what_fits_better(self):
        key = ori.key_of_operation("rot90cw")
        supplied = supplied_grid(self.truth, self.tissue, key)
        d = ori.choose_orientation(self.truth, supplied, self.counts, "fixed")
        self.assertEqual((d["outcome"], d["operation"], d["reoriented"]),
                         ("fixed", "as_supplied", False))
        self.assertEqual((d["best_other"], d["check_status"]), ("rot90cw", "mismatch"))
        self.assertIn("rotated by 90 degrees clockwise", d["message"])
        self.assertEqual(ori.unconfirmed_level(d), 0)     # the step-6 check raises the alarm

    def test_an_operation_set_by_hand_is_applied(self):
        key = ori.key_of_operation("flip_lr")
        supplied = supplied_grid(self.truth, self.tissue, key)
        right = ori.choose_orientation(self.truth, supplied, self.counts, "flip_lr")
        self.assertEqual((right["outcome"], right["orientation_key"]), ("pinned", key))
        self.assertGreater(right["r_used"], 0.8)
        wrong = ori.choose_orientation(self.truth, supplied, self.counts, "rot180")
        self.assertEqual((wrong["outcome"], wrong["operation"]), ("pinned", "rot180"))
        self.assertLess(wrong["r_used"], right["r_used"] - 0.2)
        # without counts there is nothing to compare, and the request still holds
        blind = ori.choose_orientation(self.truth, supplied, None, "flip_lr")
        self.assertEqual((blind["outcome"], blind["operation"], blind["r_used"]),
                         ("pinned", "flip_lr", None))

    def test_unknown_request(self):
        with self.assertRaises(ValueError):
            ori.choose_orientation(self.truth, self.tissue, self.counts, "upside_down")


class UnclearCases(unittest.TestCase):
    """Nothing is turned unless the data say so clearly."""

    def setUp(self):
        self.truth = load_layout(WHITELIST)

    def test_round_tissue_cannot_be_confirmed(self):
        tissue = tissue_mask(50, 50, "disc")
        d = ori.choose_orientation(self.truth, tissue, counts_for(self.truth, tissue))
        self.assertEqual((d["outcome"], d["reoriented"]), ("not_confirmed", False))
        self.assertEqual(len(d["tied_with"]), 7)
        self.assertFalse(d["weak_agreement"])
        self.assertEqual(ori.unconfirmed_level(d), 1)
        self.assertIn("could not be confirmed", d["message"])

    def test_mirror_symmetric_tissue_the_right_way_round(self):
        tissue = tissue_mask(50, 50, "left_right")
        d = ori.choose_orientation(self.truth, tissue, counts_for(self.truth, tissue))
        self.assertEqual((d["outcome"], d["reoriented"]), ("not_confirmed", False))
        self.assertEqual(d["tied_with"], ["flip_lr"])
        self.assertIn("fits about as well", d["message"])

    def test_mirror_symmetric_tissue_upside_down_is_turned_and_flagged(self):
        tissue = tissue_mask(50, 50, "left_right")
        counts = counts_for(self.truth, tissue)
        supplied = supplied_grid(self.truth, tissue, "flip_rows")
        d = ori.choose_orientation(self.truth, supplied, counts)
        self.assertEqual(d["outcome"], "reoriented_ambiguous")
        self.assertEqual(sorted([d["operation"]] + d["tied_with"]), ["flip_tb", "rot180"])
        self.assertEqual(ori.unconfirmed_level(d), 2)
        self.assertIn("--orientation", d["message"])
        # either candidate puts the tissue where it lies, up to the mirror
        back = ori.orient_grid(supplied, d["orientation_key"])
        self.assertIn(back, (tissue, [line[::-1] for line in tissue]))

    def test_fragments_unrelated_to_the_tissue_turn_nothing(self):
        tissue = tissue_mask(50, 50, "lopsided")
        rng = random.Random(11)
        for _ in range(5):
            counts = {bc: rng.randrange(0, 200) for bc in self.truth.positions()}
            d = ori.choose_orientation(self.truth, tissue, counts)
            self.assertEqual((d["outcome"], d["reoriented"]), ("not_confirmed", False))
            self.assertTrue(d["weak_agreement"])
            self.assertIn("barely agree", d["message"])

    def test_too_little_tissue_or_no_counts(self):
        tissue = [[0] * 50 for _ in range(50)]
        tissue[3][4] = 1
        d = ori.choose_orientation(self.truth, tissue,
                                   counts_for(self.truth, tissue_mask(50, 50, "lopsided")))
        self.assertEqual((d["outcome"], d["reoriented"]), ("not_assessed", False))
        self.assertIn("at least", d["reason"])
        for counts in (None, {}):
            d = ori.choose_orientation(self.truth, tissue_mask(50, 50, "lopsided"), counts)
            self.assertEqual((d["outcome"], d["reason"]),
                             ("not_assessed", "no fragment counts"))
            self.assertEqual(ori.unconfirmed_level(d), 1)
            self.assertIn("not checked", d["message"])


class Thresholds(unittest.TestCase):
    """Acting needs more than reporting."""

    def decide(self, r_supplied: float, r_best: float, gain: float, status: str) -> dict:
        report = {
            "status": status, "r_as_configured": r_supplied,
            "best_alternative": "flip_rows", "best_alternative_r": r_best,
            "best_alternative_flags": "--flip-rows", "gain": gain,
            "orientations": {"as_configured": r_supplied, "flip_rows": r_best,
                             "flip_cols": -0.2, "flip_rows_flip_cols": -0.1},
            "not_distinguishable": [], "tissue_spots": 500, "off_tissue_spots": 2000,
            "spots_excluded": 0,
        }
        layout = load_layout(WHITELIST)
        with mock.patch.object(ori, "score_orientations", return_value=report):
            return ori.choose_orientation(layout, [[0]], {"x": 1})

    def test_acting_is_stricter_than_reporting(self):
        self.assertGreater(ori.ORIENT_APPLY_MIN_R, ori.ORIENT_MIN_R)
        self.assertGreater(ori.ORIENT_APPLY_GAIN, ori.ORIENT_MISMATCH_GAIN)

    def test_between_the_two_thresholds_the_image_is_kept(self):
        low_r = ori.ORIENT_APPLY_MIN_R - 0.01
        low_gain = ori.ORIENT_APPLY_GAIN - 0.01
        for r_supplied, r_best, gain in ((0.05, low_r, low_r - 0.05),     # r too low to act
                                         (0.40, 0.40 + low_gain, low_gain),   # gain too small
                                         (0.12, 0.25, 0.13)):
            d = self.decide(r_supplied, r_best, gain, "mismatch")
            self.assertEqual((d["outcome"], d["reoriented"], d["operation"]),
                             ("suspected", False, "as_supplied"), (r_best, gain))
            self.assertEqual(ori.unconfirmed_level(d), 1)
            self.assertIn("--orientation flip_tb", d["message"])

    def test_at_the_thresholds_the_image_is_turned(self):
        d = self.decide(0.10, ori.ORIENT_APPLY_MIN_R, ori.ORIENT_APPLY_GAIN, "mismatch")
        self.assertEqual((d["outcome"], d["operation"]), ("reoriented", "flip_tb"))

    def test_a_second_candidate_close_to_the_best_is_reported(self):
        report_r = 0.80
        d = None
        report = {
            "status": "mismatch", "r_as_configured": 0.10,
            "best_alternative": "flip_rows", "best_alternative_r": report_r,
            "best_alternative_flags": "--flip-rows", "gain": 0.70,
            "orientations": {"as_configured": 0.10, "flip_rows": report_r,
                             "flip_cols": report_r - ori.ORIENT_APPLY_LEAD + 0.01,
                             "flip_rows_flip_cols": report_r - ori.ORIENT_APPLY_LEAD - 0.01},
            "not_distinguishable": [], "tissue_spots": 500, "off_tissue_spots": 2000,
            "spots_excluded": 0,
        }
        with mock.patch.object(ori, "score_orientations", return_value=report):
            d = ori.choose_orientation(load_layout(WHITELIST), [[0]], {"x": 1})
        self.assertEqual((d["outcome"], d["operation"], d["tied_with"]),
                         ("reoriented_ambiguous", "flip_tb", ["flip_lr"]))


class RectangularArray(unittest.TestCase):
    def test_only_the_flips_are_possible(self):
        with tempfile.TemporaryDirectory() as tmp:
            layout = rectangular_layout(tmp)
        tissue = tissue_mask(30, 60, "lopsided")
        counts = counts_for(layout, tissue)
        for key in ("flip_rows", "flip_cols", "flip_rows_flip_cols"):
            supplied = supplied_grid(layout, tissue, key)
            d = ori.choose_orientation(layout, supplied, counts)
            self.assertEqual((d["outcome"], d["orientation_key"]), ("reoriented", key))
            self.assertEqual(ori.orient_grid(supplied, key), tissue, key)
            self.assertEqual(len(d["scores"]), 4)
        with self.assertRaises(ValueError) as caught:
            ori.choose_orientation(layout, tissue, counts, "rot90cw")
        self.assertIn("swaps rows and columns", str(caught.exception))
        d = ori.choose_orientation(layout, tissue, counts, "rot180")
        self.assertEqual((d["outcome"], d["operation"]), ("pinned", "rot180"))


class DeadChannelsFromCounts(unittest.TestCase):
    """Step 4 runs before channel QC: the dead channels come from the counts.

    Only a channel that crosses spots with signal can be called dead (one that
    runs through empty background is "insufficient" for the channel model), so
    the channels of this test cross the tissue.
    """

    DEAD_COLS = (10, 11, 25)
    DEAD_ROW = 30

    def setUp(self):
        self.truth = load_layout(WHITELIST)
        self.tissue = tissue_mask(50, 50, "lopsided")
        self.counts = counts_for(self.truth, self.tissue)
        self.dead = {self.truth.barcode_at(r, c) for c in self.DEAD_COLS for r in range(50)}
        self.dead |= {self.truth.barcode_at(self.DEAD_ROW, c) for c in range(50)}
        for bc in self.dead:
            del self.counts[bc]                 # barcodes without fragments are not listed
        self.barcode_counts = {bc: (n, 2 * n) for bc, n in self.counts.items()}

    def test_found_without_channel_qc_outputs(self):
        self.assertEqual(ori.dead_channel_barcodes(self.truth, self.barcode_counts),
                         self.dead)
        self.assertEqual(ori.dead_channel_barcodes(self.truth, {}), set())

    def test_a_turned_image_is_still_brought_back(self):
        for key in TURNED:
            supplied = supplied_grid(self.truth, self.tissue, key)
            d = ori.choose_orientation(self.truth, supplied, self.counts, "auto", self.dead)
            self.assertEqual((d["outcome"], d["orientation_key"]), ("reoriented", key))
            self.assertEqual(d["spots_excluded"], 197, key)      # 3 x 50 + 50 - 3


class DecisionRecord(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self._tmp.name)
        self.truth = load_layout(WHITELIST)
        self.tissue = tissue_mask(50, 50, "lopsided")
        self.counts = counts_for(self.truth, self.tissue)

    def tearDown(self):
        self._tmp.cleanup()

    def test_round_trip(self):
        self.assertIsNone(ori.read_decision(self.dir))
        d = ori.choose_orientation(self.truth, self.tissue, self.counts)
        path = ori.write_decision(self.dir, d)
        self.assertEqual(path.name, "orientation.json")
        self.assertEqual(ori.read_decision(self.dir), json.loads(json.dumps(d)))
        path.write_text("{ not json")
        self.assertIsNone(ori.read_decision(self.dir))

    def test_levels(self):
        self.assertEqual(ori.unconfirmed_level(None), 0)
        levels = {o: ori.unconfirmed_level({"outcome": o}) for o in (
            "confirmed", "reoriented", "fixed", "pinned", "suspected", "not_confirmed",
            "not_assessed", "reoriented_ambiguous")}
        self.assertEqual(levels, {
            "confirmed": 0, "reoriented": 0, "fixed": 0, "pinned": 0, "suspected": 1,
            "not_confirmed": 1, "not_assessed": 1, "reoriented_ambiguous": 2})

    def test_an_orientation_found_later_is_said_for_the_supplied_image(self):
        cw = ori.key_of_operation("rot90cw")
        # image used as supplied: the check's orientation is already the answer
        self.assertEqual(iq.describe_alternative(cw, None),
                         ("rot90cw", "the image rotated by 90 degrees clockwise"))
        self.assertEqual(iq.describe_alternative(cw, {"orientation_key": "as_configured"})[0],
                         "rot90cw")
        # image used mirrored left to right, and the check wants that one mirrored
        # along the other diagonal: for the supplied image that is a quarter turn
        used = {"orientation_key": ori.key_of_operation("flip_lr")}
        self.assertEqual(
            iq.describe_alternative(ori.key_of_operation("antitranspose"), used),
            ("rot90cw", "the supplied image rotated by 90 degrees clockwise"))
        # the check wants the turn undone
        used = {"orientation_key": cw}
        self.assertEqual(iq.describe_alternative(ori.key_of_operation("rot90ccw"), used),
                         ("fixed", "the image as supplied"))


if __name__ == "__main__":
    unittest.main()
