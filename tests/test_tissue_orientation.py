"""Tissue detection on a turned image (needs numpy, OpenCV, scipy, scikit-image).

Runs spatacflow.spatial.tissue_detection on a small synthetic slide that is
supplied the right way round, rotated and mirrored, with fragment counts that
follow the tissue on the chip.  Skipped where the image libraries are missing
(the rest of the test suite needs the standard library only).

Run from the repo root:
    python -m pytest tests
"""

from __future__ import annotations

import csv
import json
import math
import os
import random
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))

try:
    import cv2
    import numpy as np
    import scipy  # noqa: F401
    import skimage  # noqa: F401
    HAVE_IMAGE_LIBS = True
except ImportError:
    HAVE_IMAGE_LIBS = False

from spatacflow.spatial import orientation as ori  # noqa: E402
from spatacflow.spatial.barcode_layout import load_layout  # noqa: E402
from spatacflow.preprocessing.fragment_counts import write_barcode_counts  # noqa: E402

WHITELIST = REPO / "spatacflow" / "data" / "whitelists" / "dbit_50x50.csv"
H, W = 99 * 8, 99 * 10          # 50 spots per axis = 99 units; not square on purpose


def inside_tissue(y: float, x: float) -> bool:
    """Off-centre blob with a corner cut off (no symmetry); y, x in 0..1."""
    return (((x - 0.38) / 0.30) ** 2 + ((y - 0.60) / 0.22) ** 2 <= 1.0
            and not (x < 0.25 and y > 0.65))


def make_slide():
    """Brightfield-like image of the chip as it lies (rows down, columns right)."""
    rng = np.random.default_rng(3)
    yy, xx = np.mgrid[0:H, 0:W].astype(float)
    yy /= H
    xx /= W
    inside = ((((xx - 0.38) / 0.30) ** 2 + ((yy - 0.60) / 0.22) ** 2 <= 1.0)
              & ~((xx < 0.25) & (yy > 0.65)))
    img = np.full((H, W, 3), 236.0) + rng.normal(0, 2.0, (H, W, 3))
    tex = cv2.GaussianBlur(rng.normal(0, 1, (H, W)).astype(np.float32), (0, 0), 4)
    tex = (tex - tex.min()) / (tex.max() - tex.min())
    tissue = np.stack([150 + 50 * tex, 95 + 40 * tex, 165 + 40 * tex], axis=-1)
    img[inside] = tissue[inside] + rng.normal(0, 4.0, (int(inside.sum()), 3))
    return np.clip(img, 0, 255).astype(np.uint8)


def write_counts(outs: Path, layout) -> None:
    """barcode_counts.tsv of a chip whose tissue lies as on the slide."""
    rng = random.Random(5)
    per_barcode = {}
    for r in range(layout.n_rows):
        for c in range(layout.n_cols):
            on = inside_tissue((r + 0.5) / layout.n_rows, (c + 0.5) / layout.n_cols)
            mean = (300.0 if on else 10.0) * math.exp(rng.gauss(0.0, 0.3))
            n = max(0, round(rng.gauss(mean, math.sqrt(mean))))
            if n:
                per_barcode[layout.barcode_at(r, c)] = [n, 2 * n]
    outs.mkdir(parents=True, exist_ok=True)
    write_barcode_counts(outs / "barcode_counts.tsv", per_barcode)


def read_positions(path: Path) -> dict:
    with open(path, newline="") as fh:
        return {row["barcode"]: row for row in csv.DictReader(fh)}


@unittest.skipUnless(HAVE_IMAGE_LIBS, "needs numpy, OpenCV, scipy and scikit-image")
class ArrayOperation(unittest.TestCase):
    def test_same_as_the_grid_operation(self):
        rng = np.random.default_rng(0)
        grid = rng.integers(0, 1000, (4, 7))
        colour = rng.integers(0, 255, (4, 7, 3))
        for key, *_ in ori.ORIENTATIONS:
            expected = ori.orient_grid(grid.tolist(), key)
            self.assertEqual(ori.orient_array(grid, key).tolist(), expected, key)
            turned = ori.orient_array(colour, key)
            self.assertEqual(turned.shape[2], 3, key)
            self.assertEqual(turned.shape[:2], (len(expected), len(expected[0])), key)
            # every channel is turned like a grey image
            self.assertEqual(turned[..., 1].tolist(),
                             ori.orient_grid(colour[..., 1].tolist(), key), key)

    def test_names_match_numpy(self):
        a = np.arange(12).reshape(3, 4)
        by_name = {name: ori.orient_array(a, ori.key_of_operation(name)).tolist()
                   for name in ori.OPERATIONS}
        self.assertEqual(by_name["flip_tb"], np.flipud(a).tolist())
        self.assertEqual(by_name["flip_lr"], np.fliplr(a).tolist())
        self.assertEqual(by_name["rot180"], np.rot90(a, 2).tolist())
        self.assertEqual(by_name["rot90ccw"], np.rot90(a, 1).tolist())
        self.assertEqual(by_name["rot90cw"], np.rot90(a, -1).tolist())
        self.assertEqual(by_name["transpose"], a.T.tolist())
        self.assertEqual(by_name["antitranspose"], np.rot90(a, 2).T.tolist())


@unittest.skipUnless(HAVE_IMAGE_LIBS, "needs numpy, OpenCV, scipy and scikit-image")
class TissueDetectionOnTurnedImages(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.dir = Path(cls._tmp.name)
        cls.outs = cls.dir / "outs"
        write_counts(cls.outs, load_layout(WHITELIST))
        true = make_slide()
        cls.images = {
            "true":       true,
            "turned_ccw": np.rot90(true, 1),       # to undo: rotate clockwise
            "mirrored":   np.fliplr(true),         # to undo: mirror left to right
        }
        cls.results = {}
        for name, image in cls.images.items():
            cls.results[name] = cls.detect(name, image)

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    @classmethod
    def detect(cls, name: str, image, *extra: str) -> dict:
        image_path = cls.dir / f"{name}.png"
        cv2.imwrite(str(image_path), np.ascontiguousarray(image))
        out = cls.dir / f"tissue_{name}{'_'.join(extra).replace('--', '_')}"
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONUTF8="1", MPLBACKEND="Agg",
                   PYTHONPATH=str(REPO) + os.pathsep + os.environ.get("PYTHONPATH", ""))
        proc = subprocess.run(
            [sys.executable, "-m", "spatacflow.spatial.tissue_detection",
             "--image", str(image_path), "--out-dir", str(out),
             "--whitelist", str(WHITELIST), "--outs-dir", str(cls.outs), *extra],
            capture_output=True, text=True, env=env, encoding="utf-8", errors="replace")
        if proc.returncode != 0:
            raise AssertionError(f"tissue detection failed for {name}:\n"
                                 + proc.stdout[-1500:] + proc.stderr[-1500:])
        return {
            "dir": out,
            "decision": json.loads((out / "orientation.json").read_text()),
            "positions": read_positions(out / "tissue_positions.csv"),
            "barcodes": (out / "tissue_barcodes.txt").read_text().split(),
        }

    def differing_spots(self, a: dict, b: dict) -> int:
        self.assertEqual(sorted(a["positions"]), sorted(b["positions"]))
        return sum(a["positions"][bc]["in_tissue"] != b["positions"][bc]["in_tissue"]
                   for bc in a["positions"])

    def test_the_image_as_the_chip_lies_is_kept(self):
        res = self.results["true"]
        d = res["decision"]
        self.assertEqual((d["outcome"], d["operation"], d["reoriented"]),
                         ("confirmed", "as_supplied", False))
        self.assertEqual((d["image_shape_supplied"], d["image_shape_used"]),
                         ([H, W], [H, W]))
        self.assertFalse((res["dir"] / "image_oriented.png").exists())
        # the tissue is where it was drawn: at most a few spots on the outline differ
        layout = load_layout(WHITELIST)
        wrong = sum(
            int(res["positions"][layout.barcode_at(r, c)]["in_tissue"])
            != int(inside_tissue((r + 0.5) / 50, (c + 0.5) / 50))
            for r in range(50) for c in range(50))
        self.assertLess(wrong, 60)
        self.assertGreater(len(res["barcodes"]), 300)

    def test_turned_images_give_the_same_table(self):
        true = self.results["true"]
        for name, operation, shape in (("turned_ccw", "rot90cw", [W, H]),
                                       ("mirrored", "flip_lr", [H, W])):
            res = self.results[name]
            d = res["decision"]
            self.assertEqual((d["outcome"], d["operation"], d["reoriented"]),
                             ("reoriented", operation, True), name)
            self.assertEqual((d["image_shape_supplied"], d["image_shape_used"]),
                             (shape, [H, W]), name)
            self.assertGreater(d["r_used"], d["r_as_supplied"] + 0.2, name)
            # same barcodes under the tissue as with the image the right way round
            self.assertLessEqual(self.differing_spots(true, res), 5, name)
            # array positions are the chip's, whatever the image
            for bc, row in res["positions"].items():
                ref = true["positions"][bc]
                self.assertEqual((row["array_row"], row["array_col"]),
                                 (ref["array_row"], ref["array_col"]), name)
            # pixel positions refer to the image as used, which is written out
            oriented = cv2.imread(str(res["dir"] / "image_oriented.png"))
            self.assertEqual(oriented.shape[:2], (H, W), name)
            self.assertTrue(np.array_equal(oriented, self.images["true"]), name)
            rows = [float(r["pxl_row_in_fullres"]) for r in res["positions"].values()]
            cols = [float(r["pxl_col_in_fullres"]) for r in res["positions"].values()]
            self.assertTrue(0 <= min(rows) and max(rows) < H, name)
            self.assertTrue(0 <= min(cols) and max(cols) < W, name)
            self.assertGreater(max(cols), H, name)          # the long side is the width
            for key in ("pxl_row_in_fullres", "pxl_col_in_fullres"):
                self.assertTrue(all(row[key] == true["positions"][bc][key]
                                    for bc, row in res["positions"].items()), (name, key))

    def test_fixed_uses_the_image_as_supplied(self):
        res = self.detect("turned_ccw", self.images["turned_ccw"], "--orientation", "fixed")
        d = res["decision"]
        self.assertEqual((d["outcome"], d["operation"], d["reoriented"]),
                         ("fixed", "as_supplied", False))
        self.assertEqual(d["best_other"], "rot90cw")
        self.assertEqual(d["image_shape_used"], [W, H])
        self.assertFalse((res["dir"] / "image_oriented.png").exists())
        self.assertGreater(self.differing_spots(self.results["true"], res), 200)


if __name__ == "__main__":
    unittest.main()
