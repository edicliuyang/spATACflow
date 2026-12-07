"""Channel QC on simulated arrays with planted artifacts (stdlib only).

Run from the repo root:
    python -m pytest tests
"""

from __future__ import annotations

import csv
import gzip
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from spatacflow.artifacts import channel_qc  # noqa: E402
from spatacflow.spatial.barcode_layout import load_layout  # noqa: E402
from spatacflow.artifacts.channel_qc import FLAGGED, fit_channels, spot_factors  # noqa: E402
from sim_channels import simulate  # noqa: E402

WHITELIST = REPO / "spatacflow" / "data" / "whitelists" / "dbit_50x50.csv"


def flagged(fit: dict) -> dict:
    return {(key[:-1], ch["index"]): ch["status"]
            for key in ("rows", "cols") for ch in fit[key]
            if ch["status"] in FLAGGED}


class NullArrays(unittest.TestCase):
    """Nothing planted: nothing may be flagged, whatever the tissue looks like."""

    def check_clean(self, **kw):
        for seed in range(5):
            fit = fit_channels(simulate(seed=seed, **kw))
            self.assertTrue(fit["converged"], f"seed {seed} did not converge")
            self.assertEqual(flagged(fit), {}, f"seed {seed}, {kw}")

    def test_tissue_blob_on_background(self):
        self.check_clean()

    def test_background_at_the_signal_threshold(self):
        self.check_clean(background=20)

    def test_tissue_edges_aligned_with_the_array(self):
        self.check_clean(tissue="block")

    def test_wide_biological_band_is_structure(self):
        self.check_clean(tissue="full", band=(22, 27, 0.3))

    def test_shallow_library(self):
        self.check_clean(tissue_mean=60, background=3)


class PlantedArtifacts(unittest.TestCase):
    ROWS = {12: 0.02, 20: 0.4, 21: 0.4}
    COLS = {30: 0.5, 18: 2.0}

    @classmethod
    def setUpClass(cls):
        cls.counts = simulate(seed=7, row_eff=cls.ROWS, col_eff=cls.COLS,
                              partial_rows={27: (5, 22, 0.15)})
        cls.fit = fit_channels(cls.counts)

    def test_exactly_the_planted_channels_are_flagged(self):
        self.assertEqual(flagged(self.fit), {
            ("row", 12): "failed", ("row", 20): "low", ("row", 21): "low",
            ("row", 27): "partial", ("col", 30): "low", ("col", 18): "high",
        })

    def test_efficiencies_are_recovered(self):
        for key, truth in (("rows", self.ROWS), ("cols", self.COLS)):
            for index, eff in truth.items():
                if eff < 0.1:
                    continue        # dead channels are masked, not corrected
                got = self.fit[key][index]["efficiency"]
                self.assertLess(abs(math.log(got / eff)), 0.2,
                                f"{key} {index}: estimated {got:.3f}, planted {eff}")

    def test_partial_stretch_is_located(self):
        part = self.fit["rows"][27]["partial"]
        self.assertLessEqual(abs(part["start"] - 5), 2)
        self.assertLessEqual(abs(part["end"] - 22), 2)
        self.assertLess(part["efficiency"], 0.3)

    def test_factors_and_mask(self):
        factor, masked = spot_factors(self.fit)
        self.assertTrue(all(masked[12]))                       # dead row: all masked
        self.assertTrue(masked[27][10] and not masked[27][40])  # partial: stretch only
        self.assertAlmostEqual(factor[20][0], self.fit["rows"][20]["efficiency"])
        self.assertEqual(factor[5][5], 1.0)                    # untouched spot
        self.assertAlmostEqual(                                # low row × high column
            factor[20][18],
            self.fit["rows"][20]["efficiency"] * self.fit["cols"][18]["efficiency"])

    def test_correction_removes_the_stripe(self):
        factor, masked = spot_factors(self.fit)
        row, above = 20, 19
        cols = [c for c in range(15, 35) if c not in self.COLS]
        raw = sum(self.counts[row][c] for c in cols) / sum(self.counts[above][c] for c in cols)
        fixed = (sum(self.counts[row][c] / factor[row][c] for c in cols)
                 / sum(self.counts[above][c] for c in cols))
        self.assertLess(raw, 0.5)
        self.assertGreater(fixed, 0.85)
        self.assertLess(fixed, 1.15)


class Limits(unittest.TestCase):
    def test_three_adjacent_low_channels_are_resolved(self):
        fit = fit_channels(simulate(seed=3, tissue="full",
                                    row_eff={22: 0.3, 23: 0.3, 24: 0.3}))
        self.assertEqual(flagged(fit), {("row", 22): "low", ("row", 23): "low",
                                        ("row", 24): "low"})

    def test_array_edge_channel_is_unresolved_unless_dead(self):
        fit = fit_channels(simulate(seed=4, tissue="full", row_eff={0: 0.02, 49: 0.5}))
        self.assertEqual(fit["rows"][0]["status"], "failed")
        self.assertEqual(fit["rows"][49]["status"], "unresolved")
        self.assertTrue(fit["rows"][49]["one_sided"])

    def test_dead_channel_on_the_tissue_margin_is_masked_not_corrected(self):
        # Row 10 runs along the top margin of the tissue blob: one side is
        # tissue, the other mostly background, so its efficiency is only a bound.
        fit = fit_channels(simulate(seed=9, row_eff={10: 0.02}))
        ch = fit["rows"][10]
        self.assertIn(ch["status"], ("low", "failed"))
        self.assertEqual(flagged(fit), {("row", 10): ch["status"]})
        factor, masked = spot_factors(fit)
        self.assertTrue(all(masked[10]))
        self.assertEqual(factor[10][25], 1.0)

    def test_mild_effect_is_not_flagged(self):
        fit = fit_channels(simulate(seed=5, tissue="full", row_eff={15: 0.8}))
        self.assertEqual(flagged(fit), {})

    def test_rectangular_array(self):
        fit = fit_channels(simulate(30, 60, seed=6, row_eff={14: 0.4}, col_eff={30: 0.02}))
        self.assertEqual(flagged(fit), {("row", 14): "low", ("col", 30): "failed"})

    def test_channels_off_tissue_are_not_assessed(self):
        fit = fit_channels(simulate(seed=8, background=2))
        self.assertEqual(fit["rows"][0]["status"], "insufficient")
        self.assertEqual(flagged(fit), {})


class EndToEnd(unittest.TestCase):
    """run(): fragments in, JSON/CSV out, using the bundled 50×50 whitelist."""

    def test_run_writes_consistent_outputs(self):
        layout = load_layout(WHITELIST)
        counts = simulate(seed=9, row_eff={22: 0.02}, col_eff={25: 0.4})
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            with gzip.open(out / "fragments.tsv.gz", "wt") as fh:
                for r in range(50):
                    for c in range(50):
                        bc = layout.barcode_at(r, c)
                        for i in range(counts[r][c]):
                            fh.write(f"chr1\t{1000 + i}\t{1200 + i}\t{bc}\t2\n")
                fh.write("chr1\t5\t50\tTTTTTTTTTTTTTTTT\t1\n")     # not on the array
            report = channel_qc.run(str(WHITELIST), out, plot=False)

            self.assertEqual(report["counts_source"], "fragments.tsv.gz")
            self.assertEqual(report["unique_fragments_off_array"], 1)
            self.assertEqual(report["channels_failed"], 1)
            self.assertEqual(report["channels_flagged"], 2)
            self.assertEqual({(f["axis"], f["index"], f["status"]) for f in report["flagged"]},
                             {("row", 22, "failed"), ("col", 25, "low")})
            # the flagged channel is reported with its barcode block and handling
            dead = next(f for f in report["flagged"] if f["axis"] == "row")
            self.assertEqual(dead["channel_barcode"], layout.row_barcodes[22])
            self.assertEqual(dead["handling"], "masked")
            low = next(f for f in report["flagged"] if f["axis"] == "col")
            self.assertEqual(low["handling"], "corrected")

            on_disk = json.loads((out / "channel_qc.json").read_text())
            self.assertEqual(on_disk["channels_flagged"], 2)
            with open(out / "channel_qc.csv", newline="") as fh:
                table = list(csv.DictReader(fh))
            self.assertEqual(len(table), 100)
            with open(out / "channel_factors.csv", newline="") as fh:
                spots = list(csv.DictReader(fh))
            self.assertEqual(len(spots), 2500)
            self.assertEqual(sum(int(s["masked"]) for s in spots), 50)
            in_col = [s for s in spots if s["array_col"] == "25" and s["array_row"] != "22"]
            self.assertTrue(all(0.3 < float(s["size_factor"]) < 0.5 for s in in_col))


if __name__ == "__main__":
    unittest.main()
