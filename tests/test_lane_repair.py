"""Lane repair: failed channels filled and weak ones topped up from the neighbouring lanes.

The plan, the draw and the pass over the fragment lines are tested on small
hand-made arrays; whole runs write the two tables of the artifact module and a
sorted fragment file with exactly the counts of the array.
"""
from __future__ import annotations

import csv
import gzip
import json
import math
import os
import random
import shutil
import stat
from pathlib import Path

import pytest

from spatacflow.artifacts import lane_repair as lr
from spatacflow.artifacts.lane_repair import IMPUTED, KEPT, NOT_REPAIRED, TOPPED_UP

EFFICIENCY = {"ok": 1.0, "failed": 0.0, "low": 0.4, "high": 2.0}


def barcode(r: int, c: int) -> str:
    """A distinct DNA word per spot (base-4 digits of the spot number)."""
    n, word = r * 64 + c, ""
    for _ in range(8):
        word = "ACGT"[n % 4] + word
        n //= 4
    return word


def lane(index: int, spec) -> dict:
    """A lane from a status, a (status, efficiency) pair or the fields of make_lane."""
    if isinstance(spec, str):
        return lr.make_lane(index, spec, EFFICIENCY.get(spec))
    if isinstance(spec, tuple):
        return lr.make_lane(index, spec[0], spec[1])
    return lr.make_lane(index, **spec)


def partial(start: int, end: int, stretch: float, rest: float = 1.0) -> dict:
    return {"status": "partial", "efficiency": rest, "start": start, "end": end,
            "stretch_efficiency": stretch}


def _factor(ln: dict, pos: int) -> float:
    if ln["status"] == "partial":
        return ln["stretch_efficiency"] if ln["start"] <= pos <= ln["end"] else 1.0
    if ln["status"] in ("failed", "low", "high"):
        return ln["efficiency"]
    return 1.0


def make_spots(n_rows=8, n_cols=10, *, depth=200, rows=None, cols=None, counts=None) -> dict:
    """An array as read_spots() returns it; counts follow the efficiency of the lanes."""
    row_lanes = [lane(r, (rows or {}).get(r, "ok")) for r in range(n_rows)]
    col_lanes = [lane(c, (cols or {}).get(c, "ok")) for c in range(n_cols)]
    if counts is None:
        counts = [[round((depth + 3 * r + c) * _factor(row_lanes[r], c) * _factor(col_lanes[c], r))
                   for c in range(n_cols)] for r in range(n_rows)]
    return {"n_rows": n_rows, "n_cols": n_cols,
            "barcode": [[barcode(r, c) for c in range(n_cols)] for r in range(n_rows)],
            "counts": [list(row) for row in counts],
            "lanes": {"row": row_lanes, "col": col_lanes}}


def by_position(plan: dict) -> dict:
    return {(s["row"], s["col"]): s for s in plan["spots"]}


def usable(statuses):
    return [s == "ok" for s in statuses]


# ── which lanes give, and how much ────────────────────────────────────────────

def test_the_two_adjacent_lanes_share_equally():
    assert lr.axis_weights(usable(["ok", "failed", "ok"]), 1) == ([(0, 0.5), (2, 0.5)], None)


def test_weights_follow_the_distance():
    # lanes 1 and 2 need repair, lane 3 is too bright to give: donors are 0 and 4
    lanes = usable(["ok", "failed", "failed", "high", "ok"])
    assert lr.axis_weights(lanes, 1)[0] == [(0, 0.75), (4, 0.25)]
    assert lr.axis_weights(lanes, 2)[0] == [(0, 0.5), (4, 0.5)]


def test_a_band_of_three_is_filled_as_a_whole_a_band_of_four_not_at_all():
    lanes = usable(["ok", "failed", "failed", "failed", "ok"])
    for i, expected in ((1, [(0, 0.75), (4, 0.25)]), (2, [(0, 0.5), (4, 0.5)]),
                        (3, [(0, 0.25), (4, 0.75)])):
        assert lr.axis_weights(lanes, i)[0] == expected
    lanes = usable(["ok", "failed", "failed", "failed", "high", "ok"])
    for i in (1, 2, 3):
        donors, reason = lr.axis_weights(lanes, i)
        assert donors is None and "(0 and 5) have 4 lanes between them" in reason
    assert lr.axis_weights(lanes, 2, max_gap=4)[0] is not None


def test_one_healthy_side_is_not_enough():
    for statuses, i, side in ((["failed", "ok", "ok"], 0, "none below index 0"),
                              (["ok", "ok", "failed"], 2, "none above index 2"),
                              (["insufficient", "failed", "ok", "ok"], 1, "none below index 1")):
        donors, reason = lr.axis_weights(usable(statuses), i)
        assert donors is None and "one side only" in reason and side in reason
    donors, reason = lr.axis_weights(usable(["failed", "failed"]), 0)
    assert donors is None and "either side" in reason


def test_only_ok_lanes_inside_the_limits_give():
    assert lr.classify(lane(0, "ok"))["donor"]
    for status in ("low", "high", "partial", "unresolved", "insufficient", "failed"):
        assert not lr.classify(lane(0, status))["donor"], status
    # status ok is not enough: the point estimate has to be unremarkable too
    for e, good in ((0.66, False), (0.67, True), (1.0, True), (1.5, True), (1.51, False)):
        c = lr.classify(lane(0, ("ok", e)))
        assert c["donor"] is good and c["need"] is None
        assert bool(c["why"]) is not good


def test_what_each_status_needs():
    assert lr.classify(lane(0, "failed"))["need"] == "dead"
    weak = lr.classify(lane(0, ("low", 0.45)))
    assert (weak["need"], weak["eff"], weak["start"]) == ("weak", 0.45, None)
    for status in ("high", "unresolved", "insufficient"):
        c = lr.classify(lane(0, status))
        assert c["need"] is None and "left as measured" in c["why"]
    dead = lr.classify(lane(0, partial(0, 3, 0.03)))
    assert (dead["need"], dead["eff"], dead["start"], dead["end"]) == ("dead", 0.0, 0, 3)
    part = lr.classify(lane(0, partial(4, 7, 0.4)))
    assert (part["need"], part["eff"], part["start"], part["end"]) == ("weak", 0.4, 4, 7)
    rich = lr.classify(lane(0, partial(0, 3, 2.3)))
    assert rich["need"] is None and "enriched" in rich["why"]
    # a class that is not selected is left alone, and is still no donor
    for status in ("low", "failed", partial(0, 3, 0.2)):
        c = lr.classify(lane(0, status), fill=())
        assert c["need"] is None and not c["donor"] and "not selected" in c["why"]


# ── the plan ──────────────────────────────────────────────────────────────────

def test_dead_column():
    spots = make_spots(cols={4: "failed"})
    plan = lr.plan_repair(spots)
    assert [(ln["axis"], ln["index"], ln["need"], ln["filled"]) for ln in plan["lanes"]] == \
        [("col", 4, "dead", True)]
    assert len(plan["spots"]) == 8
    for s in plan["spots"]:
        r = s["row"]
        assert (s["status"], s["share"]) == (IMPUTED, 1.0)
        assert s["donors"] == [(barcode(r, 3), 0.5), (barcode(r, 5), 0.5)]
        assert s["expected"] == pytest.approx((spots["counts"][r][3] + spots["counts"][r][5]) / 2)


def test_dead_row():
    for s in lr.plan_repair(make_spots(rows={2: "failed"}))["spots"]:
        assert s["donors"] == [(barcode(1, s["col"]), 0.5), (barcode(3, s["col"]), 0.5)]


def test_crossing_uses_the_four_corners():
    cell = by_position(lr.plan_repair(make_spots(rows={2: "failed"}, cols={4: "failed"})))[(2, 4)]
    assert cell["status"] == IMPUTED and cell["lane"] == "row 2 + col 4"
    assert sorted(cell["donors"]) == sorted((barcode(r, c), 0.25) for r in (1, 3) for c in (3, 5))


def test_crossing_with_a_failed_lane_that_cannot_be_filled():
    cells = by_position(lr.plan_repair(make_spots(rows={0: "failed"}, cols={4: "failed"})))
    assert cells[(0, 4)]["status"] == NOT_REPAIRED and "row 0" in cells[(0, 4)]["reason"]
    assert cells[(0, 1)]["status"] == NOT_REPAIRED
    assert cells[(3, 4)]["status"] == IMPUTED


def test_a_crossing_lane_that_is_not_repaired_does_not_stop_a_fill():
    # Row 3 is too bright or could not be assessed: its spot in the dead column
    # shares that row effect with both donors, so it is filled like the rest.
    for status in ("high", "unresolved", "insufficient"):
        cell = by_position(lr.plan_repair(make_spots(cols={4: "failed"}, rows={3: status})))[(3, 4)]
        assert cell["status"] == IMPUTED, status
        assert [bc for bc, _ in cell["donors"]] == [barcode(3, 3), barcode(3, 5)]
    # the same holds for a weak row when only failed lanes are selected (0.6.0)
    spots = make_spots(cols={4: "failed"}, rows={3: "low"})
    cell = by_position(lr.plan_repair(spots, fill=("failed",)))[(3, 4)]
    assert [bc for bc, _ in cell["donors"]] == [barcode(3, 3), barcode(3, 5)]


def test_weights_sum_to_one_and_donors_are_usable_lanes():
    spots = make_spots(n_rows=12, n_cols=12, rows={5: "failed", 6: partial(0, 5, 0.3)},
                       cols={2: "failed", 3: "high", 7: "low", 8: "failed"})
    where = {spots["barcode"][r][c]: (r, c) for r in range(12) for c in range(12)}
    plan = lr.plan_repair(spots)
    repaired = [s for s in plan["spots"] if s["status"] in (IMPUTED, TOPPED_UP)]
    assert {s["status"] for s in repaired} == {IMPUTED, TOPPED_UP}
    recipients = {s["barcode"] for s in repaired}
    for s in repaired:
        assert sum(w for _, w in s["donors"]) == pytest.approx(1.0)
        assert all(w > 0 for _, w in s["donors"])
        for bc, _ in s["donors"]:
            assert bc not in recipients                 # a donor is never repaired itself
            r, c = where[bc]
            if "col" in s["lane"]:
                assert spots["lanes"]["col"][c]["status"] == "ok"
            if "row" in s["lane"]:
                assert spots["lanes"]["row"][r]["status"] == "ok"


def test_only_failed_lanes_is_the_rule_of_the_previous_version():
    spots = make_spots(rows={2: "low", 5: partial(0, 4, 0.03)}, cols={4: "failed"})
    plan = lr.plan_repair(spots, fill=("failed",))
    assert [(ln["axis"], ln["index"]) for ln in plan["lanes"]] == [("col", 4)]
    assert {s["col"] for s in plan["spots"]} == {4}
    assert {s["status"] for s in plan["spots"]} == {IMPUTED}
    assert {(x["axis"], x["index"]) for x in plan["left"]} == {("row", 2), ("row", 5)}


# ── topping up a weak lane ────────────────────────────────────────────────────

def test_a_weak_lane_keeps_its_fragments_and_gets_the_missing_share():
    spots = make_spots(rows={3: ("low", 0.4)}, depth=1000)
    plan = lr.plan_repair(spots)
    assert [(ln["axis"], ln["index"], ln["need"], ln["efficiency"]) for ln in plan["lanes"]] == \
        [("row", 3, "weak", 0.4)]
    assert len(plan["spots"]) == 10
    for s in plan["spots"]:
        c = s["col"]
        assert s["status"] == TOPPED_UP
        assert s["donors"] == [(barcode(2, c), 0.5), (barcode(4, c), 0.5)]
        assert s["lane_share"] == pytest.approx(0.6)
        assert s["share"] == pytest.approx(0.6, abs=0.01)      # own / interpolated is 0.4 too
    copies_from, drop = lr.copy_plan(plan)
    assert drop == set()                                       # no own line is left out
    assert copies_from[barcode(2, 0)] == [(barcode(3, 0), pytest.approx(0.3, abs=0.01))]


def test_the_healthy_end_of_a_weak_lane_is_not_topped_up():
    # the lane is called low as a whole, but its first half is as deep as its neighbours
    spots = make_spots(rows={3: ("low", 0.4)}, depth=1000)
    for c in range(5):
        spots["counts"][3][c] = 1100
    cells = by_position(lr.plan_repair(spots))
    for c in range(5):
        assert cells[(3, c)]["status"] == KEPT
        assert "depth of its neighbours" in cells[(3, c)]["reason"] and not cells[(3, c)]["donors"]
    for c in range(5, 10):
        assert cells[(3, c)]["status"] == TOPPED_UP
        assert cells[(3, c)]["share"] == pytest.approx(0.6, abs=0.01)
    # no spot is asked for more than the lane is missing
    assert all(s["share"] <= s["lane_share"] + 1e-9 for s in cells.values())


def test_a_spot_is_raised_to_the_smaller_of_two_estimates_of_its_depth():
    # own depth / efficiency and the interpolated depth agree: the lane's missing share
    assert lr.top_up_share(400, 1000, 0.4) == pytest.approx(0.6)
    # a sparse spot (100 of 1000 beside it): to 100 / 0.4 = 250, not to 700
    assert lr.top_up_share(100, 1000, 0.4) * 1000 == pytest.approx(150)
    # a spot that lost less than its lane: to the depth of its neighbours, not beyond
    assert lr.top_up_share(700, 1000, 0.4) * 1000 == pytest.approx(300)
    # nothing to add, or nothing to go by
    for measured, expected in ((1000, 1000), (1300, 1000), (0, 1000), (400, 0)):
        assert lr.top_up_share(measured, expected, 0.4) == 0.0
    shares = [lr.top_up_share(m, 1000, 0.4) for m in range(0, 1001, 10)]
    assert max(shares) == pytest.approx(0.6) and all(0.0 <= s <= 0.6 + 1e-12 for s in shares)

    spots = make_spots(rows={3: ("low", 0.4)}, depth=1000)
    spots["counts"][3][2], spots["counts"][3][6], spots["counts"][3][8] = 100, 700, 0
    cells = by_position(lr.plan_repair(spots))
    # (the lane's efficiency is 0.4 up to the rounding of its counts)
    assert cells[(3, 2)]["share"] * cells[(3, 2)]["expected"] == pytest.approx(150, rel=0.002)
    assert cells[(3, 6)]["share"] * cells[(3, 6)]["expected"] == \
        pytest.approx(cells[(3, 6)]["expected"] - 700)
    assert cells[(3, 8)]["status"] == KEPT and "of its own" in cells[(3, 8)]["reason"]
    assert cells[(3, 5)]["share"] == pytest.approx(0.6, abs=0.01)      # its neighbours are not affected


# ── the efficiency of a weak lane, measured against its donor lanes ───────────

def test_a_weak_lane_that_delivers_less_than_the_channel_test_says():
    # called 0.5 by the cautious test; its spots hold a quarter of their neighbours
    spots = make_spots(rows={3: ("low", 0.5)}, depth=1000)
    for c in range(10):
        spots["counts"][3][c] = round(0.25 * (1009 + c))
    plan = lr.plan_repair(spots)
    (ln,) = plan["lanes"]
    assert (ln["need"], ln["efficiency"]) == ("weak", 0.5)
    assert ln["observed_efficiency"] == pytest.approx(0.25, abs=0.005)
    assert ln["efficiency_used"] == ln["observed_efficiency"] and "smaller number" in ln["note"]
    for s in plan["spots"]:
        assert s["status"] == TOPPED_UP and s["lane_share"] == pytest.approx(0.75, abs=0.005)
        # raised to the depth of its neighbours, not to 250 / 0.5
        assert s["measured"] + s["share"] * s["expected"] == pytest.approx(s["expected"], rel=0.02)


def test_a_weak_lane_under_a_tenth_of_its_donor_lanes_is_filled():
    spots = make_spots(cols={4: ("low", 0.12)}, depth=1000)
    for r in range(8):
        spots["counts"][r][4] = 40
    plan = lr.plan_repair(spots)
    (ln,) = plan["lanes"]
    assert (ln["status"], ln["need"], ln["efficiency_used"]) == ("low", "dead", 0.0)
    assert ln["observed_efficiency"] < 0.05 and "filled like a failed lane" in ln["note"]
    assert all((s["status"], s["share"]) == (IMPUTED, 1.0) for s in plan["spots"])
    assert lr.copy_plan(plan)[1] == {barcode(r, 4) for r in range(8)}


def test_the_estimate_of_the_channel_test_stands_when_the_lane_cannot_be_measured():
    # a stretch of three spots is too short to measure against the donor lanes
    spots = make_spots(rows={3: partial(0, 2, 0.5)}, depth=1000)
    for c in range(3):
        spots["counts"][3][c] = 250
    plan = lr.plan_repair(spots)
    (ln,) = plan["lanes"]
    assert ln["observed_efficiency"] is None and ln["efficiency_used"] == 0.5 and not ln["note"]
    for s in plan["spots"]:
        assert s["share"] * s["expected"] == pytest.approx(250)          # to 250 / 0.5


def test_a_lane_is_measured_on_its_spots_under_tissue():
    spots = make_spots(n_cols=14, rows={3: ("low", 0.5)}, depth=1000)
    for c in range(14):
        spots["counts"][3][c] = 250 if c >= 7 else 900       # off tissue it looks healthy
    tissue = {barcode(r, c) for r in range(8) for c in range(7, 14)}
    (with_tissue,) = lr.plan_repair(spots, tissue=tissue)["lanes"]
    assert with_tissue["efficiency_used"] == pytest.approx(0.25, abs=0.01)
    (without,) = lr.plan_repair(spots)["lanes"]
    assert without["observed_efficiency"] > 0.5 and without["efficiency_used"] == 0.5


# ── donors across the tissue edge ─────────────────────────────────────────────

def test_a_donor_across_the_tissue_edge_is_left_out():
    spots = make_spots(cols={4: "failed"}, depth=1000)
    # tissue: columns 0..4 of rows 2..5, so column 5 is off tissue
    tissue = {barcode(r, c) for r in range(2, 6) for c in range(0, 5)}
    cells = by_position(lr.plan_repair(spots, tissue=tissue))
    inside, outside = cells[(3, 4)], cells[(0, 4)]
    assert inside["donors"] == [(barcode(3, 3), 1.0)]
    assert (inside["in_tissue"], inside["tissue_edge"]) == (True, True)
    assert inside["expected"] == spots["counts"][3][3]
    assert outside["donors"] == [(barcode(0, 3), 0.5), (barcode(0, 5), 0.5)]
    assert (outside["in_tissue"], outside["tissue_edge"]) == (False, False)
    # without tissue calls both donors are used and nothing is said about tissue
    plain = by_position(lr.plan_repair(spots))[(3, 4)]
    assert len(plain["donors"]) == 2 and plain["in_tissue"] is None and plain["tissue_edge"] is None


def test_a_spot_with_no_donor_on_its_side_of_the_tissue_edge_is_not_repaired():
    spots = make_spots(cols={4: "failed"}, depth=1000)
    cells = by_position(lr.plan_repair(spots, tissue={barcode(3, 4)}))
    assert cells[(3, 4)]["status"] == NOT_REPAIRED
    assert "tissue edge" in cells[(3, 4)]["reason"] and cells[(3, 4)]["tissue_edge"]
    assert cells[(2, 4)]["status"] == IMPUTED


def test_the_corners_of_a_crossing_follow_the_tissue_edge_too():
    spots = make_spots(rows={2: "failed"}, cols={4: "failed"}, depth=1000)
    tissue = {barcode(r, c) for r in range(0, 3) for c in range(0, 10)}      # rows 0..2
    cell = by_position(lr.plan_repair(spots, tissue=tissue))[(2, 4)]
    assert sorted(cell["donors"]) == [(barcode(1, 3), 0.5), (barcode(1, 5), 0.5)]


def test_a_lane_estimate_that_is_too_low_cannot_overfill():
    # called 0.2, but the spots hold 0.8 of their neighbours: at most 0.2 is added
    spots = make_spots(rows={3: ("low", 0.2)}, depth=1000)
    for c in range(10):
        spots["counts"][3][c] = 800
    for s in lr.plan_repair(spots)["spots"]:
        assert s["lane_share"] == pytest.approx(0.8)
        assert s["share"] == pytest.approx(0.2, abs=0.02)


def test_two_weak_lanes_cross():
    spots = make_spots(rows={3: ("low", 0.5)}, cols={4: ("low", 0.4)}, depth=1000)
    cell = by_position(lr.plan_repair(spots))[(3, 4)]
    assert cell["status"] == TOPPED_UP and cell["lane"] == "row 3 + col 4"
    assert sorted(cell["donors"]) == sorted((barcode(r, c), 0.25) for r in (2, 4) for c in (3, 5))
    assert cell["lane_share"] == pytest.approx(0.8)            # 1 - 0.5 x 0.4
    assert cell["share"] == pytest.approx(0.8, abs=0.01)


def test_a_weak_lane_crossing_a_failed_one_is_filled():
    spots = make_spots(rows={3: ("low", 0.5)}, cols={4: "failed"}, depth=1000)
    cell = by_position(lr.plan_repair(spots))[(3, 4)]
    assert (cell["status"], cell["share"]) == (IMPUTED, 1.0)
    assert sorted(cell["donors"]) == sorted((barcode(r, c), 0.25) for r in (2, 4) for c in (3, 5))


def test_a_weak_lane_crossing_lanes_without_donors():
    # column 0 is at the edge: weak, it is left alone and the row is topped up
    # along it; failed, the crossing spot stays as it is
    spots = make_spots(rows={3: ("low", 0.5)}, cols={0: ("low", 0.4)}, depth=1000)
    cells = by_position(lr.plan_repair(spots))
    cell = cells[(3, 0)]
    assert cell["status"] == TOPPED_UP
    assert cell["donors"] == [(barcode(2, 0), 0.5), (barcode(4, 0), 0.5)]
    assert cell["lane_share"] == pytest.approx(0.5)            # the row's share only
    assert "col 0 not topped up" in cell["reason"]
    assert cells[(5, 0)]["status"] == NOT_REPAIRED and "one side only" in cells[(5, 0)]["reason"]

    spots = make_spots(rows={3: ("low", 0.5)}, cols={0: "failed"}, depth=1000)
    cells = by_position(lr.plan_repair(spots))
    assert cells[(3, 0)]["status"] == NOT_REPAIRED and "col 0" in cells[(3, 0)]["reason"]
    assert cells[(3, 5)]["status"] == TOPPED_UP


# ── a lane that failed over a stretch ─────────────────────────────────────────

def test_only_the_stretch_of_a_partial_lane_is_repaired():
    spots = make_spots(cols={5: partial(0, 3, 0.02)}, depth=1000)
    plan = lr.plan_repair(spots)
    ln = plan["lanes"][0]
    assert (ln["axis"], ln["index"], ln["need"], ln["start"], ln["end"], ln["efficiency"]) == \
        ("col", 5, "dead", 0, 3, 0.02)
    assert sorted((s["row"], s["col"]) for s in plan["spots"]) == [(r, 5) for r in range(4)]
    assert all(s["status"] == IMPUTED for s in plan["spots"])

    weak = lr.plan_repair(make_spots(cols={5: partial(4, 7, 0.4)}, depth=1000))
    assert sorted(s["row"] for s in weak["spots"]) == [4, 5, 6, 7]
    assert all(s["status"] == TOPPED_UP and s["lane_share"] == pytest.approx(0.6)
               for s in weak["spots"])


def test_an_enriched_stretch_is_left_alone():
    plan = lr.plan_repair(make_spots(cols={5: partial(0, 3, 2.3)}, depth=1000))
    assert plan["lanes"] == [] and plan["spots"] == []
    assert [(x["axis"], x["index"]) for x in plan["left"]] == [("col", 5)]
    assert "enriched" in plan["left"][0]["why"]


def test_a_partial_lane_never_gives():
    # column 5 is healthy outside its stretch, but it is not known where the
    # stretch ends exactly: the failed column beside it takes the next lane
    spots = make_spots(cols={4: "failed", 5: partial(0, 3, 0.02)}, depth=1000)
    cell = by_position(lr.plan_repair(spots))[(6, 4)]
    assert cell["donors"] == [(barcode(6, 3), 2 / 3), (barcode(6, 6), 1 / 3)]


def test_a_donor_spot_inside_a_repaired_stretch_is_not_used():
    # Row 4 is weak.  At column 5 its upper donor (3, 5) lies in the failed
    # stretch of that column, so the column is interpolated as well.
    spots = make_spots(rows={4: ("low", 0.5)}, cols={5: partial(0, 3, 0.02)}, depth=1000)
    cells = by_position(lr.plan_repair(spots))
    cell = cells[(4, 5)]
    assert cell["status"] == TOPPED_UP and cell["lane"] == "row 4"
    assert sorted(cell["donors"]) == sorted((barcode(r, c), 0.25) for r in (3, 5) for c in (4, 6))
    assert cell["lane_share"] == pytest.approx(0.5)            # the column adds no deficit here
    # one column further the plain rule applies
    assert cells[(4, 6)]["donors"] == [(barcode(3, 6), 0.5), (barcode(5, 6), 0.5)]
    # the last spot of the stretch is filled along its own row, which is healthy
    assert cells[(3, 5)]["status"] == IMPUTED
    assert sorted(cells[(3, 5)]["donors"]) == [(barcode(3, 4), 0.5), (barcode(3, 6), 0.5)]


# ── spots of a failed lane that are plainly alive ─────────────────────────────

def live_plan(measured: dict, residue=2):
    spots = make_spots(n_rows=10, cols={4: "failed"}, depth=1000)
    for r in range(10):
        spots["counts"][r][4] = residue
    for r, n in measured.items():
        spots["counts"][r][4] = n
    return by_position(lr.plan_repair(spots))


def test_a_live_spot_is_kept():
    cells = live_plan({3: 300})                     # 30 % of its neighbours
    assert cells[(3, 4)]["status"] == KEPT and cells[(3, 4)]["donors"] == []
    assert cells[(2, 4)]["status"] == IMPUTED


def test_dead_is_dead():
    assert live_plan({3: 90})[(3, 4)]["status"] == IMPUTED          # under a tenth
    # 150 of 1000 would pass the 10 % test, but every spot of the lane has that much
    assert all(c["status"] == IMPUTED for c in live_plan({}, residue=150).values())
    spots = make_spots(n_rows=10, cols={4: "failed"}, depth=40)
    spots["counts"][3][4] = 15                      # 35 % of 43, but under 20 fragments
    assert by_position(lr.plan_repair(spots))[(3, 4)]["status"] == IMPUTED


def test_the_residue_of_a_partial_lane_is_that_of_its_stretch():
    # with the median of the whole lane (healthy below the stretch) no spot
    # of the stretch could ever count as alive
    spots = make_spots(cols={5: partial(0, 3, 0.002)}, depth=1000)
    spots["counts"][2][5] = 300
    cells = by_position(lr.plan_repair(spots))
    assert cells[(2, 5)]["status"] == KEPT
    assert cells[(1, 5)]["status"] == IMPUTED


# ── the draw ──────────────────────────────────────────────────────────────────

def keep(i: int, recipient: bytes, w: float, key=b"0") -> bool:
    return lr.keep_fragment(key, b"chr1", str(1000 + 7 * i).encode(), str(1300 + 7 * i).encode(),
                            b"ACGTACGT", recipient, int(w * (1 << 64)))


def test_the_draw_is_reproducible_and_has_the_asked_probability():
    assert all(keep(i, b"AAAA", 1.0) for i in range(200))
    assert not any(keep(i, b"AAAA", 0.0) for i in range(200))
    first = [keep(i, b"AAAA", 0.5) for i in range(500)]
    assert first == [keep(i, b"AAAA", 0.5) for i in range(500)]
    assert first != [keep(i, b"AAAA", 0.5, key=b"1") for i in range(500)]
    n = 20000
    for w in (0.1, 0.25, 0.5, 0.75):
        kept = sum(keep(i, b"AAAA", w) for i in range(n))
        assert abs(kept - w * n) < 4 * math.sqrt(n * w * (1 - w)), w
    # two recipients of one donor are drawn independently
    a = [keep(i, b"AAAA", 0.5) for i in range(n)]
    b = [keep(i, b"AAAC", 0.5) for i in range(n)]
    assert abs(sum(x and y for x, y in zip(a, b)) - n / 4) < 4 * math.sqrt(n * 0.25 * 0.75)


# ── the pass over the fragment lines ──────────────────────────────────────────

def frag(chrom, start, end, bc, n=1) -> bytes:
    return f"{chrom}\t{start}\t{end}\t{bc}\t{n}\n".encode()


def stream(lines, copies_from, drop, **kw):
    out, tissue_out = [], []
    stats = lr.repair_stream(lines, copies_from, drop, out.append,
                             write_tissue=tissue_out.append if "tissue" in kw else None, **kw)
    return out, tissue_out, stats


def test_copies_join_the_group_of_their_source_sorted_by_barcode():
    lines = [frag("chr1", 100, 200, "AAAA"), frag("chr1", 100, 200, "TTTT", 3),
             frag("chr1", 150, 260, "CCCC")]
    out, _, stats = stream(lines, {"TTTT": [("GGGG", 1.0)]}, set())
    assert out == [frag("chr1", 100, 200, "AAAA"), frag("chr1", 100, 200, "GGGG", 3),
                   frag("chr1", 100, 200, "TTTT", 3), frag("chr1", 150, 260, "CCCC")]
    assert (stats["lines_in"], stats["lines_out"], stats["copied"]) == (3, 4, 1)
    assert stats["copied_per_barcode"] == {"GGGG": 1}


def test_own_lines_of_a_filled_spot_are_left_out():
    lines = [frag("chr1", 100, 200, "GGGG"), frag("chr1", 100, 200, "TTTT"),
             frag("chr1", 300, 400, "GGGG"), frag("chr1", 500, 600, "AAAA")]
    out, _, stats = stream(lines, {"TTTT": [("GGGG", 1.0)]}, {"GGGG"})
    assert out == [frag("chr1", 100, 200, "GGGG"), frag("chr1", 100, 200, "TTTT"),
                   frag("chr1", 500, 600, "AAAA")]
    assert stats["left_out"] == 2
    assert stats["seen"] == {"GGGG": 2, "TTTT": 1}             # every planned line once


def test_own_lines_of_a_topped_up_spot_stay_and_are_not_doubled():
    # GGGG is topped up from AAAA and TTTT; it already has the fragment at 100
    # (its own line comes between those of the donors) and gets the one at 300
    lines = [frag("chr1", 100, 200, "AAAA", 2), frag("chr1", 100, 200, "GGGG", 5),
             frag("chr1", 100, 200, "TTTT", 1), frag("chr1", 300, 400, "TTTT", 4),
             frag("chr1", 500, 600, "GGGG", 1)]
    out, _, stats = stream(lines, {"AAAA": [("GGGG", 1.0)], "TTTT": [("GGGG", 1.0)]}, set())
    assert out == lines[:3] + [frag("chr1", 300, 400, "GGGG", 4)] + lines[3:]
    assert (stats["copied"], stats["skipped"], stats["left_out"]) == (1, 1, 0)
    assert stats["skipped_per_barcode"] == {"GGGG": 1}
    assert stats["seen"] == {"AAAA": 1, "GGGG": 2, "TTTT": 2}


def test_two_copies_of_the_same_position_are_merged():
    lines = [frag("chr1", 100, 200, "AAAA", 2), frag("chr1", 100, 200, "TTTT", 5)]
    out, _, stats = stream(lines, {"AAAA": [("CCCC", 1.0)], "TTTT": [("CCCC", 1.0)]}, set())
    assert out == [frag("chr1", 100, 200, "AAAA", 2), frag("chr1", 100, 200, "CCCC", 7),
                   frag("chr1", 100, 200, "TTTT", 5)]
    assert (stats["copied"], stats["merged"]) == (1, 1)


def test_a_probability_of_zero_copies_nothing_and_one_copies_all():
    lines = [frag("chr1", 100 + i, 300 + i, "TTTT") for i in range(50)]
    out, _, stats = stream(lines, {"TTTT": [("GGGG", 0.0), ("CCCC", 1.0), ("AAAA", 1.7)]}, set())
    got = [x.split(b"\t")[3] for x in out]
    assert (got.count(b"GGGG"), got.count(b"CCCC"), got.count(b"AAAA")) == (0, 50, 50)
    assert stats["seen"] == {"TTTT": 50}


def test_comment_lines_pass_through_and_tissue_lines_are_written_twice():
    lines = [b"# id=sample\n", frag("chr1", 100, 200, "TTTT")]
    out, tissue_out, _ = stream(lines, {"TTTT": [("GGGG", 1.0)]}, set(), tissue={"GGGG"})
    assert out == [b"# id=sample\n", frag("chr1", 100, 200, "GGGG"), frag("chr1", 100, 200, "TTTT")]
    assert tissue_out == [b"# id=sample\n", frag("chr1", 100, 200, "GGGG")]


def test_untouched_lines_are_byte_identical_and_in_order():
    rng = random.Random(1)
    rows = sorted({("chr%d" % rng.randint(1, 3), rng.randint(1, 5000), rng.choice("ACGT") * 4)
                   for _ in range(3000)})
    lines = [frag(c, s, s + 150, bc, 1 + (s % 3)) for c, s, bc in rows]
    out, _, stats = stream(lines, {"AAAA": [("GGGG", 0.5)], "CCCC": [("GGGG", 0.5)]}, {"GGGG"})
    others = [x for x in lines if b"\tGGGG\t" not in x]
    assert [x for x in out if b"\tGGGG\t" not in x] == others
    keys = [(p[0], int(p[1]), int(p[2]), p[3]) for p in (x.split(b"\t") for x in out)]
    assert keys == sorted(keys) and len(set(keys)) == len(keys)
    assert stats["lines_out"] == len(others) + stats["copied"]


def test_a_file_sorted_by_start_only_gets_no_duplicate_line():
    # same start, ends out of order: the recipient's own line (end 200) comes
    # after a donor line with another end
    lines = [frag("chr1", 100, 300, "TTTT", 2), frag("chr1", 100, 200, "GGGG", 1),
             frag("chr1", 100, 200, "TTTT", 3), frag("chr1", 100, 300, "AAAA", 1)]
    out, _, stats = stream(lines, {"TTTT": [("GGGG", 1.0)], "AAAA": [("GGGG", 1.0)]}, set())
    keys = [tuple(x.split(b"\t")[:4]) for x in out]
    assert len(set(keys)) == len(keys) == 5
    assert sorted(out) == sorted(lines + [frag("chr1", 100, 300, "GGGG", 3)])
    assert (stats["copied"], stats["merged"], stats["skipped"]) == (1, 1, 1)
    starts = [int(x.split(b"\t")[1]) for x in out]
    assert starts == sorted(starts)


def test_a_barcode_suffix_is_kept():
    lines = [frag("chr1", 100, 200, "TTTT-1", 2), frag("chr1", 300, 400, "GGGG-1")]
    out, tissue_out, stats = stream(lines, {"TTTT": [("GGGG", 1.0)]}, {"GGGG"}, tissue={"GGGG"})
    assert out == [frag("chr1", 100, 200, "GGGG-1", 2), frag("chr1", 100, 200, "TTTT-1", 2)]
    assert tissue_out == [frag("chr1", 100, 200, "GGGG-1", 2)]
    assert stats["seen"] == {"TTTT": 1, "GGGG": 1} and stats["left_out"] == 1


def test_odd_input_lines():
    out, _, _ = stream([b"chr1\t1\t9\tTTTT\t4"], {"TTTT": [("GGGG", 1.0)]}, set())
    assert out == [frag("chr1", 1, 9, "GGGG", 4), frag("chr1", 1, 9, "TTTT", 4)]
    with pytest.raises(ValueError, match="not a fragment line"):
        stream([b"just some text\n"], {}, set())


# ── whole runs on a small array ───────────────────────────────────────────────

def write_run(root: Path, spots: dict, name="outs", seed=3, shared=0) -> Path:
    """The two tables of the artifact module and a sorted fragments.tsv.gz with
    exactly the counts of `spots`.  `shared` positions are given to every
    barcode that has room for them."""
    outs = root / name
    art = outs / "artifacts"
    art.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    common = [("chr1", 10 + 400 * i, 210 + 400 * i) for i in range(shared)]
    rows = []
    for r in range(spots["n_rows"]):
        for c in range(spots["n_cols"]):
            bc, n = spots["barcode"][r][c], spots["counts"][r][c]
            own = set(common[:n])
            while len(own) < n:
                start = rng.randint(100000, 5000000)
                own.add((rng.choice(("chr1", "chr2", "chrX")), start,
                         start + rng.randint(40, 600)))
            rows += [(chrom, s, e, bc, rng.randint(1, 4)) for chrom, s, e in own]
    rows.sort()
    with gzip.open(outs / "fragments.tsv.gz", "wb") as fh:
        for row in rows:
            fh.write(frag(*row))
    write_tables(art, spots)
    return outs


def write_tables(art: Path, spots: dict) -> None:
    def na(v):
        return "NA" if v is None else v

    with open(art / lr.CHANNEL_TABLE, "w", newline="") as fh:
        w = csv.writer(fh, delimiter="\t", lineterminator="\n")
        w.writerow(["axis", "index", "channel_barcode", "status", "efficiency", "partial_start",
                    "partial_end", "partial_efficiency"])
        for axis in ("row", "col"):
            for ln in spots["lanes"][axis]:
                # written as the pipeline writes them: positions of a stretch as floats
                w.writerow([axis, ln["index"], "", ln["status"], na(ln["efficiency"]),
                            na(None if ln["start"] is None else float(ln["start"])),
                            na(None if ln["end"] is None else float(ln["end"])),
                            na(ln["stretch_efficiency"])])
    with open(art / lr.SPOT_TABLE, "w", newline="") as fh:
        w = csv.writer(fh, delimiter="\t", lineterminator="\n")
        w.writerow(["barcode", "array_row", "array_col", "fragments"])
        for r in range(spots["n_rows"]):
            for c in range(spots["n_cols"]):
                w.writerow([spots["barcode"][r][c], r, c, spots["counts"][r][c]])


def lines_of(path: Path) -> list:
    with gzip.open(path, "rb") as fh:
        return fh.read().splitlines(keepends=True)


def table_of(out_dir: Path) -> list:
    with open(out_dir / lr.TABLE_FILE, newline="") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def repair(outs: Path, **kw) -> dict:
    kw.setdefault("plot", False)
    kw.setdefault("log", lambda *a, **k: None)
    return lr.run(outs / "artifacts", outs / "fragments.tsv.gz", kw.pop("out_dir", None), **kw)


def dead_column():
    spots = make_spots(cols={4: "failed"}, depth=120)
    for r in range(spots["n_rows"]):
        spots["counts"][r][4] = r % 3                      # a little residue
    return spots


def sort_key(line: bytes):
    p = line.split(b"\t")
    return p[0], int(p[1]), int(p[2]), p[3]


def test_read_spots_reads_what_the_artifact_module_writes(tmp_path):
    spots = make_spots(rows={2: ("low", 0.45)}, cols={5: partial(0, 3, 0.02, rest=0.9),
                                                      7: "insufficient"})
    outs = write_run(tmp_path, spots)
    assert lr.read_spots(outs / "artifacts") == spots


def test_repaired_file_of_a_failed_column(tmp_path):
    spots = dead_column()
    outs = write_run(tmp_path, spots, shared=40)
    report = repair(outs)
    out_dir = outs / lr.OUT_DIRNAME
    assert report["status"] == "repaired"
    assert (report["lanes_selected"], report["lanes_repaired"], report["spots_imputed"],
            report["spots_topped_up"]) == (1, 1, 8, 0)
    assert report["spots_repaired_in_tissue"] is None and "col 4" in report["message"]

    original = lines_of(outs / "fragments.tsv.gz")
    repaired = lines_of(out_dir / lr.FRAGMENTS_FILE)
    filled = {barcode(r, 4).encode() for r in range(8)}

    def own(line):
        return line.split(b"\t")[3] in filled

    assert [x for x in repaired if not own(x)] == [x for x in original if not own(x)]
    assert report["measured_fragments_left_out"] == sum(own(x) for x in original)
    assert (report["fragments_in"], report["fragments_out"]) == (len(original), len(repaired))
    assert report["fragments_copied"] == sum(own(x) for x in repaired)
    assert report["copies_merged"] > 0                     # the shared positions
    keys = [sort_key(x) for x in repaired]
    assert keys == sorted(keys) and len(set(keys)) == len(keys)

    # every copied line is a fragment of one of the two donors of that spot
    have: dict = {}
    for line in original:
        p = line.split(b"\t")
        have.setdefault(p[3], set()).add((p[0], p[1], p[2]))
    rows = {row["barcode"]: row for row in table_of(out_dir)}
    assert len(rows) == 8
    got: dict = {}
    for line in repaired:
        p = line.split(b"\t")
        if p[3] in filled:
            donors = [d.split(":")[0].encode() for d in rows[p[3].decode()]["donors"].split(";")]
            assert any((p[0], p[1], p[2]) in have[d] for d in donors)
            got[p[3].decode()] = got.get(p[3].decode(), 0) + 1
    for bc, row in rows.items():
        assert row["status"] == IMPUTED and float(row["fill_fraction"]) == 1.0
        assert int(row["copied_fragments"]) == int(row["repaired_fragments"]) == got[bc]
        assert (row["in_tissue"], row["donor_across_tissue_edge"]) == ("NA", "NA")
        r = int(row["array_row"])
        left, right = spots["counts"][r][3], spots["counts"][r][5]
        assert float(row["expected_fragments"]) == pytest.approx((left + right) / 2, abs=0.06)
        assert abs(got[bc] - (left + right) / 2) < 4.5 * math.sqrt((left + right) / 4)
    assert not (out_dir / lr.TISSUE_FILE).exists()
    assert not any(p.name.endswith(".tmp") for p in out_dir.iterdir())
    assert set(report["outputs"]) == {lr.FRAGMENTS_FILE, lr.TABLE_FILE} or \
        set(report["outputs"]) == {lr.FRAGMENTS_FILE, lr.FRAGMENTS_FILE + ".tbi", lr.TABLE_FILE}
    assert json.loads((out_dir / lr.REPORT_FILE).read_text())["status"] == "repaired"


def test_repaired_file_of_a_weak_row(tmp_path):
    spots = make_spots(rows={3: ("low", 0.4)}, depth=600)
    outs = write_run(tmp_path, spots, shared=60)
    report = repair(outs)
    out_dir = outs / lr.OUT_DIRNAME
    assert (report["status"], report["spots_imputed"], report["spots_topped_up"]) == \
        ("repaired", 0, 10)
    assert report["measured_fragments_left_out"] == 0
    original = lines_of(outs / "fragments.tsv.gz")
    repaired = lines_of(out_dir / lr.FRAGMENTS_FILE)
    # every measured line is still there, once and unchanged; the rest are copies
    assert sorted(set(repaired)) == sorted(repaired)
    assert set(original) <= set(repaired)
    added = [x for x in repaired if x not in set(original)]
    assert len(added) == report["fragments_copied"] == len(repaired) - len(original)
    lane = {barcode(3, c).encode() for c in range(10)}
    assert {x.split(b"\t")[3] for x in added} <= lane
    keys = [sort_key(x) for x in repaired]
    assert keys == sorted(keys) and len(set(keys)) == len(keys)
    # the shared positions: the lane has them already, so those copies are skipped
    assert report["copies_skipped"] > 0
    for row in table_of(out_dir):
        c = int(row["array_col"])
        interpolated = (spots["counts"][2][c] + spots["counts"][4][c]) / 2
        share = float(row["fill_fraction"])
        copied, skipped = int(row["copied_fragments"]), int(row["skipped_copies"])
        assert row["status"] == TOPPED_UP and share == pytest.approx(0.6, abs=0.01)
        assert float(row["lane_fill_fraction"]) == pytest.approx(0.6)
        assert int(row["repaired_fragments"]) == spots["counts"][3][c] + copied
        # the missing share of the interpolated depth, within the noise of the draw
        assert abs(copied + skipped - share * interpolated) < 4.5 * math.sqrt(share * interpolated)
        assert spots["counts"][3][c] + copied <= interpolated * 1.12


def test_the_measured_files_are_not_touched(tmp_path):
    outs = write_run(tmp_path, make_spots(rows={3: ("low", 0.4)}, cols={6: "failed"}, depth=80))

    def snapshot():
        return {str(p.relative_to(outs)): (p.stat().st_size, p.stat().st_mtime_ns, p.read_bytes())
                for p in outs.rglob("*") if p.is_file() and lr.OUT_DIRNAME not in p.parts}

    before = snapshot()
    assert repair(outs)["status"] == "repaired"
    assert snapshot() == before


def test_same_seed_same_file_other_seed_other_file(tmp_path):
    outs = write_run(tmp_path, make_spots(rows={3: ("low", 0.4)}, cols={6: "failed"}, depth=80))
    for name, seed in (("a", 0), ("b", 0), ("c", 1)):
        repair(outs, out_dir=tmp_path / name, seed=seed)
    a, b, c = (lines_of(tmp_path / d / lr.FRAGMENTS_FILE) for d in "abc")
    assert a == b and a != c


def test_tissue_file_and_tissue_columns(tmp_path):
    outs = write_run(tmp_path, dead_column())
    # tissue = columns 0..4 of rows 2..5: the donor in column 5 is across the edge
    tissue = {barcode(r, c) for r in range(2, 6) for c in range(0, 5)}
    report = repair(outs, tissue=tissue)
    out_dir = outs / lr.OUT_DIRNAME
    repaired = lines_of(out_dir / lr.FRAGMENTS_FILE)
    in_tissue = [x for x in repaired if x.split(b"\t")[3].decode() in tissue]
    assert lines_of(out_dir / lr.TISSUE_FILE) == in_tissue
    assert report["tissue"] == {"barcodes": 20, "fragments_out": len(in_tissue)}
    assert (report["spots_repaired_in_tissue"], report["spots_tissue_edge"]) == (4, 4)
    for row in table_of(out_dir):
        r = int(row["array_row"])
        inside = 2 <= r <= 5
        assert (row["in_tissue"], row["donor_across_tissue_edge"]) == \
            (("1", "1") if inside else ("0", "0"))
        # a spot under tissue takes everything from its donor under tissue
        assert row["donors"] == (f"{barcode(r, 3)}:1.0000" if inside else
                                 f"{barcode(r, 3)}:0.5000;{barcode(r, 5)}:0.5000")


def test_tables_of_another_fragment_file_are_refused(tmp_path):
    spots = dead_column()
    outs = write_run(tmp_path, spots)
    spots["counts"][2][3] += 5                             # a donor's count is off
    write_tables(outs / "artifacts", spots)
    with pytest.raises(ValueError, match="does not describe"):
        repair(outs)
    assert sorted(p.name for p in (outs / lr.OUT_DIRNAME).iterdir()) == []


def test_without_channel_calls_nothing_is_repaired(tmp_path):
    outs = write_run(tmp_path, dead_column())
    (outs / "artifacts" / lr.CHANNEL_TABLE).unlink()
    report = repair(outs)
    assert report["status"] == "no_channel_calls" and report["outputs"] == {}
    assert "detect_channels" in report["message"]
    assert sorted(p.name for p in (outs / lr.OUT_DIRNAME).iterdir()) == [lr.REPORT_FILE]


def test_an_earlier_repair_is_removed_when_nothing_needs_it_any_more(tmp_path):
    outs = write_run(tmp_path, make_spots(cols={4: "failed"}, depth=60))
    repair(outs)
    out_dir = outs / lr.OUT_DIRNAME
    assert (out_dir / lr.FRAGMENTS_FILE).exists()
    write_tables(outs / "artifacts", make_spots(depth=60))
    report = repair(outs)
    assert report["status"] == "nothing_to_repair"
    assert sorted(p.name for p in out_dir.iterdir()) == [lr.REPORT_FILE]


def test_a_lane_that_cannot_be_repaired_is_listed(tmp_path):
    outs = write_run(tmp_path, make_spots(cols={0: "failed"}, depth=60))      # edge lane
    report = repair(outs)
    assert report["status"] == "not_repaired"
    assert (report["lanes_selected"], report["lanes_repaired"]) == (1, 0)
    assert "one side only" in report["message"]
    out_dir = outs / lr.OUT_DIRNAME
    assert sorted(p.name for p in out_dir.iterdir()) == sorted([lr.TABLE_FILE, lr.REPORT_FILE])
    rows = table_of(out_dir)
    assert {row["status"] for row in rows} == {NOT_REPAIRED}
    assert all("one side only" in row["reason"] for row in rows)


def test_one_lane_filled_one_not(tmp_path):
    outs = write_run(tmp_path, make_spots(cols={0: "failed", 4: "failed"}, depth=60))
    report = repair(outs)
    assert (report["status"], report["lanes_repaired"], report["lanes_not_repaired"]) == \
        ("repaired", 1, 1)
    assert (report["spots_imputed"], report["spots_not_repaired"]) == (8, 8)
    assert "Not repaired: col 0" in report["message"]
    col0 = {barcode(r, 0).encode() for r in range(8)}

    def pick(path):
        return [x for x in lines_of(path) if x.split(b"\t")[3] in col0]

    assert pick(outs / lr.OUT_DIRNAME / lr.FRAGMENTS_FILE) == pick(outs / "fragments.tsv.gz")


def test_live_spot_keeps_its_fragments(tmp_path):
    spots = make_spots(cols={4: "failed"}, depth=300)
    spots["counts"][3][4] = 120
    outs = write_run(tmp_path, spots)
    report = repair(outs)
    assert (report["spots_imputed"], report["spots_kept_measured"]) == (7, 1)
    live = barcode(3, 4).encode()

    def pick(path):
        return [x for x in lines_of(path) if x.split(b"\t")[3] == live]

    assert pick(outs / lr.OUT_DIRNAME / lr.FRAGMENTS_FILE) == pick(outs / "fragments.tsv.gz")
    row = next(r for r in table_of(outs / lr.OUT_DIRNAME) if r["array_row"] == "3")
    assert (row["status"], row["copied_fragments"], row["measured_fragments"],
            row["repaired_fragments"]) == (KEPT, "0", "120", "120")


def test_every_class_in_one_array(tmp_path):
    # a failed column, a weak row, a column with a failed stretch and a bright
    # row: each repaired spot ends near the depth its position should have
    spots = make_spots(n_rows=12, n_cols=12, depth=400, rows={3: ("low", 0.5), 9: "high"},
                       cols={2: "failed", 7: partial(0, 4, 0.02)})
    outs = write_run(tmp_path, spots)
    report = repair(outs)
    assert (report["lanes_selected"], report["lanes_repaired"]) == (3, 3)
    assert [x["index"] for x in report["lanes_left_as_measured"]] == [9]
    rows = {(int(r["array_row"]), int(r["array_col"])): r for r in table_of(outs / lr.OUT_DIRNAME)}
    assert rows[(3, 2)]["status"] == IMPUTED and rows[(3, 7)]["status"] == IMPUTED
    assert rows[(9, 2)]["status"] == IMPUTED                # its donors share the bright row
    assert (6, 7) not in rows                               # outside the stretch
    truth = lambda r, c: (400 + 3 * r + c) * (2.0 if r == 9 else 1.0)      # noqa: E731
    for (r, c), row in rows.items():
        got = int(row["repaired_fragments"])
        assert abs(got - truth(r, c)) < 0.2 * truth(r, c), (r, c, row["status"])
    repaired = lines_of(outs / lr.OUT_DIRNAME / lr.FRAGMENTS_FILE)
    keys = [sort_key(x) for x in repaired]
    assert keys == sorted(keys) and len(set(keys)) == len(keys)


def test_the_report_knows_when_its_sources_changed(tmp_path):
    spots = dead_column()
    outs = write_run(tmp_path, spots)
    assert lr.load_report(outs) is None
    repair(outs)
    assert lr.load_report(outs)["current"] is True
    # a copied run folder: other paths and other file times, the same content
    moved = tmp_path / "moved" / "outs"
    shutil.copytree(outs, moved)
    for path in moved.rglob("*"):
        os.utime(path, ns=(1, 1))
    assert lr.load_report(moved)["current"] is True
    # the channel calls were made again and say something else
    spots["counts"][0][0] += 1
    write_tables(outs / "artifacts", spots)
    assert lr.load_report(outs)["current"] is False


def test_figure(tmp_path):
    pytest.importorskip("matplotlib")
    outs = write_run(tmp_path, make_spots(rows={3: ("low", 0.4)}, cols={0: "failed", 6: "failed"},
                                          depth=80))
    report = repair(outs, plot=True)
    assert lr.FIGURE_FILE in report["outputs"]
    assert (outs / lr.OUT_DIRNAME / lr.FIGURE_FILE).stat().st_size > 5000


def test_command_line(tmp_path, capsys):
    outs = write_run(tmp_path, dead_column())
    (outs / "spatial").mkdir()
    (outs / "spatial" / "tissue_barcodes.txt").write_text(barcode(2, 4) + "\n")
    assert lr.main(["--outs-dir", str(outs), "--fill", "failed", "--no-plot"]) == 0
    report = json.loads((outs / lr.OUT_DIRNAME / lr.REPORT_FILE).read_text())
    assert report["params"]["fill"] == ["failed"] and report["tissue"]["barcodes"] == 1
    assert "col 4" in capsys.readouterr().out
    (outs / "fragments.tsv.gz").unlink()
    assert lr.main(["--outs-dir", str(outs), "--no-plot"]) == 1
    assert "error" in capsys.readouterr().err


# ── bgzip and tabix ───────────────────────────────────────────────────────────

@pytest.fixture
def stand_in_tools(tmp_path, monkeypatch):
    """Shell stand-ins for bgzip and tabix at the front of the PATH."""
    if os.name == "nt":
        pytest.skip("needs a POSIX shell for the stand-in bgzip/tabix")

    def install(bgzip_body: str) -> Path:
        tools = tmp_path / "bin"
        tools.mkdir()
        scripts = {"bgzip": bgzip_body,
                   "tabix": '#!/bin/sh\nfor last; do :; done\n: > "$last.tbi"\n'}
        for name, body in scripts.items():
            path = tools / name
            path.write_text(body)
            path.chmod(path.stat().st_mode | stat.S_IXUSR)
        monkeypatch.setenv("PATH", f"{tools}{os.pathsep}{os.environ.get('PATH', '')}")
        return tools
    return install


def test_written_through_bgzip_and_indexed(tmp_path, stand_in_tools):
    tools = stand_in_tools('#!/bin/sh\necho "$@" > "$(dirname "$0")/args"\nexec gzip -c\n')
    outs = write_run(tmp_path, make_spots(cols={4: "failed"}, depth=60))
    report = repair(outs, threads=3)
    out_dir = outs / lr.OUT_DIRNAME
    assert (report["compression"], report["indexed"]) == ("bgzip", True)
    assert (tools / "args").read_text().split() == ["-c", "-@", "3"]
    assert (out_dir / (lr.FRAGMENTS_FILE + ".tbi")).exists()
    assert lr.FRAGMENTS_FILE + ".tbi" in report["outputs"]
    assert len(lines_of(out_dir / lr.FRAGMENTS_FILE)) == report["fragments_out"]


def test_a_failing_bgzip_leaves_no_file(tmp_path, stand_in_tools):
    stand_in_tools("#!/bin/sh\ncat > /dev/null\nexit 3\n")
    outs = write_run(tmp_path, make_spots(cols={4: "failed"}, depth=60))
    with pytest.raises(RuntimeError, match="bgzip"):
        repair(outs)
    assert sorted(p.name for p in (outs / lr.OUT_DIRNAME).iterdir()) == []
