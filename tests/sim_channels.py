"""Simulated DBiT count arrays with planted channel artifacts (stdlib only).

Used by test_channel_qc.py.  The generator is deliberately simple: a smooth
tissue signal on a low background, per-spot log-normal noise, Poisson counts,
then multiplicative channel efficiencies applied to rows, columns or part of a
row.  It is a test fixture, not a model of real chips.
"""

from __future__ import annotations

import math
import random


def _poisson(rng: random.Random, mean: float) -> int:
    if mean <= 0:
        return 0
    if mean > 50:
        return max(0, round(rng.gauss(mean, math.sqrt(mean))))
    limit, k, prod = math.exp(-mean), 0, rng.random()
    while prod > limit:
        k += 1
        prod *= rng.random()
    return k


def simulate(n_rows: int = 50, n_cols: int = 50, *, seed: int = 0,
             tissue: str = "ellipse", tissue_mean: float = 600.0,
             background: float = 15.0, noise_sd: float = 0.25,
             row_eff: dict[int, float] | None = None,
             col_eff: dict[int, float] | None = None,
             partial_rows: dict[int, tuple[int, int, float]] | None = None,
             band: tuple[int, int, float] | None = None) -> list[list[int]]:
    """Return an n_rows × n_cols matrix of unique-fragment counts.

    tissue        "ellipse" (centred blob), "block" (rows/cols 20%–80%, sharp
                  edges aligned with the array) or "full" (tissue everywhere)
    row_eff       {row: efficiency} applied to whole rows
    col_eff       {col: efficiency} applied to whole columns
    partial_rows  {row: (first_col, last_col, efficiency)} applied to part of a row
    band          (first_row, last_row, factor): a wide biological low/high band
                  (part of the true signal, not an artifact)
    """
    rng = random.Random(seed)
    row_eff, col_eff, partial_rows = row_eff or {}, col_eff or {}, partial_rows or {}
    counts = []
    for r in range(n_rows):
        line = []
        for c in range(n_cols):
            y, x = (r + 0.5) / n_rows, (c + 0.5) / n_cols
            if tissue == "ellipse":
                inside = ((x - 0.5) / 0.38) ** 2 + ((y - 0.5) / 0.33) ** 2 <= 1.0
            elif tissue == "block":
                inside = 0.2 <= x < 0.8 and 0.2 <= y < 0.8
            else:
                inside = True
            # gentle gradient inside the tissue so the signal is not flat
            mean = tissue_mean * (0.7 + 0.6 * x) * (0.8 + 0.4 * y) if inside else background
            if band and band[0] <= r <= band[1]:
                mean *= band[2]
            mean *= math.exp(rng.gauss(0.0, noise_sd))
            mean *= row_eff.get(r, 1.0) * col_eff.get(c, 1.0)
            if r in partial_rows:
                first, last, eff = partial_rows[r]
                if first <= c <= last:
                    mean *= eff
            line.append(_poisson(rng, mean))
        counts.append(line)
    return counts
