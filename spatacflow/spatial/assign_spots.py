"""Step 6 — Assign DBiT cells from the refined pixel mask.

DBiT physical layout
--------------------
The barcoded spots are arranged in a regular grid with one equal-sized gap
between every pair of adjacent spots.  For a 50×50 chip the image therefore
spans a 99×99-unit physical space (50 spots + 49 gaps per axis): spots occupy
0-indexed unit positions 0, 2, 4, …, 98 (every even unit); gaps occupy odd
units 1, 3, …, 97.  In general an axis with n spots has 2n − 1 units; the
arithmetic lives in barcode_layout.spot_interval(), which every image-side
script shares.  Rows and columns may differ in number (rectangular chips).

Tissue overlap is computed only over each spot's own unit, ignoring the gap
units between spots.  This gives a more accurate in-tissue call than the
naive 50×50 equal-cell approach, which folds one spot and one gap together.

Outputs per cell
----------------
  overlap_fraction  float32  fraction of mask pixels that are tissue (0–1)
  in_tissue_loose   bool     overlap >= LOOSE_THRESHOLD  (default 0.20)
  in_tissue_strict  bool     overlap >= STRICT_THRESHOLD (default 0.40)
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from spatacflow.spatial.barcode_layout import spot_fill, spot_interval, spot_pitch, spot_size
from spatacflow.spatial.grabcut_refine import RefinedMask

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

GRID_SIZE        = 50
LOOSE_THRESHOLD  = 0.20   # ≥ 20 % overlap → in-tissue (loose)
STRICT_THRESHOLD = 0.40   # ≥ 40 % overlap → in-tissue (strict)


# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------

@dataclass
class CellAssignment:
    overlap_fraction: np.ndarray
    """float32 (50, 50) — tissue pixel fraction inside each cell."""

    in_tissue_loose: np.ndarray
    """bool (50, 50) — overlap >= LOOSE_THRESHOLD."""

    in_tissue_strict: np.ndarray
    """bool (50, 50) — overlap >= STRICT_THRESHOLD."""

    cell_height_px: int
    """Height of one grid cell in pixels."""

    cell_width_px: int
    """Width of one grid cell in pixels."""

    diagnostics: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def assign_cells(
    refined: RefinedMask,
    *,
    grid_size:        int   = GRID_SIZE,
    n_rows:           int | None = None,
    n_cols:           int | None = None,
    loose_threshold:  float = LOOSE_THRESHOLD,
    strict_threshold: float = STRICT_THRESHOLD,
) -> CellAssignment:
    """Compute per-cell tissue overlap and call in-tissue spots.

    Parameters
    ----------
    refined:
        Output of step4 refine_mask().
    grid_size:
        Number of spots along each axis of a square chip (50 for DBiT v1).
    n_rows, n_cols:
        Array shape; default to grid_size.  Give both for a rectangular chip.
    loose_threshold:
        Minimum overlap fraction for the loose in-tissue call.
    strict_threshold:
        Minimum overlap fraction for the strict in-tissue call.
    """
    mask = refined.mask          # bool (H, W)
    H, W = mask.shape
    n_rows = n_rows or grid_size
    n_cols = n_cols or grid_size

    # Physical layout: n spots at a constant pitch, each spot_fill() × pitch
    # wide (0.5 on the classic chip: n spots + n − 1 gaps of the same width,
    # 2n − 1 units per axis).  spot_interval() returns a spot's (start, end)
    # in pixels; nothing else here knows the geometry.
    unit_h  = spot_size(n_rows, H)       # spot height in px (exact)
    unit_w  = spot_size(n_cols, W)

    spot_h = max(1, round(unit_h))       # nominal spot height in px
    spot_w = max(1, round(unit_w))       # nominal spot width  in px

    if unit_h < 1 or unit_w < 1:
        raise ValueError(
            f"Image ({H}×{W}) is too small for a {n_rows}×{n_cols} "
            f"spot grid with inter-spot gaps "
            f"(spots would be {unit_h:.2f}×{unit_w:.2f} px; at least 1 px is needed)."
        )

    print(f"[step6/assign] Image {H}×{W} → {n_rows}×{n_cols} spots, "
          f"pitch≈{spot_pitch(n_rows, H):.1f}×{spot_pitch(n_cols, W):.1f}px, "
          f"spot region≈{spot_h}×{spot_w}px (gap excluded, "
          f"spot width / pitch = {spot_fill():g}).")

    overlap = np.zeros((n_rows, n_cols), dtype=np.float32)
    for r in range(n_rows):
        y1, y2 = (int(round(v)) for v in spot_interval(r, n_rows, H))
        y2 = max(y2, y1 + 1)          # guarantee at least 1 row
        y2 = min(y2, H)
        for c in range(n_cols):
            x1, x2 = (int(round(v)) for v in spot_interval(c, n_cols, W))
            x2 = max(x2, x1 + 1)
            x2 = min(x2, W)
            overlap[r, c] = mask[y1:y2, x1:x2].mean()

    in_loose  = overlap >= loose_threshold
    in_strict = overlap >= strict_threshold

    n_loose  = int(in_loose.sum())
    n_strict = int(in_strict.sum())
    total    = n_rows * n_cols

    print(f"[step6/assign] Loose  (>={loose_threshold:.0%}): "
          f"{n_loose}/{total} spots ({100*n_loose/total:.1f}%)")
    print(f"[step6/assign] Strict (>={strict_threshold:.0%}): "
          f"{n_strict}/{total} spots ({100*n_strict/total:.1f}%)")

    diag = {
        "grid_size":          n_rows,            # kept for older readers (square chips)
        "n_rows":             n_rows,
        "n_cols":             n_cols,
        "n_units_per_axis":   2 * n_rows - 1,   # classic chip (spot_fill 0.5)
        "spot_fill":          spot_fill(),
        "unit_height_px":     round(unit_h, 2),
        "unit_width_px":      round(unit_w, 2),
        "spot_height_px":     spot_h,
        "spot_width_px":      spot_w,
        "loose_threshold":    loose_threshold,
        "strict_threshold":   strict_threshold,
        "n_tissue_loose":     n_loose,
        "n_tissue_strict":    n_strict,
        "n_total_spots":      total,
        "mean_overlap":       float(overlap.mean()),
        "max_overlap":        float(overlap.max()),
    }

    return CellAssignment(
        overlap_fraction=overlap,
        in_tissue_loose=in_loose,
        in_tissue_strict=in_strict,
        cell_height_px=spot_h,
        cell_width_px=spot_w,
        diagnostics=diag,
    )
