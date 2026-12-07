"""Step 11 — Render filtered dotmap and heatmap visualizations.

Overlays in-tissue spots onto the original slide image and produces a
standalone transparent dotmap — replacing the manual Photoshop step.

Dots are color-coded by overlap_fraction (light pink → deep red) using
the matplotlib Reds colormap, so spot confidence is immediately visible.

Input
-----
--image          : original slide image (same file used in step1)
--spots          : tissue_positions.csv from step9
--tissue-dir     : directory with overlap_fraction.npy + in_tissue_strict.npy

Spots are drawn where step 6 measured them: spot r of n along an image axis of
E pixels covers [2r, 2r + 1] × E / (2n − 1) (barcode_layout.spot_interval).
--out-dir        : output directory (default: same as --tissue-dir)

Output
------
dotmap_overlay.png
    Original slide image with color-coded filled circles at each
    in-tissue spot center.  Useful for QC and alignment verification.

dotmap_standalone.png
    Transparent-background PNG with dots only.  Can be composited
    over any background in downstream tools.

heatmap_overlay.png
    Original slide image with per-cell overlap_fraction rendered as a
    filled rectangle (HOT colormap).  Shows the continuous confidence
    surface before thresholding.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

from spatacflow.spatial.barcode_layout import spot_center, spot_interval, spot_size


def _load_spots(csv_path: Path, overlap: np.ndarray) -> list[dict]:
    """Load tissue_positions.csv or legacy under_tissue_spots.csv."""
    spots = []
    with open(csv_path, newline="") as fh:
        reader = csv.DictReader(fh)
        fields = set(reader.fieldnames or [])
        for row in reader:
            if {"array_row", "array_col", "in_tissue"}.issubset(fields):
                if str(row["in_tissue"]).strip() not in ("1", "true", "True"):
                    continue
                r = int(row["array_row"])
                c = int(row["array_col"])
                ov = float(overlap[r, c])
            else:
                r = int(row["row"])
                c = int(row["col"])
                ov = float(row.get("overlap_fraction", overlap[r, c]))
            spots.append({
                "row":     r,
                "col":     c,
                "overlap": ov,
            })
    return spots


def render_dotmap_overlay(
    img_rgb:   np.ndarray,
    spots:     list[dict],
    grid:      tuple[int, int],
    out_path:  Path,
) -> None:
    """Slide image + color-coded dots."""
    H, W = img_rgb.shape[:2]
    n_rows, n_cols = grid
    dot_r = spot_size(n_cols, W) * 0.5   # dot diameter = spot width

    # Reds colormap: normalise overlap to [0.3, 1.0] so even low spots are
    # visibly pink rather than white.
    cmap  = plt.get_cmap("Reds")
    norm  = plt.Normalize(vmin=0.0, vmax=1.0)

    fig, ax = plt.subplots(figsize=(W / 100, H / 100), dpi=100)
    ax.imshow(img_rgb)
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)   # image y-axis is top-down

    for s in spots:
        cx    = spot_center(s["col"], n_cols, W)
        cy    = spot_center(s["row"], n_rows, H)
        rgba  = cmap(norm(max(s["overlap"], 0.3)))   # floor so dots are visible
        circle = mpatches.Circle(
            (cx, cy), dot_r,
            facecolor=rgba, edgecolor="none", linewidth=0,
        )
        ax.add_patch(circle)

    # Colorbar
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    plt.colorbar(sm, ax=ax, fraction=0.02, pad=0.01, label="Overlap fraction")

    ax.axis("off")
    fig.savefig(str(out_path), dpi=100, bbox_inches="tight", pad_inches=0)
    plt.close(fig)
    print(f"[step11] Overlay:    {out_path}")


def render_dotmap_standalone(
    img_shape: tuple[int, int],
    spots:     list[dict],
    grid:      tuple[int, int],
    out_path:  Path,
) -> None:
    """Transparent-background PNG with dots only."""
    H, W   = img_shape
    n_rows, n_cols = grid
    dot_r  = spot_size(n_cols, W) * 0.5
    cmap   = plt.get_cmap("Reds")
    norm   = plt.Normalize(vmin=0.0, vmax=1.0)

    fig, ax = plt.subplots(figsize=(W / 100, H / 100), dpi=100)
    fig.patch.set_alpha(0.0)
    ax.patch.set_alpha(0.0)
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    ax.set_aspect("equal")

    for s in spots:
        cx    = spot_center(s["col"], n_cols, W)
        cy    = spot_center(s["row"], n_rows, H)
        rgba  = cmap(norm(max(s["overlap"], 0.3)))
        circle = mpatches.Circle(
            (cx, cy), dot_r,
            facecolor=rgba, edgecolor="none", linewidth=0,
        )
        ax.add_patch(circle)

    ax.axis("off")
    fig.savefig(str(out_path), dpi=100, bbox_inches="tight",
                pad_inches=0, transparent=True)
    plt.close(fig)
    print(f"[step11] Standalone: {out_path}")


def render_heatmap_overlay(
    img_rgb:     np.ndarray,
    overlap:     np.ndarray,
    in_tissue:   np.ndarray,
    out_path:    Path,
) -> None:
    """Slide image + per-cell filled rectangles colored by overlap_fraction."""
    H, W  = img_rgb.shape[:2]
    cmap  = plt.get_cmap("hot")
    norm  = plt.Normalize(vmin=0.0, vmax=1.0)

    fig, ax = plt.subplots(figsize=(W / 100, H / 100), dpi=100)
    ax.imshow(img_rgb)
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)

    n_rows, n_cols = overlap.shape
    for row in range(n_rows):
        for col in range(n_cols):
            if not in_tissue[row, col]:
                continue
            x, x2 = spot_interval(col, n_cols, W)
            y, y2 = spot_interval(row, n_rows, H)
            val = float(overlap[row, col])
            rgba = cmap(norm(val))
            rect = mpatches.Rectangle(
                (x, y), x2 - x, y2 - y,
                facecolor=(*rgba[:3], 0.45),   # semi-transparent
                edgecolor="none",
            )
            ax.add_patch(rect)

    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    plt.colorbar(sm, ax=ax, fraction=0.02, pad=0.01, label="Overlap fraction")

    ax.axis("off")
    fig.savefig(str(out_path), dpi=100, bbox_inches="tight", pad_inches=0)
    plt.close(fig)
    print(f"[step11] Heatmap:    {out_path}")


def plot_filtered_grid(
    image_path:       Path,
    spots_csv:        Path,
    tissue_dir:       Path,
    out_dir:          Path,
) -> None:
    """Render all three visualizations."""
    # Load image
    raw = cv2.imread(str(image_path))
    if raw is None:
        raise FileNotFoundError(f"Cannot read image: {image_path}")
    img_rgb = cv2.cvtColor(raw, cv2.COLOR_BGR2RGB)
    H, W    = img_rgb.shape[:2]

    # Load arrays; their shape is the spot grid
    overlap   = np.load(tissue_dir / "overlap_fraction.npy")
    in_tissue = np.load(tissue_dir / "in_tissue_strict.npy")
    grid      = (int(overlap.shape[0]), int(overlap.shape[1]))
    print(f"[step11] Grid: {grid[0]}×{grid[1]}  "
          f"spot≈{spot_size(grid[0], H):.1f}×{spot_size(grid[1], W):.1f}px  "
          f"Image: {H}×{W}px")

    # Load spot list
    spots = _load_spots(spots_csv, overlap)
    print(f"[step11] Spots to render: {len(spots)}")

    render_dotmap_overlay(img_rgb, spots, grid,
                          out_dir / "dotmap_overlay.png")

    render_dotmap_standalone((H, W), spots, grid,
                             out_dir / "dotmap_standalone.png")

    render_heatmap_overlay(img_rgb, overlap, in_tissue,
                           out_dir / "heatmap_overlay.png")

    print(f"[step11] Done. All visualizations saved to {out_dir}/")


def parse_args():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--image",         required=True,
                    help="Original slide image (TIFF/PNG/JPG)")
    ap.add_argument("--spots",         default=None,
                    help="tissue_positions.csv from step9")
    ap.add_argument("--under-tissue",  default=None,
                    help="Deprecated alias for --spots")
    ap.add_argument("--tissue-dir",    required=True,
                    help="Directory with overlap_fraction.npy + in_tissue_strict.npy")
    ap.add_argument("--out-dir",       default=None,
                    help="Output directory (default: same as --tissue-dir)")
    return ap.parse_args()


def main():
    args       = parse_args()
    tissue_dir = Path(args.tissue_dir)
    out_dir    = Path(args.out_dir) if args.out_dir else tissue_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    spots_csv = args.spots or args.under_tissue
    if not spots_csv:
        raise ValueError("Provide --spots tissue_positions.csv")

    plot_filtered_grid(
        image_path=Path(args.image),
        spots_csv=Path(spots_csv),
        tissue_dir=tissue_dir,
        out_dir=out_dir,
    )


if __name__ == "__main__":
    main()
