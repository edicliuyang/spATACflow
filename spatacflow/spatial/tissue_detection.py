#!/usr/bin/env python3
"""
Step 4: DBiT tissue detection — which spots of the array are under tissue.

Runs after the fragments exist, so the image can be checked against them.

Workflow
--------
  1  Preprocess     grayscale → CLAHE → denoise → background normalize
  2  Detector maps  intensity + texture/entropy + edge proximity → score 0–3
  3  Seed classes   score → background / probable / definite foreground;
                    image border and black artifacts forced to background
  4  Refine mask    GrabCut on the seeds → tissue mask (pixels)
  5  Orientation    per-spot tissue grid of the image as supplied, compared
                    with the per-spot fragment counts for the image as it is
                    and turned or mirrored (spatial/orientation.py).  When
                    another orientation clearly fits better, the image is used
                    turned that way; the barcode layout is never changed.
  6  Assign cells   overlap of every spot with the mask (in the frame the run
                    uses) → overlap_fraction, in_tissue_loose, in_tissue_strict
  7  Export         tissue_positions.csv, tissue_barcodes.txt, QC overlay,
                    hires / lowres images, scalefactors_json.json

Every file written here is in the frame the run uses.  When the image was
turned, image_oriented.png is the full-resolution image in that frame (the one
pxl_row_in_fullres / pxl_col_in_fullres refer to); the image given with --image
is never modified.  orientation.json records what was decided and why,
orientation_maps.png shows it.

Usage
-----
  python -m spatacflow.spatial.tissue_detection \\
      --image     slide.tif \\
      --whitelist whitelist.csv \\
      --outs-dir  outs/ \\
      --out-dir   tissue_output/

Without --outs-dir (no fragment counts) the image is used as supplied, or as
--orientation says.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np


from spatacflow.spatial.barcode_layout import load_layout, spot_interval, spot_size
from spatacflow.preprocessing.fragment_counts import load_barcode_counts  # noqa: E402
from spatacflow.spatial.orientation import (
    MAPS_FILE, ORIENTED_IMAGE_FILE, REQUESTS, choose_orientation,
    dead_channel_barcodes, orient_array, plot_orientation_maps, swaps_axes,
    write_decision,
)
from spatacflow.spatial.image_preprocess import preprocess_image, DENOISE_SIGMA
from spatacflow.spatial.detector_maps import compute_detector_maps
from spatacflow.spatial.seed_classes import compute_seed_classes
from spatacflow.spatial.grabcut_refine import RefinedMask, grabcut_refine
from spatacflow.spatial.assign_spots import assign_cells
from spatacflow.spatial.export_spots import export_under_tissue


def parse_args():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--image",    required=True,
                    help="Tissue slide image (TIFF/PNG/JPG)")
    ap.add_argument("--out-dir",  default="tissue_output",
                    help="Output directory (created if absent)")

    pre = ap.add_argument_group("Step 1 — preprocessing")
    pre.add_argument("--no-clahe",      action="store_true",
                     help="Disable CLAHE contrast enhancement")
    pre.add_argument("--denoise-sigma", type=float, default=DENOISE_SIGMA,
                     help=f"Gaussian σ for denoising (0=off, default={DENOISE_SIGMA})")
    pre.add_argument("--fluorescence",  action="store_true",
                     help="Fluorescence image: tissue is bright, background is dark. "
                          "Default is brightfield H&E (tissue dark, background bright). "
                          "Also enables background normalisation by default.")
    pre.add_argument("--image-modality", default="auto",
                     choices=("auto", "brightfield", "fluorescence"),
                     help="Image modality selection. "
                          "'auto' detects mode from image intensity distribution "
                          "(default: auto).")
    pre.add_argument("--no-bg-norm",    action="store_true",
                     help="Disable rolling-ball background normalisation "
                          "(default: off for brightfield, on for fluorescence)")
    pre.add_argument("--rolling-ball-radius", type=int, default=None,
                     help="Rolling-ball radius in px (default: auto = 10%% of image)")
    pre.add_argument("--no-fill-interior", action="store_true",
                     help="Do not turn background seeds inside densely seeded regions into "
                          "probable tissue (the behaviour before 1.0; pale tissue between "
                          "dark nuclei is then lost)")

    orient = ap.add_argument_group("Step 5 — image orientation")
    orient.add_argument("--outs-dir", default=None,
                        help="Sequencing outputs of the run (barcode_counts.tsv or "
                             "fragments.tsv.gz): the fragment map the image is compared "
                             "with. Without it the orientation is not checked.")
    orient.add_argument("--orientation", default="auto", choices=REQUESTS,
                        help="auto: use the image turned or mirrored when that clearly "
                             "fits the fragment map better (default). fixed: use it as "
                             "supplied. Or one operation to apply: flip_tb, flip_lr, "
                             "rot180, rot90cw, rot90ccw, transpose, antitranspose.")

    cells = ap.add_argument_group("Step 6 — cell assignment")
    cells.add_argument("--loose-threshold",  type=float, default=0.20,
                       help="Overlap fraction for loose in-tissue call (default: 0.20)")
    cells.add_argument("--strict-threshold", type=float, default=0.40,
                       help="Overlap fraction for strict in-tissue call (default: 0.40)")

    export = ap.add_argument_group("Step 7 — export under-tissue spots")
    export.add_argument("--whitelist",   required=True,
                        help="Barcode whitelist (BC2+BC1 per line; optional ',XxY' position labels)")
    export.add_argument("--layout",      default=None,
                        help="Explicit layout file (barcode,row,col) when the chip "
                             "does not follow the whitelist conventions; see "
                             "spatial/barcode_layout.py")
    export.add_argument("--final-mode", default="strict", choices=("strict", "loose"),
                        help="Which mask to use for spot selection (default: strict)")

    return ap.parse_args()


# One way of reading the image everywhere: the pixels as stored.  An EXIF
# rotation tag is ignored (as cv2.IMREAD_UNCHANGED does in preprocessing), so
# the mask, the overlay and the exported images are always in the same frame;
# whether that frame is the right way round is decided from the fragments.
def read_image_bgr(path: str | Path):
    """8-bit BGR image, or None when it cannot be read."""
    return cv2.imread(str(path), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)


def detect_image_modality(image_path: str | Path) -> tuple[str, dict]:
    """Heuristically classify image as brightfield or fluorescence."""
    img = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise RuntimeError(f"cv2.imread could not read '{image_path}' for modality detection.")

    if img.ndim == 3:
        if img.shape[2] == 4:
            img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        gray = img

    if gray.dtype != np.uint8:
        if np.issubdtype(gray.dtype, np.integer):
            max_val = np.iinfo(gray.dtype).max
            gray8 = (gray.astype(np.float32) / max_val * 255).astype(np.uint8)
        else:
            gray8 = np.clip(gray.astype(np.float32) * 255.0, 0, 255).astype(np.uint8)
    else:
        gray8 = gray

    h, w = gray8.shape[:2]
    max_dim = 1024
    if max(h, w) > max_dim:
        # Use strided sampling (no interpolation) so sparse dark background
        # remains visible to the heuristic.
        step = int(np.ceil(max(h, w) / max_dim))
        sample = gray8[::step, ::step]
    else:
        sample = gray8

    mean_intensity = float(sample.mean())
    dark_frac = float((sample < 30).mean())

    # Fluorescence-like slides typically have a dominant dark background.
    mode = "fluorescence" if (dark_frac > 0.35 and mean_intensity < 110.0) else "brightfield"
    diag = {
        "mean_intensity_u8": round(mean_intensity, 3),
        "dark_fraction_lt30": round(dark_frac, 6),
        "sample_shape": [int(sample.shape[0]), int(sample.shape[1])],
        "rule": "fluorescence if dark_fraction>0.35 and mean_intensity<110",
    }
    return mode, diag


def _tissue_grid(cells, final_mode: str) -> list[list[int]]:
    """The in-tissue calls that define the tissue barcodes, as a grid of 0/1."""
    mask = cells.in_tissue_strict if final_mode == "strict" else cells.in_tissue_loose
    return [[int(v) for v in line] for line in mask]


def main():
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Array shape and barcode positions come from the layout: the whitelist
    # (its XxY labels, else its order) or an explicit file.  The layout is the
    # chip; it is never changed here.
    layout = load_layout(args.whitelist, args.layout)
    n_rows, n_cols = layout.shape
    whitelist = layout.barcodes_row_major()
    print(f"[grid] {layout.describe()}")
    print(f"[grid] corners on the image: {layout.describe_corners()}")
    for note in layout.notes:
        print(f"[grid] note: {note}")

    # Resolve imaging modality.
    if args.image_modality == "auto":
        resolved_mode, modality_diag = detect_image_modality(args.image)
        source = "auto"
    elif args.image_modality == "fluorescence":
        resolved_mode, modality_diag = "fluorescence", {}
        source = "manual"
    else:
        resolved_mode, modality_diag = "brightfield", {}
        source = "manual"

    # Backward compatibility: --fluorescence forces fluorescence mode.
    if args.fluorescence and resolved_mode != "fluorescence":
        resolved_mode = "fluorescence"
        source = "manual(--fluorescence override)"

    is_fluorescence = (resolved_mode == "fluorescence")
    print(f"[mode] image modality: {resolved_mode} ({source})")
    if modality_diag:
        print(f"[mode] mean_intensity={modality_diag['mean_intensity_u8']:.1f} "
              f"dark_fraction={100*modality_diag['dark_fraction_lt30']:.1f}%")
    with open(out_dir / "image_modality.json", "w") as f:
        json.dump({
            "selected_mode": resolved_mode,
            "selection_source": source,
            "auto_diagnostics": modality_diag,
        }, f, indent=2)

    # ── Steps 1–4 on the image as supplied ───────────────────────────────────
    # Only the diagnostics (numbers) are written here.  Every image-shaped
    # output waits until the orientation is decided, so that all of them are
    # written in the same frame.

    print("\n=== Step 1: Preprocessing ===")
    # bg norm default: ON for fluorescence, OFF for brightfield H&E
    bg_norm_default = is_fluorescence
    apply_bg_norm   = bg_norm_default and not args.no_bg_norm

    pre = preprocess_image(
        args.image,
        apply_clahe=not args.no_clahe,
        denoise_sigma=args.denoise_sigma,
        apply_bg_norm=apply_bg_norm,
        rolling_ball_radius=args.rolling_ball_radius,
    )
    with open(out_dir / "preprocess_diagnostics.json", "w") as f:
        json.dump(pre.diagnostics, f, indent=2)

    print("\n=== Step 2: Detector maps ===")
    maps = compute_detector_maps(pre, tissue_is_bright=is_fluorescence)
    with open(out_dir / "detector_diagnostics.json", "w") as f:
        json.dump(maps.diagnostics, f, indent=2)

    print("\n=== Step 3: Seed classes ===")
    seeds = compute_seed_classes(pre, maps, fill_interior=not args.no_fill_interior)
    with open(out_dir / "seed_diagnostics.json", "w") as f:
        json.dump(seeds.diagnostics, f, indent=2)

    print("\n=== Step 4: GrabCut refinement ===")
    refined = RefinedMask(mask=grabcut_refine(pre, seeds))

    # ── Step 5: is the image the right way round? ────────────────────────────
    print("\n=== Step 5: Image orientation ===")
    grid_args = dict(loose_threshold=args.loose_threshold,
                     strict_threshold=args.strict_threshold,
                     n_rows=n_rows, n_cols=n_cols)
    cells = assign_cells(refined, **grid_args)      # grid of the image as supplied
    tissue_supplied = _tissue_grid(cells, args.final_mode)

    counts: dict[str, int] = {}
    dead: set[str] = set()
    counts_source = "none"
    if args.outs_dir:
        barcode_counts, counts_source = load_barcode_counts(args.outs_dir)
        counts = {bc: unique for bc, (unique, _reads) in barcode_counts.items()}
        if barcode_counts:
            try:
                dead = dead_channel_barcodes(layout, barcode_counts)
            except Exception as exc:        # the check still runs, with every spot
                print(f"[orient] dead channels could not be worked out ({exc}); "
                      f"no spot is left out")
        print(f"[orient] fragments per spot from {counts_source}: "
              f"{len(counts):,} barcodes, {len(dead):,} spots in dead channels left out")
    else:
        print("[orient] no --outs-dir: there is no fragment map to compare the image with")

    try:
        decision = choose_orientation(layout, tissue_supplied, counts,
                                      args.orientation, dead)
    except ValueError as exc:
        sys.exit(f"[orient] error: {exc}")
    key    = decision["orientation_key"]
    turned = decision["reoriented"]
    if decision["scores"]:
        ranked = ", ".join(f"{op} {r:.3f}" for op, r in
                           sorted(decision["scores"].items(), key=lambda kv: -kv[1]))
        print(f"[orient] r (tissue from the image vs fragments) by image orientation: {ranked}")
    print(f"[orient] {decision['message']}")
    if turned:
        print("[orient] every output of this step is written for the image "
              f"{decision['operation_text']}; --orientation fixed keeps it as supplied")

    def as_used(a):
        """An array of the image as supplied, in the frame the run uses."""
        return np.ascontiguousarray(orient_array(a, key))

    # ── From here on everything is in the frame the run uses ─────────────────
    cv2.imwrite(str(out_dir / "preprocessed.png"),
                as_used((pre.image * 255).astype(np.uint8)))
    for _name, _arr, _vmax in [
        ("intensity",      maps.intensity,      1.0),
        ("texture",        maps.texture,        1.0),
        ("edge_proximity", maps.edge_proximity, 1.0),
        ("combined",       maps.combined,       3.0),
    ]:
        _scaled = (_arr.clip(0, _vmax) / _vmax * 255).astype(np.uint8)
        cv2.imwrite(str(out_dir / f"{_name}.png"), as_used(_scaled))
    cv2.imwrite(str(out_dir / "seed_classes.png"),
                as_used((seeds.seed_map * 127).astype(np.uint8)))   # 0→0, 1→127, 2→254
    if turned:
        refined = RefinedMask(mask=as_used(refined.mask))
    cv2.imwrite(str(out_dir / "refined_mask.png"),
                (refined.mask.astype(np.uint8) * 255))

    # Step 6: Assign cells
    print("\n=== Step 6: Assign cells ===")
    if turned:
        cells = assign_cells(refined, **grid_args)
    else:
        print("[step6] image used as supplied: the grid of step 5 is kept")
    tissue_used = _tissue_grid(cells, args.final_mode)

    # Save cell arrays for the downstream join step (spatacflow.spatial.filter_fragments)
    np.save(str(out_dir / "overlap_fraction.npy"),  cells.overlap_fraction)
    np.save(str(out_dir / "in_tissue_loose.npy"),   cells.in_tissue_loose)
    np.save(str(out_dir / "in_tissue_strict.npy"),  cells.in_tissue_strict)
    with open(out_dir / "cell_diagnostics.json", "w") as f:
        json.dump(cells.diagnostics, f, indent=2)
    print(f"[step6] Cell arrays saved to {out_dir}/")

    # Step 6 visualizations — upscale the spot grid ×20 for visibility
    _scale = 20
    _grid_sz = (n_cols * _scale, n_rows * _scale)        # cv2 size is (width, height)
    _overlap_u8 = (cells.overlap_fraction * 255).astype(np.uint8)
    _overlap_big = cv2.resize(_overlap_u8, _grid_sz, interpolation=cv2.INTER_NEAREST)
    cv2.imwrite(str(out_dir / "tissue_grid_overlap.png"),
                cv2.applyColorMap(_overlap_big, cv2.COLORMAP_HOT))
    for _name, _mask in [("tissue_grid_loose",  cells.in_tissue_loose),
                          ("tissue_grid_strict", cells.in_tissue_strict)]:
        _vis = cv2.resize(_mask.astype(np.uint8) * 255, _grid_sz,
                          interpolation=cv2.INTER_NEAREST)
        cv2.imwrite(str(out_dir / f"{_name}.png"), _vis)
    print(f"[step6] Grid visualizations saved to {out_dir}/")

    # The image itself, read once and brought into the same frame.
    orig_bgr = read_image_bgr(args.image)
    if orig_bgr is not None:
        orig_bgr = as_used(orig_bgr)
    image_h, image_w = pre.original_shape
    supplied_shape = [int(image_h), int(image_w)]
    if swaps_axes(key):
        image_h, image_w = image_w, image_h

    # QC overlay — image + refined mask + tissue grid
    print("\n=== QC: Tissue overlay ===")
    if orig_bgr is not None:
        qc = orig_bgr.copy()
        H_orig, W_orig = qc.shape[:2]

        # Layer 1: refined mask as semi-transparent light-blue fill
        mask_up = cv2.resize(
            refined.mask.astype(np.uint8) * 255,
            (W_orig, H_orig), interpolation=cv2.INTER_NEAREST,
        )
        overlay = qc.copy()
        overlay[mask_up > 0] = (
            overlay[mask_up > 0] * 0.80 + np.array([255, 200, 0]) * 0.20
        ).astype(np.uint8)
        qc = overlay

        # Layer 2: spot rectangles in image coords, from the same spot geometry
        # step 6 used on the processed image.
        for row in range(n_rows):
            y1, y2 = (int(round(v)) for v in spot_interval(row, n_rows, H_orig))
            for col in range(n_cols):
                x1, x2 = (int(round(v)) for v in spot_interval(col, n_cols, W_orig))
                if cells.in_tissue_strict[row, col]:
                    cv2.rectangle(qc, (x1, y1), (x2, y2), (0, 0, 255), 3)      # red
                elif cells.in_tissue_loose[row, col]:
                    cv2.rectangle(qc, (x1, y1), (x2, y2), (0, 220, 255), 3)    # yellow

        cv2.imwrite(str(out_dir / "qc_overlay.png"), qc)
        print(f"[qc] Saved: {out_dir}/qc_overlay.png  "
              f"(red=strict, yellow=loose-only, blue-fill=refined-mask)")
    else:
        print(f"[qc] Warning: could not load original image {args.image}, skipping QC overlay.")

    # Step 7: Export tissue_positions.csv (SpaceRanger format) + tissue_barcodes.txt
    print("\n=== Step 7: Export tissue positions ===")
    # Full-resolution spot centers (of the frame the run uses), even when
    # processing was done on a downsampled image.
    export_under_tissue(
        tissue_dir = out_dir,
        whitelist  = whitelist,
        out_dir    = out_dir,
        final_mode = args.final_mode,
        image_h    = image_h,
        image_w    = image_w,
    )

    # ── SpaceRanger-compatible spatial image outputs ──────────────────────────
    # tissue_hires_image.png  : max 2000px on longest side  (SpaceRanger standard)
    # tissue_lowres_image.png : max 600px on longest side
    # scalefactors_json.json  : scale factors + spot diameter in full-res pixels
    print("\n=== Spatial image outputs ===")
    if orig_bgr is not None:
        H_orig, W_orig = orig_bgr.shape[:2]
        long_side = max(H_orig, W_orig)

        def _resize_to(img, max_dim: int):
            scale = max_dim / long_side
            new_w = max(1, round(W_orig * scale))
            new_h = max(1, round(H_orig * scale))
            return cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA), scale

        hires_img, hires_scalef = _resize_to(orig_bgr, 2000)
        lowres_img, lowres_scalef = _resize_to(orig_bgr, 600)

        cv2.imwrite(str(out_dir / "tissue_hires_image.png"),  hires_img)
        cv2.imwrite(str(out_dir / "tissue_lowres_image.png"), lowres_img)
        print(f"[step7] tissue_hires_image.png  : {hires_img.shape[1]}×{hires_img.shape[0]}px "
              f"(scalef={hires_scalef:.4f})")
        print(f"[step7] tissue_lowres_image.png : {lowres_img.shape[1]}×{lowres_img.shape[0]}px "
              f"(scalef={lowres_scalef:.4f})")

        scalefactors = {
            "tissue_hires_scalef":  round(hires_scalef,  8),
            "tissue_lowres_scalef": round(lowres_scalef, 8),
            # Width of one spot (not the spot-to-spot pitch, which is twice this).
            "spot_diameter_fullres": round(
                (spot_size(n_rows, H_orig) + spot_size(n_cols, W_orig)) / 2, 4),
        }
    else:
        # No readable image — write placeholder scalefactors with zeros
        print(f"[warn] Could not load image {args.image} for hires/lowres export.")
        scalefactors = {
            "tissue_hires_scalef":  0.0,
            "tissue_lowres_scalef": 0.0,
            "spot_diameter_fullres": 0.0,
        }

    with open(out_dir / "scalefactors_json.json", "w") as f:
        json.dump(scalefactors, f, indent=2)
    print(f"[step7] scalefactors_json.json : {scalefactors}")

    # The full-resolution image in the frame the run uses: what the pixel
    # coordinates of tissue_positions.csv refer to once the image was turned.
    oriented_path = out_dir / ORIENTED_IMAGE_FILE
    oriented_written = False
    if turned:
        raw = cv2.imread(str(args.image), cv2.IMREAD_UNCHANGED)    # bit depth kept
        if raw is not None:
            try:
                oriented_written = bool(cv2.imwrite(str(oriented_path), as_used(raw)))
            except cv2.error:
                oriented_written = False
        if not oriented_written and orig_bgr is not None:          # 8-bit fallback
            oriented_written = bool(cv2.imwrite(str(oriented_path), orig_bgr))
        if oriented_written:
            print(f"[orient] {ORIENTED_IMAGE_FILE}: the image {decision['operation_text']} "
                  f"({image_w}×{image_h}px); pxl_row_in_fullres / pxl_col_in_fullres "
                  f"refer to it, not to {Path(args.image).name}")
        else:
            print(f"[orient] warning: could not write {ORIENTED_IMAGE_FILE}")
    else:
        oriented_path.unlink(missing_ok=True)        # left by an earlier run

    # What was decided, and the picture of it.
    decision.update(
        final_mode           = args.final_mode,
        counts_source        = counts_source,
        image_shape_supplied = supplied_shape,
        image_shape_used     = [int(image_h), int(image_w)],
        oriented_image       = ORIENTED_IMAGE_FILE if oriented_written else None,
    )
    write_decision(out_dir, decision)
    maps_path = out_dir / MAPS_FILE
    plotted = False
    try:
        plotted = plot_orientation_maps(maps_path, layout, counts, tissue_supplied,
                                        tissue_used, decision, dead)
    except Exception as exc:                          # a figure never stops the step
        print(f"[orient] warning: {MAPS_FILE} could not be drawn ({exc})")
    if plotted:
        print(f"[orient] {maps_path}")
    else:
        maps_path.unlink(missing_ok=True)

    print("\n[step5] Image track complete.")


if __name__ == "__main__":
    main()
