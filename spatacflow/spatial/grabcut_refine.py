#!/usr/bin/env python3
"""Step 4b — GrabCut refinement of the tissue mask.

Replaces the morphological step4. Takes seed classes from step3 directly
and uses OpenCV GrabCut to let the image drive the final boundary.

Marker assignment (mirrors SpaceRanger get_mask logic):
  seed_map == 2  →  GC_FGD     (definite foreground — hard constraint)
  seed_map == 1  →  GC_PR_FGD  (probable foreground)
  seed_map == 0  →  GC_BGD     (background — hard constraint)
  artifact_mask  →  GC_BGD     (override — already baked into seed_map==0)

Output
------
  * <out-dir>/refined_mask.png — binary mask (0/255)

Standalone usage
----------------
  cd spatial/
  python -m spatacflow.spatial.grabcut_refine \\
      --image   ../pictures/MYSI0617.jpg \\
      --out-dir ../test_output

  # Fast re-run on a large image (reuse saved preprocessed.png + seed_classes.png):
  python -m spatacflow.spatial.grabcut_refine \\
      --image   ../pictures/MYSI0617.jpg \\
      --out-dir ../test_output \\
      --from-saved
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# Pipeline imports (when run from the spatial/ directory)
# ---------------------------------------------------------------------------

from spatacflow.spatial.image_preprocess import preprocess_image, DENOISE_SIGMA, PreprocessResult
from spatacflow.spatial.detector_maps import compute_detector_maps
from spatacflow.spatial.seed_classes import compute_seed_classes, SeedClasses


# ---------------------------------------------------------------------------
# Result dataclass (used by downstream steps)
# ---------------------------------------------------------------------------

from dataclasses import dataclass, field

@dataclass
class RefinedMask:
    """Binary pixel-level tissue mask produced by GrabCut."""
    mask: np.ndarray
    """bool array, shape (H, W)."""
    diagnostics: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# GrabCut logic
# ---------------------------------------------------------------------------

def grabcut_refine(
    pre: PreprocessResult,
    seeds: SeedClasses,
    *,
    n_iter: int = 6,
) -> np.ndarray:
    """Apply GrabCut using seed classes directly as markers.

    Parameters
    ----------
    pre
        PreprocessResult from step1.
    seeds
        SeedClasses from step3.
    n_iter
        GrabCut EM iterations.

    Returns
    -------
    result : bool ndarray
        True where GrabCut classified pixels as FG or probable-FG.
    """
    H, W = pre.image.shape

    # GrabCut requires a 3-channel uint8 BGR image.
    image_u8 = (pre.image * 255).clip(0, 255).astype(np.uint8)
    image_bgr = cv2.cvtColor(image_u8, cv2.COLOR_GRAY2BGR)

    seed_map      = seeds.seed_map       # uint8: 0 / 1 / 2
    artifact_mask = seeds.artifact_mask  # bool

    # --- Build GrabCut marker map -------------------------------------------
    markers = np.full((H, W), cv2.GC_PR_BGD, dtype=np.uint8)

    markers[seed_map == 1] = cv2.GC_PR_FGD   # probable foreground
    markers[seed_map == 2] = cv2.GC_FGD      # definite foreground — hard
    markers[seed_map == 0] = cv2.GC_BGD      # background — hard
    markers[artifact_mask] = cv2.GC_BGD      # artifacts — hard override

    # Fallback: if no hard-FG pixels exist, promote probable-FG to hard FG.
    if not (markers == cv2.GC_FGD).any():
        print("[step4b/grabcut] No hard-FG pixels; promoting GC_PR_FGD → GC_FGD.")
        markers[markers == cv2.GC_PR_FGD] = cv2.GC_FGD

    n_fgd = int((markers == cv2.GC_FGD).sum())
    n_bgd = int((markers == cv2.GC_BGD).sum())
    n_pr_fgd = int((markers == cv2.GC_PR_FGD).sum())
    print(f"[step4b/grabcut] Markers — hard_fg={n_fgd}, hard_bg={n_bgd}, "
          f"prob_fg={n_pr_fgd}")

    # --- Run GrabCut --------------------------------------------------------
    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)

    print(f"[step4b/grabcut] Running GrabCut ({n_iter} iterations) …")
    cv2.grabCut(
        image_bgr,
        markers,
        None,
        bgd_model,
        fgd_model,
        n_iter,
        cv2.GC_INIT_WITH_MASK,
    )

    result = np.isin(markers, [cv2.GC_FGD, cv2.GC_PR_FGD])
    print(f"[step4b/grabcut] Done. Tissue coverage: {100 * result.mean():.2f}%")
    return result


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _load_from_saved(out_dir: Path) -> tuple[PreprocessResult, SeedClasses]:
    """Load step1/step3 results from PNGs already saved in out_dir.

    preprocessed.png  → pre.image  (uint8 / 255 → float32)
    seed_classes.png  → seed_map   (0/127/254 → 0/1/2)

    artifact_mask is zeroed because artifact pixels are already class-0
    in the saved seed_map.
    """
    pre_path  = out_dir / "preprocessed.png"
    seed_path = out_dir / "seed_classes.png"

    for p in (pre_path, seed_path):
        if not p.exists():
            raise FileNotFoundError(
                f"Cached file not found: {p}\n"
                "Run spatacflow.spatial.tissue_detection first, then use --from-saved."
            )

    pre_u8 = cv2.imread(str(pre_path), cv2.IMREAD_GRAYSCALE)
    if pre_u8 is None:
        raise RuntimeError(f"cv2.imread failed: {pre_path}")
    image_f32 = pre_u8.astype(np.float32) / 255.0
    print(f"[step4b] Loaded preprocessed.png: shape={image_f32.shape}")

    # seed_classes.png saved as (seed_map * 127).astype(uint8)
    # 0 → class 0,  127 → class 1,  254 → class 2
    seed_u8 = cv2.imread(str(seed_path), cv2.IMREAD_GRAYSCALE)
    if seed_u8 is None:
        raise RuntimeError(f"cv2.imread failed: {seed_path}")
    seed_map = np.zeros_like(seed_u8, dtype=np.uint8)
    seed_map[seed_u8 >= 63]  = 1
    seed_map[seed_u8 >= 190] = 2
    print(f"[step4b] Loaded seed_classes.png: "
          f"def_fg={(seed_map==2).sum()}, "
          f"prob_fg={(seed_map==1).sum()}, "
          f"bg={(seed_map==0).sum()}")

    pre = PreprocessResult(
        image=image_f32,
        raw_gray=image_f32,
        original_shape=image_f32.shape,
        clahe_applied=True,
        denoise_sigma=0.0,
        bg_norm_applied=False,
    )
    seeds = SeedClasses(
        seed_map=seed_map,
        artifact_mask=np.zeros(image_f32.shape, dtype=bool),
    )
    return pre, seeds


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def run_grabcut_refinement(
    image_path: str | Path,
    out_dir: str | Path,
    *,
    from_saved: bool = False,
    apply_clahe: bool = True,
    denoise_sigma: float = DENOISE_SIGMA,
    apply_bg_norm: bool = False,
    rolling_ball_radius: Optional[int] = None,
    n_iter: int = 6,
) -> np.ndarray:
    """Preprocess → seed classes → GrabCut → save refined_mask.png.

    Parameters
    ----------
    image_path
        Tissue slide image.  Ignored when ``from_saved=True``.
    out_dir
        Directory to write ``refined_mask.png``.
    from_saved
        Load ``preprocessed.png`` + ``seed_classes.png`` from *out_dir*
        instead of re-running steps 1–3.  Much faster on large images.
    n_iter
        GrabCut EM iterations.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if from_saved:
        print("\n--- Loading cached step1/step3 outputs ---")
        pre, seeds = _load_from_saved(out_dir)
    else:
        print("\n--- Step 1: Preprocess ---")
        pre = preprocess_image(
            image_path,
            apply_clahe=apply_clahe,
            denoise_sigma=denoise_sigma,
            apply_bg_norm=apply_bg_norm,
            rolling_ball_radius=rolling_ball_radius,
        )

        print("\n--- Step 2: Detector maps ---")
        maps = compute_detector_maps(pre)

        print("\n--- Step 3: Seed classes ---")
        seeds = compute_seed_classes(pre, maps)

    print("\n--- Step 4b: GrabCut refinement ---")
    gc_mask = grabcut_refine(pre, seeds, n_iter=n_iter)

    out_path = out_dir / "refined_mask.png"
    cv2.imwrite(str(out_path), gc_mask.astype(np.uint8) * 255)
    print(f"[step4b] Saved: {out_path}")

    return gc_mask


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--image",      required=True,
                    help="Tissue slide image (TIFF/PNG/JPG)")
    ap.add_argument("--out-dir",    default="tissue_output",
                    help="Output directory (default: tissue_output)")
    ap.add_argument("--n-iter",     type=int, default=6,
                    help="GrabCut EM iterations (default: 6)")
    ap.add_argument("--from-saved", action="store_true",
                    help="Load preprocessed.png + seed_classes.png from "
                         "<out-dir> instead of re-running steps 1–3.")

    pre = ap.add_argument_group("Step 1 — preprocessing (match step5 flags)")
    pre.add_argument("--no-clahe",            action="store_true")
    pre.add_argument("--denoise-sigma",       type=float, default=DENOISE_SIGMA)
    pre.add_argument("--fluorescence",        action="store_true",
                     help="Enable background normalisation (fluorescence images)")
    pre.add_argument("--no-bg-norm",          action="store_true")
    pre.add_argument("--rolling-ball-radius", type=int, default=None)
    return ap.parse_args()


def main() -> None:
    args = _parse_args()
    bg_norm = args.fluorescence and not args.no_bg_norm
    run_grabcut_refinement(
        image_path=args.image,
        out_dir=args.out_dir,
        from_saved=args.from_saved,
        apply_clahe=not args.no_clahe,
        denoise_sigma=args.denoise_sigma,
        apply_bg_norm=bg_norm,
        rolling_ball_radius=args.rolling_ball_radius,
        n_iter=args.n_iter,
    )


if __name__ == "__main__":
    main()
