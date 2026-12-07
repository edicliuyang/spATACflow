"""Step 1 — Preprocess tissue slide image.

Grayscale → CLAHE → denoise → background normalize → float32 [0, 1]
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

CLAHE_CLIP_LIMIT     = 2.0
CLAHE_TILE_GRID      = (8, 8)
DENOISE_SIGMA        = 1.0
ROLLING_BALL_RADIUS_FRAC = 0.1

# Maximum longest side (px) before the image is downsampled at load time.
# All downstream steps (entropy, GrabCut, spot assignment) run on this
# reduced image.  3000 px gives ~30 px per spot unit (99-unit grid) which
# is more than sufficient for 50×50 tissue detection.
MAX_LONGEST_SIDE = 3000


# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------

@dataclass
class PreprocessResult:
    """Everything produced by Step 1."""

    image: np.ndarray
    """float32 image in [0, 1], shape (H, W). After all preprocessing."""

    raw_gray: np.ndarray
    """float32 image in [0, 1], shape (H, W). Grayscale BEFORE CLAHE.
    Used for artifact detection — CLAHE distorts dark uniform blobs and
    makes them appear textured, breaking intensity+texture artifact filters."""

    original_shape: tuple[int, int]
    """(H, W) of the raw image before any resize."""

    clahe_applied: bool
    denoise_sigma: float
    bg_norm_applied: bool

    diagnostics: dict = field(default_factory=dict)
    """Optional per-channel statistics stored for QC."""


# ---------------------------------------------------------------------------
# Main function
# ---------------------------------------------------------------------------

def preprocess_image(
    image_path: str | Path,
    *,
    apply_clahe: bool = True,
    denoise_sigma: float = DENOISE_SIGMA,
    apply_bg_norm: bool = True,
    rolling_ball_radius: Optional[int] = None,
    max_longest_side: int = MAX_LONGEST_SIDE,
) -> PreprocessResult:
    """Load a tissue slide image and return a normalized grayscale float32 array.

    Sub-steps (in order)
    --------------------
    1a  Load  — read the file with OpenCV; handle multi-channel (BGR / BGRA /
                single-channel) and 16-bit inputs transparently.
    1b  Gray  — convert to single-channel grayscale.
    1c  CLAHE — apply Contrast Limited Adaptive Histogram Equalization.
    1d  Denoise — light Gaussian smoothing to reduce scanner noise.
    1e  Background normalization — MORPH_OPEN rolling-ball filter (fluorescence only).
                For brightfield H&E, leave apply_bg_norm=False (default).
                For fluorescence, set apply_bg_norm=True.
    1f  Scale  — map to [0, 1] float32.
    """
    image_path = Path(image_path)
    if not image_path.exists():
        raise FileNotFoundError(f"Tissue image not found: {image_path}")

    # 1a LOAD
    raw = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
    if raw is None:
        raise RuntimeError(
            f"cv2.imread could not read '{image_path}'.  "
            "Verify the file is a valid image (TIFF/PNG/JPG)."
        )
    original_shape = raw.shape[:2]
    print(f"[step1/preprocess] Loaded {image_path.name}: "
          f"shape={raw.shape}, dtype={raw.dtype}")

    # 1b-pre DOWNSAMPLE (if image exceeds max_longest_side)
    if max_longest_side > 0:
        h0, w0 = raw.shape[:2]
        ls = max(h0, w0)
        if ls > max_longest_side:
            scale  = max_longest_side / ls
            new_h  = int(round(h0 * scale))
            new_w  = int(round(w0 * scale))
            raw    = cv2.resize(raw, (new_w, new_h), interpolation=cv2.INTER_AREA)
            print(f"[step1/preprocess] Downsampled {h0}×{w0} → {new_h}×{new_w} "
                  f"(max_longest_side={max_longest_side}, scale={scale:.3f}).")

    # 1b GRAYSCALE
    if raw.ndim == 3:
        n_channels = raw.shape[2]
        if n_channels == 4:
            raw = cv2.cvtColor(raw, cv2.COLOR_BGRA2BGR)
        gray_raw = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY)
        print(f"[step1/preprocess] Converted {n_channels}-channel image to grayscale.")
    else:
        gray_raw = raw.copy()
        print("[step1/preprocess] Image is already single-channel.")

    if gray_raw.dtype != np.uint8:
        max_val = np.iinfo(gray_raw.dtype).max if np.issubdtype(gray_raw.dtype, np.integer) else 1.0
        gray8 = (gray_raw.astype(np.float32) / max_val * 255).astype(np.uint8)
        print(f"[step1/preprocess] Rescaled {gray_raw.dtype} → uint8.")
    else:
        gray8 = gray_raw.copy()

    diag: dict = {
        "original_shape": original_shape,
        "original_dtype": str(raw.dtype),
        "pre_clahe_mean": float(gray8.mean()),
        "pre_clahe_std":  float(gray8.std()),
    }

    # Save pre-CLAHE gray normalised to [0, 1] for downstream artifact detection.
    # CLAHE distorts uniform dark regions (artifacts) making them appear textured,
    # so artifact detection must operate on this pre-CLAHE image.
    _pre_clahe_min = float(gray8.min())
    _pre_clahe_max = float(gray8.max())
    if _pre_clahe_max > _pre_clahe_min:
        raw_gray = (gray8.astype(np.float32) - _pre_clahe_min) / (_pre_clahe_max - _pre_clahe_min)
    else:
        raw_gray = np.zeros_like(gray8, dtype=np.float32)

    # 1c CLAHE
    clahe_applied = False
    if apply_clahe:
        clahe = cv2.createCLAHE(
            clipLimit=CLAHE_CLIP_LIMIT,
            tileGridSize=CLAHE_TILE_GRID,
        )
        gray8 = clahe.apply(gray8)
        clahe_applied = True
        diag["post_clahe_mean"] = float(gray8.mean())
        diag["post_clahe_std"]  = float(gray8.std())
        print(f"[step1/preprocess] CLAHE applied "
              f"(clipLimit={CLAHE_CLIP_LIMIT}, tileGrid={CLAHE_TILE_GRID}).")

    # 1d DENOISING
    if denoise_sigma > 0:
        gray8 = cv2.GaussianBlur(gray8, (0, 0), sigmaX=denoise_sigma)
        print(f"[step1/preprocess] Gaussian denoise: σ={denoise_sigma}.")
    else:
        print("[step1/preprocess] Denoising skipped (sigma=0).")

    # 1e BACKGROUND NORMALISATION
    bg_norm_applied = False
    if apply_bg_norm:
        h, w = gray8.shape
        if rolling_ball_radius is None:
            rolling_ball_radius = max(10, int(min(h, w) * ROLLING_BALL_RADIUS_FRAC))
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (2 * rolling_ball_radius + 1, 2 * rolling_ball_radius + 1),
        )
        # MORPH_OPEN (erode → dilate) removes bright features and estimates
        # the slowly-varying background.
        # Fluorescence: tissue is bright, background is dark → gray8 - background
        #   gives tissue-positive signal ✓
        # Brightfield: background is bright, so MORPH_OPEN estimates the bright
        #   background → gray8 - background clips to 0 (tissue is darker).
        #   For brightfield, bg norm should be disabled (--no-bg-norm / default).
        #   Use this path only for fluorescence or when explicitly requested.
        background = cv2.morphologyEx(gray8, cv2.MORPH_OPEN, kernel)
        gray8 = cv2.subtract(gray8, background)
        bg_norm_applied = True
        diag["rolling_ball_radius_px"] = rolling_ball_radius
        diag["post_bgnorm_mean"] = float(gray8.mean())
        diag["post_bgnorm_std"]  = float(gray8.std())
        print(f"[step1/preprocess] Background normalised "
              f"(rolling-ball radius={rolling_ball_radius} px).")

    # 1f SCALE TO [0, 1]
    img_min = float(gray8.min())
    img_max = float(gray8.max())
    if img_max > img_min:
        image_f32 = (gray8.astype(np.float32) - img_min) / (img_max - img_min)
    else:
        image_f32 = np.zeros_like(gray8, dtype=np.float32)
        print("[step1/preprocess] WARNING: image is entirely uniform after preprocessing.")

    diag["final_min"]  = float(image_f32.min())
    diag["final_max"]  = float(image_f32.max())
    diag["final_mean"] = float(image_f32.mean())
    diag["final_std"]  = float(image_f32.std())

    print(f"[step1/preprocess] Done. Final image: "
          f"shape={image_f32.shape}, "
          f"mean={diag['final_mean']:.3f}, "
          f"std={diag['final_std']:.3f}")

    return PreprocessResult(
        image=image_f32,
        raw_gray=raw_gray,
        original_shape=original_shape,
        clahe_applied=clahe_applied,
        denoise_sigma=denoise_sigma,
        bg_norm_applied=bg_norm_applied,
        diagnostics=diag,
    )
