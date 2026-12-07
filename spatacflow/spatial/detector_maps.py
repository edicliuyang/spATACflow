"""Step 2 — Compute detector maps from the preprocessed image.

Three complementary tissue-probability maps:
  A  Intensity     — Otsu + adaptive threshold
  B  Texture       — local Shannon entropy
  C  Edge proximity — Canny edges + Gaussian decay
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import scipy.ndimage
from skimage.filters.rank import entropy as rank_entropy
from skimage.morphology import disk

from spatacflow.spatial.image_preprocess import PreprocessResult

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

ENTROPY_DISK_RADIUS  = 5
CANNY_CLOSE_KSIZE    = 5
EDGE_DECAY_SIGMA     = 8.0


# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------

@dataclass
class DetectorMaps:
    """Three complementary tissue-probability maps, each float32 in [0, 1]."""

    intensity:      np.ndarray
    """Detector A — intensity-based map (1 = darker, likely tissue in H&E)."""

    texture:        np.ndarray
    """Detector B — local-entropy texture map (1 = high information content)."""

    edge_proximity: np.ndarray
    """Detector C — edge-proximity map (1 = close to a tissue contour edge)."""

    combined: np.ndarray
    """Sum A + B + C, range [0, 3]."""

    diagnostics: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Internal detectors
# ---------------------------------------------------------------------------

def _detector_intensity(
    img_uint8: np.ndarray,
    *,
    tissue_is_bright: bool = False,
) -> np.ndarray:
    """Detector A — Otsu + adaptive intensity threshold, combined with OR.

    Parameters
    ----------
    tissue_is_bright
        True for fluorescence-like images (bright tissue, dark background),
        False for brightfield-like images (dark tissue, bright background).
    """
    threshold_type = cv2.THRESH_BINARY if tissue_is_bright else cv2.THRESH_BINARY_INV

    # A1: global Otsu
    _, binary_otsu = cv2.threshold(
        img_uint8, 0, 255, threshold_type + cv2.THRESH_OTSU
    )

    # A2: adaptive mean threshold
    h, w = img_uint8.shape
    block_candidate = max(11, int(min(h, w) / 25))
    block_size = block_candidate if block_candidate % 2 == 1 else block_candidate + 1
    block_size = min(block_size, 101)
    binary_adaptive = cv2.adaptiveThreshold(
        img_uint8,
        255,
        cv2.ADAPTIVE_THRESH_MEAN_C,
        threshold_type,
        block_size,
        5,
    )

    combined = cv2.bitwise_or(binary_otsu, binary_adaptive)
    return (combined / 255.0).astype(np.float32)


def _detector_texture(
    img_uint8: np.ndarray,
    entropy_radius: int = ENTROPY_DISK_RADIUS,
) -> np.ndarray:
    """Detector B — local Shannon entropy (high = textured, likely tissue)."""
    selem = disk(entropy_radius)
    ent = rank_entropy(img_uint8, selem).astype(np.float32)

    e_min, e_max = float(ent.min()), float(ent.max())
    if e_max > e_min:
        ent = (ent - e_min) / (e_max - e_min)
    else:
        ent[:] = 0.0

    return ent


def _detector_edge_proximity(
    img_uint8: np.ndarray,
    close_ksize: int   = CANNY_CLOSE_KSIZE,
    decay_sigma: float = EDGE_DECAY_SIGMA,
) -> np.ndarray:
    """Detector C — Canny edges converted to a soft Gaussian proximity field.

    Algorithm
    ---------
    C1  Auto-threshold Canny (thresholds derived from the image median).
    C2  Morphological closing to bridge short edge gaps.
    C3  Euclidean distance transform from edges.
    C4  Gaussian decay: proximity = exp(−dist² / (2σ²)).
    """
    # C1 — auto-threshold Canny
    median_val  = float(np.median(img_uint8))
    low_thresh  = max(0.0,   (1.0 - 0.33) * median_val)
    high_thresh = min(255.0, (1.0 + 0.33) * median_val)
    edges = cv2.Canny(img_uint8, low_thresh, high_thresh)

    # C2 — morphological closing
    if close_ksize > 1:
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (close_ksize, close_ksize)
        )
        edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)

    # C3 — distance transform
    non_edge_mask = edges == 0
    dist = scipy.ndimage.distance_transform_edt(non_edge_mask).astype(np.float32)

    # C4 — Gaussian decay
    proximity = np.exp(-(dist ** 2) / (2.0 * decay_sigma ** 2))
    return proximity.astype(np.float32)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def compute_detector_maps(
    preprocessed: PreprocessResult,
    *,
    tissue_is_bright: bool = False,
    entropy_radius:    int   = ENTROPY_DISK_RADIUS,
    canny_close_ksize: int   = CANNY_CLOSE_KSIZE,
    edge_decay_sigma:  float = EDGE_DECAY_SIGMA,
) -> DetectorMaps:
    """Compute all three detector maps from the preprocessed image."""
    img_f32   = preprocessed.image
    img_uint8 = (img_f32 * 255).clip(0, 255).astype(np.uint8)

    polarity = "bright_tissue" if tissue_is_bright else "dark_tissue"
    print(f"[step2/detectors] Intensity polarity: {polarity}")
    print("[step2/detectors] Computing Detector A (intensity) ...")
    det_a = _detector_intensity(img_uint8, tissue_is_bright=tissue_is_bright)
    print(f"  A: mean={det_a.mean():.3f}  tissue coverage ≈ {100*det_a.mean():.1f}%")

    print("[step2/detectors] Computing Detector B (local entropy) ...")
    det_b = _detector_texture(img_uint8, entropy_radius=entropy_radius)
    print(f"  B: mean={det_b.mean():.3f}  std={det_b.std():.3f}")

    print("[step2/detectors] Computing Detector C (edge proximity) ...")
    det_c = _detector_edge_proximity(
        img_uint8,
        close_ksize=canny_close_ksize,
        decay_sigma=edge_decay_sigma,
    )
    print(f"  C: mean={det_c.mean():.3f}  std={det_c.std():.3f}")

    combined = det_a + det_b + det_c
    print(f"[step2/detectors] Combined map: min={combined.min():.3f}  "
          f"max={combined.max():.3f}  mean={combined.mean():.3f}")

    diag = {
        "entropy_radius":    entropy_radius,
        "canny_close_ksize": canny_close_ksize,
        "edge_decay_sigma":  edge_decay_sigma,
        "tissue_is_bright":  tissue_is_bright,
        "det_A_mean":        float(det_a.mean()),
        "det_B_mean":        float(det_b.mean()),
        "det_B_std":         float(det_b.std()),
        "det_C_mean":        float(det_c.mean()),
        "combined_mean":     float(combined.mean()),
        "combined_max":      float(combined.max()),
    }

    return DetectorMaps(
        intensity=det_a,
        texture=det_b,
        edge_proximity=det_c,
        combined=combined,
        diagnostics=diag,
    )


def save_map(arr: np.ndarray, path: Path, vmin: float = 0.0, vmax: float = 1.0) -> None:
    """Save a float map as a grayscale PNG scaled to [vmin, vmax]."""
    scaled = np.clip((arr - vmin) / max(vmax - vmin, 1e-6), 0.0, 1.0)
    cv2.imwrite(str(path), (scaled * 255).astype(np.uint8))
