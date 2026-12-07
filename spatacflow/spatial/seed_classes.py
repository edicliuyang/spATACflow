"""Step 3 — Convert combined detector score to seed classes.

Maps the 0–3 combined score to three seed classes:
  0 = definite background
  1 = probable foreground   (score == 1)
  2 = definite foreground   (score >= 2)

Background pixels inside a densely seeded region become probable foreground
(see INTERIOR_MIN_DENSITY below).

Then forces pixels to background:
  - image border margin
  - detected black artifacts (dark + non-textured contiguous regions)
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import scipy.ndimage

from spatacflow.spatial.image_preprocess import PreprocessResult
from spatacflow.spatial.detector_maps import DetectorMaps

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Fixed border margin in pixels forced to background around each edge.
# A small fixed value (not a fraction) avoids scaling with image size —
# after Step 1 downsampling to ~3000px, each spot unit is ~30px, so even
# 5px leaves >80% of edge spot units available for tissue detection.
BORDER_MARGIN_PX = 5

# Pre-CLAHE intensity below this → candidate artifact pixel.
# Black ink / bubble artifacts sit near 0 in the raw grayscale.
# Tissue is typically > 0.3 in raw_gray so 0.08 cleanly separates them.
ARTIFACT_INTENSITY_THRESH = 0.08

# Minimum connected-component area (as fraction of image) to qualify as an
# artifact.  Filters out isolated dark noise pixels while capturing ink blobs.
# Note: texture threshold is intentionally omitted — CLAHE creates artificial
# entropy in uniform dark regions, making texture unreliable for artifact detection.
ARTIFACT_MIN_AREA_FRAC = 0.0005

# Interior of densely seeded regions.  On a stained section with resolved nuclei
# the global intensity threshold separates the nuclei from everything else, and
# the paler tissue between them scores as background: a hard constraint that
# GrabCut cannot undo, so the mask ends up as nuclei and the tissue edge only.
# A background pixel surrounded by foreground seeds lies inside tissue: where at
# least INTERIOR_MIN_DENSITY of a window (INTERIOR_WINDOW_FRAC of the short image
# side, about one spot) is foreground, it becomes probable foreground, which
# GrabCut may still reject by colour (a lumen, a tear).  Sparse seeds, as on the
# empty slide, stay far below the density and are not touched.
INTERIOR_WINDOW_FRAC = 1.0 / 40.0
INTERIOR_MIN_WINDOW_PX = 15
INTERIOR_MIN_DENSITY = 0.35


# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------

@dataclass
class SeedClasses:
    seed_map: np.ndarray
    """uint8 array, values 0 / 1 / 2."""

    artifact_mask: np.ndarray
    """bool array, True where black artifacts were detected."""

    diagnostics: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _detect_black_artifacts(
    preprocessed: PreprocessResult,
    detector_maps: DetectorMaps,
    intensity_thresh: float,
    texture_thresh: float,   # kept for API compatibility, not used
    min_area_frac: float,
) -> np.ndarray:
    """Return a bool mask of large dark artifact regions (ink, bubbles).

    Uses `preprocessed.raw_gray` (pre-CLAHE) for intensity gating.
    Texture filtering is skipped: CLAHE creates artificial entropy in uniform
    dark blobs, making texture unreliable. Component size alone distinguishes
    compact artifact blobs from isolated dark noise pixels.
    """
    H, W = preprocessed.image.shape
    min_area_px = max(1, int(H * W * min_area_frac))

    # Dark pixels in the pre-CLAHE image only
    candidates = preprocessed.raw_gray < intensity_thresh

    # Keep only large connected components.
    # Use ndimage.sum for batch size computation — avoids an O(n_labels×pixels)
    # loop which is prohibitively slow on large (e.g. 8 K×8 K) images.
    labeled, n_labels = scipy.ndimage.label(candidates)
    if n_labels == 0:
        return np.zeros((H, W), dtype=bool)
    label_ids = np.arange(1, n_labels + 1)
    sizes     = scipy.ndimage.sum(candidates, labeled, label_ids)
    large     = label_ids[np.array(sizes) >= min_area_px]
    artifact  = np.isin(labeled, large)
    return artifact


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def compute_seed_classes(
    preprocessed: PreprocessResult,
    detector_maps: DetectorMaps,
    *,
    border_margin_px:          int   = BORDER_MARGIN_PX,
    artifact_intensity_thresh: float = ARTIFACT_INTENSITY_THRESH,
    artifact_min_area_frac:    float = ARTIFACT_MIN_AREA_FRAC,
    fill_interior:             bool  = True,
) -> SeedClasses:
    """Convert combined detector score to seed classes and apply overrides."""
    combined = detector_maps.combined   # float32 [0, 3]
    H, W = combined.shape

    # --- Score → seed class -------------------------------------------------
    seed = np.zeros((H, W), dtype=np.uint8)
    seed[combined >= 1.0] = 1   # probable foreground
    seed[combined >= 2.0] = 2   # definite foreground

    # --- Interior of densely seeded regions → probable foreground ------------
    n_interior = 0
    if fill_interior:
        window = max(INTERIOR_MIN_WINDOW_PX, int(round(min(H, W) * INTERIOR_WINDOW_FRAC)))
        density = scipy.ndimage.uniform_filter((seed >= 1).astype(np.float32), size=window,
                                               mode="constant", cval=0.0)
        interior = (seed == 0) & (density >= INTERIOR_MIN_DENSITY)
        n_interior = int(interior.sum())
        seed[interior] = 1
        print(f"[step3/seed] Interior of densely seeded regions: {n_interior} px "
              f"({100 * n_interior / (H * W):.2f}% of image) set to probable foreground "
              f"(window {window}px, density >= {INTERIOR_MIN_DENSITY}).")

    # --- Force image border to background -----------------------------------
    m = max(1, border_margin_px)
    seed[:m,  :]  = 0
    seed[-m:, :]  = 0
    seed[:,  :m]  = 0
    seed[:, -m:]  = 0
    print(f"[step3/seed] Border margin forced to background: {m}px.")

    # --- Force black artifacts to background --------------------------------
    artifact_mask = _detect_black_artifacts(
        preprocessed, detector_maps,
        intensity_thresh=artifact_intensity_thresh,
        texture_thresh=0.0,   # unused — see _detect_black_artifacts
        min_area_frac=artifact_min_area_frac,
    )
    seed[artifact_mask] = 0
    print(f"[step3/seed] Artifact pixels forced to background: "
          f"{artifact_mask.sum()} px "
          f"({100 * artifact_mask.mean():.2f}% of image).")

    # --- Diagnostics --------------------------------------------------------
    diag = {
        "n_definite_fg":    int((seed == 2).sum()),
        "n_probable_fg":    int((seed == 1).sum()),
        "n_background":     int((seed == 0).sum()),
        "n_interior_filled": n_interior,
        "n_artifact_px":    int(artifact_mask.sum()),
        "artifact_frac":    float(artifact_mask.mean()),
        "border_margin_px": m,
    }
    print(f"[step3/seed] Classes — "
          f"definite_fg={diag['n_definite_fg']}, "
          f"probable_fg={diag['n_probable_fg']}, "
          f"background={diag['n_background']}.")

    return SeedClasses(
        seed_map=seed,
        artifact_mask=artifact_mask,
        diagnostics=diag,
    )
