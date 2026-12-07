#!/usr/bin/env python3
"""Nuclei per spot (optional).

Counts nuclei in the registered image and assigns each to the spot that
contains its centroid.  The count is a covariate: fragments per spot follow the
number of nuclei under the spot, so it separates "few cells here" from "this
channel worked badly" in spatial QC and in the artifact model.

Methods (configuration `spatial.nuclei`):

  classical  no extra dependency.  The nuclear signal (haematoxylin from colour
             deconvolution for brightfield images, the chosen or brightest
             channel for fluorescence) is smoothed, thresholded locally, and
             touching nuclei are split with a distance-transform watershed.
  stardist   StarDist 2D pretrained models (2D_versatile_fluo / 2D_versatile_he)
  cellpose   Cellpose "nuclei" model
             Both need their package installed; neither is a hard dependency.

Nuclei are 5-12 um across, so the image has to resolve them: with more than
about 1.5 um per pixel the counts are not reliable and the output says so
(`resolution_adequate: false`) instead of presenting them as counts.

Output: nuclei_counts.tsv (barcode, array_row, array_col, nuclei,
nuclei_area_fraction), nuclei.tsv (one line per nucleus), nuclei_overlay.png and
nuclei_summary.json.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

from spatacflow.spatial.geometry import ArrayGeometry, geometry_for

MAX_PIXEL_UM = 1.5            # coarser images cannot resolve single nuclei
NUCLEUS_DIAMETER_UM = (4.0, 20.0)


def nuclear_signal(image: np.ndarray, modality: str = "auto", channel: int | None = None):
    """Float image in which nuclei are bright, and the modality used."""
    img = image
    if img.ndim == 2:
        gray = img.astype(np.float32)
        if modality == "auto":
            modality = "fluorescence" if np.mean(gray) < 0.35 * float(gray.max() or 1) \
                else "brightfield"
        sig = gray if modality == "fluorescence" else float(gray.max()) - gray
    else:
        rgb = img[:, :, :3][:, :, ::-1].astype(np.float32)          # BGR -> RGB
        scale = 255.0 if img.dtype == np.uint8 else float(rgb.max() or 1.0)
        rgb = rgb / scale
        if modality == "auto":
            modality = "fluorescence" if float(rgb.mean()) < 0.35 else "brightfield"
        if modality == "fluorescence":
            sig = rgb[:, :, channel] if channel is not None else rgb.max(axis=2)
        elif channel is not None:
            sig = 1.0 - rgb[:, :, channel]
        else:
            from skimage.color import rgb2hed
            sig = rgb2hed(np.clip(rgb, 0, 1))[:, :, 0]               # haematoxylin
    sig = sig.astype(np.float32)
    lo, hi = np.percentile(sig, [1, 99.8])
    return np.clip((sig - lo) / max(hi - lo, 1e-6), 0, 1), modality


def segment_classical(signal: np.ndarray, pixel_um: float) -> np.ndarray:
    """Label image of nuclei from a nuclear-signal image."""
    from scipy import ndimage as ndi
    from skimage.feature import peak_local_max
    from skimage.filters import gaussian, threshold_local, threshold_otsu
    from skimage.segmentation import watershed

    d_min, d_max = (v / pixel_um for v in NUCLEUS_DIAMETER_UM)
    typical = max(2.0, 8.0 / pixel_um)                    # px across a typical nucleus
    smooth = gaussian(signal, sigma=max(0.5, typical / 8.0), preserve_range=True)
    block = int(max(15, round(typical * 6))) | 1
    local = threshold_local(smooth, block_size=block, offset=-0.02)
    try:
        glob = threshold_otsu(smooth)
    except ValueError:
        glob = 0.5
    mask = (smooth > local) & (smooth > 0.5 * glob)
    min_area = max(4, int(math.pi * (d_min / 2.0) ** 2 * 0.5))
    labelled, n_objects = ndi.label(mask)            # drop objects smaller than min_area
    if n_objects:
        mask &= (np.bincount(labelled.ravel()) >= min_area)[labelled]
    mask = ndi.binary_fill_holes(mask)
    distance = ndi.distance_transform_edt(mask)
    peaks = peak_local_max(distance, min_distance=max(1, int(round(typical / 2.5))),
                           labels=ndi.label(mask)[0], exclude_border=False)
    markers = np.zeros(mask.shape, dtype=np.int32)
    markers[tuple(peaks.T)] = np.arange(1, len(peaks) + 1)
    labels = watershed(-distance, markers, mask=mask)
    max_area = math.pi * (d_max / 2.0) ** 2 * 1.5
    areas = np.bincount(labels.ravel())
    drop = np.flatnonzero((areas < min_area) | (areas > max_area))
    drop = drop[drop > 0]
    if len(drop):
        labels[np.isin(labels, drop)] = 0
    return labels


def segment_stardist(image: np.ndarray, modality: str) -> np.ndarray:
    try:
        from csbdeep.utils import normalize
        from stardist.models import StarDist2D
    except ImportError as exc:
        raise RuntimeError("spatial.nuclei: stardist needs the 'stardist' package "
                           "(pip install stardist tensorflow)") from exc
    if modality == "brightfield" and image.ndim == 3:
        model = StarDist2D.from_pretrained("2D_versatile_he")
        labels, _ = model.predict_instances(normalize(image[:, :, :3][:, :, ::-1], 1, 99.8))
    else:
        model = StarDist2D.from_pretrained("2D_versatile_fluo")
        gray = image if image.ndim == 2 else image[:, :, :3].max(axis=2)
        labels, _ = model.predict_instances(normalize(gray, 1, 99.8))
    return labels


def segment_cellpose(signal: np.ndarray, pixel_um: float) -> np.ndarray:
    try:
        from cellpose import models
    except ImportError as exc:
        raise RuntimeError("spatial.nuclei: cellpose needs the 'cellpose' package "
                           "(pip install cellpose)") from exc
    try:
        model = models.CellposeModel(model_type="nuclei")
    except TypeError:
        model = models.CellposeModel()
    out = model.eval(signal, diameter=max(4.0, 8.0 / pixel_um), channels=[0, 0])
    return out[0]


def count_per_spot(labels: np.ndarray, geometry: ArrayGeometry, px_to_um: np.ndarray):
    """(counts grid, area-fraction grid, nuclei table) from a label image."""
    from scipy import ndimage as ndi

    ids = np.unique(labels)
    ids = ids[ids > 0]
    counts = np.zeros((geometry.n_rows, geometry.n_cols), dtype=np.int32)
    area = np.zeros((geometry.n_rows, geometry.n_cols), dtype=np.float64)
    nuclei = []
    if len(ids) == 0:
        return counts, area, nuclei
    centroids = np.array(ndi.center_of_mass(labels > 0, labels, ids))     # (y, x)
    areas_px = np.bincount(labels.ravel())[ids]
    um2_per_px = abs(np.linalg.det(px_to_um[:2, :2]))
    xy_um = np.column_stack([centroids[:, 1], centroids[:, 0]]) @ px_to_um[:2, :2].T \
        + px_to_um[:2, 2]
    for (x, y), a_px, (cy, cx) in zip(xy_um, areas_px, centroids):
        spot = geometry.spot_at_um(float(x), float(y))
        a_um2 = float(a_px) * um2_per_px
        row = col = -1
        if spot is not None:
            row, col = spot
            counts[row, col] += 1
            area[row, col] += a_um2
        nuclei.append((float(cx), float(cy), float(x), float(y), a_um2, row, col))
    return counts, area / (geometry.spot_um ** 2), nuclei


def run(image_path, geometry: ArrayGeometry, um_to_px: np.ndarray, out_dir, barcodes_row_major,
        *, method: str = "classical", modality: str = "auto", channel: int | None = None) -> dict:
    """Segment nuclei and write the per-spot table.

    um_to_px: 3 x 3 matrix from array micrometres to pixels of `image_path`.
    """
    import cv2

    from spatacflow.spatial.registration import decompose, read_image

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    image = read_image(image_path)
    pixel_um = decompose(um_to_px)["pixel_size_um"]
    signal, modality = nuclear_signal(image, modality, channel)
    adequate = bool(pixel_um <= MAX_PIXEL_UM)
    if method == "classical":
        labels = segment_classical(signal, pixel_um)
    elif method == "stardist":
        labels = segment_stardist(image, modality)
    elif method == "cellpose":
        labels = segment_cellpose(signal, pixel_um)
    else:
        raise ValueError(f"unknown nuclei method {method!r}")

    counts, area_fraction, nuclei = count_per_spot(labels, geometry, np.linalg.inv(um_to_px))
    with open(out_dir / "nuclei_counts.tsv", "w", newline="\n") as fh:
        fh.write("barcode\tarray_row\tarray_col\tnuclei\tnuclei_area_fraction\n")
        for i, bc in enumerate(barcodes_row_major):
            r, c = divmod(i, geometry.n_cols)
            fh.write(f"{bc}\t{r}\t{c}\t{int(counts[r, c])}\t{area_fraction[r, c]:.4f}\n")
    with open(out_dir / "nuclei.tsv", "w", newline="\n") as fh:
        fh.write("x_px\ty_px\tx_um\ty_um\tarea_um2\tarray_row\tarray_col\n")
        for cx, cy, x, y, a, r, c in nuclei:
            fh.write(f"{cx:.1f}\t{cy:.1f}\t{x:.2f}\t{y:.2f}\t{a:.1f}\t{r}\t{c}\n")

    try:
        from skimage.segmentation import find_boundaries
        vis = image if image.ndim == 3 else cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        vis = vis[:, :, :3].copy()
        if vis.dtype != np.uint8:
            vis = (np.clip(vis / float(vis.max() or 1), 0, 1) * 255).astype(np.uint8)
        vis[find_boundaries(labels, mode="outer")] = (0, 255, 255)
        side = max(vis.shape[:2])
        if side > 3000:
            s = 3000 / side
            vis = cv2.resize(vis, (round(vis.shape[1] * s), round(vis.shape[0] * s)),
                             interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(out_dir / "nuclei_overlay.png"), vis)
    except Exception:                                         # noqa: BLE001 - a picture only
        pass

    in_spots = int(counts.sum())
    summary = {
        "method": method, "modality": modality, "pixel_size_um": pixel_um,
        "resolution_adequate": adequate,
        "nuclei_total": len(nuclei), "nuclei_in_spots": in_spots,
        "spots_with_nuclei": int((counts > 0).sum()),
        "median_nuclei_per_spot_with_nuclei": float(np.median(counts[counts > 0]))
        if (counts > 0).any() else 0.0,
        "note": None if adequate else (
            f"the image has {pixel_um:.2f} um per pixel; single nuclei need about "
            f"{MAX_PIXEL_UM} um per pixel or finer, so these counts are a rough index of "
            f"nuclear signal, not counts of nuclei"),
    }
    (out_dir / "nuclei_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--spatial-dir", required=True,
                    help="directory with registration.json (and the registered image)")
    ap.add_argument("--image", default=None, help="default: the final image of the run")
    ap.add_argument("--whitelist", default=None)
    ap.add_argument("--layout", default=None)
    ap.add_argument("--bc2-len", type=int, default=None)
    ap.add_argument("--spot-um", type=float, default=50.0)
    ap.add_argument("--pitch-um", type=float, default=None)
    ap.add_argument("--method", default="classical", choices=("classical", "stardist", "cellpose"))
    ap.add_argument("--modality", default="auto", choices=("auto", "brightfield", "fluorescence"))
    ap.add_argument("--channel", type=int, default=None)
    args = ap.parse_args(argv)

    from spatacflow.spatial.barcode_layout import load_layout
    from spatacflow.spatial.registration import read_record

    spatial_dir = Path(args.spatial_dir)
    try:
        layout = load_layout(args.whitelist, args.layout, args.bc2_len)
        geometry = geometry_for(*layout.shape, args.spot_um, args.pitch_um)
        record = read_record(spatial_dir)
        if not record or "matrix_um_to_final_px" not in record:
            raise ValueError(f"{spatial_dir}/registration.json has no final registration; "
                             f"run `spatacflow spatial` first")
        image = args.image
        if image is None:
            name = record.get("final_image")
            image = spatial_dir / name if name and (spatial_dir / name).exists() else name
        if not image or not Path(image).exists():
            raise ValueError("the image of the run was not found; give --image")
        summary = run(image, geometry, np.array(record["matrix_um_to_final_px"]), spatial_dir,
                      layout.barcodes_row_major(), method=args.method, modality=args.modality,
                      channel=args.channel)
    except (ValueError, RuntimeError) as exc:
        print(f"[nuclei] error: {exc}", file=sys.stderr)
        return 2
    print(f"[nuclei] {summary['nuclei_total']:,} nuclei, {summary['nuclei_in_spots']:,} inside "
          f"spots ({summary['spots_with_nuclei']:,} spots); {summary['pixel_size_um']:.2f} um/px")
    if summary["note"]:
        print(f"[nuclei] note: {summary['note']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
