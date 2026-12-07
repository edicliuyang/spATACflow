#!/usr/bin/env python3
"""Registration of the tissue image to the barcode array.

Registration answers one question: where on the image is each spot?  It is
stored as a 3 x 3 matrix that maps array coordinates in micrometres (origin at
the outer corner of spot row 0 / column 0, x along columns, y along rows; see
spatial/geometry.py) to pixel coordinates (x = column, y = row) of the image:

    [x_px, y_px, 1]^T = M . [x_um, y_um, 1]^T

Three ways to get M (configuration `spatial.registration.mode`):

  cropped    the image was cropped to the array, so its corners are the corners
             of the array (the only mode up to 0.6.0).  M is a pure scaling.
  landmarks  M is fitted by least squares to points whose array position and
             pixel position are both known: fiducials, channel crossings, the
             corners of the array.  A landmark is `row,col,x_px,y_px[,anchor]`
             with fractional rows/columns allowed; anchor `center` (default)
             means the centre of that spot, `corner` its top-left corner, so the
             four array corners are (0,0), (0,n_cols), (n_rows,n_cols),
             (n_rows,0) with anchor corner.  Three or more landmarks fit an
             affine transform, two or more a similarity (rotation, uniform
             scale, shift).
  auto       the channel pattern is looked for in the image (periodic stripes
             at the channel pitch along both axes).  When no convincing grid is
             found the image is treated as cropped and that is recorded.

For landmarks and auto the image is resampled into the frame of the array
(image_registered.png: the array fills the image, rows down, columns right), so
that tissue detection and every later step work on one kind of image.  Both the
matrix to the supplied image and the matrix to the registered image are saved in
registration.json, together with the residuals of the fit and the QA result.

Checks (registration QA): landmark residuals, anisotropy and shear of the fitted
transform, array corners falling outside the image, an image whose aspect ratio
cannot be the array's (cropped mode), and - once tissue is detected and
fragments exist - the agreement between tissue in the image and fragments per
spot.  grid_overlay.png shows the grid on the image.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

from spatacflow.spatial.geometry import ArrayGeometry, geometry_for

REGISTRATION_FILE = "registration.json"
REGISTERED_IMAGE = "image_registered.png"
GRID_OVERLAY = "grid_overlay.png"

MAX_ANISOTROPY = 0.03        # |scale_x / scale_y - 1| above this is reported
MAX_SHEAR_DEG = 1.5
MAX_ASPECT_DIFF = 0.03       # cropped mode: image aspect vs array aspect
AUTO_MIN_CONFIDENCE = 0.35


# ── transforms ────────────────────────────────────────────────────────────────

def fit_transform(src: np.ndarray, dst: np.ndarray, model: str = "affine") -> np.ndarray:
    """Least-squares 3 x 3 matrix taking src (n x 2) to dst (n x 2).

    affine      six parameters, needs 3 points not on a line
    similarity  rotation + uniform scale + shift (no mirror), needs 2 points
    """
    src = np.asarray(src, dtype=float)
    dst = np.asarray(dst, dtype=float)
    n = len(src)
    if src.shape != dst.shape or src.ndim != 2 or src.shape[1] != 2:
        raise ValueError("landmarks must be n x 2 arrays of the same shape")
    if model == "affine":
        if n < 3:
            raise ValueError("an affine registration needs at least 3 landmarks "
                             "(2 are enough with model: similarity)")
        A = np.hstack([src, np.ones((n, 1))])
        if np.linalg.matrix_rank(A, tol=1e-9 * max(1.0, np.abs(A).max())) < 3:
            raise ValueError("the landmarks lie on one line: an affine registration needs "
                             "landmarks that span both directions")
        coef, *_ = np.linalg.lstsq(A, dst, rcond=None)
        M = np.eye(3)
        M[:2, :] = coef.T
        return M
    if model == "similarity":
        if n < 2:
            raise ValueError("a similarity registration needs at least 2 landmarks")
        sc, dc = src.mean(axis=0), dst.mean(axis=0)
        s0, d0 = src - sc, dst - dc
        denom = float((s0 ** 2).sum())
        if denom <= 0:
            raise ValueError("the landmarks coincide")
        a = float((s0 * d0).sum()) / denom
        b = float((s0[:, 0] * d0[:, 1] - s0[:, 1] * d0[:, 0]).sum()) / denom
        R = np.array([[a, -b], [b, a]])
        M = np.eye(3)
        M[:2, :2] = R
        M[:2, 2] = dc - R @ sc
        return M
    raise ValueError(f"unknown registration model {model!r}")


def apply(M: np.ndarray, pts: np.ndarray) -> np.ndarray:
    pts = np.asarray(pts, dtype=float)
    return pts @ M[:2, :2].T + M[:2, 2]


def decompose(M: np.ndarray) -> dict:
    """Scale, rotation, shear and handedness of an affine matrix (um -> px)."""
    a, b, c, d = M[0, 0], M[0, 1], M[1, 0], M[1, 1]
    sx = math.hypot(a, c)                       # px per um along array x
    sy = math.hypot(b, d)
    det = a * d - b * c
    rotation = math.degrees(math.atan2(c, a))
    cos_axes = (a * b + c * d) / (sx * sy) if sx > 0 and sy > 0 else 0.0
    shear = math.degrees(math.asin(max(-1.0, min(1.0, cos_axes))))
    mean_scale = math.sqrt(abs(det)) if det else 0.0
    return {
        "scale_x_px_per_um": sx, "scale_y_px_per_um": sy,
        "pixel_size_um": 1.0 / mean_scale if mean_scale else None,
        "rotation_deg": rotation, "shear_deg": shear,
        "anisotropy": (sx / sy - 1.0) if sy else None,
        "mirrored": bool(det < 0),
    }


def cropped_matrix(geometry: ArrayGeometry, image_shape: tuple[int, int]) -> np.ndarray:
    """um -> px when the image is exactly the array."""
    h, w = image_shape[:2]
    return np.array([[w / geometry.width_um, 0.0, 0.0],
                     [0.0, h / geometry.height_um, 0.0],
                     [0.0, 0.0, 1.0]])


def landmark_points(landmarks: list[dict], geometry: ArrayGeometry):
    """Array (um) and image (px) coordinates of the landmarks."""
    src, dst = [], []
    for lm in landmarks:
        row, col = float(lm["row"]), float(lm["col"])
        anchor = str(lm.get("anchor") or "center").lower()
        if anchor not in ("center", "centre", "corner"):
            raise ValueError(f"landmark anchor must be center or corner, not {anchor!r}")
        x, y = geometry.corner_um(row, col) if anchor == "corner" else geometry.center_um(row, col)
        src.append((x, y))
        dst.append((float(lm["x_px"]), float(lm["y_px"])))
    return np.array(src, dtype=float), np.array(dst, dtype=float)


def read_landmarks(path: str | Path) -> list[dict]:
    """CSV with the columns row,col,x_px,y_px[,anchor]."""
    out = []
    with open(path, newline="") as fh:
        first = fh.readline()
        fh.seek(0)
        reader = csv.DictReader(fh, delimiter="\t" if "\t" in first and "," not in first else ",")
        fields = {(f or "").strip().lower(): f for f in (reader.fieldnames or [])}
        need = ("row", "col", "x_px", "y_px")
        if any(k not in fields for k in need):
            raise ValueError(f"{path}: landmark file needs the columns {', '.join(need)} "
                             f"(found {reader.fieldnames})")
        for rec in reader:
            if not (rec.get(fields["row"]) or "").strip():
                continue
            lm = {k: float(rec[fields[k]]) for k in need}
            lm["anchor"] = (rec.get(fields.get("anchor", ""), "") or "center").strip().lower()
            out.append(lm)
    return out


# ── automatic grid detection ──────────────────────────────────────────────────

def _profile(gray: np.ndarray, axis: int) -> tuple[np.ndarray, np.ndarray]:
    """Mean intensity profile along one axis: (slow background removed, as it is)."""
    p = gray.mean(axis=axis).astype(float)
    n = len(p)
    width = max(5, n // 8) | 1
    kernel = np.ones(width) / width
    padded = np.pad(p, width // 2, mode="reflect")
    return p - np.convolve(padded, kernel, mode="valid")[:n], p


def _period(profile: np.ndarray, lo: int, hi: int) -> tuple[float, float]:
    """(period in px, strength 0..1) from the autocorrelation of a profile."""
    p = profile - profile.mean()
    denom = float((p ** 2).sum())
    if denom <= 0 or hi <= lo:
        return 0.0, 0.0
    ac = np.correlate(p, p, mode="full")[len(p) - 1:] / denom
    hi = min(hi, len(ac) - 2)
    if hi <= lo:
        return 0.0, 0.0
    seg = ac[lo:hi + 1]
    k = int(np.argmax(seg)) + lo
    if not (ac[k] >= ac[k - 1] and ac[k] >= ac[k + 1]):
        return 0.0, 0.0
    # parabolic refinement of the peak position
    y0, y1, y2 = ac[k - 1], ac[k], ac[k + 1]
    shift = 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2) if (y0 - 2 * y1 + y2) != 0 else 0.0
    return k + float(shift), float(max(0.0, ac[k]))


def _comb_start(profile: np.ndarray, period: float, n: int, fill: float,
                raw: np.ndarray | None = None):
    """Start (px) of n pulses of width fill*period that best match the profile.

    A train of channels and the train of gaps between them look alike once the
    background is removed, so the best match is known only up to half a pitch.
    The raw profile settles it: the gaps between channels are the same surface
    as the area outside the array, the channels are not, so the phase whose gaps
    are closest to the level outside the array is the right one.  Returns
    (start, score, phase_margin); the margin is None when the array leaves too
    little of the image free to tell.
    """
    length = len(profile)
    extent = (n - 1 + fill) * period
    if extent > length or period <= 1:
        return None, 0.0, None
    template = np.zeros(int(math.ceil(extent)) + 1)
    for i in range(n):
        a = int(round(i * period))
        b = max(a + 1, int(round((i + fill) * period)))
        template[a:b] = 1.0
    template -= template.mean()
    norm_t = float(np.sqrt((template ** 2).sum()))
    p = profile - profile.mean()
    corr = np.correlate(p, template, mode="valid")
    # normalise by the local energy of the profile
    win = np.ones(len(template))
    energy = np.sqrt(np.maximum(np.correlate(p ** 2, win, mode="valid"), 1e-12))
    score = np.abs(corr) / (energy * norm_t)
    k = int(np.argmax(score))
    if raw is None:
        return float(k), float(score[k]), None

    def gap_mismatch(start: int):
        """|gaps - outside| - |channels - outside| of the raw profile (lower = better)."""
        if start < 0 or start >= len(score):
            return None
        inside = np.zeros(length, dtype=bool)
        pulses = np.zeros(length, dtype=bool)
        end = min(length, start + len(template))
        inside[start:end] = True
        for i in range(n):
            a = start + int(round(i * period))
            b = max(a + 1, start + int(round((i + fill) * period)))
            pulses[a:min(b, length)] = True
        outside = ~inside
        gaps = inside & ~pulses
        if outside.sum() < max(10, 0.05 * length) or not gaps.any() or not pulses.any():
            return None
        level = float(np.median(raw[outside]))
        return abs(float(raw[gaps].mean()) - level) - abs(float(raw[pulses].mean()) - level)

    half = int(round(period / 2.0))
    candidates = []
    for start in (k, k - half, k + half):
        if 0 <= start < len(score) and score[start] >= 0.6 * score[k]:
            m = gap_mismatch(start)
            if m is not None:
                candidates.append((m, start))
    if len(candidates) < 2:
        return float(k), float(score[k]), None
    candidates.sort()
    best_m, best_start = candidates[0]
    spread = float(np.std(raw)) or 1.0
    margin = (candidates[1][0] - best_m) / spread
    return float(best_start), float(score[best_start]), float(margin)


def detect_grid(gray: np.ndarray, geometry: ArrayGeometry, *, max_side: int = 1600,
                angles=None) -> dict:
    """Look for the channel grid in a grayscale image.

    Returns {"found", "confidence", "matrix" (um -> px of `gray`), ...}.  The
    grid is assumed to be roughly upright (within +-5 degrees) and to span at
    least 40 % of the image along each axis.
    """
    import cv2

    h, w = gray.shape[:2]
    scale = min(1.0, max_side / max(h, w))
    small = cv2.resize(gray, (max(1, round(w * scale)), max(1, round(h * scale))),
                       interpolation=cv2.INTER_AREA) if scale < 1 else gray
    small = small.astype(np.float32)
    sh, sw = small.shape
    if angles is None:
        angles = np.arange(-5.0, 5.01, 0.5)

    def analyse(img):
        res = {}
        for name, axis, n, size in (("x", 0, geometry.n_cols, sw), ("y", 1, geometry.n_rows, sh)):
            prof, raw = _profile(img, axis)
            units = n - 1 + geometry.fill
            lo = max(3, int(0.4 * size / units))
            hi = int(1.02 * size / units)
            period, strength = _period(prof, lo, hi)
            res[name] = (prof, period, strength, raw)
        return res

    best = None
    centre = (sw / 2.0, sh / 2.0)
    for angle in angles:
        if abs(angle) < 1e-9:
            img = small
        else:
            R = cv2.getRotationMatrix2D(centre, float(angle), 1.0)
            img = cv2.warpAffine(small, R, (sw, sh), flags=cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_REFLECT)
        res = analyse(img)
        strength = min(res["x"][2], res["y"][2])
        if best is None or strength > best[0]:
            best = (strength, float(angle), res)
    strength, angle, res = best
    out = {"found": False, "confidence": 0.0, "angle_deg": angle,
           "period_px": [None, None], "autocorrelation": [res["x"][2], res["y"][2]]}
    if strength <= 0:
        out["reason"] = "no periodic channel pattern along both axes"
        return out
    px, py = res["x"][1], res["y"][1]
    x0, score_x, margin_x = _comb_start(res["x"][0], px, geometry.n_cols, geometry.fill,
                                        res["x"][3])
    y0, score_y, margin_y = _comb_start(res["y"][0], py, geometry.n_rows, geometry.fill,
                                        res["y"][3])
    if x0 is None or y0 is None:
        out["reason"] = "the array would not fit in the image at the detected pitch"
        return out
    confidence = float(min(strength, score_x, score_y))
    # rotated-frame px -> small px: undo the rotation about the centre
    R = cv2.getRotationMatrix2D(centre, angle, 1.0)                 # small -> rotated
    R3 = np.vstack([R, [0, 0, 1]])
    um_to_rot = np.array([[px / geometry.pitch_um, 0, x0],
                          [0, py / geometry.pitch_um, y0],
                          [0, 0, 1.0]])
    um_to_small = np.linalg.inv(R3) @ um_to_rot
    S = np.diag([1.0 / scale, 1.0 / scale, 1.0])
    out.update({
        "found": confidence >= AUTO_MIN_CONFIDENCE,
        "confidence": confidence,
        "period_px": [px / scale, py / scale],
        "comb_score": [score_x, score_y],
        "phase_margin": [margin_x, margin_y],
        "phase_resolved": margin_x is not None and margin_y is not None,
        "matrix": (S @ um_to_small),
    })
    if not out["found"]:
        out["reason"] = (f"grid match too weak (confidence {confidence:.2f} < "
                         f"{AUTO_MIN_CONFIDENCE})")
    return out


# ── resampling and drawing ────────────────────────────────────────────────────

def rectify(image: np.ndarray, M: np.ndarray, geometry: ArrayGeometry,
            max_side: int = 8000) -> tuple[np.ndarray, np.ndarray]:
    """Resample the image so that the array fills it; returns (image, um -> new px)."""
    import cv2

    d = decompose(M)
    s = math.sqrt(d["scale_x_px_per_um"] * d["scale_y_px_per_um"])
    s = min(s, max_side / max(geometry.width_um, geometry.height_um))
    out_w = max(1, int(round(geometry.width_um * s)))
    out_h = max(1, int(round(geometry.height_um * s)))
    M_new = np.array([[out_w / geometry.width_um, 0, 0],
                      [0, out_h / geometry.height_um, 0],
                      [0, 0, 1.0]])
    warp = M_new @ np.linalg.inv(M)                      # supplied px -> new px
    border = float(np.median(image)) if image.ndim == 2 else \
        [float(v) for v in np.median(image.reshape(-1, image.shape[-1]), axis=0)]
    out = cv2.warpAffine(image, warp[:2].astype(np.float64), (out_w, out_h),
                         flags=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_CONSTANT, borderValue=border)
    return out, M_new


def draw_grid(image: np.ndarray, M: np.ndarray, geometry: ArrayGeometry, *,
              in_tissue: np.ndarray | None = None, landmarks: list[dict] | None = None,
              max_side: int = 2400) -> np.ndarray:
    """The array drawn over an image: outline, spots, row 0 / column 0 markers."""
    import cv2

    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    elif image.shape[2] == 4:
        image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    if image.dtype != np.uint8:
        lo, hi = float(image.min()), float(image.max())
        image = ((image - lo) / (hi - lo + 1e-9) * 255).astype(np.uint8)
    h, w = image.shape[:2]
    scale = min(1.0, max_side / max(h, w))
    canvas = cv2.resize(image, (max(1, round(w * scale)), max(1, round(h * scale))),
                        interpolation=cv2.INTER_AREA) if scale < 1 else image.copy()
    T = np.diag([scale, scale, 1.0]) @ M
    thick = max(1, round(max(canvas.shape[:2]) / 1200))

    def poly(points, color, thickness):
        pts = np.round(apply(T, np.array(points))).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(canvas, [pts], True, color, thickness, cv2.LINE_AA)

    n_spots = geometry.n_rows * geometry.n_cols
    if n_spots <= 40_000:
        for r in range(geometry.n_rows):
            for c in range(geometry.n_cols):
                x0, y0, x1, y1 = geometry.bounds_um(r, c)
                on = in_tissue is not None and bool(in_tissue[r, c])
                if in_tissue is not None and not on and n_spots > 10_000:
                    continue
                poly([(x0, y0), (x1, y0), (x1, y1), (x0, y1)],
                     (40, 40, 230) if on else (200, 200, 200), thick)
    poly(geometry.outline_um(), (0, 200, 255), thick * 2)
    # row 0 edge (top of the array) and column 0 edge (left), so a flip is visible
    top = apply(T, np.array([(0, 0), (geometry.width_um, 0)]))
    left = apply(T, np.array([(0, 0), (0, geometry.height_um)]))
    cv2.line(canvas, tuple(int(v) for v in top[0]), tuple(int(v) for v in top[1]),
             (255, 120, 0), thick * 3, cv2.LINE_AA)
    cv2.line(canvas, tuple(int(v) for v in left[0]), tuple(int(v) for v in left[1]),
             (0, 170, 0), thick * 3, cv2.LINE_AA)
    font = cv2.FONT_HERSHEY_SIMPLEX
    fs = max(0.5, max(canvas.shape[:2]) / 1600)
    origin = apply(T, np.array([(0, 0)]))[0]
    cv2.putText(canvas, "row 0 (blue edge), col 0 (green edge)",
                (int(origin[0]) + 6, max(int(origin[1]) - 8, int(22 * fs))), font, fs,
                (255, 255, 255), thick * 3, cv2.LINE_AA)
    cv2.putText(canvas, "row 0 (blue edge), col 0 (green edge)",
                (int(origin[0]) + 6, max(int(origin[1]) - 8, int(22 * fs))), font, fs,
                (30, 30, 30), thick, cv2.LINE_AA)
    for lm in landmarks or []:
        seen = (int(round(lm["x_px"] * scale)), int(round(lm["y_px"] * scale)))
        fitted = (int(round(lm["fitted_x_px"] * scale)), int(round(lm["fitted_y_px"] * scale)))
        cv2.drawMarker(canvas, seen, (0, 0, 255), cv2.MARKER_CROSS, 14 * thick, thick * 2)
        cv2.circle(canvas, fitted, 6 * thick, (0, 255, 0), thick * 2, cv2.LINE_AA)
        cv2.line(canvas, seen, fitted, (0, 255, 255), thick, cv2.LINE_AA)
    return canvas


# ── the registration step ─────────────────────────────────────────────────────

def read_image(path: str | Path):
    import cv2

    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        try:
            from skimage import io as skio
            arr = skio.imread(str(path))
            if arr.ndim == 3 and arr.shape[2] >= 3:
                arr = arr[:, :, :3][:, :, ::-1]
            img = np.ascontiguousarray(arr)
        except Exception as exc:                            # noqa: BLE001
            raise ValueError(f"cannot read image {path}: {exc}") from None
    return img


def to_gray(image: np.ndarray) -> np.ndarray:
    import cv2

    img = image
    if img.ndim == 3:
        img = cv2.cvtColor(img[:, :, :3], cv2.COLOR_BGR2GRAY) if img.shape[2] >= 3 else img[:, :, 0]
    if img.dtype != np.uint8:
        lo, hi = np.percentile(img, [0.5, 99.5])
        img = np.clip((img.astype(np.float32) - lo) / max(hi - lo, 1e-9), 0, 1) * 255
        img = img.astype(np.uint8)
    return img


def qa_checks(M: np.ndarray, geometry: ArrayGeometry, image_shape, mode: str,
              rmse_px: float | None, max_rmse_px: float | None) -> list[dict]:
    """Checks of a registration; each is {"level": ok|warn|error, "message"}."""
    checks = []
    d = decompose(M)
    h, w = image_shape[:2]
    if d["mirrored"]:
        checks.append({"level": "warn", "message":
                       "the transform mirrors the array (rows or columns run backwards on "
                       "the image): check the landmark order or the layout"})
    if d["anisotropy"] is not None and abs(d["anisotropy"]) > MAX_ANISOTROPY:
        if mode == "cropped":
            array_aspect = geometry.width_um / geometry.height_um
            checks.append({"level": "warn", "message":
                           f"the image is {w} x {h} px (aspect {w / h:.3f}) but the array is "
                           f"{geometry.width_um:g} x {geometry.height_um:g} um (aspect "
                           f"{array_aspect:.3f}): it does not look cropped to the array; use "
                           f"landmarks"})
        else:
            checks.append({"level": "warn", "message":
                           f"pixel scale differs between the axes by "
                           f"{abs(d['anisotropy']):.1%}: check the landmarks"})
    if abs(d["shear_deg"]) > MAX_SHEAR_DEG:
        checks.append({"level": "warn", "message":
                       f"the fitted transform has {d['shear_deg']:.1f} degrees of shear; a "
                       f"flat chip under a microscope should have none"})
    corners = apply(M, np.array(geometry.outline_um()))
    margin = 0.02 * max(h, w)
    outside = int(((corners[:, 0] < -margin) | (corners[:, 0] > w + margin)
                   | (corners[:, 1] < -margin) | (corners[:, 1] > h + margin)).sum())
    if outside:
        checks.append({"level": "warn", "message":
                       f"{outside} of the 4 array corners fall outside the image: spots "
                       f"there have no image"})
    if rmse_px is not None:
        spot_px = geometry.spot_um * math.sqrt(d["scale_x_px_per_um"] * d["scale_y_px_per_um"])
        limit = max_rmse_px if max_rmse_px is not None else 0.25 * spot_px
        if rmse_px > limit:
            checks.append({"level": "error" if max_rmse_px is not None else "warn", "message":
                           f"landmark RMSE is {rmse_px:.1f} px ({rmse_px / spot_px:.2f} spot "
                           f"widths), above {limit:.1f} px"})
    if not checks:
        checks.append({"level": "ok", "message": "no problem found"})
    return checks


def register(image_path: str | Path, geometry: ArrayGeometry, out_dir: str | Path, *,
             mode: str = "cropped", model: str = "affine", landmarks: list[dict] | None = None,
             max_rmse_px: float | None = None) -> dict:
    """Register an image, write registration.json (+ image_registered.png, grid_overlay.png).

    Returns the registration record; record["image_for_detection"] is the image
    tissue detection should use.
    """
    import cv2

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    image = read_image(image_path)
    h, w = image.shape[:2]
    record = {
        "mode_requested": mode, "mode": mode, "model": None,
        "image": str(image_path), "image_shape": [int(h), int(w)],
        "array": geometry.as_dict(),
        "coordinates": "array: um, origin at the outer corner of spot (row 0, col 0), x along "
                       "columns, y along rows; image: px, x = column, y = row",
    }
    fitted_landmarks, rmse, max_res = [], None, None
    auto_info = None

    if mode == "landmarks":
        if not landmarks:
            raise ValueError("registration mode 'landmarks' needs landmarks "
                             "(spatial.registration.landmarks or landmarks_file)")
        src, dst = landmark_points(landmarks, geometry)
        M = fit_transform(src, dst, model)
        fit = apply(M, src)
        res = np.hypot(*(fit - dst).T)
        rmse, max_res = float(np.sqrt((res ** 2).mean())), float(res.max())
        for lm, f, r in zip(landmarks, fit, res):
            fitted_landmarks.append({**{k: lm[k] for k in ("row", "col", "x_px", "y_px")},
                                     "anchor": lm.get("anchor", "center"),
                                     "fitted_x_px": float(f[0]), "fitted_y_px": float(f[1]),
                                     "residual_px": float(r)})
        record["model"] = model
        record["degrees_of_freedom"] = int(2 * len(src) - (6 if model == "affine" else 4))
    elif mode == "auto":
        auto_info = detect_grid(to_gray(image), geometry)
        if auto_info["found"]:
            M = np.asarray(auto_info["matrix"], dtype=float)
            record["model"] = "grid (rotation + per-axis scale)"
        else:
            M = cropped_matrix(geometry, (h, w))
            record["mode"] = "cropped"
            record["fallback"] = (f"no grid found ({auto_info.get('reason', 'unknown')}): the "
                                  f"image is treated as cropped to the array")
        auto_info = {k: (np.asarray(v).tolist() if isinstance(v, np.ndarray) else v)
                     for k, v in auto_info.items()}
    elif mode == "cropped":
        M = cropped_matrix(geometry, (h, w))
        record["model"] = "scaling"
    else:
        raise ValueError(f"unknown registration mode {mode!r}")

    record["matrix_um_to_image_px"] = M.tolist()
    record["matrix_image_px_to_um"] = np.linalg.inv(M).tolist()
    record["transform"] = decompose(M)
    if fitted_landmarks:
        record.update(landmarks=fitted_landmarks, rmse_px=rmse, max_residual_px=max_res,
                      rmse_um=rmse * (record["transform"]["pixel_size_um"] or float("nan")))
    if auto_info is not None:
        record["auto"] = auto_info

    checks = qa_checks(M, geometry, (h, w), record["mode"], rmse, max_rmse_px)
    if record["mode"] == "auto":
        checks = [c for c in checks if c["level"] != "ok"]
        if not auto_info.get("phase_resolved"):
            checks.append({"level": "warn", "message":
                           "the grid was found, but the array fills the image so completely "
                           "that channels cannot be told from the gaps between them: the grid "
                           "may be off by half a pitch; check grid_overlay.png or use landmarks"})
        checks.append({"level": "warn" if auto_info["confidence"] < 0.5 else "ok", "message":
                       f"grid found automatically (confidence {auto_info['confidence']:.2f}); "
                       f"check grid_overlay.png"})
    record["qa"] = {"status": max((c["level"] for c in checks),
                                  key=("ok", "warn", "error").index), "checks": checks}

    if record["mode"] == "cropped":
        record["registered_image"] = None
        record["matrix_um_to_registered_px"] = M.tolist()
        record["image_for_detection"] = str(image_path)
        (out_dir / REGISTERED_IMAGE).unlink(missing_ok=True)
        overlay_image, overlay_M = image, M
    else:
        rect, M_rect = rectify(image, M, geometry)
        cv2.imwrite(str(out_dir / REGISTERED_IMAGE), rect)
        record["registered_image"] = REGISTERED_IMAGE
        record["registered_image_shape"] = [int(rect.shape[0]), int(rect.shape[1])]
        record["matrix_um_to_registered_px"] = M_rect.tolist()
        record["image_for_detection"] = str(out_dir / REGISTERED_IMAGE)
        overlay_image, overlay_M = image, M
    try:
        cv2.imwrite(str(out_dir / GRID_OVERLAY),
                    draw_grid(overlay_image, overlay_M, geometry, landmarks=fitted_landmarks))
        record["grid_overlay"] = GRID_OVERLAY
    except Exception as exc:                                  # noqa: BLE001 - a picture only
        record["grid_overlay"] = None
        record["grid_overlay_error"] = str(exc)
    write_record(out_dir, record)
    return record


def write_record(out_dir: str | Path, record: dict) -> Path:
    path = Path(out_dir) / REGISTRATION_FILE
    path.write_text(json.dumps(record, indent=2, default=float) + "\n")
    return path


def read_record(out_dir: str | Path) -> dict | None:
    try:
        return json.loads((Path(out_dir) / REGISTRATION_FILE).read_text())
    except (OSError, ValueError):
        return None


def finalize(spatial_dir: str | Path, geometry: ArrayGeometry) -> dict | None:
    """After tissue detection: record the frame the run uses and redraw the grid.

    Tissue detection may turn the image (spatial/orientation.py).  The frame it
    ends in is again an image filled by the array, so the matrix to that frame is
    a scaling; it is stored as matrix_um_to_final_px together with the agreement
    between tissue and fragments, and grid_overlay.png is redrawn with the spots
    under tissue marked.
    """
    import cv2

    spatial_dir = Path(spatial_dir)
    record = read_record(spatial_dir) or {"mode": "cropped", "array": geometry.as_dict()}
    decision = None
    try:
        decision = json.loads((spatial_dir / "orientation.json").read_text())
    except (OSError, ValueError):
        pass
    final_image = None
    for name in ("image_oriented.png", REGISTERED_IMAGE):
        if (spatial_dir / name).exists():
            final_image = spatial_dir / name
            break
    if final_image is None and record.get("image") and Path(record["image"]).exists():
        final_image = Path(record["image"])
    shape = None
    if decision and decision.get("image_shape_used"):
        shape = tuple(decision["image_shape_used"])
    image = None
    if final_image is not None:
        try:
            image = read_image(final_image)
            shape = image.shape[:2]
        except ValueError:
            image = None
    if shape:
        M_final = cropped_matrix(geometry, shape)
        record["final_image"] = final_image.name if final_image is not None and \
            final_image.parent == spatial_dir else (str(final_image) if final_image else None)
        record["final_image_shape"] = [int(shape[0]), int(shape[1])]
        record["matrix_um_to_final_px"] = M_final.tolist()
        record["pixel_size_um_final"] = decompose(M_final)["pixel_size_um"]
    if decision:
        record["orientation"] = {
            k: decision.get(k) for k in ("operation", "orientation_key", "reoriented", "status",
                                         "message", "r_as_supplied", "r_used", "scores")
            if k in decision}
        checks = [c for c in record.get("qa", {}).get("checks", []) if c.get("level") != "ok"
                  and not c.get("source") == "orientation"]
        status = str(decision.get("status", ""))
        if status in ("mismatch", "suspected", "not_confirmed"):
            checks.append({"level": "warn", "source": "orientation",
                           "message": decision.get("message", "image orientation not confirmed")})
        if not checks:
            checks = [{"level": "ok", "message": "no problem found"}]
        record["qa"] = {"status": max((c["level"] for c in checks),
                                      key=("ok", "warn", "error").index), "checks": checks}
    if image is not None and shape:
        in_tissue = None
        try:
            in_tissue = np.load(spatial_dir / "in_tissue_strict.npy")
        except (OSError, ValueError):
            pass
        try:
            cv2.imwrite(str(spatial_dir / GRID_OVERLAY),
                        draw_grid(image, M_final, geometry, in_tissue=in_tissue))
            record["grid_overlay"] = GRID_OVERLAY
        except Exception as exc:                              # noqa: BLE001
            record["grid_overlay_error"] = str(exc)
    write_record(spatial_dir, record)
    return record


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--image", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--whitelist", default=None)
    ap.add_argument("--layout", default=None)
    ap.add_argument("--bc2-len", type=int, default=None)
    ap.add_argument("--rows", type=int, default=None)
    ap.add_argument("--cols", type=int, default=None)
    ap.add_argument("--spot-um", type=float, default=50.0)
    ap.add_argument("--pitch-um", type=float, default=None)
    ap.add_argument("--mode", default="cropped", choices=("cropped", "landmarks", "auto"))
    ap.add_argument("--model", default="affine", choices=("affine", "similarity"))
    ap.add_argument("--landmarks", default=None, help="CSV: row,col,x_px,y_px[,anchor]")
    ap.add_argument("--landmarks-json", default=None, help="JSON list of landmarks")
    ap.add_argument("--max-rmse-px", type=float, default=None)
    args = ap.parse_args(argv)

    try:
        if args.whitelist or args.layout:
            from spatacflow.spatial.barcode_layout import load_layout
            n_rows, n_cols = load_layout(args.whitelist, args.layout, args.bc2_len).shape
        elif args.rows and args.cols:
            n_rows, n_cols = args.rows, args.cols
        else:
            ap.error("give --whitelist / --layout, or --rows and --cols")
        geometry = geometry_for(n_rows, n_cols, args.spot_um, args.pitch_um, args.rows, args.cols)
        landmarks = []
        if args.landmarks_json:
            landmarks += json.loads(Path(args.landmarks_json).read_text())
        if args.landmarks:
            landmarks += read_landmarks(args.landmarks)
        record = register(args.image, geometry, args.out_dir, mode=args.mode, model=args.model,
                          landmarks=landmarks, max_rmse_px=args.max_rmse_px)
    except ValueError as exc:
        print(f"[registration] error: {exc}", file=sys.stderr)
        return 2
    t = record["transform"]
    print(f"[registration] mode {record['mode']}"
          + (f" (requested {record['mode_requested']}; {record['fallback']})"
             if record.get("fallback") else "")
          + f": {t['pixel_size_um']:.3f} um/px, rotation {t['rotation_deg']:.2f} deg")
    if record.get("rmse_px") is not None:
        print(f"[registration] {len(record['landmarks'])} landmarks, RMSE "
              f"{record['rmse_px']:.2f} px, largest residual {record['max_residual_px']:.2f} px")
    for check in record["qa"]["checks"]:
        if check["level"] != "ok":
            print(f"[registration] {check['level']}: {check['message']}")
    if record["qa"]["status"] == "error":
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
