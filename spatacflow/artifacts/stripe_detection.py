"""Stripes and local artifacts from robust residuals of the depth map.

artifacts/channel_qc.py asks one question per channel with a conservative
two-sided test.  This module looks at the same map without assuming where the
problem is:

  1  background   log1p(fragments) is smoothed with a median filter over a
                  window several channels wide, ignoring spots that are not
                  used (off tissue).  A median over (2w+1)^2 spots is not moved
                  by one bad row or column, nor by a band up to w channels wide,
                  so tissue structure goes into the background and stripes stay
                  in the residual.
  2  residual     R = log1p(fragments) - background, with a robust spread
                  s = 1.4826 x MAD(R).
  3  stripes      for every row and column: the median of R along it, its
                  standard error (1.2533 s / sqrt(n)) and its distance from the
                  other channels' medians in robust units.  A channel is a
                  stripe when the median is at least `min_effect` away from zero
                  (as a fold change), z >= `z_stripe` by its standard error, and
                  it stands out from the other channels (robust z >= `z_between`).
  4  segments     a partial failure is a stretch of one channel that differs
                  from the same stretch of the channels next to it.  For every
                  channel the residual is compared with the median of the two
                  channels on either side (so smooth structure and tissue edges
                  cancel), single spots are capped at `z_clip` (so one dropped
                  spot is not a stretch), and the contiguous stretch with the
                  most extreme mean is found by a scan over all stretches of at
                  least `min_segment` spots.  It is reported when it is
                  significant, shorter than `max_segment_fraction` of the
                  channel, and most of its spots are shifted the same way.
  5  local        spots with |R| / s >= `z_local` that touch each other form
                  a component; components of at least `min_component` spots
                  that are not just a stripe are local artifacts (bubble,
                  debris, detached tissue).

Outputs: stripes.tsv (one line per channel), segments.tsv, local_artifacts.tsv
and, per spot, the residual, its z-score and what it belongs to.

The numbers are thresholds on robust statistics, not a generative model; the
negative-binomial model in artifacts/correction.py estimates channel effects
with uncertainty.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from spatacflow.utils.spots import grid_shape

PARAMS = {
    "window": 3,                  # half-width of the background median filter (7 x 7)
    "min_used": 6,                # used spots a filter window needs
    "z_stripe": 4.0,              # median residual / its standard error
    "z_between": 3.0,             # robust z of the channel among channels
    "min_effect": 1.3,            # fold change a stripe must reach
    "min_spots": 8,               # used spots a channel needs to be tested
    "min_segment": 4,
    "max_segment_fraction": 0.8,
    "z_segment": 6.0,
    "z_clip": 3.0,                # cap on a single spot in the segment scan
    "segment_neighbours": 2,      # channels on either side used as the reference
    "segment_consistency": 0.7,   # share of a stretch's spots shifted the same way
    "min_signal": 20,             # no tissue calls: neighbourhood median depth to be used
    "z_local": 3.5,
    "min_component": 3,
}


def nan_median_filter(grid: np.ndarray, half: int, min_used: int) -> np.ndarray:
    """Median over a (2*half+1)^2 window ignoring NaN; NaN where too few values."""
    from numpy.lib.stride_tricks import sliding_window_view

    padded = np.pad(grid, half, mode="constant", constant_values=np.nan)
    windows = sliding_window_view(padded, (2 * half + 1, 2 * half + 1))
    flat = windows.reshape(grid.shape[0], grid.shape[1], -1)
    n = np.isfinite(flat).sum(axis=2)
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            med = np.nanmedian(flat, axis=2)
    med[n < min_used] = np.nan
    return med


def _mad_scale(x: np.ndarray) -> float:
    x = x[np.isfinite(x)]
    if len(x) < 3:
        return 0.0
    return float(1.4826 * np.median(np.abs(x - np.median(x))))


def _best_segment(values: np.ndarray, min_len: int):
    """Stretch of consecutive finite values with the most extreme mean / SE.

    Returns (start, end inclusive, mean, n) over positions of `values`; NaN
    positions break a stretch only in that they are not counted.
    """
    idx = np.flatnonzero(np.isfinite(values))
    if len(idx) < min_len:
        return None
    v = values[idx]
    csum = np.concatenate([[0.0], np.cumsum(v)])
    n = len(v)
    best = None
    for a in range(n - min_len + 1):
        lengths = np.arange(min_len, n - a + 1)
        sums = csum[a + lengths] - csum[a]
        stat = np.abs(sums) / np.sqrt(lengths)
        k = int(np.argmax(stat))
        if best is None or stat[k] > best[0]:
            best = (float(stat[k]), a, a + int(lengths[k]) - 1, float(sums[k] / lengths[k]),
                    int(lengths[k]))
    stat, a, b, mean, length = best
    return int(idx[a]), int(idx[b]), mean, length, stat


def usable_spots(spots: pd.DataFrame, *, depth_col: str = "fragments", window: int = 3,
                 min_used: int = 6, min_signal: float = 20.0) -> np.ndarray:
    """Spots that take part in artifact estimation.

    Under tissue when the table has tissue calls; otherwise the spots whose
    neighbourhood carries signal (median depth around them >= min_signal), so
    that the empty part of an array does not vote.
    """
    if spots["in_tissue"].notna().any():
        return spots["in_tissue"].fillna(0).to_numpy() > 0
    n_rows, n_cols = grid_shape(spots)
    r = spots["array_row"].to_numpy()
    c = spots["array_col"].to_numpy()
    depth = np.full((n_rows, n_cols), np.nan)
    depth[r, c] = spots[depth_col].fillna(0).to_numpy(dtype=float)
    local = nan_median_filter(depth, window, min_used)
    return np.nan_to_num(local, nan=0.0)[r, c] >= min_signal


def channel_differential(Z: np.ndarray, k: int, clip: float) -> np.ndarray:
    """Residual of every line (row of Z) relative to its neighbouring lines.

    D[i] = clip(Z[i]) - median over the k lines on either side of clip(Z), per
    position, rescaled to unit robust spread.  NaN where a spot or all of its
    neighbours are unused.
    """
    import warnings

    Zc = np.clip(Z, -clip, clip)
    n = Z.shape[0]
    D = np.full(Z.shape, np.nan)
    for i in range(n):
        idx = [j for j in range(i - k, i + k + 1) if j != i and 0 <= j < n]
        if not idx:
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            ref = np.nanmedian(Zc[idx], axis=0)
        D[i] = Zc[i] - ref
    scale = _mad_scale(D)
    return D / scale if scale > 0 else D


def detect(spots: pd.DataFrame, *, depth_col: str = "fragments", use: np.ndarray | None = None,
           params: dict | None = None) -> dict:
    """Stripe, segment and local-artifact detection on a spot table.

    use    boolean per spot: which spots take part (default: under tissue when
           the table has tissue calls, else spots whose surroundings have signal).
    Returns {"spots": DataFrame, "stripes": DataFrame, "segments": DataFrame,
             "local": DataFrame, "summary": dict}.
    """
    from scipy import ndimage as ndi

    p = dict(PARAMS)
    p.update(params or {})
    n_rows, n_cols = grid_shape(spots)
    r = spots["array_row"].to_numpy()
    c = spots["array_col"].to_numpy()
    depth = np.zeros((n_rows, n_cols))
    depth[r, c] = spots[depth_col].fillna(0).to_numpy(dtype=float)
    present = np.zeros((n_rows, n_cols), dtype=bool)
    present[r, c] = True

    if use is None:
        use_spot = usable_spots(spots, depth_col=depth_col, window=p["window"],
                                min_used=p["min_used"], min_signal=p["min_signal"])
    else:
        use_spot = np.asarray(use, dtype=bool)
    used = np.zeros((n_rows, n_cols), dtype=bool)
    used[r, c] = use_spot

    L = np.where(used, np.log1p(depth), np.nan)
    background = nan_median_filter(L, p["window"], p["min_used"])
    R = L - background
    scale = _mad_scale(R)
    Z = R / scale if scale > 0 else np.full_like(R, np.nan)

    # ── stripes ──────────────────────────────────────────────────────────────
    records = []
    for axis, n_lines in (("row", n_rows), ("col", n_cols)):
        lines = R if axis == "row" else R.T
        med = np.full(n_lines, np.nan)
        n_used = np.zeros(n_lines, dtype=int)
        for i in range(n_lines):
            v = lines[i][np.isfinite(lines[i])]
            n_used[i] = len(v)
            if len(v) >= p["min_spots"]:
                med[i] = np.median(v)
        between = _mad_scale(med)
        centre = np.nanmedian(med) if np.isfinite(med).any() else 0.0
        for i in range(n_lines):
            rec = {"axis": axis, "index": i, "n_spots": int(n_used[i]),
                   "median_residual": None, "fold_change": None, "z": None,
                   "z_between": None, "status": "insufficient"}
            if np.isfinite(med[i]) and scale > 0:
                se = 1.2533 * scale / math.sqrt(n_used[i])
                z = med[i] / se
                zb = (med[i] - centre) / between if between > 0 else float("inf") * np.sign(med[i])
                fold = math.exp(med[i])
                rec.update(median_residual=float(med[i]), fold_change=float(fold), z=float(z),
                           z_between=float(zb))
                big = fold >= p["min_effect"] or fold <= 1.0 / p["min_effect"]
                if big and abs(z) >= p["z_stripe"] and abs(zb) >= p["z_between"]:
                    rec["status"] = "low" if med[i] < 0 else "high"
                else:
                    rec["status"] = "ok"
            records.append(rec)
    stripes = pd.DataFrame(records)

    # ── partial failures: a stretch of a channel ─────────────────────────────
    seg_records = []
    if scale > 0:
        for axis, n_lines in (("row", n_rows), ("col", n_cols)):
            lines = Z if axis == "row" else Z.T
            resid = R if axis == "row" else R.T
            diff = channel_differential(lines, p["segment_neighbours"], p["z_clip"])
            for i in range(n_lines):
                found = _best_segment(diff[i], p["min_segment"])
                if not found:
                    continue
                a, b, mean_d, length, stat = found
                n_line = int(np.isfinite(diff[i]).sum())
                if stat < p["z_segment"] or length > p["max_segment_fraction"] * n_line:
                    continue
                inside = diff[i][a:b + 1]
                inside = inside[np.isfinite(inside)]
                same_way = float((np.sign(inside) == np.sign(mean_d)).mean())
                if same_way < p["segment_consistency"]:
                    continue
                rest = np.concatenate([diff[i][:a], diff[i][b + 1:]])
                rest = rest[np.isfinite(rest)]
                rest_mean = float(rest.mean()) if len(rest) else 0.0
                if len(rest) >= p["min_segment"] and abs(rest_mean) > 0.5 * abs(mean_d) \
                        and np.sign(rest_mean) == np.sign(mean_d):
                    continue                      # the whole channel is shifted: a stripe
                seg_resid = resid[i][a:b + 1]
                seg_resid = seg_resid[np.isfinite(seg_resid)]
                seg_records.append({
                    "axis": axis, "index": i, "start": a, "end": b, "n_spots": length,
                    "fraction_of_channel": length / n_line if n_line else None,
                    "mean_z": mean_d,
                    "fold_change": float(math.exp(np.median(seg_resid))) if len(seg_resid)
                    else None,
                    "z": stat, "status": "low" if mean_d < 0 else "high"})
    segments = pd.DataFrame(seg_records, columns=["axis", "index", "start", "end", "n_spots",
                                                  "fraction_of_channel", "mean_z", "fold_change",
                                                  "z", "status"])

    # ── per-spot membership ──────────────────────────────────────────────────
    in_stripe = np.zeros((n_rows, n_cols), dtype=bool)
    for rec in records:
        if rec["status"] in ("low", "high"):
            if rec["axis"] == "row":
                in_stripe[rec["index"], :] = True
            else:
                in_stripe[:, rec["index"]] = True
    in_segment = np.zeros((n_rows, n_cols), dtype=bool)
    for rec in seg_records:
        if rec["axis"] == "row":
            in_segment[rec["index"], rec["start"]:rec["end"] + 1] = True
        else:
            in_segment[rec["start"]:rec["end"] + 1, rec["index"]] = True

    # ── local artifacts ──────────────────────────────────────────────────────
    local_id = np.zeros((n_rows, n_cols), dtype=int)
    local_records = []
    if scale > 0:
        outlier = np.isfinite(Z) & (np.abs(Z) >= p["z_local"]) & ~in_stripe & ~in_segment
        for sign, name in ((-1, "low"), (1, "high")):
            labels, n_lab = ndi.label(outlier & (np.sign(Z) == sign), structure=np.ones((3, 3)))
            for k in range(1, n_lab + 1):
                comp = labels == k
                size = int(comp.sum())
                if size < p["min_component"]:
                    continue
                rr, cc = np.nonzero(comp)
                new_id = len(local_records) + 1
                local_id[comp] = new_id
                local_records.append({
                    "id": new_id, "status": name, "n_spots": size,
                    "row_min": int(rr.min()), "row_max": int(rr.max()),
                    "col_min": int(cc.min()), "col_max": int(cc.max()),
                    "mean_z": float(Z[comp].mean()),
                    "fold_change": float(math.exp(R[comp].mean()))})
    local = pd.DataFrame(local_records, columns=["id", "status", "n_spots", "row_min", "row_max",
                                                 "col_min", "col_max", "mean_z", "fold_change"])

    out = spots[["barcode", "array_row", "array_col"]].copy()
    out["stripe_used"] = used[r, c].astype(int)
    out["depth_background"] = np.expm1(background[r, c])
    out["depth_residual"] = R[r, c]
    out["depth_residual_z"] = Z[r, c]
    out["in_stripe"] = in_stripe[r, c].astype(int)
    out["in_segment"] = in_segment[r, c].astype(int)
    out["local_artifact"] = local_id[r, c]

    flagged = stripes[stripes["status"].isin(["low", "high"])]
    summary = {
        "params": p,
        "spots_used": int(used.sum()),
        "residual_scale_log": scale,
        "stripes_flagged": int(len(flagged)),
        "stripes_low": int((flagged["status"] == "low").sum()),
        "stripes_high": int((flagged["status"] == "high").sum()),
        "channels_tested": int((stripes["status"] != "insufficient").sum()),
        "segments_flagged": int(len(segments)),
        "local_artifacts": int(len(local)),
        "spots_in_stripes": int((in_stripe & used).sum()),
        "spots_in_segments": int((in_segment & used).sum()),
        "spots_in_local_artifacts": int((local_id > 0).sum()),
        "flagged": flagged[["axis", "index", "status", "fold_change", "z"]].to_dict("records"),
    }
    return {"spots": out, "stripes": stripes, "segments": segments, "local": local,
            "summary": summary, "residual": R, "background": background}
