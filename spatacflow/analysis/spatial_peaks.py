"""Spatially variable features: Moran's I with artifact-aware screening.

Moran's I of every feature is computed on the graph that joins every analysed
spot to the spots within analysis.spatial_radius array steps (2 by default: a
5 × 5 window; with sparse counts a wider window finds broad patterns that direct
neighbours alone miss, a radius of 1 keeps the finest structure) and
standardised with the randomisation variance.  P-values come
from a permutation null pooled over features seen in a similar number of spots
(analysis.spatial_permutations shufflings of the spots, 50 by default), followed
by Benjamini-Hochberg across features.  The normal approximation
(spatial_permutations: 0) is only safe for features present in many spots: for a
peak seen in five spots one chance pair of neighbours gives z > 10.

Values are depth-normalised on the linear scale (count / spot depth).  A channel
that loses or gains fragments scales every feature of its spots by the same
factor, so on this scale its effect cancels in expectation; a log or binarised
scale would turn the depth difference into apparent spatial structure of every
feature.

What normalisation cannot remove (leakage along a channel, locally contaminated
spots, a channel whose composition differs) is screened for.  Each spatially
variable feature gets a `screen` verdict; nothing is deleted:

    pass               no sign that the pattern follows the array
    channel_dependent  no longer significant once the spots on flagged rows and
                       columns are left out: the pattern lives on those channels
    anisotropic        autocorrelated along rows but not along columns, or the
                       reverse: a stripe, which tissue rarely produces unless a
                       boundary happens to run along the array
    factor_correlated  follows the channel correction factors of Module 4.4

The verdicts are prompts to look at a feature, not proof of an artifact.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse, stats

from spatacflow.analysis.differential import bh_adjust
from spatacflow.utils import spots as sp

SCREEN_PARAMS = {
    "alpha": 0.05,              # FDR for calling a feature spatially variable
    "min_i": 0.02,              # and a minimum effect size
    "anisotropy": 0.6,          # |I_row − I_col| / (|I_row| + |I_col|) above this ...
    "min_directional_i": 0.05,  # ... with the stronger direction at least this
    "factor_corr": 0.3,         # |Pearson r| with the log channel factor
}


def directional_graphs(spots: pd.DataFrame, mask: np.ndarray, *, radius: int = 1):
    """(neighbourhood, along-row, along-column) graphs among the spots selected by mask.

    The neighbourhood graph joins every spot to the spots within `radius` array
    steps (radius 1: the eight touching spots); the two directional graphs always
    join direct neighbours only.
    """
    mask = np.asarray(mask, dtype=bool)
    idx = np.flatnonzero(mask)
    n_rows, n_cols = sp.grid_shape(spots)
    grid = np.full((n_rows, n_cols), -1, dtype=np.int64)
    sub = spots.iloc[idx]
    grid[sub["array_row"].to_numpy(), sub["array_col"].to_numpy()] = np.arange(len(idx))

    def graph(steps):
        rows, cols = [], []
        for dr, dc in steps:
            if dc < 0:
                a, b = grid[:n_rows - dr, -dc:], grid[dr:, :n_cols + dc]
            else:
                a, b = grid[:n_rows - dr, :n_cols - dc], grid[dr:, dc:]
            ok = (a >= 0) & (b >= 0)
            rows.append(a[ok])
            cols.append(b[ok])
        r, c = np.concatenate(rows), np.concatenate(cols)
        m = sparse.coo_matrix((np.ones(len(r)), (r, c)), shape=(len(idx), len(idx)))
        return (m + m.T).tocsr()

    radius = max(int(radius), 1)
    window = [(dr, dc) for dr in range(radius + 1) for dc in range(-radius, radius + 1)
              if dr > 0 or dc > 0]
    return graph(window), graph([(0, 1)]), graph([(1, 0)])


def morans_i_features(X, W, *, chunk: int = 4000) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Moran's I, z-score and one-sided p-value of every column of X on graph W.

    Uses the randomisation variance (Cliff & Ord), with each feature's kurtosis.
    Features without variance, and graphs without edges, give NaN.
    """
    X = sparse.csc_matrix(X, dtype=np.float64)
    W = sparse.csr_matrix(W, dtype=np.float64)
    n, p = X.shape
    I = np.full(p, np.nan)
    z = np.full(p, np.nan)
    pv = np.full(p, np.nan)
    S0 = float(W.sum())
    if S0 <= 0 or n < 5:
        return I, z, pv
    deg = np.asarray(W.sum(axis=1)).ravel()
    S1 = 2.0 * S0                                   # binary symmetric weights
    S2 = 4.0 * float(np.sum(deg ** 2))
    EI = -1.0 / (n - 1)
    for lo in range(0, p, chunk):
        Xc = X[:, lo:lo + chunk]
        s1 = np.asarray(Xc.sum(axis=0)).ravel()
        x2 = Xc.copy()
        x2.data = x2.data ** 2
        s2 = np.asarray(x2.sum(axis=0)).ravel()
        x3 = Xc.copy()
        x3.data = x3.data ** 3
        s3 = np.asarray(x3.sum(axis=0)).ravel()
        x2.data = x2.data ** 2
        s4 = np.asarray(x2.sum(axis=0)).ravel()
        m = s1 / n
        zz = s2 - n * m ** 2
        cross = np.asarray(Xc.multiply(W @ Xc).sum(axis=0)).ravel()
        dx = np.asarray(Xc.T @ deg).ravel()
        zwz = cross - 2.0 * m * dx + m ** 2 * S0
        ok = zz > 1e-12 * np.maximum(s2, 1e-300)
        with np.errstate(divide="ignore", invalid="ignore"):
            i_val = np.where(ok, (n / S0) * zwz / zz, np.nan)
            m4 = s4 - 4 * m * s3 + 6 * m ** 2 * s2 - 3 * n * m ** 4
            kurt = np.where(ok, (m4 / n) / (zz / n) ** 2, np.nan)
            var = (n * ((n * n - 3 * n + 3) * S1 - n * S2 + 3 * S0 ** 2)
                   - kurt * ((n * n - n) * S1 - 2 * n * S2 + 6 * S0 ** 2)) \
                / ((n - 1) * (n - 2) * (n - 3) * S0 ** 2) - EI ** 2
            z_val = np.where(ok & (var > 0), (i_val - EI) / np.sqrt(var), np.nan)
        I[lo:lo + chunk] = i_val
        z[lo:lo + chunk] = z_val
        pv[lo:lo + chunk] = stats.norm.sf(z_val)
    return I, z, pv


def strata_by_detection(n_spots: np.ndarray, *, min_size: int = 2000) -> np.ndarray:
    """Stratum of every feature: features seen in a similar number of spots.

    Consecutive detection counts are merged until a stratum holds at least
    min_size features, so the sparse end (where the null distribution changes
    quickly with the count) gets one stratum per count.
    """
    n_spots = np.asarray(n_spots)
    values, counts = np.unique(n_spots, return_counts=True)
    stratum_of_value = np.zeros(len(values), dtype=np.int64)
    current, held = 0, 0
    for i, c in enumerate(counts):
        stratum_of_value[i] = current
        held += int(c)
        if held >= min_size:
            current, held = current + 1, 0
    if held and current > 0:                      # a short tail joins the stratum before it
        stratum_of_value[stratum_of_value == current] = current - 1
    return stratum_of_value[np.searchsorted(values, n_spots)]


def pooled_permutation_pvalues(X, W, z_observed: np.ndarray, n_spots: np.ndarray, *,
                               permutations: int = 50, min_stratum: int = 2000,
                               seed: int = 0) -> np.ndarray:
    """One-sided p-values of Moran's I against a permutation null pooled over features.

    A feature seen in a handful of spots has a strongly skewed null: most
    shufflings give no adjacent pair at all, a few give one and with it a z-score
    above 10, so the normal approximation calls about as many of these features
    spatially variable as have a chance pair.  Shuffling the spots gives one null
    z-score per feature; pooling them over the features of a stratum (similar
    number of spots with signal) gives permutations × stratum-size null values,
    enough resolution for multiple testing across tens of thousands of features.
    """
    rng = np.random.default_rng(seed)
    X = sparse.csr_matrix(X, dtype=np.float64)
    strata = strata_by_detection(n_spots, min_size=min_stratum)
    n_strata = int(strata.max()) + 1 if len(strata) else 0
    order = np.argsort(strata, kind="stable")
    bounds = np.searchsorted(strata[order], np.arange(n_strata + 1))
    null = np.empty((permutations, X.shape[1]))
    for b in range(permutations):
        _, z_perm, _ = morans_i_features(X[rng.permutation(X.shape[0])], W)
        null[b] = z_perm
    pv = np.full(X.shape[1], np.nan)
    for s in range(n_strata):
        members = order[bounds[s]:bounds[s + 1]]
        pool = null[:, members].ravel()
        pool = np.sort(pool[np.isfinite(pool)])
        if not len(pool):
            continue
        pv[members] = empirical_pvalues(z_observed[members], pool)
    return pv


TAIL_SIZE = 250             # null values the tail is fitted to
MIN_EXCEEDANCES = 10        # fewer null values above an observation: use the fitted tail


def empirical_pvalues(z: np.ndarray, null_sorted: np.ndarray) -> np.ndarray:
    """P(null ≥ z) from a sorted null sample, with a fitted tail beyond its reach.

    Where at least MIN_EXCEEDANCES null values exceed an observation the p-value is
    the empirical one, (exceedances + 1) / (N + 1).  Further out the null sample
    cannot resolve p-values small enough for multiple testing, so the largest
    TAIL_SIZE null values are fitted with a generalised Pareto distribution
    (Knijnenburg et al. 2009) and the tail is extrapolated.  A fitted shape below
    zero would bound the tail and give p = 0, so the shape is kept at zero or above
    (an exponential tail at the least), which errs on the conservative side.
    """
    z = np.asarray(z, dtype=float)
    n = len(null_sorted)
    ge = n - np.searchsorted(null_sorted, z, side="left")
    p = (ge + 1.0) / (n + 1.0)
    n_tail = int(min(TAIL_SIZE, n // 20))
    far = np.isfinite(z) & (ge < MIN_EXCEEDANCES)
    if n_tail >= 30 and far.any():
        threshold = null_sorted[n - n_tail - 1]
        excess = null_sorted[n - n_tail:] - threshold
        excess = excess[excess > 0]
        if len(excess) >= 20:
            shape, scale = 0.0, float(excess.mean())
            try:
                fitted_shape, _, fitted_scale = stats.genpareto.fit(excess, floc=0)
                if np.isfinite(fitted_shape) and np.isfinite(fitted_scale) and fitted_scale > 0 \
                        and 0.0 < fitted_shape < 1.0:
                    shape, scale = float(fitted_shape), float(fitted_scale)
            except (ValueError, RuntimeError, FloatingPointError):
                pass
            beyond = far & (z > threshold)
            tail = (len(excess) / n) * stats.genpareto.sf(z[beyond] - threshold, shape,
                                                          scale=scale)
            # never below what the fit says, never above the empirical value
            p[beyond] = np.minimum(p[beyond], np.maximum(tail, np.finfo(float).tiny))
    return np.where(np.isfinite(z), p, np.nan)


def test_features(X, W, *, permutations: int = 50, seed: int = 0):
    """(Moran's I, z, p) of every column of X; p from the pooled permutation null,
    or from the normal approximation when permutations is 0."""
    I, z, pv = morans_i_features(X, W)
    if permutations > 0 and np.isfinite(z).any():
        n_spots = np.asarray((sparse.csc_matrix(X) != 0).sum(axis=0)).ravel()
        pv = pooled_permutation_pvalues(X, W, z, n_spots, permutations=permutations, seed=seed)
    return I, z, pv


def spatial_features(X, spots: pd.DataFrame, mask: np.ndarray, *, depth: np.ndarray | None = None,
                     names=None, flagged: np.ndarray | None = None,
                     log_factor: np.ndarray | None = None, artifact_aware: bool = True,
                     permutations: int = 50, radius: int = 2, params: dict | None = None,
                     seed: int = 0) -> tuple[pd.DataFrame, dict]:
    """Moran's I of every feature, with the artifact screen.

    X          analysed spots × features (counts); rows follow spots[mask].
    depth      per-spot depth used for normalisation (default: row sums of X).
    flagged    per analysed spot: on a flagged row or column (Module 4).
    log_factor per analysed spot: log of the channel correction factor.
    """
    prm = dict(SCREEN_PARAMS)
    prm.update(params or {})
    X = sparse.csr_matrix(X, dtype=np.float64)
    n, p = X.shape
    names = np.asarray(names if names is not None else np.arange(p))
    d = np.asarray(X.sum(axis=1)).ravel() if depth is None else np.asarray(depth, dtype=float)
    norm = (sparse.diags(np.where(d > 0, 1e4 / np.where(d > 0, d, 1.0), 0.0)) @ X).tocsc()
    W, W_row, W_col = directional_graphs(spots, mask, radius=radius)

    I, z, pv = test_features(norm, W, permutations=permutations, seed=seed)
    padj = bh_adjust(pv)
    table = pd.DataFrame({
        "feature": names,
        "mean": np.asarray(norm.mean(axis=0)).ravel(),
        "frac_spots": np.asarray((X > 0).sum(axis=0)).ravel() / max(n, 1),
        "morans_i": I, "z": z, "pvalue": pv, "padj": padj,
    })
    sv = (padj <= prm["alpha"]) & (I >= prm["min_i"])
    table["spatially_variable"] = sv
    table["screen"] = np.where(sv, "pass", "")
    summary = {"features": int(p), "spots": int(n), "neighbour_pairs": int(W.nnz // 2),
               "radius": int(radius), "spatially_variable": int(sv.sum()), "alpha": prm["alpha"],
               "pvalues": (f"pooled permutation null ({permutations} permutations, fitted tail)"
                           if permutations > 0 else "normal approximation"),
               "artifact_aware": bool(artifact_aware)}
    if not artifact_aware:
        return table, summary

    i_row, _, _ = morans_i_features(norm, W_row)
    i_col, _, _ = morans_i_features(norm, W_col)
    table["morans_i_row"], table["morans_i_col"] = i_row, i_col
    with np.errstate(divide="ignore", invalid="ignore"):
        aniso = (i_row - i_col) / (np.abs(i_row) + np.abs(i_col))
    table["anisotropy"] = aniso
    stripe = sv & (np.abs(aniso) >= prm["anisotropy"]) \
        & (np.fmax(i_row, i_col) >= prm["min_directional_i"])

    dependent = np.zeros(p, dtype=bool)
    if flagged is not None and np.any(flagged) and not np.all(flagged):
        clean = ~np.asarray(flagged, dtype=bool)
        sub_mask = np.zeros(len(spots), dtype=bool)
        sub_mask[np.flatnonzero(np.asarray(mask, dtype=bool))[clean]] = True
        W_clean, _, _ = directional_graphs(spots, sub_mask, radius=radius)
        i_c, _, p_c = test_features(norm[clean], W_clean, permutations=permutations,
                                    seed=seed + 1)
        padj_c = bh_adjust(p_c)
        table["morans_i_clean"], table["padj_clean"] = i_c, padj_c
        dependent = sv & ~((padj_c <= prm["alpha"]) & (i_c >= prm["min_i"]))
        summary["flagged_spots"] = int(np.sum(flagged))
    correlated = np.zeros(p, dtype=bool)
    if log_factor is not None:
        f = np.asarray(log_factor, dtype=float)
        ok = np.isfinite(f)
        if ok.sum() > 10 and np.nanstd(f[ok]) > 0:
            sub = norm[ok]
            fc = f[ok] - f[ok].mean()
            m = np.asarray(sub.mean(axis=0)).ravel()
            sq = sub.copy()
            sq.data = sq.data ** 2
            var = np.asarray(sq.mean(axis=0)).ravel() - m ** 2
            cov = np.asarray(sub.T @ fc).ravel() / ok.sum()
            with np.errstate(divide="ignore", invalid="ignore"):
                r = cov / np.sqrt(np.maximum(var, 0) * np.mean(fc ** 2))
            table["factor_corr"] = r
            correlated = sv & (np.abs(np.nan_to_num(r)) >= prm["factor_corr"])
    screen = np.where(sv, "pass", "").astype(object)
    screen[stripe] = "anisotropic"
    screen[correlated] = "factor_correlated"
    screen[dependent] = "channel_dependent"
    table["screen"] = screen
    summary.update(
        screened_out=int(np.sum(sv & (screen != "pass"))),
        passing=int(np.sum(screen == "pass")),
        channel_dependent=int(dependent.sum()), anisotropic=int(stripe.sum()),
        factor_correlated=int(correlated.sum()), screen_params=prm)
    return table, summary
