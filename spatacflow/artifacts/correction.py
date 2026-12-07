"""Channel-effect model: estimate and, where it is safe, correct.

Unique fragments Y in the spot at row i, column j are modelled as negative
binomial with mean mu_ij and dispersion theta (variance mu + mu^2 / theta):

    log mu_ij = alpha + r_i + c_j + f(x_i, y_j) + beta' X_ij

    r_i, c_j     effect of the row channel and of the column channel
    f            a smooth surface over the array (tensor-product cubic
                 B-splines): tissue, cell density, anything that changes
                 gradually.  A channel effect is what is left once a smooth
                 surface has had its say, so a tissue edge is not a channel.
    X            optional covariates measured per spot: tissue coverage of the
                 spot and nuclei under it (when the image step provided them)

Estimation is penalised maximum likelihood by iteratively reweighted least
squares:

  * a ridge penalty on r and c (artifact.ridge) keeps channels with few usable
    spots near zero instead of fitting noise;
  * a second-difference penalty on the spline coefficients controls the
    smoothness of f; its weight is chosen by AIC over a small grid;
  * theta is estimated by maximum likelihood, alternating with the mean.

A smooth change from channel to channel can be written either as channel
effects or as part of f, so only the part of a channel effect that its
neighbours do not share is identified.  That part is what is reported: from
the fitted effect of a channel the median of the `window` channels on either
side is subtracted (a median, so that a dead neighbour does not move it), and
the matching linear map is applied to the covariance.  Channels closer than
`window` to the edge of the array have neighbours on one side only; they are
marked one_sided and need a larger fold change before anything is applied.

Spots the model cannot explain (dropped spots, debris: Pearson residual beyond
`outlier_z`) are given zero weight and the model is fitted again, so that a few
bad spots do not turn into a channel effect.

Every channel gets an effect, a standard error (from the penalised information
matrix, inflated by the Pearson dispersion when the fit is over-dispersed), a
z-score and a confidence, 2 * Phi(|z|) - 1.  Effects are centred on the median
channel of their axis, so 1.0 means "like a typical channel".

What is done with the estimates

  * An effect is applied only when its confidence reaches
    artifact.min_confidence and the fold change is at least `min_fold`.
  * A channel whose efficiency is below `mask_below` is masked, not corrected:
    dividing by 0.05 does not bring back fragments that were never captured, it
    multiplies noise by 20.
  * The correction is a size factor per spot (efficiency of its row x
    efficiency of its column).  `adjusted_fragments` = fragments / factor is
    written next to the observed count.  No fragment is created, moved or
    removed, and the fragment file is never touched; downstream steps use the
    factor as an offset or weight if asked to.

With method "robust" the factors come from the two-sided median estimator of
artifacts/channel_qc.py instead of this model.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from spatacflow.utils.spots import grid_shape

MIN_FOLD = 1.2            # smallest fold change that is applied
MIN_FOLD_ONE_SIDED = 2.0  # ... for channels with neighbours on one side only
DETREND_WINDOW = 3        # channels on either side a channel is compared with
OUTLIER_Z = 4.0           # Pearson residual beyond which a spot is left out
MASK_BELOW = 0.10         # efficiency below which a channel is masked
SMOOTH_GRID = (0.1, 1.0, 10.0, 100.0)


def bspline_basis(x: np.ndarray, n_basis: int, lo: float, hi: float) -> np.ndarray:
    """Clamped cubic B-spline basis with equally spaced knots (rows sum to 1)."""
    from scipy.interpolate import BSpline

    n_basis = max(4, int(n_basis))
    k = 3
    if hi <= lo:
        hi = lo + 1.0
    inner = np.linspace(lo, hi, n_basis - k + 1)
    t = np.concatenate([[lo] * k, inner, [hi] * k])
    xc = np.clip(x.astype(float), lo, hi)
    B = BSpline.design_matrix(xc, t, k, extrapolate=False).toarray()
    return B


def _difference_penalty(n: int, order: int = 2) -> np.ndarray:
    D = np.diff(np.eye(n), n=order, axis=0)
    return D.T @ D


def nb_theta_ml(y: np.ndarray, mu: np.ndarray, lo: float = 0.02, hi: float = 1e4) -> float:
    """Maximum-likelihood NB dispersion theta for given means."""
    from scipy.optimize import minimize_scalar
    from scipy.special import gammaln

    def nll(log_theta):
        th = math.exp(log_theta)
        ll = (gammaln(y + th) - gammaln(th) + th * math.log(th) + y * np.log(mu + 1e-300)
              - (th + y) * np.log(th + mu))
        return -float(ll.sum())

    res = minimize_scalar(nll, bounds=(math.log(lo), math.log(hi)), method="bounded")
    return float(math.exp(res.x))


def nb_deviance(y: np.ndarray, mu: np.ndarray, theta: float) -> float:
    with np.errstate(divide="ignore", invalid="ignore"):
        t1 = np.where(y > 0, y * np.log(y / mu), 0.0)
        t2 = (y + theta) * np.log((y + theta) / (mu + theta))
    return float(2.0 * (t1 - t2).sum())


def penalised_nb(X, y: np.ndarray, P: np.ndarray, *, theta: float | None = None,
                 weights: np.ndarray | None = None, max_iter: int = 60,
                 tol: float = 1e-7) -> dict:
    """Penalised NB regression with log link by IRLS.

    X is a scipy sparse (or dense) design matrix, P the penalty matrix.  When
    theta is None it is estimated, alternating with the coefficients.
    """
    from scipy import sparse

    X = sparse.csr_matrix(X)
    n, p = X.shape
    beta = np.zeros(p)
    pw = np.ones(n) if weights is None else np.asarray(weights, dtype=float)
    kept = pw > 0
    # start: constant model on the unpenalised directions via a light ridge
    eta = np.full(n, math.log(max(y.mean(), 1e-3)))
    estimate_theta = theta is None
    th = 10.0 if estimate_theta else float(theta)
    ridge0 = 1e-8 * np.eye(p)
    converged = False
    dev_old = None
    for outer in range(6 if estimate_theta else 1):
        for it in range(max_iter):
            mu = np.exp(np.clip(eta, -30, 30))
            w = pw * mu / (1.0 + mu / th)
            z = eta + (y - mu) / np.maximum(mu, 1e-10)
            XtW = X.T.multiply(w).tocsr()
            A = (XtW @ X).toarray() + P + ridge0
            rhs = XtW @ z
            try:
                new_beta = np.linalg.solve(A, rhs)
            except np.linalg.LinAlgError:
                new_beta = np.linalg.lstsq(A, rhs, rcond=None)[0]
            # step halving on the penalised deviance
            def objective(b):
                m = np.exp(np.clip(X @ b, -30, 30))
                return nb_deviance(y[kept], m[kept], th) + float(b @ P @ b)
            obj_new = objective(new_beta)
            if dev_old is not None:
                step = 1.0
                while obj_new > dev_old + 1e-8 * abs(dev_old) and step > 1e-3:
                    step *= 0.5
                    cand = beta + step * (new_beta - beta)
                    obj_new = objective(cand)
                    if obj_new <= dev_old + 1e-8 * abs(dev_old):
                        new_beta = cand
                        break
            change = float(np.max(np.abs(new_beta - beta))) if it else float("inf")
            beta = new_beta
            eta = X @ beta
            if dev_old is not None and abs(dev_old - obj_new) <= tol * (abs(obj_new) + 0.1) \
                    and change < 1e-4:
                converged = True
                dev_old = obj_new
                break
            dev_old = obj_new
        if not estimate_theta:
            break
        mu = np.exp(np.clip(eta, -30, 30))
        new_th = nb_theta_ml(y[kept], mu[kept])
        if abs(math.log(new_th / th)) < 0.02:
            th = new_th
            break
        th = new_th
        dev_old = None
    mu = np.exp(np.clip(eta, -30, 30))
    w = pw * mu / (1.0 + mu / th)
    XtW = X.T.multiply(w).tocsr()
    XtWX = (XtW @ X).toarray()
    cov = np.linalg.pinv(XtWX + P + ridge0)
    edf = float(np.trace(cov @ XtWX))
    dev = nb_deviance(y[kept], mu[kept], th)
    pearson = float((((y - mu) ** 2) / (mu + mu ** 2 / th))[kept].sum())
    phi = pearson / max(int(kept.sum()) - edf, 1.0)
    return {"beta": beta, "cov": cov, "mu": mu, "theta": th, "deviance": dev, "edf": edf,
            "aic": dev + 2.0 * edf, "pearson_dispersion": phi, "converged": converged, "n": n}


def fit_channel_model(spots: pd.DataFrame, *, depth_col: str = "fragments",
                      use: np.ndarray | None = None, n_basis: int = 6, ridge: float = 1.0,
                      covariates: list[str] | None = None, min_spots: int = 5,
                      smooth_grid=SMOOTH_GRID, window: int = DETREND_WINDOW,
                      outlier_z: float = OUTLIER_Z) -> dict:
    """Fit the channel model on the used spots of an array.

    use    spots that take part (default: under tissue when there are tissue
           calls, else the spots whose surroundings carry signal).
    Returns per-channel estimates, per-spot fitted values and the fit summary.
    """
    from scipy import sparse

    from spatacflow.artifacts.stripe_detection import usable_spots

    n_rows, n_cols = grid_shape(spots)
    if use is None:
        use = usable_spots(spots, depth_col=depth_col)
    use = np.asarray(use, dtype=bool)
    sub = spots.loc[use]
    if len(sub) < max(50, 4 * (n_basis ** 2) // 3):
        raise ValueError(f"only {len(sub)} usable spots: too few to fit the channel model")
    y = sub[depth_col].fillna(0).to_numpy(dtype=float)
    r = sub["array_row"].to_numpy()
    c = sub["array_col"].to_numpy()
    n = len(sub)

    R = sparse.csr_matrix((np.ones(n), (np.arange(n), r)), shape=(n, n_rows))
    C = sparse.csr_matrix((np.ones(n), (np.arange(n), c)), shape=(n, n_cols))
    Bx = bspline_basis(c, n_basis, 0, n_cols - 1)
    By = bspline_basis(r, n_basis, 0, n_rows - 1)
    kx, ky = Bx.shape[1], By.shape[1]
    B = (By[:, :, None] * Bx[:, None, :]).reshape(n, ky * kx)      # index: ky * kx

    cov_names, cov_cols = [], []
    for name in covariates or []:
        if name not in sub.columns:
            continue
        v = sub[name].to_numpy(dtype=float)
        if not np.isfinite(v).all() or np.nanstd(v) < 1e-9:
            continue
        cov_names.append(name)
        cov_cols.append((v - v.mean()) / v.std())
    Xc = np.column_stack(cov_cols) if cov_cols else np.zeros((n, 0))

    X = sparse.hstack([R, C, sparse.csr_matrix(B), sparse.csr_matrix(Xc)], format="csr")
    p_row, p_col, p_s, p_x = n_rows, n_cols, ky * kx, Xc.shape[1]
    Sx = _difference_penalty(kx)
    Sy = _difference_penalty(ky)
    S = np.kron(Sy, np.eye(kx)) + np.kron(np.eye(ky), Sx)

    def penalty(lam_s):
        P = np.zeros((X.shape[1], X.shape[1]))
        P[:p_row, :p_row] = ridge * np.eye(p_row)
        P[p_row:p_row + p_col, p_row:p_row + p_col] = ridge * np.eye(p_col)
        a = p_row + p_col
        P[a:a + p_s, a:a + p_s] = lam_s * S + 1e-6 * np.eye(p_s)
        return P

    best = None
    theta = None
    tried = []
    for lam in smooth_grid:
        fit = penalised_nb(X, y, penalty(lam), theta=theta)
        if theta is None:
            theta = fit["theta"]                 # estimated once, on the first fit
        tried.append({"smooth_penalty": lam, "aic": fit["aic"], "edf": fit["edf"]})
        if best is None or fit["aic"] < best[1]["aic"]:
            best = (lam, fit)
    lam, fit = best
    fit = penalised_nb(X, y, penalty(lam), theta=None)     # final fit, theta re-estimated
    spot_weight = np.ones(n)
    for _ in range(3):                                     # leave out spots it cannot explain
        mu0 = fit["mu"]
        pr = (y - mu0) / np.sqrt(mu0 + mu0 ** 2 / fit["theta"])
        new_weight = (np.abs(pr) <= outlier_z).astype(float)
        if new_weight.sum() < 0.5 * n or np.array_equal(new_weight, spot_weight):
            break
        spot_weight = new_weight
        fit = penalised_nb(X, y, penalty(lam), theta=None, weights=spot_weight)
    beta, cov = fit["beta"], fit["cov"]
    inflate = math.sqrt(max(1.0, fit["pearson_dispersion"]))

    channels = []
    row_n = np.bincount(r, weights=spot_weight, minlength=n_rows).astype(int)
    col_n = np.bincount(c, weights=spot_weight, minlength=n_cols).astype(int)
    for axis, offset, count, n_used in (("row", 0, n_rows, row_n),
                                        ("col", p_row, n_cols, col_n)):
        assessed = n_used >= min_spots
        eff, eff_cov, one_sided = detrend_effects(
            beta[offset:offset + count], cov[offset:offset + count, offset:offset + count],
            assessed, window)
        se = np.sqrt(np.clip(np.diag(eff_cov), 0, None)) * inflate
        centre = 0.0
        for i in range(count):
            e = float(eff[i] - centre)
            s = float(se[i])
            z = e / s if s > 0 else 0.0
            conf = math.erf(abs(z) / math.sqrt(2.0))          # 2*Phi(|z|) - 1
            channels.append({
                "axis": axis, "index": i, "n_spots": int(n_used[i]),
                "assessed": int(assessed[i]), "one_sided": int(one_sided[i]),
                "effect_log": e if assessed[i] else float("nan"),
                "se": s if assessed[i] else float("nan"),
                "z": z if assessed[i] else float("nan"),
                "confidence": conf if assessed[i] else float("nan"),
                "efficiency": math.exp(e) if assessed[i] else float("nan"),
            })
    channels = pd.DataFrame(channels)

    fitted = np.full(len(spots), np.nan)
    fitted[np.flatnonzero(use)] = fit["mu"]
    resid = np.full(len(spots), np.nan)
    mu = fit["mu"]
    resid[np.flatnonzero(use)] = (y - mu) / np.sqrt(mu + mu ** 2 / fit["theta"])
    outlier = np.zeros(len(spots), dtype=int)
    outlier[np.flatnonzero(use)] = (spot_weight == 0).astype(int)
    a = p_row + p_col
    smooth = np.full(len(spots), np.nan)
    smooth[np.flatnonzero(use)] = B @ beta[a:a + p_s]
    summary = {
        "model": "negative binomial, log link: row + column + smooth surface"
                 + (" + " + " + ".join(cov_names) if cov_names else ""),
        "spots_used": int(n), "spots_left_out_as_outliers": int((spot_weight == 0).sum()),
        "theta": fit["theta"], "deviance": fit["deviance"],
        "effective_df": fit["edf"], "aic": fit["aic"],
        "pearson_dispersion": fit["pearson_dispersion"],
        "se_inflation": inflate, "converged": bool(fit["converged"]),
        "ridge": ridge, "smooth_penalty": lam, "smooth_basis_per_axis": int(n_basis),
        "smooth_penalty_search": tried,
        "covariates": {name: float(beta[a + p_s + k]) for k, name in enumerate(cov_names)},
    }
    return {"channels": channels, "fitted": fitted, "pearson_residual": resid,
            "smooth_log": smooth, "outlier": outlier, "summary": summary}


def detrend_effects(effects: np.ndarray, cov: np.ndarray, assessed: np.ndarray,
                    window: int = DETREND_WINDOW, extreme_fold: float = 3.0):
    """Channel effects relative to the neighbouring channels.

    effect_i - median(effects of the nearest `window` usable channels on either
    side).  A channel that is itself far off (beyond `extreme_fold`) is not used
    as a reference for others, so two dead channels next to each other do not
    make their healthy neighbour look enriched; which channels are far off is
    found by repeating the comparison a few times.  The covariance uses the same
    comparison with a mean in place of the median (a linear map), which removes
    the weakly identified common level and trend from the standard errors.
    Returns (effects, covariance, one_sided).
    """
    n = len(effects)
    limit = math.log(extreme_fold)
    extreme = np.zeros(n, dtype=bool)
    out = np.zeros(n)
    M = np.eye(n)
    one_sided = np.zeros(n, dtype=bool)
    for _ in range(4):
        out = np.zeros(n)
        M = np.eye(n)
        usable = assessed & ~extreme
        for i in range(n):
            before = [j for j in range(i - 1, -1, -1) if usable[j]][:window]
            after = [j for j in range(i + 1, n) if usable[j]][:window]
            # neighbours further than 2 * window away say little about this channel
            before = [j for j in before if i - j <= 2 * window]
            after = [j for j in after if j - i <= 2 * window]
            one_sided[i] = len(before) < window or len(after) < window
            nb = before + after
            if not nb:
                one_sided[i] = True
                continue
            out[i] = effects[i] - np.median(effects[nb])
            M[i, nb] -= 1.0 / len(nb)
        new_extreme = assessed & (np.abs(out) > limit)
        if np.array_equal(new_extreme, extreme):
            break
        extreme = new_extreme
    return out, M @ cov @ M.T, one_sided


def decide(channels: pd.DataFrame, *, min_confidence: float = 0.95, min_fold: float = MIN_FOLD,
           mask_below: float = MASK_BELOW,
           min_fold_one_sided: float = MIN_FOLD_ONE_SIDED) -> pd.DataFrame:
    """Add `action` to a channel table: none, corrected or masked."""
    ch = channels.copy()
    eff = ch["efficiency"].to_numpy(dtype=float)
    conf = ch["confidence"].to_numpy(dtype=float)
    confident = np.isfinite(conf) & (conf >= min_confidence)
    need = np.full(len(ch), min_fold)
    if "one_sided" in ch.columns:
        need = np.where(ch["one_sided"].fillna(0).to_numpy() > 0, min_fold_one_sided, min_fold)
    big = np.isfinite(eff) & ((eff >= need) | (eff <= 1.0 / need))
    action = np.where(confident & big, "corrected", "none").astype(object)
    action[confident & np.isfinite(eff) & (eff < mask_below)] = "masked"
    ch["action"] = action
    ch["applied_efficiency"] = np.where(action == "corrected", eff, 1.0)
    return ch


def spot_factors(spots: pd.DataFrame, channels: pd.DataFrame, *,
                 depth_col: str = "fragments") -> pd.DataFrame:
    """Per-spot size factors from a decided channel table."""
    rows = channels[channels["axis"] == "row"].set_index("index")
    cols = channels[channels["axis"] == "col"].set_index("index")
    r = spots["array_row"].to_numpy()
    c = spots["array_col"].to_numpy()
    out = spots[["barcode", "array_row", "array_col"]].copy()
    out["fragments"] = spots[depth_col].fillna(0).to_numpy()
    out["row_efficiency"] = rows["efficiency"].reindex(r).to_numpy()
    out["col_efficiency"] = cols["efficiency"].reindex(c).to_numpy()
    out["row_confidence"] = rows["confidence"].reindex(r).to_numpy()
    out["col_confidence"] = cols["confidence"].reindex(c).to_numpy()
    out["row_action"] = rows["action"].reindex(r).to_numpy()
    out["col_action"] = cols["action"].reindex(c).to_numpy()
    factor = rows["applied_efficiency"].reindex(r).to_numpy() \
        * cols["applied_efficiency"].reindex(c).to_numpy()
    masked = (out["row_action"].to_numpy() == "masked") | (out["col_action"].to_numpy() == "masked")
    out["size_factor"] = factor
    out["masked"] = masked.astype(int)
    out["adjusted_fragments"] = np.where(masked, np.nan, out["fragments"] / factor)
    return out
