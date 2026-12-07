"""Differential accessibility.

Two questions, two units of replication:

rank_features     Which features mark a domain within one sample?  Spots are the
                  observations: Welch's t-test of each group against the rest on
                  depth-normalised, log-transformed counts, computed from sparse
                  group moments.  The p-values describe this one section; spots
                  of one section are not independent replicates of a condition.

pseudobulk_test   Do conditions differ?  Samples (or donors) are the
                  observations: counts are summed per replicate, converted to
                  log2 CPM of a library size that does not follow the changing
                  features (median of ratios), and compared with a moderated t-test:
                  each feature's variance is shrunk towards the variance
                  typical of features of its abundance, and the weight of that
                  prior is estimated from the data (empirical Bayes; Smyth
                  2004, as in limma-trend).  With two or three replicates per
                  condition this is where the power comes from.
                  Without at least two replicates per condition only fold changes
                  are reported.  The pseudobulk count table is written out so that
                  edgeR / DESeq2 can be run on it.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse, special, stats


def bh_adjust(p: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values (NaN stays NaN)."""
    p = np.asarray(p, dtype=float)
    out = np.full(p.shape, np.nan)
    ok = np.isfinite(p)
    m = int(ok.sum())
    if m == 0:
        return out
    order = np.argsort(p[ok])
    ranked = p[ok][order] * m / (np.arange(m) + 1)
    adj = np.minimum.accumulate(ranked[::-1])[::-1]
    res = np.empty(m)
    res[order] = np.minimum(adj, 1.0)
    out[ok] = res
    return out


def normalise(X, size: np.ndarray | None = None, *, scale: float = 1e4, log: bool = True):
    """counts / spot size × scale (optionally log1p) as CSR float64."""
    X = sparse.csr_matrix(X, dtype=np.float64)
    total = np.asarray(X.sum(axis=1)).ravel() if size is None else np.asarray(size, dtype=float)
    f = np.where(total > 0, scale / np.where(total > 0, total, 1.0), 0.0)
    out = (sparse.diags(f) @ X).tocsr()
    if log:
        out.data = np.log1p(out.data)
    return out


def group_moments(X, codes: np.ndarray, n_groups: int):
    """Per-group sum, sum of squares and number of non-zero entries of every feature."""
    G = sparse.csr_matrix((np.ones(len(codes)), (codes, np.arange(len(codes)))),
                          shape=(n_groups, len(codes)))
    X = sparse.csr_matrix(X)
    sq = X.copy()
    sq.data = sq.data ** 2
    nz = X.copy()
    nz.data = np.ones_like(nz.data)
    return (np.asarray((G @ X).todense()), np.asarray((G @ sq).todense()),
            np.asarray((G @ nz).todense()))


def rank_features(X, labels, *, size: np.ndarray | None = None, names=None,
                  min_fraction: float = 0.0, scale: float = 1e4) -> pd.DataFrame:
    """Each group against all other spots, for every feature.

    Returns a long table: group, feature, log2fc, mean_in, mean_out, frac_in,
    frac_out, statistic, pvalue, padj (BH within the group), sorted by group and
    statistic.  mean_* are depth-normalised counts (per `scale`) on the linear
    scale; the test is on their log1p.
    """
    labels = np.asarray(labels)
    values, codes = np.unique(labels, return_inverse=True)
    k, n = len(values), len(labels)
    n_feat = X.shape[1]
    names = np.asarray(names if names is not None else np.arange(n_feat))
    lin = normalise(X, size, scale=scale, log=False)
    logx = lin.copy()
    logx.data = np.log1p(logx.data)
    s_log, ss_log, nnz = group_moments(logx, codes, k)
    s_lin = np.asarray((sparse.csr_matrix((np.ones(n), (codes, np.arange(n))), shape=(k, n))
                        @ lin).todense())
    n_g = np.bincount(codes, minlength=k).astype(float)
    tot_log, tot_ss, tot_lin, tot_nnz = (s_log.sum(0), ss_log.sum(0), s_lin.sum(0), nnz.sum(0))
    depth = np.asarray(sparse.csr_matrix(X).sum(axis=1)).ravel() if size is None else np.asarray(size)
    # half a count in a spot of median depth: keeps fold changes of rare features finite
    prior = 0.5 * scale / max(float(np.median(depth)), 1.0)

    parts = []
    for g in range(k):
        n1, n0 = n_g[g], n - n_g[g]
        if n1 < 2 or n0 < 2:
            continue
        m1, m0 = s_log[g] / n1, (tot_log - s_log[g]) / n0
        v1 = np.maximum(ss_log[g] / n1 - m1 ** 2, 0) * n1 / (n1 - 1)
        v0 = np.maximum((tot_ss - ss_log[g]) / n0 - m0 ** 2, 0) * n0 / (n0 - 1)
        se2 = v1 / n1 + v0 / n0
        with np.errstate(divide="ignore", invalid="ignore"):
            t = np.where(se2 > 0, (m1 - m0) / np.sqrt(se2), 0.0)
            df = np.where(se2 > 0, se2 ** 2 / ((v1 / n1) ** 2 / (n1 - 1)
                                               + (v0 / n0) ** 2 / (n0 - 1) + 1e-300), 1.0)
        p = 2.0 * stats.t.sf(np.abs(t), np.maximum(df, 1.0))
        mean_in, mean_out = s_lin[g] / n1, (tot_lin - s_lin[g]) / n0
        log2fc = np.log2((mean_in + prior) / (mean_out + prior))
        frac_in, frac_out = nnz[g] / n1, (tot_nnz - nnz[g]) / n0
        tested = np.maximum(frac_in, frac_out) >= min_fraction
        p = np.where(tested, p, np.nan)
        df_g = pd.DataFrame({"group": values[g], "feature": names, "log2fc": log2fc,
                             "mean_in": mean_in, "mean_out": mean_out, "frac_in": frac_in,
                             "frac_out": frac_out, "statistic": t, "pvalue": p,
                             "padj": bh_adjust(p)})
        parts.append(df_g.sort_values("statistic", ascending=False, kind="stable"))
    if not parts:
        return pd.DataFrame(columns=["group", "feature", "log2fc", "mean_in", "mean_out",
                                     "frac_in", "frac_out", "statistic", "pvalue", "padj"])
    return pd.concat(parts, ignore_index=True)


def top_markers(table: pd.DataFrame, *, n: int = 50, max_padj: float = 0.05,
                min_log2fc: float = 0.5) -> pd.DataFrame:
    """The strongest enriched features of every group."""
    if len(table) == 0:
        return table
    sel = table[(table["padj"] <= max_padj) & (table["log2fc"] >= min_log2fc)]
    return sel.groupby("group", sort=False, group_keys=False).head(n).reset_index(drop=True)


def marker_summary(table: pd.DataFrame, *, max_padj: float = 0.05,
                   min_log2fc: float = 0.5) -> dict:
    """Number of enriched features per group."""
    if len(table) == 0:
        return {}
    sel = table[(table["padj"] <= max_padj) & (table["log2fc"] >= min_log2fc)]
    counts = sel.groupby("group").size()
    return {str(g): int(counts.get(g, 0)) for g in pd.unique(table["group"])}


# ── replicate-level comparison ────────────────────────────────────────────────

def pseudobulk(X, groups) -> tuple[np.ndarray, list]:
    """Sum counts over spots per group: (groups × features dense array, group names)."""
    values, codes = np.unique(np.asarray(groups).astype(str), return_inverse=True)
    G = sparse.csr_matrix((np.ones(len(codes)), (codes, np.arange(len(codes)))),
                          shape=(len(values), len(codes)))
    return np.asarray((G @ sparse.csr_matrix(X)).todense()), list(values)


def effective_library_sizes(counts: np.ndarray, *, min_features: int = 50) -> np.ndarray:
    """Library size per replicate, scaled by the median ratio to the average replicate.

    Total counts move when a set of features changes in one direction, and every
    unchanged feature then appears shifted the other way.  The median ratio of a
    replicate's counts to the geometric mean over replicates (Anders & Huber 2010)
    does not move as long as most features are unchanged.  The result is scaled
    so that its geometric mean is that of the total counts; with fewer than
    `min_features` features counted in every replicate the totals are returned.
    """
    counts = np.asarray(counts, dtype=float)
    total = counts.sum(axis=1)
    total = np.where(total > 0, total, 1.0)
    full = (counts > 0).all(axis=0)
    if full.sum() < min_features or len(counts) < 2:
        return total
    logs = np.log(counts[:, full])
    factor = np.exp(np.median(logs - logs.mean(axis=0), axis=1))
    return factor * np.exp(np.mean(np.log(total)) - np.mean(np.log(factor)))


def log_cpm(counts: np.ndarray, *, prior: float = 0.5,
            library: np.ndarray | None = None) -> np.ndarray:
    """log2 counts per million of `library` (default: the total counts of each row)."""
    lib = counts.sum(axis=1).astype(float) if library is None else np.asarray(library, float)
    lib = np.where(lib > 0, lib, 1.0)[:, None]
    return np.log2((counts + prior) / (lib + 2 * prior) * 1e6)


def _trigamma_inverse(x: float) -> float:
    """y with trigamma(y) = x (Newton steps on 1/trigamma, which is nearly linear)."""
    if x > 1e7:
        return 1.0 / np.sqrt(x)
    if x < 1e-6:
        return 1.0 / x
    y = 0.5 + 1.0 / x
    for _ in range(50):
        tri = float(special.polygamma(1, y))
        step = tri * (1.0 - tri / x) / float(special.polygamma(2, y))
        y += step
        if -step / y < 1e-8:
            break
    return y


def squeeze_variances(s2: np.ndarray, df: int, covariate: np.ndarray | None = None, *,
                      fit: np.ndarray | None = None, n_bins: int = 20,
                      ) -> tuple[np.ndarray, float, np.ndarray]:
    """Empirical-Bayes shrinkage of feature variances (Smyth 2004; limma `squeezeVar`).

    s2         residual variances, each on `df` degrees of freedom.
    covariate  optional abundance per feature: the prior variance then follows
               the abundance (means of log variance in quantile bins, joined
               linearly), because log CPM is noisier where counts are low.
    fit        features the prior is estimated from (default: all).

    A scaled inverse chi-square prior with variance s0² and d0 degrees of freedom
    is fitted to the variances: s0² from the mean of log s2, d0 from how much more
    log s2 spreads than `df` degrees of freedom explain.  When there is no such
    extra spread the features share one variance and d0 is infinite.
    Returns (shrunk variances, d0, prior variance per feature).
    """
    s2 = np.asarray(s2, dtype=float)
    fit = np.ones(len(s2), dtype=bool) if fit is None else np.asarray(fit, dtype=bool)
    floor = 1e-5 * float(np.median(s2[fit])) or 1e-12
    e = np.log(np.maximum(s2, floor)) - special.digamma(df / 2.0) + np.log(df / 2.0)
    n = int(fit.sum())
    if covariate is not None and n >= 10 * n_bins:
        x = np.asarray(covariate, dtype=float)
        edges = np.quantile(x[fit], np.linspace(0, 1, n_bins + 1))
        which = np.clip(np.searchsorted(edges, x[fit], side="right") - 1, 0, n_bins - 1)
        used = np.bincount(which, minlength=n_bins) > 0
        centre = np.bincount(which, weights=x[fit], minlength=n_bins)[used] / np.bincount(which)[used]
        level = np.bincount(which, weights=e[fit], minlength=n_bins)[used] / np.bincount(which)[used]
        trend, lost = np.interp(x, centre, level), int(used.sum())
    else:
        trend, lost = np.full(len(s2), e[fit].mean()), 1
    extra = float(((e[fit] - trend[fit]) ** 2).sum() / max(n - lost, 1)
                  - special.polygamma(1, df / 2.0))
    if extra > 0:
        d0 = 2.0 * _trigamma_inverse(extra)
        s0 = np.exp(trend + special.digamma(d0 / 2.0) - np.log(d0 / 2.0))
        return (d0 * s0 + df * s2) / (d0 + df), float(d0), s0
    s0 = np.exp(trend)
    return s0.copy(), float("inf"), s0


def pseudobulk_test(counts: np.ndarray, condition, *, reference: str | None = None,
                    names=None, min_count: int = 10, prior_df: float | None = None,
                    ) -> pd.DataFrame:
    """Two-condition comparison with replicates as observations.

    counts     replicates × features (pseudobulk sums).
    condition  one label per replicate; exactly two distinct labels.
    prior_df   weight of the prior variance in degrees of freedom.  None (default):
               estimated from the data together with an abundance trend of the
               prior variance (`squeeze_variances`); with fewer than 200 tested
               features, or when a number is given, the median variance is the
               prior, with 4 degrees of freedom unless given.
    Returns feature, log2fc (other vs reference), mean_logcpm, statistic, pvalue,
    padj, n_reference, n_other; `attrs` holds reference, other and prior_df.
    p-values are NaN when either condition has fewer than two replicates.
    """
    condition = np.asarray(condition).astype(str)
    levels = sorted(set(condition))
    if len(levels) != 2:
        raise ValueError(f"pseudobulk_test compares two conditions; found {levels}")
    ref = reference if reference in levels else levels[0]
    other = [lv for lv in levels if lv != ref][0]
    a, b = condition == ref, condition == other
    names = np.asarray(names if names is not None else np.arange(counts.shape[1]))
    keep = counts.sum(axis=0) >= min_count
    y = log_cpm(counts, library=effective_library_sizes(counts))
    ma, mb = y[a].mean(axis=0), y[b].mean(axis=0)
    out = pd.DataFrame({"feature": names, "log2fc": mb - ma, "mean_logcpm": y.mean(axis=0),
                        "statistic": np.nan, "pvalue": np.nan, "padj": np.nan})
    na, nb = int(a.sum()), int(b.sum())
    out["n_reference"], out["n_other"] = na, nb
    out.attrs.update(reference=ref, other=other)
    if na >= 2 and nb >= 2:
        d = na + nb - 2
        s2 = (((y[a] - ma) ** 2).sum(axis=0) + ((y[b] - mb) ** 2).sum(axis=0)) / d
        if prior_df is None and keep.sum() >= 200:
            post, d0, _ = squeeze_variances(s2, d, out["mean_logcpm"].to_numpy(), fit=keep)
        else:
            d0 = 4.0 if prior_df is None else float(prior_df)
            s0 = float(np.median(s2[keep])) if keep.any() else float(np.median(s2))
            post = (d0 * s0 + d * s2) / (d0 + d)
        t = (mb - ma) / np.sqrt(np.maximum(post, 1e-12) * (1.0 / na + 1.0 / nb))
        p = 2.0 * (stats.t.sf(np.abs(t), d0 + d) if np.isfinite(d0) else stats.norm.sf(np.abs(t)))
        p = np.where(keep, p, np.nan)
        out["statistic"], out["pvalue"], out["padj"] = t, p, bh_adjust(p)
        out.attrs["prior_df"] = d0
    return out
