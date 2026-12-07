"""Optional batch correction of the joint embedding, and how to judge it.

Harmony (harmonypy) is run on the LSI embedding when integration.batch_correction
is `harmony`.  The uncorrected embedding is always kept: correction can remove
biology that differs between samples (a domain present in one condition only),
so every corrected result is written next to its uncorrected counterpart and
`mixing()` is reported for both.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def have_harmony() -> bool:
    try:
        import harmonypy  # noqa: F401
        return True
    except ImportError:
        return False


def harmony(embedding: np.ndarray, batches, *, seed: int = 0, theta: float | None = None,
            max_iter: int = 10) -> np.ndarray:
    """Harmony-corrected embedding (same shape as the input)."""
    import harmonypy

    meta = pd.DataFrame({"batch": np.asarray(batches).astype(str)})
    kwargs = {"random_state": seed, "max_iter_harmony": max_iter, "verbose": False}
    if theta is not None:
        kwargs["theta"] = theta
    result = harmonypy.run_harmony(np.asarray(embedding, dtype=np.float64), meta, ["batch"],
                                   **kwargs)
    Z = np.asarray(result.Z_corr)
    if Z.shape != embedding.shape:               # older harmonypy returns components × cells
        Z = Z.T
    return Z.astype(np.float32)


def mixing(embedding: np.ndarray, batches, *, k: int = 30) -> dict:
    """How well batches mix in an embedding.

    For every spot, the share of its k nearest neighbours that come from another
    batch, divided by the share expected if batches were perfectly mixed (the
    proportion of spots outside its own batch).  1 = fully mixed, 0 = separated.
    Reported overall and per batch.
    """
    from spatacflow.analysis.clustering import neighbours

    batches = np.asarray(batches).astype(str)
    values, codes = np.unique(batches, return_inverse=True)
    if len(values) < 2 or embedding.shape[0] <= k:
        return {"batches": len(values), "score": None}
    idx, _ = neighbours(embedding, k)
    other = (codes[idx] != codes[:, None]).mean(axis=1)
    share = np.bincount(codes) / len(codes)
    expected = 1.0 - share[codes]
    ratio = np.where(expected > 0, other / np.where(expected > 0, expected, 1.0), np.nan)
    return {"batches": len(values), "k": int(idx.shape[1]),
            "score": float(np.nanmean(ratio)),
            "per_batch": {str(v): float(np.nanmean(ratio[codes == i]))
                          for i, v in enumerate(values)}}
