"""Simulated artifacts with known truth, for benchmarking detection and correction.

Two sources of data

  real data + injected artifacts   `inject()` takes a real fragment set and
      changes it the way a failing chip would.  Everything outside the
      injected artifact stays real, so sensitivity is measured on real
      tissue structure and real noise.
  synthetic data                   `synthetic_dataset()` builds an array with
      known spatial domains, domain-specific peaks and realistic depth, and
      draws fragments from it.  Domains, peaks and per-spot depth are the
      truth, so clustering and spatial tests can be scored as well.

Artifacts (ranges that are worth scanning in a benchmark)

  channel depletion    a row or column keeps a fraction 1 - d of its fragments
                       (d = 0.2 ... 1.0), by binomial thinning of fragments
  channel enrichment   a row or column ends up e times deeper than the rest
                       (e = 1.5 ... 5).  Fragments cannot be invented, so every
                       other spot is thinned to 1 / e instead: the contrast is
                       the same, the cost is depth.
  partial failure      depletion over a stretch covering 10 ... 100 % of a channel
  barcode leakage      a fraction (1 ... 20 %) of each spot's fragments also
                       appears, as identical coordinates, in another spot of the
                       same row or column (the read-pair count of the copy is 1)
  spot dropout         a random 1 ... 20 % of spots lose nearly all fragments

Thinning acts on unique fragments.  The read-pair count in column 5 is thinned
with the same probability (a fragment survives when at least one of its read
pairs does), so duplicate statistics of the simulated library stay coherent.

Every call returns the simulated fragments together with truth tables: one row
per channel (what was done to it) and one per spot (expected depth ratio,
whether it was dropped, how many leaked fragments it received).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from spatacflow.utils.io import Fragments
from spatacflow.utils.spots import grid_shape


@dataclass
class ArtifactSpec:
    """What to inject.  Channels are (axis, index) with axis 'row' or 'col'."""

    depletion: list[tuple[str, int, float]] = field(default_factory=list)    # axis, index, d
    enrichment: list[tuple[str, int, float]] = field(default_factory=list)   # axis, index, e
    partial: list[tuple[str, int, float, float, float | None]] = field(default_factory=list)
    #        axis, index, depletion, fraction of length, start (0..1 or None = random)
    leakage: float = 0.0                 # fraction of fragments copied along a channel
    leakage_axis: str = "both"           # row | col | both
    leakage_range: int | None = None     # copies go at most this many spots away (None: anywhere)
    dropout: float = 0.0                 # fraction of spots dropped
    dropout_keep: float = 0.02           # share of fragments a dropped spot keeps
    seed: int = 0


def random_spec(n_rows: int, n_cols: int, *, n_depleted: int = 0, depletion: float = 0.5,
                n_enriched: int = 0, enrichment: float = 2.0, n_partial: int = 0,
                partial_depletion: float = 0.8, partial_fraction: float = 0.4,
                leakage: float = 0.0, dropout: float = 0.0, seed: int = 0,
                avoid_edges: int = 3) -> ArtifactSpec:
    """A spec with randomly chosen, non-adjacent channels away from the array edge."""
    rng = np.random.default_rng(seed)
    pool = [("row", i) for i in range(avoid_edges, n_rows - avoid_edges)] + \
           [("col", i) for i in range(avoid_edges, n_cols - avoid_edges)]
    order = rng.permutation(len(pool))
    chosen: list[tuple[str, int]] = []
    for k in order:
        axis, idx = pool[k]
        if all(not (a == axis and abs(i - idx) <= 2) for a, i in chosen):
            chosen.append((axis, idx))
        if len(chosen) >= n_depleted + n_enriched + n_partial:
            break
    it = iter(chosen)
    spec = ArtifactSpec(leakage=leakage, dropout=dropout, seed=seed)
    for _ in range(n_depleted):
        a, i = next(it)
        spec.depletion.append((a, i, depletion))
    for _ in range(n_enriched):
        a, i = next(it)
        spec.enrichment.append((a, i, enrichment))
    for _ in range(n_partial):
        a, i = next(it)
        spec.partial.append((a, i, partial_depletion, partial_fraction, None))
    return spec


def inject(frags: Fragments, spots: pd.DataFrame, spec: ArtifactSpec):
    """Apply a spec to fragments coded on the spot table.

    Returns (fragments, truth_channels, truth_spots).
    """
    if frags.n_barcodes != len(spots):
        raise ValueError("fragments must be coded on the spot table (reorder_barcodes)")
    rng = np.random.default_rng(spec.seed)
    n_rows, n_cols = grid_shape(spots)
    row = spots["array_row"].to_numpy()
    col = spots["array_col"].to_numpy()
    n_spots = len(spots)
    keep = np.ones((n_rows, n_cols))                 # expected kept fraction per spot
    channels = []

    for axis, idx, d in spec.depletion:
        if not 0 <= d <= 1:
            raise ValueError("depletion must be between 0 and 1")
        if axis == "row":
            keep[idx, :] *= 1 - d
        else:
            keep[:, idx] *= 1 - d
        channels.append({"axis": axis, "index": idx, "artifact": "depletion",
                         "efficiency": 1 - d, "start": 0,
                         "end": (n_cols if axis == "row" else n_rows) - 1})
    for axis, idx, d, frac, start in spec.partial:
        length = n_cols if axis == "row" else n_rows
        span = max(1, int(round(frac * length)))
        a = int(rng.integers(0, length - span + 1)) if start is None \
            else int(round(start * (length - span)))
        if axis == "row":
            keep[idx, a:a + span] *= 1 - d
        else:
            keep[a:a + span, idx] *= 1 - d
        channels.append({"axis": axis, "index": idx,
                         "artifact": "partial" if span < length else "depletion",
                         "efficiency": 1 - d, "start": a, "end": a + span - 1})
    for axis, idx, e in spec.enrichment:
        if e < 1:
            raise ValueError("enrichment must be at least 1")
        others = np.ones((n_rows, n_cols), dtype=bool)
        if axis == "row":
            others[idx, :] = False
        else:
            others[:, idx] = False
        keep[others] /= e
        channels.append({"axis": axis, "index": idx, "artifact": "enrichment",
                         "efficiency": float(e), "start": 0,
                         "end": (n_cols if axis == "row" else n_rows) - 1})

    dropped = np.zeros(n_spots, dtype=bool)
    if spec.dropout > 0:
        n_drop = int(round(spec.dropout * n_spots))
        dropped[rng.choice(n_spots, size=n_drop, replace=False)] = True
        keep[row[dropped], col[dropped]] *= spec.dropout_keep

    # thinning: a fragment with k read pairs keeps Binomial(k, p) of them
    p = keep[row, col][frags.barcode]
    new_count = rng.binomial(frags.count, np.clip(p, 0, 1))
    alive = new_count > 0
    # with p < 1 the survival of a unique fragment is 1-(1-p)^k, not p; for the
    # truth table the realised ratio is reported next to the nominal one.
    out = Fragments(frags.chrom[alive], frags.start[alive], frags.end[alive],
                    frags.barcode[alive], new_count[alive].astype(np.int32),
                    list(frags.chroms), list(frags.barcodes))

    received = np.zeros(n_spots, dtype=np.int64)
    if spec.leakage > 0:
        n = len(out)
        leak = rng.random(n) < spec.leakage
        src = out.barcode[leak]
        r0, c0 = row[src], col[src]
        if spec.leakage_axis == "row":
            along_row = np.ones(len(src), dtype=bool)
        elif spec.leakage_axis == "col":
            along_row = np.zeros(len(src), dtype=bool)
        else:
            along_row = rng.random(len(src)) < 0.5
        index = np.full((n_rows, n_cols), -1, dtype=np.int64)
        index[row, col] = np.arange(n_spots)

        def other(position, size):
            if spec.leakage_range is None:
                shift = rng.integers(1, size, size=len(position))
                return (position + shift) % size
            step = rng.integers(1, spec.leakage_range + 1, size=len(position))
            sign = np.where(rng.random(len(position)) < 0.5, -1, 1)
            target = position + sign * step
            bounce = (target < 0) | (target >= size)
            target[bounce] = position[bounce] - sign[bounce] * step[bounce]
            return np.clip(target, 0, size - 1)

        r1 = np.where(along_row, r0, other(r0, n_rows))
        c1 = np.where(along_row, other(c0, n_cols), c0)
        dst = index[r1, c1]
        ok = (dst >= 0) & (dst != src)
        li = np.flatnonzero(leak)[ok]
        dst = dst[ok]
        received = np.bincount(dst, minlength=n_spots)
        copies = Fragments(out.chrom[li], out.start[li], out.end[li], dst.astype(np.int32),
                           np.ones(len(li), dtype=np.int32), list(out.chroms),
                           list(out.barcodes))
        # a copy that lands on a fragment the spot already has adds nothing
        merged = Fragments(np.concatenate([out.chrom, copies.chrom]),
                           np.concatenate([out.start, copies.start]),
                           np.concatenate([out.end, copies.end]),
                           np.concatenate([out.barcode, copies.barcode]),
                           np.concatenate([out.count, copies.count]),
                           list(out.chroms), list(out.barcodes))
        key = np.lexsort((merged.barcode, merged.end, merged.start, merged.chrom))
        ch, st, en, bc = (merged.chrom[key], merged.start[key], merged.end[key],
                          merged.barcode[key])
        first = np.ones(len(key), dtype=bool)
        first[1:] = (ch[1:] != ch[:-1]) | (st[1:] != st[:-1]) | (en[1:] != en[:-1]) \
            | (bc[1:] != bc[:-1])
        out = merged.subset(key[first])

    before = np.bincount(frags.barcode, minlength=n_spots)
    after = np.bincount(out.barcode, minlength=n_spots)
    truth_spots = spots[["barcode", "array_row", "array_col"]].copy()
    truth_spots["fragments_before"] = before
    truth_spots["fragments_after"] = after
    truth_spots["nominal_keep"] = keep[row, col]
    truth_spots["dropped"] = dropped.astype(int)
    truth_spots["leaked_fragments_received"] = received
    in_art = np.zeros((n_rows, n_cols), dtype=bool)
    for chn in channels:
        if chn["axis"] == "row":
            in_art[chn["index"], chn["start"]:chn["end"] + 1] = True
        else:
            in_art[chn["start"]:chn["end"] + 1, chn["index"]] = True
    truth_spots["in_channel_artifact"] = in_art[row, col].astype(int)
    # Efficiency as realised in unique fragments (a fragment with several read
    # pairs survives thinning more often than the nominal rate), relative to the
    # spots no channel artifact touches.
    grid_before = np.zeros((n_rows, n_cols))
    grid_after = np.zeros((n_rows, n_cols))
    grid_before[row, col] = before
    grid_after[row, col] = np.maximum(after - received, 0)
    clean = ~in_art
    base = grid_after[clean].sum() / max(grid_before[clean].sum(), 1.0)
    for chn in channels:
        sel = np.zeros((n_rows, n_cols), dtype=bool)
        if chn["axis"] == "row":
            sel[chn["index"], chn["start"]:chn["end"] + 1] = True
        else:
            sel[chn["start"]:chn["end"] + 1, chn["index"]] = True
        ratio = grid_after[sel].sum() / max(grid_before[sel].sum(), 1.0)
        chn["realised_efficiency"] = float(ratio / base) if base > 0 else float("nan")
    truth_channels = pd.DataFrame(channels, columns=["axis", "index", "artifact", "efficiency",
                                                     "realised_efficiency", "start", "end"])
    return out, truth_channels, truth_spots


# ── synthetic data ────────────────────────────────────────────────────────────

def domain_map(n_rows: int, n_cols: int, n_domains: int, rng, tissue_fraction: float = 0.75):
    """(domain id per spot or -1 off tissue) for a blob-shaped tissue with smooth domains."""
    from scipy import ndimage as ndi

    yy, xx = np.mgrid[0:n_rows, 0:n_cols]
    # tissue: a smooth random blob around the centre
    noise = ndi.gaussian_filter(rng.normal(size=(n_rows, n_cols)), sigma=max(n_rows, n_cols) / 8)
    noise = noise / (np.abs(noise).max() + 1e-9)
    radius = np.hypot((yy - (n_rows - 1) / 2) / (n_rows / 2), (xx - (n_cols - 1) / 2) / (n_cols / 2))
    field_ = radius + 0.35 * noise
    tissue = field_ <= np.quantile(field_, tissue_fraction)
    # domains: nearest of n_domains seeds placed in the tissue, on a warped grid
    seeds = np.column_stack(np.nonzero(tissue))[rng.choice(int(tissue.sum()), n_domains,
                                                           replace=False)]
    warp_y = ndi.gaussian_filter(rng.normal(size=(n_rows, n_cols)), sigma=n_rows / 10) * n_rows
    warp_x = ndi.gaussian_filter(rng.normal(size=(n_rows, n_cols)), sigma=n_cols / 10) * n_cols
    d = np.stack([np.hypot(yy + warp_y - sy, xx + warp_x - sx) for sy, sx in seeds])
    dom = d.argmin(axis=0)
    dom[~tissue] = -1
    return dom


def synthetic_dataset(n_rows: int = 30, n_cols: int = 30, *, n_domains: int = 4,
                      n_peaks: int = 4000, n_marker_per_domain: int = 250,
                      mean_fragments: float = 3000.0, frip: float = 0.35,
                      background_fragments: float = 60.0, marker_fold: float = 6.0,
                      chrom_sizes: dict | None = None, duplicate_mean: float = 1.4,
                      seed: int = 0, barcodes: list[str] | None = None,
                      spot_um: float = 50.0, pitch_um: float = 100.0,
                      sample_seed: int | None = None, condition_fold: float = 1.0,
                      condition_fraction: float = 0.05):
    """A synthetic spatial ATAC array with known domains.

    Returns (fragments, spots, truth) where truth holds `peaks` (DataFrame with
    the domain each marker peak belongs to), `domains` (per spot) and the
    parameters.  Fragments carry read-pair counts drawn so that the library has
    a duplicate rate of about 1 - 1/duplicate_mean.

    Several samples of one experiment: give them the same `seed` (the peaks,
    their accessibility and the domain markers) and different `sample_seed`s
    (the tissue outline, the domain map, depth and the fragments).  A treated
    sample has `condition_fold` ≠ 1: a fixed `condition_fraction` of the
    non-marker peaks (the same peaks in every sample of the seed) is that many
    times as accessible.
    """
    bio = np.random.default_rng(seed)                 # what the samples of an experiment share
    rng = bio if sample_seed is None else np.random.default_rng([int(seed), int(sample_seed)])
    chrom_sizes = chrom_sizes or {"chr1": 40_000_000, "chr2": 30_000_000, "chr3": 20_000_000}
    chroms = list(chrom_sizes)
    sizes = np.array([chrom_sizes[c] for c in chroms], dtype=np.int64)
    n_spots = n_rows * n_cols
    if barcodes is None:
        barcodes = [_index_barcode(i, 16) for i in range(n_spots)]
    row, col = np.divmod(np.arange(n_spots), n_cols)
    dom = domain_map(n_rows, n_cols, n_domains, rng)[row, col]
    tissue = dom >= 0

    # peaks: random 500-bp windows; marker peaks are specific to one domain
    p_chrom = bio.choice(len(chroms), size=n_peaks, p=sizes / sizes.sum())
    p_start = (bio.random(n_peaks) * (sizes[p_chrom] - 2000)).astype(np.int64) + 500
    order = np.lexsort((p_start, p_chrom))
    p_chrom, p_start = p_chrom[order], p_start[order]
    base = bio.gamma(2.0, 1.0, size=n_peaks)
    marker_of = np.full(n_peaks, -1)
    ids = bio.permutation(n_peaks)[:n_domains * n_marker_per_domain]
    for d in range(n_domains):
        marker_of[ids[d * n_marker_per_domain:(d + 1) * n_marker_per_domain]] = d
    # peaks that respond to the condition: drawn from their own stream, so that asking for
    # them changes nothing else
    responsive = np.zeros(n_peaks, dtype=bool)
    plain = np.flatnonzero(marker_of < 0)
    n_resp = int(round(condition_fraction * len(plain)))
    if n_resp:
        pick = np.random.default_rng([int(seed), 7919]).choice(plain, size=n_resp, replace=False)
        responsive[pick] = True
    if condition_fold != 1.0:
        base = np.where(responsive, base * condition_fold, base)
    weights = np.tile(base, (n_domains, 1))
    for d in range(n_domains):
        weights[d, marker_of == d] *= marker_fold
    weights /= weights.sum(axis=1, keepdims=True)

    # depth: log-normal around the mean, smooth cell-density trend inside tissue
    from scipy import ndimage as ndi
    density = ndi.gaussian_filter(rng.normal(size=(n_rows, n_cols)), sigma=3.0)
    density = np.exp(0.35 * density / (density.std() + 1e-9))[row, col]
    depth = np.where(tissue,
                     rng.lognormal(np.log(mean_fragments), 0.25, n_spots) * density,
                     rng.lognormal(np.log(background_fragments), 0.5, n_spots))
    depth = rng.poisson(depth)

    out_chrom, out_start, out_end, out_bc = [], [], [], []
    lengths_nfr = lambda k: rng.gamma(6.0, 14.0, k).astype(np.int64) + 35          # noqa: E731
    lengths_mono = lambda k: rng.normal(200, 22, k).astype(np.int64)                # noqa: E731
    for s in range(n_spots):
        n = int(depth[s])
        if n == 0:
            continue
        in_peak = rng.random(n) < (frip if tissue[s] else 0.08)
        k = int(in_peak.sum())
        w = weights[dom[s]] if tissue[s] else base / base.sum()
        pk = rng.choice(n_peaks, size=k, p=w)
        centre = p_start[pk] + 250 + rng.normal(0, 70, k).astype(np.int64)
        ch = np.concatenate([p_chrom[pk], rng.choice(len(chroms), size=n - k,
                                                     p=sizes / sizes.sum())])
        centre = np.concatenate([centre, (rng.random(n - k) * (sizes[ch[k:]] - 2000)).astype(
            np.int64) + 1000])
        mono = rng.random(n) < 0.3
        length = np.where(mono, lengths_mono(n), lengths_nfr(n))
        length = np.clip(length, 30, 900)
        start = np.maximum(centre - length // 2, 0)
        out_chrom.append(ch)
        out_start.append(start)
        out_end.append(start + length)
        out_bc.append(np.full(n, s))
    chrom = np.concatenate(out_chrom).astype(np.int32)
    start = np.concatenate(out_start).astype(np.int32)
    end = np.concatenate(out_end).astype(np.int32)
    bc = np.concatenate(out_bc).astype(np.int32)
    # unique per barcode; read pairs ~ 1 + geometric so that mean = duplicate_mean
    key = np.lexsort((bc, end, start, chrom))
    chrom, start, end, bc = chrom[key], start[key], end[key], bc[key]
    first = np.ones(len(key), dtype=bool)
    first[1:] = (chrom[1:] != chrom[:-1]) | (start[1:] != start[:-1]) | (end[1:] != end[:-1]) \
        | (bc[1:] != bc[:-1])
    chrom, start, end, bc = chrom[first], start[first], end[first], bc[first]
    p_geo = 1.0 / max(duplicate_mean, 1.0)
    count = rng.geometric(p_geo, size=len(bc)).astype(np.int32)
    frags = Fragments(chrom, start, end, bc, count, chroms, list(barcodes))

    spots = pd.DataFrame({
        "barcode": barcodes, "array_row": row, "array_col": col,
        "in_tissue": tissue.astype(float), "tissue_overlap": tissue.astype(float),
        "x_um": col * pitch_um + spot_um / 2, "y_um": row * pitch_um + spot_um / 2,
        "pxl_row": np.nan, "pxl_col": np.nan,
    })
    peaks = pd.DataFrame({"chrom": [chroms[i] for i in p_chrom], "start": p_start,
                          "end": p_start + 500, "marker_of_domain": marker_of,
                          "condition_responsive": responsive.astype(int)})
    truth = {"peaks": peaks, "domains": dom, "depth": depth, "chrom_sizes": chrom_sizes,
             "params": {"n_rows": n_rows, "n_cols": n_cols, "n_domains": n_domains,
                        "frip": frip, "seed": seed, "sample_seed": sample_seed,
                        "condition_fold": condition_fold,
                        "condition_fraction": condition_fraction}}
    return frags, spots, truth


def _index_barcode(i: int, length: int) -> str:
    """A distinct DNA string for an integer (base-4 digits)."""
    s = []
    for _ in range(length):
        s.append("ACGT"[i % 4])
        i //= 4
    return "".join(reversed(s))


# ── scoring ───────────────────────────────────────────────────────────────────

def score_channel_calls(truth_channels: pd.DataFrame, called: pd.DataFrame,
                        n_rows: int, n_cols: int) -> dict:
    """Sensitivity / precision of flagged channels against the injected ones.

    called: DataFrame with axis, index (the channels a detector flagged) and
    optionally `efficiency`.
    """
    truth = {(r.axis, int(r.index)): r for r in truth_channels.itertuples()}
    calls = {(r.axis, int(r.index)): r for r in called.itertuples()}
    tp = [k for k in calls if k in truth]
    fp = [k for k in calls if k not in truth]
    fn = [k for k in truth if k not in calls]
    total = n_rows + n_cols
    out = {
        "injected": len(truth), "called": len(calls),
        "true_positives": len(tp), "false_positives": len(fp), "false_negatives": len(fn),
        "sensitivity": len(tp) / len(truth) if truth else None,
        "precision": len(tp) / len(calls) if calls else None,
        "false_positive_rate": len(fp) / max(total - len(truth), 1),
    }
    errors = []
    for k in tp:
        est = getattr(calls[k], "efficiency", None)
        if est is not None and np.isfinite(est) and truth[k].artifact != "partial":
            real = getattr(truth[k], "realised_efficiency", None)
            ref = real if real is not None and np.isfinite(real) else truth[k].efficiency
            errors.append(np.log(max(est, 1e-3)) - np.log(max(ref, 1e-3)))
    if errors:
        out["efficiency_log_error_median"] = float(np.median(errors))
        out["efficiency_log_error_mad"] = float(np.median(np.abs(errors - np.median(errors))))
    return out
