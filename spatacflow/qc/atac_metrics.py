"""Per-spot ATAC quality metrics from a fragment file.

Everything is computed from the fragments in one pass over arrays, for every
barcode at once:

  fragments, read_pairs, duplicate_rate
  tss_enrichment      cut sites within 50 bp of the nearest TSS, per bp, over
                      cut sites 1000-2000 bp from it, per bp (one pseudo-count
                      in the flank).  A cut site is counted once, at its nearest
                      TSS.  The library-wide score uses the same flanks: the
                      highest point of the aggregate profile around TSSs divided
                      by its mean 1000-2000 bp away.
  tss_cut_fraction    share of cut sites within 1 kb of a TSS
  frip                share of fragments overlapping a peak
  nfr_fraction        fragments shorter than 147 bp
  mono_fraction       fragments of 147-293 bp
  nucleosome_signal   mono_fraction / nfr_fraction
  blacklist_fraction  share of fragments overlapping the blacklist
  mito_fraction       mitochondrial read pairs / all read pairs (taken from
                      fragment_stats.tsv: mitochondrial fragments are not in the
                      fragment file)

Cut sites are the two ends of a fragment: `start` and `end - 1` (the fragment
file holds Tn5-corrected, half-open intervals).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from spatacflow.utils.io import Fragments, is_primary_contig, read_bed

TSS_WINDOW = 2000
TSS_BIN = 10
TSS_CENTER = 50                 # +- bp counted as "at the TSS"
TSS_FLANK = (1000, 2000)        # background, both sides
TSS_NEAR = 1000
NFR_MAX = 147
MONO_MAX = 294


def read_tss(path: str | Path) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """TSS positions per chromosome: {chrom: (sorted positions, strand +1/-1)}.

    BED with at least 3 columns; with a strand in column 6 the TSS of a '-'
    feature is its end - 1, otherwise its start.
    """
    by_chrom: dict[str, set] = {}
    with open(path) as fh:
        for line in fh:
            if not line.strip() or line.startswith(("#", "track", "browser")):
                continue
            cols = line.rstrip("\n").split("\t")
            if len(cols) < 3:
                continue
            chrom = cols[0]
            if not is_primary_contig(chrom):
                continue
            strand = cols[5].strip() if len(cols) >= 6 else "+"
            pos = int(cols[2]) - 1 if strand == "-" else int(cols[1])
            by_chrom.setdefault(chrom, set()).add((pos, -1 if strand == "-" else 1))
    out = {}
    for chrom, items in by_chrom.items():
        arr = np.array(sorted(items), dtype=np.int64)
        out[chrom] = (arr[:, 0], arr[:, 1])
    return out


def _by_chrom(frags: Fragments):
    """Yield (chrom name, index array) for every chromosome with fragments."""
    order = np.argsort(frags.chrom, kind="stable")
    codes = frags.chrom[order]
    bounds = np.flatnonzero(np.diff(codes)) + 1
    starts = np.concatenate([[0], bounds])
    ends = np.concatenate([bounds, [len(codes)]])
    for a, b in zip(starts, ends):
        if b > a:
            yield frags.chroms[int(codes[a])], order[a:b]


def tss_metrics(frags: Fragments, tss: dict) -> dict:
    """Per-barcode TSS counts and the aggregate profile."""
    n = frags.n_barcodes
    center = np.zeros(n, dtype=np.int64)
    flank = np.zeros(n, dtype=np.int64)
    near = np.zeros(n, dtype=np.int64)
    n_bins = 2 * TSS_WINDOW // TSS_BIN + 1
    profile = np.zeros(n_bins, dtype=np.int64)
    n_tss = 0
    for chrom, idx in _by_chrom(frags):
        if chrom not in tss:
            continue
        pos, strand = tss[chrom]
        n_tss += len(pos)
        bc = frags.barcode[idx]
        for cuts in (frags.start[idx].astype(np.int64), frags.end[idx].astype(np.int64) - 1):
            j = np.searchsorted(pos, cuts)
            left = np.clip(j - 1, 0, len(pos) - 1)
            right = np.clip(j, 0, len(pos) - 1)
            d_left = cuts - pos[left]
            d_right = cuts - pos[right]
            use_right = np.abs(d_right) < np.abs(d_left)
            d = np.where(use_right, d_right, d_left)
            s = np.where(use_right, strand[right], strand[left])
            ad = np.abs(d)
            inside = ad <= TSS_WINDOW
            if not inside.any():
                continue
            d, s, ad, b = d[inside], s[inside], ad[inside], bc[inside]
            center += np.bincount(b[ad <= TSS_CENTER], minlength=n)
            flank += np.bincount(b[(ad >= TSS_FLANK[0]) & (ad <= TSS_FLANK[1])], minlength=n)
            near += np.bincount(b[ad <= TSS_NEAR], minlength=n)
            signed = d * s
            bins = (signed + TSS_WINDOW + TSS_BIN // 2) // TSS_BIN
            profile += np.bincount(np.clip(bins, 0, n_bins - 1), minlength=n_bins)
    center_bp = 2 * TSS_CENTER + 1
    flank_bp = 2 * (TSS_FLANK[1] - TSS_FLANK[0] + 1)
    score = (center / center_bp) / ((flank + 1.0) / flank_bp)
    flank_bins = (TSS_FLANK[1] - TSS_FLANK[0]) // TSS_BIN
    background = np.concatenate([profile[:flank_bins], profile[-flank_bins:]]).mean()
    norm_profile = profile / background if background > 0 else np.zeros(n_bins)
    return {
        "center": center, "flank": flank, "near": near, "score": score,
        "profile": norm_profile, "profile_raw": profile,
        "profile_x": np.arange(n_bins) * TSS_BIN - TSS_WINDOW,
        "library_score": float(norm_profile.max()) if background > 0 else None,
        "n_tss": n_tss,
    }


def merge_intervals(chrom: np.ndarray, start: np.ndarray, end: np.ndarray):
    """Sorted, non-overlapping intervals per chromosome: {chrom: (starts, ends)}."""
    out = {}
    chrom = np.asarray(chrom)
    for c in pd.unique(chrom):
        m = chrom == c
        s, e = np.asarray(start)[m].astype(np.int64), np.asarray(end)[m].astype(np.int64)
        order = np.argsort(s, kind="stable")
        s, e = s[order], e[order]
        run_end = np.maximum.accumulate(e)
        new = np.ones(len(s), dtype=bool)
        new[1:] = s[1:] > run_end[:-1]
        group = np.cumsum(new) - 1
        ms = s[new]
        me = np.zeros(len(ms), dtype=np.int64)
        np.maximum.at(me, group, e)
        out[str(c)] = (ms, me)
    return out


def read_intervals(path: str | Path) -> dict:
    df = read_bed(path)
    return merge_intervals(df["chrom"].to_numpy(), df["start"].to_numpy(), df["end"].to_numpy())


def overlap_mask(frags: Fragments, intervals: dict) -> np.ndarray:
    """True for fragments that overlap any interval (intervals merged per chromosome)."""
    hit = np.zeros(len(frags), dtype=bool)
    for chrom, idx in _by_chrom(frags):
        if chrom not in intervals:
            continue
        s, e = intervals[chrom]
        fs = frags.start[idx].astype(np.int64)
        fe = frags.end[idx].astype(np.int64)
        # intervals starting before the fragment ends, minus those ending at or before
        # its start: positive when at least one overlaps
        n_started = np.searchsorted(s, fe, side="left")
        n_ended = np.searchsorted(e, fs, side="right")
        hit[idx] = n_started > n_ended
    return hit


def fraction_overlapping(frags: Fragments, intervals: dict) -> tuple[np.ndarray, float]:
    """(per-barcode fraction of fragments overlapping the intervals, library fraction)."""
    n = frags.n_barcodes
    hit = overlap_mask(frags, intervals)
    total = np.bincount(frags.barcode, minlength=n).astype(float)
    inside = np.bincount(frags.barcode[hit], minlength=n).astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        frac = np.where(total > 0, inside / total, np.nan)
    return frac, float(hit.mean()) if len(hit) else float("nan")


def read_fragment_stats(path: str | Path) -> pd.DataFrame | None:
    """fragment_stats.tsv of the fragment step (for the mitochondrial fraction)."""
    path = Path(path)
    if not path.exists():
        return None
    try:
        df = pd.read_csv(path, sep="\t", na_values=["NA"])
    except (OSError, ValueError):
        return None
    return df if "barcode" in df.columns else None


def spot_metrics(frags: Fragments, *, tss: dict | None = None, peaks: dict | None = None,
                 blacklist: dict | None = None,
                 fragment_stats: pd.DataFrame | None = None) -> tuple[pd.DataFrame, dict]:
    """Table of per-barcode metrics (one row per barcode of `frags`) and library summary."""
    n = frags.n_barcodes
    unique = np.bincount(frags.barcode, minlength=n).astype(np.int64)
    reads = np.bincount(frags.barcode, weights=frags.count, minlength=n).astype(np.int64)
    width = frags.width
    with np.errstate(invalid="ignore", divide="ignore"):
        nfr = np.bincount(frags.barcode[width < NFR_MAX], minlength=n) / np.maximum(unique, 1)
        mono = np.bincount(frags.barcode[(width >= NFR_MAX) & (width < MONO_MAX)],
                           minlength=n) / np.maximum(unique, 1)
        mean_len = np.bincount(frags.barcode, weights=width, minlength=n) / np.maximum(unique, 1)
        dup = np.where(reads > 0, 1.0 - unique / np.maximum(reads, 1), np.nan)
        nuc_signal = np.where(nfr > 0, mono / np.where(nfr > 0, nfr, 1), np.nan)
    has = unique > 0
    table = pd.DataFrame({
        "barcode": frags.barcodes,
        "fragments": unique,
        "read_pairs": reads,
        "duplicate_rate": np.where(has, dup, np.nan),
        "nfr_fraction": np.where(has, nfr, np.nan),
        "mono_fraction": np.where(has, mono, np.nan),
        "nucleosome_signal": np.where(has, nuc_signal, np.nan),
        "mean_fragment_length": np.where(has, mean_len, np.nan),
    })
    total = int(unique.sum())
    lengths = np.bincount(np.minimum(width, 1000), minlength=1001)
    summary = {
        "barcodes": int(n),
        "barcodes_with_fragments": int(has.sum()),
        "fragments": total,
        "read_pairs": int(reads.sum()),
        "duplicate_rate": float(1 - total / reads.sum()) if reads.sum() else None,
        "nfr_fraction": float((width < NFR_MAX).mean()) if total else None,
        "mono_fraction": float(((width >= NFR_MAX) & (width < MONO_MAX)).mean()) if total else None,
        "median_fragment_length": float(np.median(width)) if total else None,
        "fragment_length_histogram": lengths.tolist(),
    }

    if tss:
        t = tss_metrics(frags, tss)
        cuts = np.maximum(2 * unique, 1)
        table["tss_enrichment"] = np.where(has, t["score"], np.nan)
        table["tss_cut_fraction"] = np.where(has, t["near"] / cuts, np.nan)
        table["tss_center_cuts"] = t["center"]
        summary.update(tss_enrichment_score=t["library_score"], tss_sites=t["n_tss"],
                       tss_cut_fraction=float(t["near"].sum() / max(2 * total, 1)),
                       tss_profile=np.round(t["profile"], 4).tolist(),
                       tss_profile_x=t["profile_x"].tolist())
    else:
        table["tss_enrichment"] = np.nan
        table["tss_cut_fraction"] = np.nan
        summary["tss_enrichment_score"] = None

    if peaks:
        frac, lib = fraction_overlapping(frags, peaks)
        table["frip"] = frac
        summary.update(frip=lib, peaks=int(sum(len(s) for s, _ in peaks.values())))
    else:
        table["frip"] = np.nan
        summary["frip"] = None

    if blacklist:
        frac, lib = fraction_overlapping(frags, blacklist)
        table["blacklist_fraction"] = frac
        summary["blacklist_fraction"] = lib
    else:
        table["blacklist_fraction"] = np.nan

    table["mito_fraction"] = np.nan
    if fragment_stats is not None and "mito_read_pairs" in fragment_stats.columns:
        stats = fragment_stats.set_index("barcode")
        mito = table["barcode"].map(stats["mito_read_pairs"]).fillna(0).to_numpy(dtype=float)
        denom = mito + reads
        table["mito_fraction"] = np.where(denom > 0, mito / np.maximum(denom, 1), np.nan)
        all_mito = float(stats["mito_read_pairs"].sum())
        summary["mito_fraction"] = all_mito / (all_mito + float(reads.sum())) \
            if (all_mito + reads.sum()) else None
    return table, summary


def update_frip(table: pd.DataFrame, frags: Fragments, peaks: dict, source: str) -> float:
    """Recompute FRiP with another peak set; the earlier value is kept alongside.

    Returns the library-wide FRiP.
    """
    frac, lib = fraction_overlapping(frags, peaks)
    by_bc = dict(zip(frags.barcodes, frac))
    if "frip" in table.columns and "frip_preliminary" not in table.columns \
            and table["frip"].notna().any():
        table["frip_preliminary"] = table["frip"]
    table["frip"] = table["barcode"].map(by_bc)
    table.attrs["frip_source"] = source
    return lib
