"""Transcription-factor motifs: occurrences in peaks, enrichment, per-spot activity.

Needs the genome FASTA (reference.fasta) and a motif file (reference.motifs) in
JASPAR PFM or MEME format; without either the step is skipped and says so.

Occurrences   log-odds PWM scan of both strands of every peak.  The threshold of
              each motif is the score reached with probability 5e-5 at a random
              position under the peaks' own base composition (exact score
              distribution by dynamic programming), as motifmatchr does.
Enrichment    hypergeometric test of a peak set (the marker peaks of a domain)
              against background peaks drawn to match its GC content.
Activity      chromVAR-style deviations: for every spot and motif, accessibility
              of the peaks carrying the motif relative to expectation from spot
              depth and average peak accessibility, standardised against
              background peak sets matched for GC content and accessibility.
              Background matching uses a quantile grid, a simplification of
              chromVAR's density sampling; run chromVAR itself on the exported
              matrices when its exact procedure is required.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse, stats

from spatacflow.analysis.differential import bh_adjust
from spatacflow.utils.io import open_text

BASES = "ACGT"
_CODE = np.full(256, 4, dtype=np.uint8)
for _i, _b in enumerate(BASES):
    _CODE[ord(_b)] = _i
    _CODE[ord(_b.lower())] = _i


@dataclass
class Motif:
    id: str
    name: str
    counts: np.ndarray            # width × 4 (A, C, G, T), counts or probabilities

    @property
    def width(self) -> int:
        return int(self.counts.shape[0])


# ── reading motif files ───────────────────────────────────────────────────────

def read_motifs(path: str | Path) -> list[Motif]:
    """Motifs from a JASPAR PFM file (">ID NAME" + four rows) or a MEME file."""
    text = open_text(path).read()
    if re.search(r"^MEME version", text, flags=re.M) or re.search(r"^MOTIF\s", text, flags=re.M):
        return _read_meme(text)
    return _read_jaspar(text)


def _read_jaspar(text: str) -> list[Motif]:
    motifs = []
    header, rows = None, {}

    def flush():
        if header is not None and len(rows) == 4:
            mat = np.array([rows[b] for b in BASES], dtype=float).T
            if mat.ndim == 2 and mat.shape[0] > 0:
                parts = header.split(None, 1)
                motifs.append(Motif(parts[0], parts[1].strip() if len(parts) > 1 else parts[0],
                                    mat))

    plain: list[list[float]] = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith(">"):
            if header is not None and not rows and len(plain) == 4:
                rows = dict(zip(BASES, plain))
            flush()
            header, rows, plain = line[1:].strip(), {}, []
            continue
        numbers = [float(v) for v in re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?",
                                                line.split("[", 1)[-1])]
        letter = line[0].upper()
        if "[" in line and letter in BASES:
            rows[letter] = numbers
        else:                                   # raw PFM: four unlabelled rows A, C, G, T
            plain.append([float(v) for v in line.replace("[", " ").replace("]", " ").split()
                          if re.fullmatch(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", v)])
    if header is not None and not rows and len(plain) == 4:
        rows = dict(zip(BASES, plain))
    flush()
    return motifs


def _read_meme(text: str) -> list[Motif]:
    motifs = []
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if line.startswith("MOTIF"):
            parts = line.split()
            mid = parts[1]
            name = parts[2] if len(parts) > 2 else mid
            while i < len(lines) and "letter-probability matrix" not in lines[i]:
                i += 1
            if i >= len(lines):
                break
            m = re.search(r"w=\s*(\d+)", lines[i])
            rows = []
            i += 1
            while i < len(lines):
                vals = lines[i].split()
                if len(vals) != 4:
                    break
                try:
                    rows.append([float(v) for v in vals])
                except ValueError:
                    break
                i += 1
                if m and len(rows) == int(m.group(1)):
                    break
            if rows:
                motifs.append(Motif(mid, name, np.array(rows, dtype=float)))
            continue
        i += 1
    return motifs


# ── PWMs and thresholds ───────────────────────────────────────────────────────

def log_odds(motif: Motif, background: np.ndarray, *, pseudocount: float = 0.8) -> np.ndarray:
    """width × 4 log2-odds matrix."""
    counts = np.asarray(motif.counts, dtype=float)
    total = counts.sum(axis=1, keepdims=True)
    if np.all(total <= 1.0 + 1e-6):               # probabilities: treat as 100 sites
        counts = counts * 100.0
        total = counts.sum(axis=1, keepdims=True)
    prob = (counts + pseudocount * background) / (total + pseudocount)
    return np.log2(prob / background)


def score_threshold(pwm: np.ndarray, background: np.ndarray, *, pvalue: float = 5e-5,
                    step: float = 0.05) -> float:
    """Smallest score s with P(score >= s) <= pvalue at a random background position."""
    ints = np.round(pwm / step).astype(np.int64)
    lo = int(ints.min(axis=1).sum())
    hi = int(ints.max(axis=1).sum())
    dist = np.zeros(hi - lo + 1)
    offset = 0
    dist[0] = 1.0
    span = 1
    for row in ints:
        rmin = int(row.min())
        new = np.zeros(hi - lo + 1)
        for b in range(4):
            shift = int(row[b]) - rmin
            new[shift:shift + span] += dist[:span] * background[b]
        span += int(row.max()) - rmin
        offset += rmin
        dist = new
    tail = np.cumsum(dist[::-1])[::-1]             # P(score index >= k)
    ok = np.flatnonzero(tail <= pvalue)
    k = int(ok[0]) if len(ok) else len(dist)       # unreachable threshold when none
    return (k + offset) * step - 0.5 * step


# ── sequences ─────────────────────────────────────────────────────────────────

def peak_sequences(fasta: str | Path, peaks: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Base codes of all peaks, concatenated with an N between peaks.

    Returns (codes uint8 with A,C,G,T = 0..3 and anything else 4, offsets) where
    peak i occupies codes[offsets[i]:offsets[i + 1] - 1].
    """
    try:
        import pysam
    except ImportError as exc:                     # pragma: no cover
        raise RuntimeError("reading the genome FASTA needs pysam (pip install pysam)") from exc
    fa = pysam.FastaFile(str(fasta))
    known = set(fa.references)
    chunks, offsets, pos = [], [0], 0
    sep = np.array([4], dtype=np.uint8)
    for chrom, start, end in zip(peaks["chrom"], peaks["start"], peaks["end"]):
        if chrom in known:
            seq = fa.fetch(chrom, max(int(start), 0), int(end))
            codes = _CODE[np.frombuffer(seq.encode("ascii", "replace"), dtype=np.uint8)]
        else:
            codes = np.zeros(0, dtype=np.uint8)
        chunks.extend([codes, sep])
        pos += len(codes) + 1
        offsets.append(pos)
    fa.close()
    return (np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.uint8),
            np.asarray(offsets, dtype=np.int64))


def gc_content(codes: np.ndarray, offsets: np.ndarray) -> np.ndarray:
    gc = np.concatenate([[0], np.cumsum((codes == 1) | (codes == 2))])
    acgt = np.concatenate([[0], np.cumsum(codes < 4)])
    a, b = offsets[:-1], offsets[1:]
    n = acgt[b] - acgt[a]
    return np.where(n > 0, (gc[b] - gc[a]) / np.maximum(n, 1), np.nan)


def base_frequencies(codes: np.ndarray) -> np.ndarray:
    counts = np.bincount(codes[codes < 4], minlength=4).astype(float)
    if counts.sum() == 0:
        return np.full(4, 0.25)
    freq = counts / counts.sum()
    at, gc = 0.5 * (freq[0] + freq[3]), 0.5 * (freq[1] + freq[2])   # strand-symmetric
    return np.array([at, gc, gc, at])


# ── scanning ──────────────────────────────────────────────────────────────────

def _scan_numpy(codes: np.ndarray, offsets: np.ndarray, pwm5: np.ndarray, rc5: np.ndarray,
                threshold: float) -> np.ndarray:
    w = pwm5.shape[0]
    n = len(codes) - w + 1
    hits = np.zeros(len(offsets) - 1, dtype=bool)
    if n <= 0:
        return hits
    fwd = np.zeros(n, dtype=np.float32)
    rev = np.zeros(n, dtype=np.float32)
    for j in range(w):
        window = codes[j:j + n]
        fwd += pwm5[j][window]
        rev += rc5[j][window]
    pos = np.flatnonzero(np.maximum(fwd, rev) >= threshold)
    if len(pos):
        hits[np.unique(np.searchsorted(offsets, pos, side="right") - 1)] = True
    return hits


def _make_numba_scan():
    try:
        import numba
    except ImportError:
        return None

    @numba.njit(parallel=True, cache=False, nogil=True)
    def scan(codes, offsets, pwm5, rc5, threshold):      # pragma: no cover
        n_peaks = offsets.shape[0] - 1
        w = pwm5.shape[0]
        hits = np.zeros(n_peaks, dtype=np.bool_)
        for p in numba.prange(n_peaks):
            a = offsets[p]
            b = offsets[p + 1] - 1 - w + 1
            for i in range(a, b):
                f = 0.0
                r = 0.0
                for j in range(w):
                    c = codes[i + j]
                    f += pwm5[j, c]
                    r += rc5[j, c]
                if f >= threshold or r >= threshold:
                    hits[p] = True
                    break
        return hits

    return scan


_NUMBA_SCAN = None


def scan_motifs(codes: np.ndarray, offsets: np.ndarray, motifs: list[Motif], *,
                pvalue: float = 5e-5, background: np.ndarray | None = None,
                use_numba: bool = True, log=None) -> sparse.csc_matrix:
    """Peaks × motifs boolean matrix: the motif occurs in the peak (either strand)."""
    global _NUMBA_SCAN
    bg = base_frequencies(codes) if background is None else np.asarray(background, dtype=float)
    scan = None
    if use_numba:
        if _NUMBA_SCAN is None:
            _NUMBA_SCAN = _make_numba_scan() or False
        scan = _NUMBA_SCAN or None
    n_peaks = len(offsets) - 1
    cols, rows = [], []
    for k, motif in enumerate(motifs):
        pwm = log_odds(motif, bg)
        thr = score_threshold(pwm, bg, pvalue=pvalue)
        pad = np.full((pwm.shape[0], 1), -1e6)
        pwm5 = np.ascontiguousarray(np.hstack([pwm, pad]), dtype=np.float32)
        rc5 = np.ascontiguousarray(np.hstack([pwm[::-1, ::-1], pad]), dtype=np.float32)
        if scan is not None:
            hits = scan(codes, offsets, pwm5, rc5, np.float32(thr))
        else:
            hits = _scan_numpy(codes, offsets, pwm5, rc5, thr)
        idx = np.flatnonzero(hits)
        rows.append(idx)
        cols.append(np.full(len(idx), k, dtype=np.int64))
        if log and (k + 1) % 200 == 0:
            log(f"scanned {k + 1}/{len(motifs)} motifs")
    r = np.concatenate(rows) if rows else np.zeros(0, dtype=np.int64)
    c = np.concatenate(cols) if cols else np.zeros(0, dtype=np.int64)
    return sparse.csc_matrix((np.ones(len(r), dtype=bool), (r, c)),
                             shape=(n_peaks, len(motifs)))


# ── enrichment ────────────────────────────────────────────────────────────────

def matched_background(foreground: np.ndarray, gc: np.ndarray, *, n: int = 10000,
                       n_bins: int = 40, seed: int = 0) -> np.ndarray:
    """Peaks outside the foreground, sampled to follow its GC distribution."""
    rng = np.random.default_rng(seed)
    is_fg = np.zeros(len(gc), dtype=bool)
    is_fg[foreground] = True
    pool = np.flatnonzero(~is_fg & np.isfinite(gc))
    if len(pool) <= n:
        return pool
    edges = np.linspace(0, 1, n_bins + 1)
    fg_bin = np.clip(np.digitize(gc[foreground][np.isfinite(gc[foreground])], edges) - 1,
                     0, n_bins - 1)
    pool_bin = np.clip(np.digitize(gc[pool], edges) - 1, 0, n_bins - 1)
    share = np.bincount(fg_bin, minlength=n_bins) / max(len(fg_bin), 1)
    chosen = []
    for b in range(n_bins):
        members = pool[pool_bin == b]
        want = int(round(share[b] * n))
        if want and len(members):
            chosen.append(rng.choice(members, size=min(want, len(members)), replace=False))
    return np.sort(np.concatenate(chosen)) if chosen else pool[:n]


def enrichment(M, foreground: np.ndarray, motifs: list[Motif], *,
               background: np.ndarray | None = None) -> pd.DataFrame:
    """Hypergeometric enrichment of every motif in the foreground peaks."""
    M = sparse.csc_matrix(M)
    n_peaks = M.shape[0]
    fg = np.asarray(foreground, dtype=np.int64)
    bg = np.setdiff1d(np.arange(n_peaks), fg) if background is None \
        else np.asarray(background, dtype=np.int64)
    rows = sparse.csr_matrix(M)
    k_fg = np.asarray(rows[fg].sum(axis=0)).ravel().astype(float)
    k_bg = np.asarray(rows[bg].sum(axis=0)).ravel().astype(float)
    n_fg, n_bg = len(fg), len(bg)
    p = stats.hypergeom.sf(k_fg - 1, n_fg + n_bg, k_fg + k_bg, n_fg)
    with np.errstate(divide="ignore", invalid="ignore"):
        fold = (k_fg / max(n_fg, 1)) / np.where(k_bg > 0, k_bg / max(n_bg, 1), np.nan)
    out = pd.DataFrame({
        "motif_id": [m.id for m in motifs], "motif": [m.name for m in motifs],
        "foreground_hits": k_fg.astype(int), "foreground_peaks": n_fg,
        "background_hits": k_bg.astype(int), "background_peaks": n_bg,
        "fold_enrichment": fold, "pvalue": p, "padj": bh_adjust(p)})
    return out.sort_values("pvalue", kind="stable").reset_index(drop=True)


# ── per-spot activity ─────────────────────────────────────────────────────────

def background_peaks(gc: np.ndarray, mean_access: np.ndarray, *, iterations: int = 50,
                     n_bins: int = 20, seed: int = 0) -> np.ndarray:
    """iterations × peaks: for every peak, peaks of similar GC and accessibility."""
    rng = np.random.default_rng(seed)
    n = len(gc)
    g = np.nan_to_num(gc, nan=np.nanmedian(gc) if np.isfinite(gc).any() else 0.5)
    a = np.log10(np.maximum(mean_access, 1e-12))

    def qbin(v):
        edges = np.unique(np.quantile(v, np.linspace(0, 1, n_bins + 1)))
        return np.clip(np.searchsorted(edges, v, side="right") - 1, 0, max(len(edges) - 2, 0))

    cell = qbin(g) * (n_bins + 1) + qbin(a)
    order = np.argsort(cell, kind="stable")
    sorted_cell = cell[order]
    starts = np.searchsorted(sorted_cell, sorted_cell, side="left")
    ends = np.searchsorted(sorted_cell, sorted_cell, side="right")
    out = np.empty((iterations, n), dtype=np.int64)
    for b in range(iterations):
        pick = starts + (rng.random(n) * (ends - starts)).astype(np.int64)
        out[b, order] = order[pick]
    return out


def deviations(X, M, gc: np.ndarray, *, iterations: int = 50, seed: int = 0,
               log=None) -> dict:
    """chromVAR-style motif activity.

    X  spots × peaks counts;  M  peaks × motifs occurrence matrix.
    Returns {"z" (spots × motifs), "deviation", "variability", "n_peaks"}.
    """
    X = sparse.csr_matrix(X, dtype=np.float64)
    M = sparse.csr_matrix(M, dtype=np.float64)
    depth = np.asarray(X.sum(axis=1)).ravel()
    peak_total = np.asarray(X.sum(axis=0)).ravel()
    total = peak_total.sum()
    if total <= 0:
        raise ValueError("the count matrix is empty")
    share = peak_total / total

    def dev(Mb):
        observed = np.asarray((X @ Mb).todense())
        expected = np.outer(depth, np.asarray(share @ Mb).ravel())
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(expected > 0, (observed - expected) / expected, 0.0)

    raw = dev(M)
    bg = background_peaks(gc, peak_total / max(X.shape[0], 1), iterations=iterations, seed=seed)
    n_peaks = M.shape[0]
    s1 = np.zeros_like(raw)
    s2 = np.zeros_like(raw)
    for b in range(iterations):
        P = sparse.csr_matrix((np.ones(n_peaks), (bg[b], np.arange(n_peaks))),
                              shape=(n_peaks, n_peaks))
        d = dev(P @ M)
        s1 += d
        s2 += d * d
        if log and (b + 1) % 10 == 0:
            log(f"motif background {b + 1}/{iterations}")
    mean = s1 / iterations
    sd = np.sqrt(np.maximum(s2 / iterations - mean ** 2, 0) * iterations / max(iterations - 1, 1))
    with np.errstate(divide="ignore", invalid="ignore"):
        z = np.where(sd > 0, (raw - mean) / sd, 0.0)
    z[depth <= 0] = 0.0
    used = depth > 0
    return {"z": z.astype(np.float32), "deviation": (raw - mean).astype(np.float32),
            "variability": z[used].std(axis=0, ddof=1) if used.sum() > 1 else np.zeros(M.shape[1]),
            "n_spots": int(used.sum()),
            "n_peaks": np.asarray(M.sum(axis=0)).ravel().astype(int)}


def motif_table(motifs: list[Motif], result: dict) -> pd.DataFrame:
    """Motifs ranked by variability (the standard deviation of the per-spot z-scores).

    Without motif-specific variation the z-scores have unit variance, so
    (n − 1) · variability² follows a chi-square distribution with n − 1 degrees of
    freedom (the chromVAR test).  With hundreds of spots the test detects very
    small excesses: read the p-value together with the variability itself.
    """
    v = np.asarray(result["variability"], dtype=float)
    n = int(result.get("n_spots") or 0)
    has = np.asarray(result["n_peaks"]) > 0
    p = np.where(has, stats.chi2.sf((n - 1) * v ** 2, n - 1), np.nan) if n > 1 \
        else np.full(len(v), np.nan)
    out = pd.DataFrame({"motif_id": [m.id for m in motifs], "motif": [m.name for m in motifs],
                        "width": [m.width for m in motifs], "peaks_with_motif": result["n_peaks"],
                        "variability": v, "pvalue": p, "padj": bh_adjust(p)})
    return out.sort_values("variability", ascending=False, kind="stable").reset_index(drop=True)
