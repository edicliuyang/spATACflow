#!/usr/bin/env python3
"""
tss_enrichment.py — Compute TSS enrichment score and fragment size distribution.

TSS enrichment:
  For each TSS, open a ±2000 bp window and count fragment cut sites (left = start,
  right = end, both already Tn5-corrected by step3) into 10 bp bins.
  Aggregate across all TSSs → normalize by flanking background (±1000–2000 bp).
  TSS enrichment score = max of the normalized profile.  Score >4 is good quality.

Fragment size distribution:
  Histogram of fragment sizes (end - start) up to 1000 bp.
  Good ATAC-seq shows a nucleosomal ladder: NFR peak <200 bp, mono-nuc ~200 bp,
  di-nuc ~400 bp.

Usage:
  python tss_enrichment.py --fragments outs/fragments.tsv.gz --tss ref/tss_grch38.bed
"""

import argparse
import gzip
import json
import sys
from pathlib import Path

import numpy as np

WINDOW   = 2000   # bp each side of TSS
BIN_SIZE = 10     # bp per bin
N_BINS   = (2 * WINDOW) // BIN_SIZE + 1   # 401
BG_BINS  = 100    # bins 0–99 and 301–400 used as background (±1000–2000 bp)
PASS_THRESHOLD = 4.0

# Contigs to skip
_SKIP_PREFIXES = ("chrUn", "chrEBV", "_random", "_alt", "_fix", "chrM")


def _skip_contig(chrom: str) -> bool:
    return any(chrom.startswith(p) or p in chrom for p in _SKIP_PREFIXES)


def parse_tss_bed(tss_bed: str) -> list[tuple[str, int]]:
    """
    Read a BED file (≥3 cols; 6-col strand-aware is preferred).
    Returns list of (chrom, tss_pos) tuples, deduplicated.
    For + strand (or unknown): TSS = start.
    For - strand: TSS = end - 1.
    """
    tss_list = []
    seen: set[tuple[str, int]] = set()
    with open(tss_bed) as fh:
        for line in fh:
            if line.startswith("#") or not line.strip():
                continue
            cols = line.split("\t")
            chrom = cols[0].strip()
            if _skip_contig(chrom):
                continue
            start = int(cols[1])
            end   = int(cols[2])
            strand = cols[5].strip() if len(cols) >= 6 else "+"
            tss = start if strand != "-" else end - 1
            key = (chrom, tss)
            if key not in seen:
                seen.add(key)
                tss_list.append(key)
    return tss_list


def compute_tss_profile(
    fragments_gz: str,
    tss_list: list[tuple[str, int]],
) -> tuple[np.ndarray, int]:
    """
    Returns (normalized_profile, n_tss_processed).
    normalized_profile is shape (N_BINS,): enrichment fold-over-background.
    """
    try:
        import pysam
    except ImportError:
        sys.exit("[tss] ERROR: pysam is required.  pip install pysam")

    profile = np.zeros(N_BINS, dtype=np.float64)
    n_processed = 0

    tbx = pysam.TabixFile(fragments_gz)
    valid_chroms = set(tbx.contigs)

    for chrom, tss_pos in tss_list:
        if chrom not in valid_chroms:
            continue

        fetch_start = max(0, tss_pos - WINDOW)
        fetch_end   = tss_pos + WINDOW + 1

        try:
            rows = tbx.fetch(chrom, fetch_start, fetch_end)
        except ValueError:
            continue

        local = np.zeros(N_BINS, dtype=np.float64)
        for row in rows:
            cols  = row.split("\t")
            f_start = int(cols[1])   # left cut (Tn5-corrected)
            f_end   = int(cols[2])   # right cut (Tn5-corrected)

            for cut in (f_start, f_end):
                offset = cut - tss_pos             # negative left of TSS
                if -WINDOW <= offset <= WINDOW:
                    idx = (offset + WINDOW) // BIN_SIZE
                    if 0 <= idx < N_BINS:
                        local[idx] += 1

        profile += local
        n_processed += 1

    tbx.close()

    if n_processed == 0:
        return profile, 0

    profile /= n_processed   # mean per TSS

    # Normalize by flanking background
    bg = np.mean(np.concatenate([profile[:BG_BINS], profile[N_BINS - BG_BINS:]]))
    if bg > 0:
        profile = profile / bg

    return profile, n_processed


MAX_FRAG_SIZE = 1000   # bp — cap for size histogram
NFR_MAX       = 147    # <147 bp = nucleosome-free region
MONO_MIN      = 147    # 147–294 bp = mono-nucleosomal
MONO_MAX      = 294
DI_MIN        = 294    # 294–500 bp = di-nucleosomal
DI_MAX        = 500


def compute_fragment_sizes(fragments_gz: str) -> np.ndarray:
    """
    Stream fragments.tsv.gz and return a size histogram array of length MAX_FRAG_SIZE+1
    (index = fragment size in bp, value = count).  Sizes > MAX_FRAG_SIZE are ignored.
    """
    counts = np.zeros(MAX_FRAG_SIZE + 1, dtype=np.int64)
    opener = gzip.open if fragments_gz.endswith(".gz") else open
    with opener(fragments_gz, "rt") as fh:
        for line in fh:
            if line.startswith("#"):
                continue
            cols = line.split("\t")
            if len(cols) < 3:
                continue
            try:
                size = int(cols[2]) - int(cols[1])
            except ValueError:
                continue
            if 1 <= size <= MAX_FRAG_SIZE:
                counts[size] += 1
    return counts


def _nearest_tss_distance(tss_positions: np.ndarray, pos: int) -> int | None:
    """Return absolute distance from pos to nearest TSS on this contig."""
    if tss_positions.size == 0:
        return None
    i = int(np.searchsorted(tss_positions, pos, side="left"))
    best = None
    if i < tss_positions.size:
        best = abs(int(tss_positions[i]) - pos)
    if i > 0:
        d2 = abs(int(tss_positions[i - 1]) - pos)
        best = d2 if best is None else min(best, d2)
    return best


def compute_cell_level_tss_qc(
    fragments_gz: str,
    tss_list: list[tuple[str, int]],
) -> dict:
    """
    Compute per-barcode unique fragment count and an approximate cell-level TSS score.

    Score definition (cut-site based):
      tss_score = center_cuts / max(flank_cuts / 2, 1)
      center window: |d| <= 50 bp from nearest TSS
      flank window:  900 <= |d| <= 1000 bp from nearest TSS
    """
    tss_by_chrom: dict[str, np.ndarray] = {}
    for chrom, _ in tss_list:
        tss_by_chrom.setdefault(chrom, [])
    for chrom, tss in tss_list:
        tss_by_chrom[chrom].append(tss)
    for chrom in list(tss_by_chrom.keys()):
        tss_by_chrom[chrom] = np.array(sorted(set(tss_by_chrom[chrom])), dtype=np.int32)

    unique_frags: dict[str, int] = {}
    center_cuts: dict[str, int] = {}
    flank_cuts: dict[str, int] = {}

    opener = gzip.open if fragments_gz.endswith(".gz") else open
    with opener(fragments_gz, "rt") as fh:
        for line in fh:
            if line.startswith("#"):
                continue
            cols = line.split("\t")
            if len(cols) < 4:
                continue
            chrom = cols[0]
            try:
                start = int(cols[1])
                end = int(cols[2])
            except ValueError:
                continue
            bc = cols[3].strip()

            unique_frags[bc] = unique_frags.get(bc, 0) + 1
            arr = tss_by_chrom.get(chrom)
            if arr is None or arr.size == 0:
                continue

            for cut in (start, end):
                d = _nearest_tss_distance(arr, cut)
                if d is None:
                    continue
                if d <= 50:
                    center_cuts[bc] = center_cuts.get(bc, 0) + 1
                elif 900 <= d <= 1000:
                    flank_cuts[bc] = flank_cuts.get(bc, 0) + 1

    rows = []
    for bc, nfrag in unique_frags.items():
        c = center_cuts.get(bc, 0)
        f = flank_cuts.get(bc, 0)
        denom = max(f / 2.0, 1.0)
        score = c / denom
        rows.append((bc, nfrag, c, f, score))

    rows.sort(key=lambda x: x[1], reverse=True)
    return {"rows": rows, "n_barcodes": len(rows)}


def plot_fragment_sizes(counts: np.ndarray, fracs: dict, output_png: str) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("[tss] matplotlib not available — skipping fragment size plot.", file=sys.stderr)
        return

    sizes = np.arange(len(counts))
    total = counts.sum()
    if total == 0:
        return

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.fill_between(sizes[1:], counts[1:], alpha=0.4, color="#2563eb")
    ax.plot(sizes[1:], counts[1:], color="#2563eb", linewidth=1.0)

    # Shade regions
    ax.axvspan(1,        NFR_MAX,  alpha=0.07, color="#34c759", label=f"NFR <{NFR_MAX} bp  ({fracs['nfr_frac']*100:.1f}%)")
    ax.axvspan(MONO_MIN, MONO_MAX, alpha=0.07, color="#ff9f0a", label=f"Mono {MONO_MIN}–{MONO_MAX} bp  ({fracs['mono_frac']*100:.1f}%)")
    ax.axvspan(DI_MIN,   DI_MAX,   alpha=0.07, color="#ff3b30", label=f"Di {DI_MIN}–{DI_MAX} bp  ({fracs['di_frac']*100:.1f}%)")

    ax.set_xlabel("Fragment size (bp)")
    ax.set_ylabel("Fragment count")
    ax.set_title("Fragment size distribution", fontsize=11, fontweight="bold")
    ax.set_xlim(0, MAX_FRAG_SIZE)
    ax.set_ylim(bottom=0)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output_png, dpi=150)
    plt.close(fig)


def plot_tss_profile(profile: np.ndarray, score: float, output_png: str) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("[tss] matplotlib not available — skipping plot.", file=sys.stderr)
        return

    positions = np.arange(N_BINS) * BIN_SIZE - WINDOW

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(positions, profile, color="#2563eb", linewidth=1.5)
    ax.axhline(1.0, color="#9ca3af", linestyle="--", linewidth=0.8, label="background")
    ax.axhline(PASS_THRESHOLD, color="#ef4444", linestyle="--", linewidth=0.8,
               label=f"threshold ({PASS_THRESHOLD})")
    ax.set_xlabel("Distance from TSS (bp)")
    ax.set_ylabel("Normalized enrichment")
    badge = "PASS" if score >= PASS_THRESHOLD else "LOW"
    ax.set_title(f"TSS enrichment  —  score: {score:.2f}  [{badge}]",
                 fontsize=11, fontweight="bold")
    ax.legend(fontsize=8)
    ax.set_xlim(-WINDOW, WINDOW)
    ax.set_ylim(bottom=0)
    fig.tight_layout()
    fig.savefig(output_png, dpi=150)
    plt.close(fig)


def plot_cell_tss_vs_fragments(rows: list[tuple[str, int, int, int, float]], output_png: str) -> None:
    """Hexbin plot of per-barcode unique fragments vs approximate TSS score."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("[tss] matplotlib not available — skipping cell-level TSS plot.", file=sys.stderr)
        return

    if not rows:
        return

    x = np.array([max(r[1], 1) for r in rows], dtype=np.float64)
    y = np.array([r[4] for r in rows], dtype=np.float64)

    fig, ax = plt.subplots(figsize=(7.5, 5))
    hb = ax.hexbin(
        x, y,
        xscale="log",
        gridsize=70,
        mincnt=1,
        bins="log",
        cmap="Blues",
    )
    cb = fig.colorbar(hb, ax=ax)
    cb.set_label("log10(bin count)")
    ax.axvline(1000, color="#6b7280", linestyle="--", linewidth=0.9)
    ax.axhline(4.0, color="#6b7280", linestyle="--", linewidth=0.9)
    ax.set_xlabel("Number of unique fragments")
    ax.set_ylabel("TSS enrichment score (approx.)")
    ax.set_title("Cell-level TSS vs unique fragments", fontsize=11, fontweight="bold")
    ax.set_ylim(bottom=min(-1.0, float(np.nanmin(y)) - 0.5))
    fig.tight_layout()
    fig.savefig(output_png, dpi=150)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fragments", required=True,
                    help="Path to fragments.tsv.gz (must have .tbi tabix index).")
    ap.add_argument("--tss",       required=True,
                    help="Path to TSS BED file (generate once with ref/make_tss_bed.py).")
    ap.add_argument("--output",    default="outs/",
                    help="Output directory (default: outs/).")
    args = ap.parse_args()

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    tbi = args.fragments + ".tbi"
    if not Path(tbi).exists():
        sys.exit(f"[tss] ERROR: tabix index not found: {tbi}\n"
                 f"[tss] Run: tabix -p bed {args.fragments}")

    print(f"[tss] Loading TSS positions from {args.tss} ...")
    tss_list = parse_tss_bed(args.tss)
    print(f"[tss] {len(tss_list):,} unique TSS positions loaded.")

    print(f"[tss] Computing enrichment profile (this takes ~2 min) ...")
    profile, n_proc = compute_tss_profile(args.fragments, tss_list)

    if n_proc == 0:
        print("[tss] WARNING: no TSS positions overlapped the fragment file — "
              "check that chromosome names match (e.g. chr1 vs 1).", file=sys.stderr)
        score = 0.0
    else:
        score = float(np.max(profile))

    badge = "PASS" if score >= PASS_THRESHOLD else "LOW"
    print(f"[tss] TSS enrichment score: {score:.2f}  ({badge})  "
          f"[{n_proc:,} TSSs processed]")

    # Fragment size distribution
    print(f"[tss] Computing fragment size distribution ...")
    frag_counts = compute_fragment_sizes(args.fragments)
    total_frags = int(frag_counts.sum())
    fracs: dict = {}
    if total_frags > 0:
        fracs = {
            "nfr_frac":  float(frag_counts[1:NFR_MAX].sum()  / total_frags),
            "mono_frac": float(frag_counts[MONO_MIN:MONO_MAX].sum() / total_frags),
            "di_frac":   float(frag_counts[DI_MIN:DI_MAX].sum()    / total_frags),
        }
        print(f"[tss] NFR (<{NFR_MAX} bp): {fracs['nfr_frac']*100:.1f}%  "
              f"Mono ({MONO_MIN}–{MONO_MAX} bp): {fracs['mono_frac']*100:.1f}%  "
              f"Di ({DI_MIN}–{DI_MAX} bp): {fracs['di_frac']*100:.1f}%")
    else:
        fracs = {"nfr_frac": 0.0, "mono_frac": 0.0, "di_frac": 0.0}

    # Write plain-text score (for shell log extraction)
    (out_dir / "tss_enrichment_score.txt").write_text(f"{score:.4f}\n")

    # Write JSON (for make_web_summary.py)
    json_path = out_dir / "tss_enrichment.json"
    json_path.write_text(json.dumps({
        "tss_enrichment_score": round(score, 4),
        "pass_qc":              score >= PASS_THRESHOLD,
        "n_tss_processed":      n_proc,
        "nfr_frac":             round(fracs["nfr_frac"],  4),
        "mono_frac":            round(fracs["mono_frac"], 4),
        "di_frac":              round(fracs["di_frac"],   4),
    }, indent=2) + "\n")

    # Write TSS profile plot
    png_path = str(out_dir / "tss_enrichment_profile.png")
    plot_tss_profile(profile, score, png_path)

    # Write fragment size distribution plot
    frag_png = str(out_dir / "fragment_size_distribution.png")
    plot_fragment_sizes(frag_counts, fracs, frag_png)

    # Cell-level TSS-vs-fragments QC (barcode-level)
    print("[tss] Computing cell-level TSS-vs-fragments QC ...")
    cell_qc = compute_cell_level_tss_qc(args.fragments, tss_list)
    cell_png = str(out_dir / "cell_tss_vs_fragments.png")
    plot_cell_tss_vs_fragments(cell_qc["rows"], cell_png)

    # Save per-barcode table (for downstream comparisons)
    cell_csv = out_dir / "cell_tss_qc.csv"
    with open(cell_csv, "w") as fh:
        fh.write("barcode,unique_fragments,tss_center_cuts,tss_flank_cuts,tss_score_approx\n")
        for bc, nfrag, center, flank, score_i in cell_qc["rows"]:
            fh.write(f"{bc},{nfrag},{center},{flank},{score_i:.6f}\n")

    print(f"[tss] Outputs: {json_path}  {png_path}  {frag_png}  {cell_png}  {cell_csv}")


if __name__ == "__main__":
    main()
