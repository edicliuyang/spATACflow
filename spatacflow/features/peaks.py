"""Peak calling on pseudobulk fragments, and the peak set every matrix is built on.

Calling
    macs3      MACS3 callpeak on the fragments of the chosen barcodes.
                 peak_input: cutsites   the two Tn5 cut sites of each fragment as
                                        1-bp tags, --shift -75 --extsize 150
                                        (signal centred on insertions; default)
                 peak_input: fragments  -f FRAG --max-count 1: whole fragments,
                                        each unique barcode-fragment once
               Either way a fragment counts once however many read pairs stand
               behind it (column 5 is ignored): duplicates were collapsed per
               barcode and must not be re-inflated.
    builtin    no external tool: cut sites in 100-bp bins, a 300-bp sliding
               window tested against max(genome-wide rate, local 10-kb rate) with
               a Poisson tail, Benjamini-Hochberg across windows.  Coarser than
               MACS3; it is the fallback when macs3 is not installed and the
               source of the preliminary peaks used for a first FRiP.

Peak set
    Summits are extended to a fixed width (analysis.peak_width, 501 bp) so that
    counts are comparable between peaks; overlapping peaks are resolved by
    keeping the more significant one, repeatedly (so no two peaks overlap).
    Peaks on unplaced / mitochondrial contigs, overlapping the blacklist or
    running off a chromosome end are dropped.

peaks.bed columns: chrom, start, end, name, score (-log10 q, capped at 1000),
strand (.), signal, -log10 p, -log10 q, summit offset.
"""
from __future__ import annotations

import gzip
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from spatacflow.utils.io import Fragments, is_primary_contig, iter_fragment_lines

PEAK_COLUMNS = ["chrom", "start", "end", "name", "score", "strand", "signal", "pvalue",
                "qvalue", "summit"]


def have_macs3() -> bool:
    return shutil.which("macs3") is not None


def effective_genome_size(chrom_sizes: dict | None, given=None) -> str:
    """Value for MACS3 -g: as given, else ~ mappable share of the primary contigs."""
    if given not in (None, ""):
        return str(given)
    if chrom_sizes:
        total = sum(v for k, v in chrom_sizes.items() if is_primary_contig(k))
        if total > 0:
            return str(int(total * 0.9))
    return "hs"


def write_cutsite_bed(fragments: str | Path, out: str | Path, barcodes: set | None = None) -> int:
    """Both ends of every fragment as stranded 1-bp BED lines; returns fragments used."""
    n = 0
    with gzip.open(out, "wt", compresslevel=1) as fh:
        for line in iter_fragment_lines(fragments):
            parts = line.split("\t", 4)
            if len(parts) < 4:
                continue
            if barcodes is not None:
                bc = parts[3].strip()
                if bc not in barcodes and bc.rsplit("-", 1)[0] not in barcodes:
                    continue
            chrom, start, end = parts[0], int(parts[1]), int(parts[2])
            fh.write(f"{chrom}\t{start}\t{start + 1}\t.\t.\t+\n"
                     f"{chrom}\t{end - 1}\t{end}\t.\t.\t-\n")
            n += 1
    return n


def run_macs3(fragments: str | Path, out_dir: str | Path, *, name: str = "pseudobulk",
              barcodes: list[str] | None = None, genome_size: str = "hs",
              qvalue: float = 0.01, peak_input: str = "cutsites", log=None) -> Path:
    """Run macs3 callpeak; returns the narrowPeak file."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    base = ["macs3", "callpeak", "-g", str(genome_size), "-q", str(qvalue), "-n", name,
            "--outdir", str(out_dir), "--nomodel", "--call-summits"]
    tmp = None
    if peak_input == "fragments":
        cmd = base + ["-t", str(fragments), "-f", "FRAG", "--max-count", "1"]
        if barcodes is not None:
            bc_file = out_dir / f"{name}.barcodes.txt"
            bc_file.write_text("\n".join(barcodes) + "\n")
            cmd += ["--barcodes", str(bc_file)]
    else:
        tmp = out_dir / f"{name}.cutsites.bed.gz"
        n = write_cutsite_bed(fragments, tmp, set(barcodes) if barcodes is not None else None)
        if n == 0:
            raise RuntimeError("no fragments for the chosen barcodes: nothing to call peaks on")
        cmd = base + ["-t", str(tmp), "-f", "BED", "--shift", "-75", "--extsize", "150",
                      "--keep-dup", "all"]
    log_path = out_dir / f"{name}.macs3.log"
    with open(log_path, "wb") as fh:
        fh.write((" ".join(cmd) + "\n").encode())
        fh.flush()
        rc = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT).returncode
    if tmp is not None:
        tmp.unlink(missing_ok=True)
    if rc != 0:
        raise RuntimeError(f"macs3 callpeak failed (exit code {rc}); see {log_path}")
    narrow = out_dir / f"{name}_peaks.narrowPeak"
    if not narrow.exists():
        raise RuntimeError(f"macs3 finished without {narrow}")
    if log:
        log(f"macs3 ({peak_input}): {sum(1 for _ in open(narrow)):,} summits in {narrow.name}")
    return narrow


def read_narrowpeak(path: str | Path) -> pd.DataFrame:
    """narrowPeak -> DataFrame with an absolute summit position."""
    cols = ["chrom", "start", "end", "name", "score", "strand", "signal", "pvalue", "qvalue",
            "summit"]
    try:
        df = pd.read_csv(path, sep="\t", header=None, names=cols, comment="#")
    except pd.errors.EmptyDataError:
        df = pd.DataFrame(columns=cols)
    df["summit_pos"] = df["start"] + df["summit"].where(df["summit"] >= 0,
                                                       (df["end"] - df["start"]) // 2)
    return df


def builtin_summits(frags: Fragments, *, qvalue: float = 0.01, bin_size: int = 100,
                    min_count: int = 5, barcodes_mask: np.ndarray | None = None) -> pd.DataFrame:
    """Peak summits from cut-site density, without external tools (see module docstring)."""
    from scipy import ndimage as ndi
    from scipy.stats import poisson

    sel = None
    if barcodes_mask is not None:
        sel = np.asarray(barcodes_mask, dtype=bool)[frags.barcode]
    chrom = frags.chrom if sel is None else frags.chrom[sel]
    start = frags.start if sel is None else frags.start[sel]
    end = frags.end if sel is None else frags.end[sel]
    order = np.argsort(chrom, kind="stable")
    codes = chrom[order]
    bounds = np.flatnonzero(np.diff(codes)) + 1
    seg_start = np.concatenate([[0], bounds])
    seg_end = np.concatenate([bounds, [len(codes)]])

    per_chrom = []
    total_cuts = 0
    total_bins = 0
    for a, b in zip(seg_start, seg_end):
        if b <= a:
            continue
        name = frags.chroms[int(codes[a])]
        if not is_primary_contig(name):
            continue
        idx = order[a:b]
        cuts = np.concatenate([start[idx].astype(np.int64), end[idx].astype(np.int64) - 1])
        counts = np.bincount(cuts // bin_size)
        per_chrom.append((name, counts))
        total_cuts += len(cuts)
        total_bins += len(counts)
    if not per_chrom or total_cuts == 0:
        return pd.DataFrame(columns=PEAK_COLUMNS + ["summit_pos"])
    genome_rate = total_cuts / total_bins * 3.0             # per 3-bin window

    rows = []
    for name, counts in per_chrom:
        window = np.convolve(counts, np.ones(3, dtype=np.int64), mode="same")
        local = ndi.uniform_filter1d(counts.astype(np.float64), size=101, mode="nearest") * 3.0
        lam = np.maximum(local, genome_rate)
        cand = np.flatnonzero(window >= min_count)
        if len(cand) == 0:
            continue
        p = poisson.sf(window[cand] - 1, lam[cand])
        rows.append((name, cand, window[cand], lam[cand], p, counts))
    if not rows:
        return pd.DataFrame(columns=PEAK_COLUMNS + ["summit_pos"])
    all_p = np.concatenate([r[4] for r in rows])
    # Benjamini-Hochberg over every window tested (windows below min_count are not
    # tested but are counted in the number of hypotheses, which is conservative)
    m = total_bins
    order_p = np.argsort(all_p)
    ranked = all_p[order_p] * m / (np.arange(len(all_p)) + 1)
    q_sorted = np.minimum.accumulate(ranked[::-1])[::-1]
    q = np.empty_like(q_sorted)
    q[order_p] = np.minimum(q_sorted, 1.0)

    out = []
    offset = 0
    for name, cand, win, lam, p, counts in rows:
        qq = q[offset:offset + len(cand)]
        offset += len(cand)
        sig = qq <= qvalue
        if not sig.any():
            continue
        bins = cand[sig]
        # consecutive significant windows form one region; its summit is the best window
        breaks = np.flatnonzero(np.diff(bins) > 1) + 1
        starts_i = np.concatenate([[0], breaks])
        ends_i = np.concatenate([breaks, [len(bins)]])
        wsig, lsig, psig, qsig = win[sig], lam[sig], p[sig], qq[sig]
        for s, e in zip(starts_i, ends_i):
            k = s + int(np.argmax(wsig[s:e]))
            centre = int(bins[k]) * bin_size + bin_size // 2
            out.append((name, int(bins[s]) * bin_size, (int(bins[e - 1]) + 1) * bin_size, "",
                        0, ".", float(wsig[k] / lsig[k]),
                        float(-np.log10(max(psig[k], 1e-300))),
                        float(-np.log10(max(qsig[k], 1e-300))), 0, centre))
    df = pd.DataFrame(out, columns=PEAK_COLUMNS + ["summit_pos"])
    df["summit"] = df["summit_pos"] - df["start"]
    return df


def resolve_overlaps(chrom: np.ndarray, start: np.ndarray, end: np.ndarray,
                     score: np.ndarray) -> np.ndarray:
    """Indices of a non-overlapping subset: the best-scoring peak wins, repeatedly."""
    keep = []
    chrom = np.asarray(chrom)
    for c in pd.unique(chrom):
        idx = np.flatnonzero(chrom == c)
        s, e, sc = start[idx], end[idx], score[idx]
        order = np.argsort(-sc, kind="stable")
        taken_s: list[int] = []
        taken_e: list[int] = []
        import bisect
        for k in order:
            a, b = int(s[k]), int(e[k])
            pos = bisect.bisect_left(taken_s, a)
            if pos > 0 and taken_e[pos - 1] > a:
                continue
            if pos < len(taken_s) and taken_s[pos] < b:
                continue
            taken_s.insert(pos, a)
            taken_e.insert(pos, b)
            keep.append(int(idx[k]))
    return np.array(sorted(keep), dtype=np.int64)


def finalize_peaks(summits: pd.DataFrame, *, width: int | None = 501,
                   chrom_sizes: dict | None = None, blacklist: dict | None = None,
                   prefix: str = "peak") -> pd.DataFrame:
    """Fixed-width, non-overlapping, filtered peak set from summits."""
    if len(summits) == 0:
        return pd.DataFrame(columns=PEAK_COLUMNS)
    df = summits.copy()
    df = df[[is_primary_contig(c) for c in df["chrom"]]].reset_index(drop=True)
    if width:
        half = width // 2
        df["start"] = df["summit_pos"] - half
        df["end"] = df["summit_pos"] - half + width
        df["summit"] = half
    df = df[df["start"] >= 0]
    if chrom_sizes:
        size = df["chrom"].map(chrom_sizes)
        df = df[size.isna() | (df["end"] <= size.fillna(0))]
    df = df.reset_index(drop=True)
    if blacklist and len(df):
        hit = np.zeros(len(df), dtype=bool)
        for c in df["chrom"].unique():
            if c not in blacklist:
                continue
            bs, be = blacklist[c]
            m = (df["chrom"] == c).to_numpy()
            s, e = df.loc[m, "start"].to_numpy(), df.loc[m, "end"].to_numpy()
            hit[m] = np.searchsorted(bs, e, side="left") > np.searchsorted(be, s, side="right")
        df = df[~hit].reset_index(drop=True)
    if len(df) == 0:
        return pd.DataFrame(columns=PEAK_COLUMNS)
    score = df["qvalue"].to_numpy(dtype=float) + 1e-6 * df["signal"].to_numpy(dtype=float)
    keep = resolve_overlaps(df["chrom"].to_numpy(), df["start"].to_numpy(),
                            df["end"].to_numpy(), score)
    df = df.iloc[keep]
    df = df.sort_values(["chrom", "start"], kind="stable").reset_index(drop=True)
    df["name"] = [f"{prefix}_{i + 1}" for i in range(len(df))]
    df["score"] = np.minimum(np.round(df["qvalue"] * 10), 1000).astype(int)
    df["strand"] = "."
    return df[PEAK_COLUMNS]


def write_peaks(path: str | Path, peaks: pd.DataFrame) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    peaks.to_csv(path, sep="\t", header=False, index=False, float_format="%.5g",
                 lineterminator="\n")


def read_peaks(path: str | Path) -> pd.DataFrame:
    """Peak BED (3 or more columns) with the standard column names."""
    from spatacflow.utils.io import read_bed

    df = read_bed(path)
    rename = {f"col{i}": name for i, name in enumerate(PEAK_COLUMNS[3:], start=4)}
    df = df.rename(columns=rename)
    if "name" not in df.columns or (df["name"].astype(str) == "").all():
        df["name"] = [f"{c}:{s}-{e}" for c, s, e in zip(df["chrom"], df["start"], df["end"])]
    for col in ("signal", "pvalue", "qvalue"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df.sort_values(["chrom", "start"], kind="stable").reset_index(drop=True)


def peak_intervals(peaks: pd.DataFrame) -> dict:
    """{chrom: (starts, ends)} merged, for overlap tests (FRiP)."""
    from spatacflow.qc.atac_metrics import merge_intervals

    return merge_intervals(peaks["chrom"].to_numpy(), peaks["start"].to_numpy(),
                           peaks["end"].to_numpy())


def call_peaks(fragments: str | Path, out_dir: str | Path, *, caller: str = "macs3",
               barcodes: list[str] | None = None, frags: Fragments | None = None,
               chrom_sizes: dict | None = None, genome_size=None, qvalue: float = 0.01,
               width: int | None = 501, peak_input: str = "cutsites",
               blacklist: dict | None = None, name: str = "pseudobulk", prefix: str = "peak",
               log=print) -> tuple[pd.DataFrame, dict]:
    """Call peaks on the pseudobulk of `barcodes`; returns (peaks, info)."""
    out_dir = Path(out_dir)
    info = {"caller_requested": caller, "peak_input": peak_input, "qvalue": qvalue,
            "width": width, "barcodes": None if barcodes is None else len(barcodes)}
    used = caller
    if caller == "macs3" and not have_macs3():
        used = "builtin"
        info["note"] = "macs3 is not installed: the built-in caller was used"
        log(info["note"])
    if used == "macs3":
        narrow = run_macs3(fragments, out_dir / "macs3", name=name, barcodes=barcodes,
                           genome_size=effective_genome_size(chrom_sizes, genome_size),
                           qvalue=qvalue, peak_input=peak_input, log=log)
        summits = read_narrowpeak(narrow)
    else:
        if frags is None:
            from spatacflow.utils.io import read_fragments
            frags = read_fragments(fragments, barcodes=barcodes)
            mask = None
        else:
            mask = None
            if barcodes is not None:
                wanted = set(barcodes)
                mask = np.array([b in wanted for b in frags.barcodes], dtype=bool)
        summits = builtin_summits(frags, qvalue=qvalue, barcodes_mask=mask)
    peaks = finalize_peaks(summits, width=width, chrom_sizes=chrom_sizes, blacklist=blacklist,
                           prefix=prefix)
    info.update(caller=used, summits=int(len(summits)), peaks=int(len(peaks)))
    return peaks, info


def call_domain_peaks(fragments: str | Path, out_dir: str | Path, domains: dict, *,
                      min_spots: int = 20, **kwargs) -> tuple[pd.DataFrame, dict]:
    """Peaks called per domain and merged into one non-overlapping set.

    domains: {barcode: domain label}.  A peak keeps the name of the domain it was
    most significant in; scores are compared after ranking within each domain so
    that deep domains do not take every overlap.
    """
    out_dir = Path(out_dir)
    log = kwargs.pop("log", print)
    width = kwargs.get("width", 501)
    by_domain: dict = {}
    for bc, label in domains.items():
        by_domain.setdefault(str(label), []).append(bc)
    parts = []
    info = {"domains": {}}
    for label in sorted(by_domain):
        bcs = by_domain[label]
        if len(bcs) < min_spots:
            info["domains"][label] = {"spots": len(bcs), "skipped": "too few spots"}
            continue
        tag = f"domain_{label}"
        peaks, pinfo = call_peaks(fragments, out_dir, barcodes=bcs, name=tag, prefix=tag,
                                  log=log, **kwargs)
        write_peaks(out_dir / f"peaks_{tag}.bed", peaks)
        info["domains"][label] = {"spots": len(bcs), "peaks": int(len(peaks)),
                                  "caller": pinfo["caller"]}
        if len(peaks):
            peaks = peaks.copy()
            peaks["domain"] = label
            # rank-normalised score in (0, 1]: comparable across domains
            peaks["rank_score"] = peaks["qvalue"].rank(pct=True)
            parts.append(peaks)
    if not parts:
        return pd.DataFrame(columns=PEAK_COLUMNS + ["domain"]), info
    allp = pd.concat(parts, ignore_index=True)
    keep = resolve_overlaps(allp["chrom"].to_numpy(), allp["start"].to_numpy(),
                            allp["end"].to_numpy(), allp["rank_score"].to_numpy())
    merged = allp.iloc[keep].sort_values(["chrom", "start"], kind="stable").reset_index(drop=True)
    merged["name"] = [f"peak_{i + 1}" for i in range(len(merged))]
    info["merged_peaks"] = int(len(merged))
    info["width"] = width
    return merged[PEAK_COLUMNS + ["domain"]], info
