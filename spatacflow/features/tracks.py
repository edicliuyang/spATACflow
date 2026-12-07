"""Genome tracks: insertion coverage as BigWig.

The signal is the number of Tn5 insertions per bin (default 50 bp), each
fragment contributing its two ends once, scaled to insertions per million
insertions of the group (CPM) so that pseudobulk and per-domain tracks can be
viewed on one scale.

BigWig is written with pyBigWig, or with UCSC bedGraphToBigWig when that is on
PATH; without either, a bgzip-compressed bedGraph is written instead and the
returned record says so.
"""
from __future__ import annotations

import gzip
import shutil
import subprocess
from pathlib import Path

import numpy as np

from spatacflow.features.matrix import _by_chrom
from spatacflow.utils.io import Fragments, is_primary_contig


def coverage_runs(frags: Fragments, chrom_sizes: dict, *, bin_size: int = 50,
                  barcode_mask: np.ndarray | None = None, normalize: str = "cpm"):
    """Yield (chrom, starts, ends, values) run-length encoded, in chrom_sizes order."""
    sub = frags if barcode_mask is None else frags.subset(np.asarray(barcode_mask)[frags.barcode])
    total = 2 * len(sub)
    scale = 1.0
    if normalize == "cpm" and total > 0:
        scale = 1e6 / total
    per_chrom = dict(_by_chrom(sub))
    for chrom in chrom_sizes:
        idx = per_chrom.get(chrom)
        if idx is None or not is_primary_contig(chrom):
            continue
        size = int(chrom_sizes[chrom])
        n_bins = -(-size // bin_size)
        cuts = np.concatenate([sub.start[idx].astype(np.int64), sub.end[idx].astype(np.int64) - 1])
        cuts = cuts[(cuts >= 0) & (cuts < size)]
        if len(cuts) == 0:
            continue
        counts = np.bincount(cuts // bin_size, minlength=n_bins)[:n_bins]
        change = np.flatnonzero(np.diff(counts)) + 1
        run_lo = np.concatenate([[0], change])
        run_hi = np.concatenate([change, [n_bins]])
        values = counts[run_lo]
        keep = values > 0
        starts = run_lo[keep] * bin_size
        ends = np.minimum(run_hi[keep] * bin_size, size)
        yield chrom, starts.astype(np.int64), ends.astype(np.int64), \
            (values[keep] * scale).astype(np.float64)


def _write_bedgraph(path: Path, runs) -> int:
    n = 0
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "wt") as fh:
        for chrom, starts, ends, values in runs:
            fh.write("".join(f"{chrom}\t{s}\t{e}\t{v:.5g}\n"
                             for s, e, v in zip(starts, ends, values)))
            n += len(starts)
    return n


def write_track(path: str | Path, frags: Fragments, chrom_sizes: dict, *, bin_size: int = 50,
                barcode_mask: np.ndarray | None = None, normalize: str = "cpm") -> dict:
    """Write one coverage track; returns {"path", "format", "intervals", "insertions"}."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    sizes = {c: int(s) for c, s in chrom_sizes.items() if is_primary_contig(c)}
    n_ins = 2 * (len(frags) if barcode_mask is None
                 else int(np.asarray(barcode_mask)[frags.barcode].sum()))
    record = {"path": str(path), "format": "bigwig", "bin_size": int(bin_size),
              "normalize": normalize, "insertions": int(n_ins), "intervals": 0}
    runs = coverage_runs(frags, sizes, bin_size=bin_size, barcode_mask=barcode_mask,
                         normalize=normalize)
    try:
        import pyBigWig
    except ImportError:
        pyBigWig = None
    if pyBigWig is not None:
        bw = pyBigWig.open(str(path), "w")
        bw.addHeader([(c, s) for c, s in sizes.items()])
        n = 0
        for chrom, starts, ends, values in runs:
            bw.addEntries([chrom] * len(starts), starts.tolist(), ends=ends.tolist(),
                          values=values.tolist())
            n += len(starts)
        bw.close()
        record["intervals"] = n
        return record
    tool = shutil.which("bedGraphToBigWig")
    if tool:
        bg = path.with_suffix(".bedGraph")
        sizes_file = path.with_suffix(".chrom.sizes")
        record["intervals"] = _write_bedgraph(bg, runs)
        sizes_file.write_text("".join(f"{c}\t{s}\n" for c, s in sizes.items()))
        rc = subprocess.run([tool, str(bg), str(sizes_file), str(path)]).returncode
        bg.unlink(missing_ok=True)
        sizes_file.unlink(missing_ok=True)
        if rc == 0:
            return record
    bg = path.with_suffix(".bedGraph.gz")
    record.update(path=str(bg), format="bedgraph",
                  note="pyBigWig and bedGraphToBigWig are not installed: wrote a bedGraph")
    record["intervals"] = _write_bedgraph(bg, coverage_runs(
        frags, sizes, bin_size=bin_size, barcode_mask=barcode_mask, normalize=normalize))
    return record


def write_tracks(out_dir: str | Path, frags: Fragments, chrom_sizes: dict, *,
                 groups: dict | None = None, bin_size: int = 50, min_spots: int = 5,
                 log=print) -> list[dict]:
    """pseudobulk.bw for all barcodes in `frags`, plus one track per group.

    groups: {barcode: label}; tracks are named domain_<label>.bw (numeric labels
    are zero-padded: domain_01.bw).
    """
    out_dir = Path(out_dir)
    records = []
    rec = write_track(out_dir / "pseudobulk.bw", frags, chrom_sizes, bin_size=bin_size)
    rec["group"] = "pseudobulk"
    rec["spots"] = int(len(np.unique(frags.barcode)))
    records.append(rec)
    if groups:
        labels = np.array([str(groups.get(b, "")) for b in frags.barcodes], dtype=object)
        for label in sorted(set(labels) - {""}, key=_label_key):
            mask = labels == label
            if int(mask.sum()) < min_spots:
                continue
            rec = write_track(out_dir / f"domain_{_pad(label)}.bw", frags, chrom_sizes,
                              bin_size=bin_size, barcode_mask=mask)
            rec["group"] = f"domain_{label}"
            rec["spots"] = int(mask.sum())
            records.append(rec)
    for rec in records:
        log(f"track {Path(rec['path']).name}: {rec['intervals']:,} intervals, "
            f"{rec['insertions']:,} insertions ({rec['format']})")
    return records


def _label_key(label: str):
    return (0, int(label)) if str(label).isdigit() else (1, str(label))


def _pad(label: str) -> str:
    return f"{int(label):02d}" if str(label).isdigit() else str(label)
