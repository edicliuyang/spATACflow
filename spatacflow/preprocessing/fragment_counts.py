#!/usr/bin/env python3
"""
qc/fragment_counts.py — per-barcode fragment counts, read once and shared.

Two numbers per barcode:
  unique_fragments   rows of fragments.tsv.gz (distinct chrom/start/end/barcode)
  read_pairs         sum of column 5 (how many read pairs collapsed into those
                     rows; equals unique_fragments when the file has no column 5)

Step 3 writes them to <outs>/barcode_counts.tsv while it collapses duplicates.
load_barcode_counts() reads that table when it is there and otherwise makes one
pass over fragments.tsv.gz, so every QC script (metric_eval, make_web_summary,
image QC, channel QC) reports the same numbers without re-scanning the
fragment file.

Stdlib only.
"""

from __future__ import annotations

import gzip
from pathlib import Path

COUNTS_NAME = "barcode_counts.tsv"
HEADER = ("barcode", "unique_fragments", "read_pairs")


def write_barcode_counts(path: str | Path, counts: dict[str, list[int]]) -> None:
    """counts: {barcode: [unique_fragments, read_pairs]}."""
    with open(path, "w") as fh:
        fh.write("\t".join(HEADER) + "\n")
        for bc in sorted(counts):
            unique, reads = counts[bc]
            fh.write(f"{bc}\t{unique}\t{reads}\n")


def read_barcode_counts(path: str | Path) -> dict[str, tuple[int, int]]:
    out: dict[str, tuple[int, int]] = {}
    with open(path) as fh:
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3 or parts[0] == HEADER[0] or line.startswith("#"):
                continue
            out[parts[0]] = (int(parts[1]), int(parts[2]))
    return out


def scan_fragments(fragments_gz: str | Path) -> dict[str, tuple[int, int]]:
    """One pass over a fragment file → {barcode: (unique_fragments, read_pairs)}."""
    counts: dict[str, list[int]] = {}
    with gzip.open(fragments_gz, "rt") as fh:
        for line in fh:
            if line.startswith("#"):
                continue
            parts = line.split("\t")
            if len(parts) < 4:
                continue
            bc = parts[3].strip()
            n = 1
            if len(parts) >= 5:
                try:
                    n = max(1, int(parts[4]))
                except ValueError:
                    n = 1
            entry = counts.get(bc)
            if entry is None:
                counts[bc] = [1, n]
            else:
                entry[0] += 1
                entry[1] += n
    return {bc: (v[0], v[1]) for bc, v in counts.items()}


def load_barcode_counts(outs_dir: str | Path,
                        fragments_gz: str | Path | None = None,
                        counts_path: str | Path | None = None,
                        ) -> tuple[dict[str, tuple[int, int]], str]:
    """Return ({barcode: (unique_fragments, read_pairs)}, source).

    source is "barcode_counts.tsv", "fragments.tsv.gz" or "none" (no input found).
    """
    outs_dir = Path(outs_dir)
    table = Path(counts_path) if counts_path else outs_dir / COUNTS_NAME
    if table.exists():
        try:
            return read_barcode_counts(table), COUNTS_NAME
        except (OSError, ValueError):
            pass   # unreadable table: fall back to the fragment file
    frags = Path(fragments_gz) if fragments_gz else outs_dir / "fragments.tsv.gz"
    if frags.exists():
        return scan_fragments(frags), "fragments.tsv.gz"
    return {}, "none"
