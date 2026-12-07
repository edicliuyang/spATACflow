"""Adapter and linker trimming for the genomic part of a read.

DBiT-seq read 2 carries, in order,

    linker | BC2 | linker | BC1 | linker | ME (AGATGTGTATAAGAGACAG) | genome

so the genome starts right after the Tn5 mosaic end (ME).  Two things are done
here, each in exactly one place of the pipeline:

  5' side   find where the ME ends in a read (`locate_me`).  With
            `barcode.genomic_start: auto` the genomic tail starts there, read by
            read, which removes every base of linker and ME even when an indel in
            the linkers shifts the read.  With a fixed start the same search is run
            on a sample of reads, as a check of the configured position.
  3' side   cut read-through into the opposite adapter (`trim_3p`): when a
            fragment is shorter than the read, the read continues into the reverse
            complement of the ME.

chromap aligns end to end without soft clipping, so adapter bases left at
either side cost mismatches or the alignment.
"""

from __future__ import annotations

ME_SEQUENCE = "AGATGTGTATAAGAGACAG"
ME_REVCOMP = "CTGTCTCTTATACACATCT"

_COMP = str.maketrans("ACGTNacgtn", "TGCANtgcan")


def revcomp(seq: str) -> str:
    return seq.translate(_COMP)[::-1]


def hamming(a: str, b: str, limit: int) -> int:
    """Mismatches between equally long strings; stops counting above `limit`."""
    n = 0
    for x, y in zip(a, b):
        if x != y:
            n += 1
            if n > limit:
                return n
    return n


def locate_me(seq: str, expected_start: int, me: str = ME_SEQUENCE, window: int = 6,
              max_mismatch: int = 2) -> int:
    """0-based position right after the ME, or -1 when it is not found.

    The ME is looked for within `window` positions of `expected_start`, exact
    matches first, then with up to `max_mismatch` substitutions (the closest
    position to the expected one wins).
    """
    m = len(me)
    if seq.startswith(me, expected_start):
        return expected_start + m
    lo = max(0, expected_start - window)
    hi = expected_start + window
    pos = seq.find(me, lo, hi + m)
    if pos >= 0:
        return pos + m
    if max_mismatch <= 0:
        return -1
    best_pos, best_mm = -1, max_mismatch + 1
    for delta in range(0, window + 1):
        for start in ((expected_start,) if delta == 0
                      else (expected_start - delta, expected_start + delta)):
            if start < 0 or start + m > len(seq):
                continue
            mm = hamming(seq[start:start + m], me, best_mm - 1)
            if mm < best_mm:
                best_pos, best_mm = start, mm
                if mm <= 1:
                    return best_pos + m
    return best_pos + m if best_pos >= 0 else -1


def trim_3p(seq: str, adapter: str = ME_REVCOMP, min_overlap: int = 5) -> int:
    """Length of `seq` to keep after cutting a 3' adapter.

    A complete adapter is cut wherever it occurs; at the very end of the read a
    prefix of the adapter of at least `min_overlap` bases is cut as well.  Only
    exact matches are trimmed, so a genomic base is never removed on a guess.
    """
    pos = seq.find(adapter)
    if pos >= 0:
        return pos
    n = len(seq)
    for k in range(min(len(adapter) - 1, n), min_overlap - 1, -1):
        if seq.endswith(adapter[:k]):
            return n - k
    return n


def trim_record(record: str, adapter: str = ME_REVCOMP, min_overlap: int = 5):
    """Trim the 3' adapter of a 4-line FASTQ record; returns (record, new_length)."""
    head, seq, plus, qual = record.split("\n")[:4]
    keep = trim_3p(seq, adapter, min_overlap)
    if keep == len(seq):
        return record, keep
    return f"{head}\n{seq[:keep]}\n{plus}\n{qual[:keep]}\n", keep
