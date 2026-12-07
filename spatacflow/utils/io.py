"""Fragment-file and table I/O shared by every module.

A fragment file is the standard 5-column, tab-separated, position-sorted,
bgzip-compressed table

    chrom   start   end   barcode   read_pairs

with 0-based half-open coordinates of the two Tn5 cut sites.  Column 5 is the
number of read pairs that collapsed into the row (its PCR multiplicity).  Lines
starting with '#' are a header (Cell Ranger writes one) and are skipped.
"""

from __future__ import annotations

import gzip
import io
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

import numpy as np

CHUNK_ROWS = 4_000_000


def open_text(path: str | Path, mode: str = "rt"):
    """Open a plain or gzip/bgzip file as text."""
    path = str(path)
    if path.endswith((".gz", ".bgz")):
        return gzip.open(path, mode)
    return open(path, mode)


# ── fragments in memory ───────────────────────────────────────────────────────

@dataclass
class Fragments:
    """A fragment file as integer arrays (one entry per unique fragment)."""

    chrom: np.ndarray            # int32 codes into `chroms`
    start: np.ndarray            # int32, 0-based
    end: np.ndarray              # int32, exclusive
    barcode: np.ndarray          # int32 codes into `barcodes`
    count: np.ndarray            # int32 read pairs behind the fragment (>= 1)
    chroms: list[str] = field(default_factory=list)
    barcodes: list[str] = field(default_factory=list)

    def __len__(self) -> int:
        return int(self.start.shape[0])

    @property
    def n_barcodes(self) -> int:
        return len(self.barcodes)

    @property
    def width(self) -> np.ndarray:
        return self.end - self.start

    def subset(self, mask: np.ndarray) -> "Fragments":
        """Rows selected by a boolean mask or index array (codes are kept)."""
        return Fragments(self.chrom[mask], self.start[mask], self.end[mask],
                         self.barcode[mask], self.count[mask],
                         list(self.chroms), list(self.barcodes))

    def barcode_index(self) -> dict[str, int]:
        return {b: i for i, b in enumerate(self.barcodes)}

    def codes_for(self, barcodes) -> np.ndarray:
        """Code of each given barcode (-1 when it has no fragment)."""
        index = self.barcode_index()
        return np.array([index.get(b, -1) for b in barcodes], dtype=np.int64)

    def per_barcode(self) -> tuple[np.ndarray, np.ndarray]:
        """(unique fragments, read pairs) per barcode code."""
        n = self.n_barcodes
        unique = np.bincount(self.barcode, minlength=n)
        reads = np.bincount(self.barcode, weights=self.count, minlength=n).astype(np.int64)
        return unique, reads

    def reorder_barcodes(self, barcodes: list[str]) -> "Fragments":
        """Re-code barcodes to the given list; fragments of other barcodes are dropped."""
        new_index = {b: i for i, b in enumerate(barcodes)}
        lut = np.array([new_index.get(b, -1) for b in self.barcodes], dtype=np.int32)
        codes = lut[self.barcode] if len(self) else np.zeros(0, dtype=np.int32)
        keep = codes >= 0
        return Fragments(self.chrom[keep], self.start[keep], self.end[keep],
                         codes[keep], self.count[keep], list(self.chroms), list(barcodes))


def _encode(values, index: dict, names: list) -> np.ndarray:
    """Map an array of strings to stable integer codes, extending index/names."""
    import pandas as pd

    codes, uniques = pd.factorize(values, sort=False)
    lut = np.empty(len(uniques), dtype=np.int32)
    for i, u in enumerate(uniques):
        j = index.get(u)
        if j is None:
            j = len(names)
            index[u] = j
            names.append(u)
        lut[i] = j
    return lut[codes] if len(codes) else np.zeros(0, dtype=np.int32)


def read_fragments(path: str | Path, *, barcodes: list[str] | None = None,
                   chroms: set[str] | None = None, strip_suffix: bool = True,
                   chunk_rows: int = CHUNK_ROWS) -> Fragments:
    """Load a fragment file.

    barcodes       when given, they define the barcode codes (in that order) and
                   fragments of other barcodes are dropped.
    chroms         keep only these contigs.
    strip_suffix   remove a trailing "-1" style suffix from barcodes (Cell Ranger).
    """
    import pandas as pd

    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"fragment file not found: {path}")
    chrom_index: dict[str, int] = {}
    chrom_names: list[str] = []
    bc_index: dict[str, int] = {}
    bc_names: list[str] = []
    fixed = barcodes is not None
    if fixed:
        bc_names = list(barcodes)
        bc_index = {b: i for i, b in enumerate(bc_names)}

    parts: list[tuple] = []
    reader = pd.read_csv(
        path, sep="\t", header=None, comment="#", usecols=[0, 1, 2, 3, 4],
        names=["chrom", "start", "end", "barcode", "count"],
        dtype={"chrom": str, "start": np.int64, "end": np.int64, "barcode": str},
        chunksize=chunk_rows, engine="c", compression="infer",
        on_bad_lines="skip",
    )
    for chunk in reader:
        if chunk.empty:
            continue
        if chroms is not None:
            chunk = chunk[chunk["chrom"].isin(chroms)]
        bc = chunk["barcode"]
        if strip_suffix and bc.str.contains("-", regex=False).any():
            bc = bc.str.replace(r"-\d+$", "", regex=True)
        if fixed:
            codes = pd.Index(bc_names).get_indexer(bc.to_numpy()).astype(np.int32)
        else:
            codes = _encode(bc.to_numpy(), bc_index, bc_names)
        count = pd.to_numeric(chunk["count"], errors="coerce").fillna(1).to_numpy()
        count = np.maximum(count, 1).astype(np.int32)
        ccodes = _encode(chunk["chrom"].to_numpy(), chrom_index, chrom_names)
        start = chunk["start"].to_numpy().astype(np.int32)
        end = chunk["end"].to_numpy().astype(np.int32)
        keep = codes >= 0
        if not keep.all():
            ccodes, start, end, codes, count = (a[keep] for a in (ccodes, start, end, codes, count))
        parts.append((ccodes, start, end, codes, count))

    if not parts:
        z = np.zeros(0, dtype=np.int32)
        return Fragments(z, z.copy(), z.copy(), z.copy(), z.copy(), chrom_names, bc_names)
    cat = [np.concatenate([p[i] for p in parts]) for i in range(5)]
    return Fragments(cat[0], cat[1], cat[2], cat[3], cat[4], chrom_names, bc_names)


def iter_fragment_lines(path: str | Path) -> Iterator[str]:
    """Data lines of a fragment file (header/comment lines skipped)."""
    with open_text(path) as fh:
        for line in fh:
            if line and line[0] != "#":
                yield line


# ── writing ───────────────────────────────────────────────────────────────────

def have_bgzip() -> bool:
    return shutil.which("bgzip") is not None


def have_tabix() -> bool:
    return shutil.which("tabix") is not None


class _BgzipWriter:
    """Text writer that pipes through bgzip when it is installed, else gzip."""

    def __init__(self, path: Path, threads: int = 4):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._proc = None
        if have_bgzip():
            self._raw = open(self.path, "wb")
            self._proc = subprocess.Popen(["bgzip", "-c", "-@", str(max(1, threads))],
                                          stdin=subprocess.PIPE, stdout=self._raw)
            self._fh = io.TextIOWrapper(self._proc.stdin, encoding="ascii", newline="\n",
                                        write_through=False)
        else:
            self._raw = None
            self._fh = gzip.open(self.path, "wt", newline="\n")

    def write(self, text: str) -> None:
        self._fh.write(text)

    def close(self) -> None:
        self._fh.close()
        if self._proc is not None:
            rc = self._proc.wait()
            self._raw.close()
            if rc != 0:
                raise RuntimeError(f"bgzip failed (rc={rc}) writing {self.path}")

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False


def tabix_index(path: str | Path) -> bool:
    """Index a bgzip fragment file; False when tabix/bgzip are not available."""
    if not (have_tabix() and have_bgzip()):
        return False
    proc = subprocess.run(["tabix", "-f", "-p", "bed", str(path)],
                          capture_output=True, text=True)
    return proc.returncode == 0


def filter_fragment_file(src: str | Path, dst: str | Path, keep: set[str], *,
                         threads: int = 4, index: bool = True) -> dict:
    """Stream the fragments of the barcodes in `keep` from src to dst.

    The source order is preserved, so a sorted input gives a sorted output.
    Returns {"fragments_total", "fragments_kept", "barcodes"}.
    """
    n_total = n_kept = 0
    with _BgzipWriter(Path(dst), threads) as out:
        buf: list[str] = []
        for line in iter_fragment_lines(src):
            n_total += 1
            parts = line.split("\t", 4)
            if len(parts) >= 4 and parts[3].rstrip("\n") in keep:
                buf.append(line)
                n_kept += 1
                if len(buf) >= 100_000:
                    out.write("".join(buf))
                    buf.clear()
        if buf:
            out.write("".join(buf))
    if index:
        tabix_index(dst)
    return {"fragments_total": n_total, "fragments_kept": n_kept, "barcodes": len(keep)}


def write_fragments(path: str | Path, frags: Fragments, *, sort: bool = True,
                    threads: int = 4, index: bool = True) -> None:
    """Write a Fragments object as a bgzip fragment file (sorted by contig name,
    start, end, barcode: the order `sort -k1,1 -k2,2n -k3,3n -k4,4` gives)."""
    order = np.arange(len(frags))
    if sort and len(frags):
        chrom_rank = np.argsort(np.argsort(np.array(frags.chroms, dtype=object)))
        bc_rank = np.argsort(np.argsort(np.array(frags.barcodes, dtype=object)))
        order = np.lexsort((bc_rank[frags.barcode], frags.end, frags.start,
                            chrom_rank[frags.chrom]))
    chroms = np.array(frags.chroms, dtype=object)
    bcs = np.array(frags.barcodes, dtype=object)
    with _BgzipWriter(Path(path), threads) as out:
        step = 500_000
        for lo in range(0, len(order), step):
            idx = order[lo:lo + step]
            c = chroms[frags.chrom[idx]]
            b = bcs[frags.barcode[idx]]
            s, e, n = frags.start[idx], frags.end[idx], frags.count[idx]
            out.write("".join(f"{c[i]}\t{s[i]}\t{e[i]}\t{b[i]}\t{n[i]}\n"
                              for i in range(len(idx))))
    if index:
        tabix_index(path)


# ── intervals ─────────────────────────────────────────────────────────────────

def read_bed(path: str | Path, *, min_cols: int = 3):
    """Read a BED-like file into a DataFrame (chrom, start, end, + extra columns)."""
    import pandas as pd

    rows = []
    with open_text(path) as fh:
        for line in fh:
            if not line.strip() or line.startswith(("#", "track", "browser")):
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) < min_cols:
                parts = line.split()
            if len(parts) < min_cols:
                continue
            rows.append(parts)
    if not rows:
        return pd.DataFrame({"chrom": pd.Series(dtype=str),
                             "start": pd.Series(dtype=np.int64),
                             "end": pd.Series(dtype=np.int64)})
    width = max(len(r) for r in rows)
    names = ["chrom", "start", "end"] + [f"col{i}" for i in range(4, width + 1)]
    df = pd.DataFrame([r + [""] * (width - len(r)) for r in rows], columns=names)
    df["start"] = df["start"].astype(np.int64)
    df["end"] = df["end"].astype(np.int64)
    return df


def read_chrom_sizes(path: str | Path) -> dict[str, int]:
    """chrom.sizes or .fai → {contig: length}, in file order."""
    sizes: dict[str, int] = {}
    with open_text(path) as fh:
        for line in fh:
            parts = line.split()
            if len(parts) >= 2 and not line.startswith("#"):
                sizes[parts[0]] = int(parts[1])
    return sizes


def chrom_sizes_from_fragments(frags: Fragments) -> dict[str, int]:
    """Largest fragment end per contig: a stand-in when no chrom.sizes is given."""
    sizes: dict[str, int] = {}
    if len(frags):
        maxima = np.zeros(len(frags.chroms), dtype=np.int64)
        np.maximum.at(maxima, frags.chrom, frags.end)
        for name, m in zip(frags.chroms, maxima):
            if m > 0:
                sizes[name] = int(m)
    return sizes


PRIMARY_EXCLUDE_PREFIXES = ("chrUn", "chrEBV", "GL", "KI", "JH", "MU", "KB", "KQ", "KZ", "KN", "KV")
PRIMARY_EXCLUDE_SUBSTR = ("_random", "_alt", "_fix", "_decoy", "_hap")
MITO_NAMES = ("chrM", "MT", "chrMT", "M")


def is_primary_contig(name: str) -> bool:
    """True for assembled nuclear chromosomes (no scaffolds, decoys or mitochondria)."""
    if name in MITO_NAMES:
        return False
    if name.startswith(PRIMARY_EXCLUDE_PREFIXES):
        return False
    return not any(s in name for s in PRIMARY_EXCLUDE_SUBSTR)


# ── FASTQ streams ─────────────────────────────────────────────────────────────

class _PipeReader:
    """Text lines of a gzip file, decompressed by pigz/gzip in a child process."""

    def __init__(self, path: Path, tool: str, buffering: int):
        self.path = path
        self._proc = subprocess.Popen([tool, "-dc", str(path)], stdout=subprocess.PIPE,
                                      bufsize=buffering)
        self._fh = io.TextIOWrapper(self._proc.stdout, encoding="ascii", errors="replace",
                                    newline="\n")
        self.readline = self._fh.readline

    def __iter__(self):
        return iter(self._fh)

    def close(self) -> None:
        self._fh.close()
        rc = self._proc.wait()
        if rc not in (0, -13, 141):          # closed early (SIGPIPE) is not an error
            raise RuntimeError(f"decompressing {self.path} failed (rc={rc})")


class _PipeWriter:
    """Text writer compressed by pigz/gzip in a child process."""

    def __init__(self, path: Path, tool: str, threads: int, buffering: int):
        self.path = path
        self._raw = open(path, "wb")
        cmd = [tool, "-c"] + (["-p", str(max(1, threads))] if tool == "pigz" else [])
        self._proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=self._raw,
                                      bufsize=buffering)
        self._fh = io.TextIOWrapper(self._proc.stdin, encoding="ascii", newline="\n")
        self.write = self._fh.write
        self.writelines = self._fh.writelines

    def close(self) -> None:
        self._fh.close()
        rc = self._proc.wait()
        self._raw.close()
        if rc != 0:
            raise RuntimeError(f"compressing {self.path} failed (rc={rc})")


def open_fastq_read(path: str | Path, buffering: int = 8 * 1024 * 1024):
    """Open a FASTQ for reading; .gz files are decompressed in a child process."""
    path = Path(path)
    if path.suffix.lower() != ".gz":
        return open(path, "rt", buffering=buffering, newline="\n")
    tool = shutil.which("pigz") or shutil.which("gzip")
    if tool:
        return _PipeReader(path, Path(tool).name if Path(tool).name in ("pigz", "gzip") else tool,
                           buffering)
    return gzip.open(path, "rt", newline="\n")


def open_fastq_write(path: str | Path, threads: int = 4, buffering: int = 4 * 1024 * 1024):
    """Open a FASTQ for writing; .gz files are compressed in a child process."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() != ".gz":
        return open(path, "wt", buffering=buffering, newline="\n")
    tool = shutil.which("pigz") or shutil.which("gzip")
    if tool:
        return _PipeWriter(path, "pigz" if Path(tool).name.startswith("pigz") else "gzip",
                           threads, buffering)
    return gzip.open(path, "wt", compresslevel=4, newline="\n")


def fastq_read_lengths(path: str | Path, n: int = 2000) -> list[int]:
    """Sequence lengths of the first n records of a FASTQ."""
    lengths = []
    fh = open_fastq_read(path, buffering=1024 * 1024)
    try:
        while len(lengths) < n:
            if not fh.readline():
                break
            lengths.append(len(fh.readline().rstrip("\r\n")))
            fh.readline()
            fh.readline()
    finally:
        try:
            fh.close()
        except RuntimeError:
            pass
    return lengths
