#!/usr/bin/env python
"""What the artifact-aware screen does to spatially variable peaks, against known truth.

A simulated sample with channel artifacts is run through the pipeline; its
`analysis/spatial_peaks.tsv` is then compared with the simulated peaks: domain
marker peaks are truly spatial, every other peak is not.  A peak that is
spatially variable only because a row or column lost fragments should be marked
by the screen; a marker peak should pass it.

    spatacflow simulate --outdir sim --depleted 2 --enriched 1 --leakage 0.03
    spatacflow run --config sim/config.yaml
    python benchmarks/screen_accuracy.py --run sim/results --truth sim/truth/peaks.tsv

    # or let the script do all three, with and without artifacts
    python benchmarks/screen_accuracy.py --simulate work/screen
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))


def score(run: Path, truth: Path) -> dict:
    sv = pd.read_csv(run / "outs" / "analysis" / "spatial_peaks.tsv", sep="\t")
    peaks = pd.read_csv(truth, sep="\t")
    loc = sv["feature"].str.extract(r"(?P<chrom>[^:]+):(?P<start>\d+)-(?P<end>\d+)")
    start, end = loc["start"].astype(int).to_numpy(), loc["end"].astype(int).to_numpy()
    marker = np.zeros(len(sv), dtype=bool)
    for chrom, part in peaks[peaks["marker_of_domain"] > 0].groupby("chrom"):
        part = part.sort_values("start")
        on = (loc["chrom"] == chrom).to_numpy()
        # a called peak is a marker when it overlaps a simulated marker peak
        marker[on] = (np.searchsorted(part["start"].to_numpy(), end[on], side="left")
                      > np.searchsorted(part["end"].to_numpy(), start[on], side="right"))
    variable = sv["spatially_variable"].to_numpy().astype(bool)
    screen = sv["screen"].fillna("").astype(str).to_numpy()   # pass | anisotropic | ...
    passed = variable & (screen == "pass")
    marked = variable & ~passed
    out = {
        "run": str(run), "peaks_tested": len(sv), "marker_peaks_tested": int(marker.sum()),
        "variable": int(variable.sum()),
        "variable_markers": int((variable & marker).sum()),
        "variable_other": int((variable & ~marker).sum()),
        "marked_by_screen": int(marked.sum()),
        "markers_marked": int((marked & marker).sum()),
        "other_marked": int((marked & ~marker).sum()),
        "other_left_after_screen": int((passed & ~marker).sum()),
    }
    print(f"\n{run}")
    print(f"  {out['peaks_tested']:,} peaks tested, {out['marker_peaks_tested']:,} overlap a "
          f"simulated marker peak")
    print(f"  spatially variable: {out['variable']:,} "
          f"({out['variable_markers']:,} markers, {out['variable_other']:,} others)")
    print(f"  marked by the screen: {out['marked_by_screen']:,} "
          f"({out['markers_marked']:,} markers, {out['other_marked']:,} others); "
          f"non-marker peaks left: {out['other_left_after_screen']:,}")
    if marked.any():
        print("  screen classes:", dict(pd.Series(screen[marked]).value_counts()))
    return out


def simulated(base: Path, *, size: int, seed: int) -> list[tuple[Path, Path]]:
    from spatacflow.simulate import simulate

    pairs = []
    for name, kw in (("clean", {}),
                     ("artifacts", dict(depleted=2, depletion=0.6, enriched=1, enrichment=2.0,
                                        leakage=0.03))):
        d = base / name
        if not (d / "results" / "outs" / "analysis" / "spatial_peaks.tsv").is_file():
            simulate(d, rows=size, cols=size, domains=4, mean_fragments=2500, seed=seed,
                     log=lambda *a, **k: None, **kw)
            subprocess.run([sys.executable, "-m", "spatacflow", "run", "--config",
                            str(d / "config.yaml"), "--until", "analysis",
                            "--set", "analysis.peak_caller=builtin",
                            "--set", "analysis.motif_activity=false"],
                           check=True, cwd=REPO, stdout=subprocess.DEVNULL)
        pairs.append((d / "results", d / "truth" / "peaks.tsv"))
    return pairs


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", action="append", default=[], type=Path)
    ap.add_argument("--truth", action="append", default=[], type=Path,
                    help="truth/peaks.tsv of the run in the same position")
    ap.add_argument("--simulate", type=Path, help="directory for a clean and an artifact sample")
    ap.add_argument("--size", type=int, default=30)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    if len(args.run) != len(args.truth):
        ap.error("every --run needs its --truth")
    pairs = list(zip(args.run, args.truth))
    if args.simulate:
        pairs += simulated(args.simulate, size=args.size, seed=args.seed)
    if not pairs:
        ap.error("give --run with --truth, or --simulate")
    table = pd.DataFrame([score(r, t) for r, t in pairs])
    if args.out:
        table.to_csv(args.out, sep="\t", index=False)
        print(f"\nwritten: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
