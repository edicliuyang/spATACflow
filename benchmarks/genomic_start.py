#!/usr/bin/env python3
"""Benchmark: where the genomic tail of read 2 starts.

In the DBiT-seq layout read 2 is

    linker(32) BC2(8) linker(30) BC1(8) linker(30) ME(19) genome...

so the genome starts at position 127.  Earlier versions of the pipeline cut
the read at 117, which leaves 10 nt of mosaic end at the head of the read that
is aligned.  This script measures what that costs, on reads simulated from a
known set of fragments:

    1. spatacflow simulate --fastq            (reads + genome + chromap index)
    2. spatacflow count  with barcode.genomic_start = 117 | 127 | auto
    3. compare each fragment file with the fragments that were simulated

    python benchmarks/genomic_start.py --workdir bench_start [--r2-length 150]

Outputs in --workdir: genomic_start.tsv, genomic_start.png and one run
directory per setting.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from compare_fragments import compare, read          # noqa: E402

GENOME_AT = 127


def spatacflow(*args) -> None:
    cmd = [sys.executable, "-m", "spatacflow", *[str(a) for a in args]]
    print("$", " ".join(cmd), flush=True)
    rc = subprocess.run(cmd).returncode
    if rc != 0:
        raise SystemExit(f"command failed ({rc}): {' '.join(cmd)}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workdir", required=True)
    ap.add_argument("--starts", nargs="+", default=["117", "127", "auto"])
    ap.add_argument("--rows", type=int, default=16)
    ap.add_argument("--cols", type=int, default=16)
    ap.add_argument("--mean-fragments", type=float, default=1500)
    ap.add_argument("--r2-length", type=int, default=150)
    ap.add_argument("--error-rate", type=float, default=0.002)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args(argv)

    work = Path(args.workdir).resolve()
    data = work / "data"
    if not (data / "config.yaml").exists():
        spatacflow("simulate", "--outdir", data, "--fastq", "--rows", args.rows, "--cols",
                   args.cols, "--mean-fragments", args.mean_fragments, "--r2-length",
                   args.r2_length, "--error-rate", args.error_rate, "--threads", args.threads,
                   "--seed", args.seed)
    truth = read(data / "fragments.tsv.gz")

    rows = []
    for start in args.starts:
        run = work / f"start_{start}"
        first = GENOME_AT if start == "auto" else int(start)
        tail = args.r2_length - first
        # tails under 30 nt: the alignment stage lowers chromap's minimum read length itself
        sets = ["--set", f"barcode.genomic_start={start}"]
        spatacflow("count", "--config", data / "config.yaml", "--outdir", run, "--threads",
                   args.threads, *sets)
        outs = run / "outs"
        res = compare(truth, read(outs / "fragments.tsv.gz"))
        al = json.loads((outs / "alignment_metrics.json").read_text()).get("chromap_stats", {})
        bc = json.loads((outs / "barcode_metrics.json").read_text())
        rows.append({
            "genomic_start": start, "tail_nt": tail,
            "adapter_nt_in_tail": max(GENOME_AT - first, 0),
            "read_pairs": bc.get("total_reads"),
            "mapped_fraction": al.get("mapped_fraction"),
            "fragments": res["observed_fragments"], "exact": res["exact"],
            "recall": round(res["recall"], 4), "precision": round(res["precision"], 4),
            "not_in_truth": res["extra"],
            "r2_end_shifted": res.get("extra_with_same_start", 0)
            + res.get("extra_with_same_end", 0),
            "most_common_shifts": json.dumps({
                **res.get("shift_of_end_when_start_is_right", {}),
                **{f"s{k}": v for k, v in
                   res.get("shift_of_start_when_end_is_right", {}).items()}}),
        })
        (run / "comparison.json").write_text(json.dumps(res, indent=2) + "\n")

    table = pd.DataFrame(rows)
    table.to_csv(work / "genomic_start.tsv", sep="\t", index=False)
    print(table.drop(columns=["most_common_shifts"]).to_string(index=False))

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 3, figsize=(9.6, 2.8))
        labels = [str(s) for s in table["genomic_start"]]
        for ax, col, title in zip(
                axes, ("mapped_fraction", "recall", "precision"),
                ("Reads mapped", "Simulated fragments recovered",
                 "Fragments that are exactly right")):
            values = 100 * table[col].astype(float)
            ax.hlines(labels, 0, values, color="#257de0", linewidth=2)
            ax.scatter(values, labels, s=40, color="#257de0", zorder=3)
            for v, lab in zip(values, labels):
                ax.annotate(f"{v:.1f}%", (v, lab), textcoords="offset points", xytext=(6, -3),
                            fontsize=8, color="#191919")
            ax.set_xlim(0, 112)
            ax.set_title(title, loc="left", fontsize=10, fontweight="bold")
            ax.set_xlabel("%", color="#666666")
            ax.invert_yaxis()
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            ax.tick_params(length=0, colors="#666666")
            ax.grid(axis="x", color="#e7e7e7", linewidth=0.6)
            ax.set_axisbelow(True)
        axes[0].set_ylabel("barcode.genomic_start", color="#666666")
        fig.tight_layout()
        fig.savefig(work / "genomic_start.png", dpi=200)
        print(work / "genomic_start.png")
    except ImportError:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
