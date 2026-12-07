#!/usr/bin/env python
"""How close does lane repair bring failed and weak lanes to what was simulated?

Samples with known domains are simulated with failed lanes, weak lanes or partly
failed lanes.  Channels are called and repaired with
`spatacflow artifact --lane-repair`, and the repaired spots are compared with
the truth:

  lanes    injected lanes that were selected and repaired, and lanes that were
           selected without an injected artifact
  depth    fragments of a repaired spot relative to its fragments before the
           artifact was injected: in the measured file, then in the repaired file
  signal   of a spot's fragments in marker peaks, the share that lies in the
           marker peaks of its own domain.  Spots that no artifact touches give
           the reference.  A filled spot whose donors are in its own domain
           should reach the reference; a filled spot at a border between domains
           carries a mixture of the two, by construction.

Only spots under tissue are scored.

    python benchmarks/lane_repair_accuracy.py --work work/lane_repair
    python benchmarks/lane_repair_accuracy.py --work work/lane_repair --seeds 8 --out table.tsv
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

SCENARIOS = [
    ("failed lanes (3 % left)", dict(depleted=3, depletion=0.97)),
    ("weak lanes (25 % left)", dict(depleted=3, depletion=0.75)),
    ("weak lanes (45 % left)", dict(depleted=3, depletion=0.55)),
    ("partly failed lanes (20 % left on 40 % of the lane)", dict(partial=2)),
]


def table(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, sep="\t", dtype={"barcode": str})


def marker_counts(fragments: Path, peaks: pd.DataFrame) -> pd.DataFrame:
    """Per barcode and domain: fragments whose midpoint lies in a marker peak of the domain."""
    f = pd.read_csv(fragments, sep="\t", header=None, comment="#", usecols=[0, 1, 2, 3],
                    names=["chrom", "start", "end", "barcode"], dtype={"barcode": str})
    mid = ((f["start"] + f["end"]) // 2).to_numpy()
    domain = np.zeros(len(f), dtype=int)
    chrom = f["chrom"].to_numpy()
    for name, part in peaks[peaks["marker_of_domain"] > 0].groupby("chrom"):
        part = part.sort_values("start")
        on = np.flatnonzero(chrom == name)
        j = np.clip(np.searchsorted(part["start"].to_numpy(), mid[on], side="right") - 1, 0, None)
        inside = (mid[on] >= part["start"].to_numpy()[j]) & (mid[on] < part["end"].to_numpy()[j])
        domain[on] = np.where(inside, part["marker_of_domain"].to_numpy()[j], 0)
    hit = pd.DataFrame({"barcode": f["barcode"].to_numpy()[domain > 0], "domain": domain[domain > 0]})
    return hit.groupby(["barcode", "domain"]).size().unstack(fill_value=0)


def own_share(counts: pd.DataFrame, barcodes, domains) -> np.ndarray:
    """Share of the marker-peak fragments of each barcode that are in its own domain's peaks."""
    out = np.full(len(barcodes), np.nan)
    for k, (bc, d) in enumerate(zip(barcodes, domains)):
        if bc in counts.index and d in counts.columns:
            total = counts.loc[bc].sum()
            if total >= 10:                       # too few fragments say nothing
                out[k] = counts.at[bc, d] / total
    return out


def score(sample: Path) -> tuple[pd.DataFrame, dict]:
    """Per repaired spot under tissue, and the lane counts of one sample."""
    outs = sample / "results" / "outs"
    report = json.loads((outs / "lane_repair" / "lane_repair.json").read_text())
    truth = table(sample / "truth" / "spots.tsv")
    channels = pd.read_csv(sample / "truth" / "channels.tsv", sep="\t")
    injected = {(r.axis, int(r.index)) for r in channels.itertuples()}
    selected = {(ln["axis"], int(ln["index"])) for ln in report.get("lanes", [])}
    repaired = {(ln["axis"], int(ln["index"])) for ln in report.get("lanes", []) if ln["filled"]}
    lanes = {"injected": len(injected), "repaired": len(injected & repaired),
             "selected_not_repaired": len((injected & selected) - repaired),
             "not_injected_selected": len(selected - injected)}
    domain_of = dict(zip(truth["barcode"], truth["domain"]))
    peaks = pd.read_csv(sample / "truth" / "peaks.tsv", sep="\t")
    measured = marker_counts(sample / "fragments.tsv.gz", peaks)

    healthy = truth[(truth["domain"] > 0) & (truth["in_channel_artifact"] == 0)]
    reference = own_share(measured, healthy["barcode"], healthy["domain"])
    lanes["reference_signal"] = float(np.nanmedian(reference))

    path = outs / "lane_repair" / "lane_repair.tsv"
    if report.get("status") != "repaired" or not path.is_file():
        return pd.DataFrame(), lanes
    spots = table(path).merge(truth[["barcode", "domain", "fragments_before",
                                     "in_channel_artifact"]], on="barcode")
    spots = spots[(spots["domain"] > 0) & spots["status"].isin(["imputed", "topped_up"])
                  & (spots["fragments_before"] > 0)].copy()
    after = marker_counts(outs / "lane_repair" / "fragments_repaired.tsv.gz", peaks)
    spots["signal_measured"] = own_share(measured, spots["barcode"], spots["domain"])
    spots["signal_repaired"] = own_share(after, spots["barcode"], spots["domain"])
    spots["border"] = [any(domain_of.get(item.split(":")[0]) != d for item in str(donors).split(";"))
                       for donors, d in zip(spots["donors"], spots["domain"])]
    spots["measured_ratio"] = spots["measured_fragments"] / spots["fragments_before"]
    spots["repaired_ratio"] = spots["repaired_fragments"] / spots["fragments_before"]
    return spots, lanes


def spread(values) -> str:
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return "no spots"
    return f"{np.median(v):.2f} ({np.quantile(v, 0.05):.2f}-{np.quantile(v, 0.95):.2f})"


def middle(values) -> str:
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    return f"{np.median(v):.2f}" if len(v) else "no spots"


def summarize(name: str, spots: pd.DataFrame, lanes: list[dict]) -> dict:
    total = {key: sum(item[key] for item in lanes) for key in
             ("injected", "repaired", "selected_not_repaired", "not_injected_selected")}
    reference = float(np.median([item["reference_signal"] for item in lanes]))
    row = {"scenario": name, "samples": len(lanes), **total,
           "reference_signal": round(reference, 3)}
    print(f"\n{name}: {len(lanes)} samples")
    print(f"  lanes: {total['repaired']} of {total['injected']} injected lanes repaired, "
          f"{total['selected_not_repaired']} selected but not repaired, "
          f"{total['injected'] - total['repaired'] - total['selected_not_repaired']} not selected; "
          f"{total['not_injected_selected']} lanes selected without an injected artifact")
    print(f"  own-domain share of marker-peak fragments in untouched spots: {reference:.2f}")
    if len(spots) == 0:
        print("  no spot was repaired")
        return row
    inside = spots[spots["in_channel_artifact"] > 0]
    outside = spots[spots["in_channel_artifact"] == 0]
    for label, key in (("filled", "imputed"), ("topped up", "topped_up")):
        part = inside[inside["status"] == key]
        row[f"{key}_spots"] = len(part)
        if len(part) == 0:
            continue
        error = np.abs(np.log2(part["repaired_ratio"]))
        row[f"{key}_measured_ratio"] = round(float(part["measured_ratio"].median()), 3)
        row[f"{key}_repaired_ratio"] = round(float(part["repaired_ratio"].median()), 3)
        row[f"{key}_within_1p5_fold"] = round(float((error <= np.log2(1.5)).mean()), 3)
        print(f"  {label}: {len(part):,} spots of injected lanes")
        print(f"    depth relative to the truth, median (5-95 %): measured "
              f"{spread(part['measured_ratio'])}, repaired {spread(part['repaired_ratio'])}; "
              f"{100 * (error <= np.log2(1.5)).mean():.0f}% within 1.5-fold")
        own, mixed = part[~part["border"]], part[part["border"]]
        row[f"{key}_signal_same_domain"] = round(float(own["signal_repaired"].median()), 3) \
            if own["signal_repaired"].notna().any() else None
        row[f"{key}_signal_border"] = round(float(mixed["signal_repaired"].median()), 3) \
            if mixed["signal_repaired"].notna().any() else None
        row[f"{key}_border_spots"] = len(mixed)
        print(f"    own-domain signal after repair: {middle(own['signal_repaired'])} with donors "
              f"in the spot's domain ({len(own):,} spots), {middle(mixed['signal_repaired'])} "
              f"with a donor in another domain ({len(mixed):,} spots)"
              + (f"; before repair {middle(part['signal_measured'])}" if key == "topped_up" else ""))
    row["healthy_spots_changed"] = len(outside)
    if len(outside):
        row["healthy_repaired_ratio"] = round(float(outside["repaired_ratio"].median()), 3)
        print(f"  {len(outside):,} spots outside the injected stretch were changed as well "
              f"(depth relative to the truth after repair: {spread(outside['repaired_ratio'])})")
    return row


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", type=Path, required=True, help="directory for the simulated samples")
    ap.add_argument("--seeds", type=int, default=4, help="samples per scenario")
    ap.add_argument("--size", type=int, default=30, help="rows and columns of the array")
    ap.add_argument("--mean-fragments", type=float, default=2000.0)
    ap.add_argument("--out", type=Path, help="write the summary table here")
    args = ap.parse_args()
    from spatacflow.simulate import simulate

    rows = []
    for k, (name, kw) in enumerate(SCENARIOS):
        parts, lanes = [], []
        for seed in range(1, args.seeds + 1):
            sample = args.work / f"scenario{k + 1}_seed{seed}"
            if not (sample / "results" / "outs" / "lane_repair" / "lane_repair.json").is_file():
                simulate(sample, rows=args.size, cols=args.size, domains=4,
                         mean_fragments=args.mean_fragments, seed=seed,
                         log=lambda *a, **b: None, **kw)
                subprocess.run([sys.executable, "-m", "spatacflow", "artifact", "--config",
                                str(sample / "config.yaml"), "--lane-repair"],
                               check=True, cwd=REPO, stdout=subprocess.DEVNULL)
            spots, counts = score(sample)
            parts.append(spots)
            lanes.append(counts)
        rows.append(summarize(name, pd.concat(parts, ignore_index=True), lanes))
    if args.out:
        pd.DataFrame(rows).to_csv(args.out, sep="\t", index=False)
        print(f"\nwritten: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
