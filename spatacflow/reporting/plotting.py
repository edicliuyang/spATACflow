"""Static figures of a run (outs/plots/*.png), drawn from the result tables.

The interactive report is the place to explore a run; these are the same
views as files for slides and manuscripts.  Colours are the report's light
palette: one blue ramp for magnitudes, blue-gray-red for signed values, and a
fixed order of hues for categories (a domain keeps its colour in every panel).

    qc_overview.png   fragment lengths, TSS profile, saturation, barcode rank
    spatial_qc.png    maps of depth, TSS enrichment, FRiP and the spots kept
    artifacts.png     channel efficiencies, depth residuals, size factors, sharing
    domains.png       domains on the array and in the embedding
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

SEQ = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
DIV = ["#1b64be", "#efefef", "#dc3c3d"]
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
OTHER, MUTED = "#9a9a9a", "#d9d9d9"
TEXT, TEXT_2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold",
        "axes.titlelocation": "left", "axes.labelcolor": TEXT_2, "axes.edgecolor": AXIS,
        "axes.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
        "xtick.color": TEXT_2, "ytick.color": TEXT_2, "xtick.major.size": 0,
        "ytick.major.size": 0, "text.color": TEXT, "legend.frameon": False,
        "figure.dpi": 100, "savefig.dpi": 200, "savefig.bbox": "tight",
        "figure.facecolor": "white", "axes.facecolor": "white",
    })
    return plt


def _cmap(colors, name):
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list(name, colors)
    cmap.set_bad(MUTED)
    return cmap


def _table(path: Path) -> pd.DataFrame | None:
    try:
        return pd.read_csv(path, sep="\t", na_values=["NA"], dtype={"barcode": str})
    except (OSError, ValueError, pd.errors.EmptyDataError):
        return None


def _json(path: Path) -> dict:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return {}


def _grid(table: pd.DataFrame, values) -> np.ndarray:
    r = table["array_row"].to_numpy(dtype=int)
    c = table["array_col"].to_numpy(dtype=int)
    grid = np.full((r.max() + 1, c.max() + 1), np.nan)
    grid[r, c] = np.asarray(values, dtype=float)
    return grid


def _map(ax, fig, grid, title, cmap, *, vmin=None, vmax=None, label="", ticks=None):
    im = ax.imshow(np.ma.masked_invalid(grid), cmap=cmap, vmin=vmin, vmax=vmax,
                   interpolation="nearest", aspect="equal")
    ax.set_title(title)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for side in ax.spines.values():
        side.set_visible(False)
    bar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03, ticks=ticks)
    bar.outline.set_visible(False)
    bar.ax.tick_params(length=0, labelsize=8)
    if label:
        bar.set_label(label, color=TEXT_2, fontsize=8)
    return im


def _category_map(ax, grid, title, colors: dict, labels: dict):
    """Map of integer categories with a legend (values not in `colors` are muted)."""
    from matplotlib.colors import to_rgb
    from matplotlib.patches import Patch

    rgb = np.ones(grid.shape + (3,))
    rgb[:] = to_rgb(MUTED)
    for value, color in colors.items():
        rgb[grid == value] = to_rgb(color)
    rgb[np.isnan(grid)] = to_rgb("#f3f3f3")
    ax.imshow(rgb, interpolation="nearest", aspect="equal")
    ax.set_title(title)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for side in ax.spines.values():
        side.set_visible(False)
    present = [v for v in colors if (grid == v).any()]
    ax.legend(handles=[Patch(facecolor=colors[v], label=labels[v]) for v in present],
              loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=8, handlelength=1,
              handleheight=1, borderaxespad=0)


def domain_colors(labels) -> dict:
    """Colour per domain label: fixed order, 'Other' gray beyond eight."""
    values = sorted({int(v) for v in labels if pd.notna(v)})
    return {v: (SERIES[i] if i < len(SERIES) else OTHER) for i, v in enumerate(values)}


# ── figures ───────────────────────────────────────────────────────────────────

def qc_overview(outs: Path, path: Path) -> bool:
    plt = _plt()
    lengths = _table(outs / "qc" / "fragment_lengths.tsv")
    tss = _table(outs / "qc" / "tss_profile.tsv")
    sat = _table(outs / "saturation.tsv")
    spots = _table(outs / "qc" / "spot_qc.tsv")
    if spots is None:
        spots = _table(outs / "qc" / "spot_metrics.tsv")
    panels = [p for p in ("lengths", "tss", "sat", "rank") if {
        "lengths": lengths is not None and len(lengths), "tss": tss is not None and len(tss),
        "sat": sat is not None and len(sat) and sat["saturation"].notna().any(),
        "rank": spots is not None and len(spots)}[p]]
    if not panels:
        return False
    fig, axes = plt.subplots(1, len(panels), figsize=(3.6 * len(panels), 3.0), squeeze=False)
    for ax, panel in zip(axes[0], panels):
        if panel == "lengths":
            d = lengths[lengths["length"] <= 800]
            share = 100 * d["fragments"] / max(lengths["fragments"].sum(), 1)
            ax.fill_between(d["length"], share, color=SERIES[0], alpha=0.15, linewidth=0)
            ax.plot(d["length"], share, color=SERIES[0], linewidth=1.5)
            ax.set(title="Fragment length", xlabel="Fragment length (bp)",
                   ylabel="Fragments (%)", xlim=(0, 800), ylim=(0, None))
        elif panel == "tss":
            ax.plot(tss["distance"], tss["enrichment"], color=SERIES[0], linewidth=1.5)
            ax.axhline(1, color=AXIS, linewidth=0.8)
            lib = _json(outs / "qc" / "qc_metrics.json").get("tss_enrichment_score")
            ax.set(title="TSS enrichment" + (f"  {lib:.1f}" if lib else ""),
                   xlabel="Distance from TSS (bp)", ylabel="Insertions relative to flanks",
                   ylim=(0, None))
        elif panel == "sat":
            seen = sat[sat["extrapolated"] == 0]
            more = sat[sat["extrapolated"] == 1]
            ax.plot(seen["read_pairs"] / 1e6, seen["unique_fragments"] / 1e6, color=SERIES[0],
                    linewidth=2, label="observed")
            if len(more):
                both = pd.concat([seen.tail(1), more])
                ax.plot(both["read_pairs"] / 1e6, both["unique_fragments"] / 1e6,
                        color=SERIES[0], linewidth=1.5, linestyle=(0, (3, 2)),
                        label="extrapolated")
                ax.legend(loc="lower right", fontsize=8)
            value = _json(outs / "saturation.json").get("sequencing_saturation")
            ax.set(title="Saturation" + (f"  {100 * value:.1f}%" if value is not None else ""),
                   xlabel="Read pairs in fragments (M)", ylabel="Unique fragments (M)",
                   xlim=(0, None), ylim=(0, None))
        else:
            depth = np.sort(spots["fragments"].fillna(0).to_numpy())[::-1]
            depth = depth[depth > 0]
            rank = np.arange(1, len(depth) + 1)
            ax.plot(rank, depth, color=AXIS, linewidth=1.2)
            if "keep" in spots.columns:
                kept = np.sort(spots.loc[spots["keep"] > 0, "fragments"].to_numpy())[::-1]
                ax.plot(np.arange(1, len(kept) + 1), kept, color=SERIES[0], linewidth=2,
                        label="kept for analysis")
                ax.legend(loc="lower left", fontsize=8)
            ax.set(title="Fragments per spot", xlabel="Spots, ranked", xscale="log",
                   ylabel="Unique fragments", yscale="log")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return True


def spatial_qc(outs: Path, path: Path) -> bool:
    plt = _plt()
    t = _table(outs / "qc" / "spot_qc.tsv")
    if t is None:
        t = _table(outs / "qc" / "spot_metrics.tsv")
    if t is None or "array_row" not in t.columns:
        return False
    seq = _cmap(SEQ, "seq")
    panels = [("fragments", "Unique fragments", "log10")]
    for col, title in (("tss_enrichment", "TSS enrichment"), ("frip", "Fraction in peaks")):
        if col in t.columns and t[col].notna().any():
            panels.append((col, title, ""))
    has_status = "keep" in t.columns
    n = len(panels) + int(has_status)
    fig, axes = plt.subplots(1, n, figsize=(3.5 * n + (1.2 if has_status else 0), 3.3),
                             squeeze=False)
    tissue = t["in_tissue"].fillna(1).to_numpy() > 0 if "in_tissue" in t.columns \
        else np.ones(len(t), dtype=bool)
    for ax, (col, title, scale) in zip(axes[0], panels):
        v = t[col].to_numpy(dtype=float)
        if scale == "log10":
            v = np.where(v > 0, np.log10(np.maximum(v, 1)), np.nan)
            _map(ax, fig, _grid(t, v), title, seq, label="log10")
        else:
            shown = np.where(tissue, v, np.nan)           # off-tissue spots are noise here
            hi = np.nanpercentile(shown, 99) if np.isfinite(shown).any() else None
            _map(ax, fig, _grid(t, shown), title, seq, vmin=0, vmax=hi)
    if has_status:
        frag = t["fragments"].fillna(0).to_numpy()
        status = np.where(frag == 0, 0, np.where(~tissue, 1, np.where(t["keep"] > 0, 3, 2)))
        _category_map(axes[0][-1], _grid(t, status), "Spots kept for analysis",
                      {3: SERIES[0], 2: SERIES[1], 1: MUTED, 0: "#f3f3f3"},
                      {3: "kept", 2: "under tissue, excluded", 1: "off tissue",
                       0: "no fragments"})
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return True


EFFICIENCY_FLOOR = 0.01     # channels below this are drawn at the floor of the log axis
MAX_CHANNEL_LABELS = 8


def _channel_panel(ax, channels: pd.DataFrame) -> None:
    """Efficiency of every row and column on a log axis; the flagged channels that
    depart most are named (the full list is in artifacts/channel_model.tsv)."""
    from matplotlib.ticker import FixedLocator, NullLocator

    eff = channels["efficiency"].to_numpy(dtype=float)
    shown = np.clip(np.where(np.isfinite(eff), eff, np.nan), EFFICIENCY_FLOOR, None)
    if "status" in channels.columns:
        flagged = (channels["status"].fillna("ok") != "ok").to_numpy()
    elif "action" in channels.columns:
        flagged = (channels["action"].fillna("none") != "none").to_numpy()
    else:
        flagged = np.zeros(len(channels), dtype=bool)
    for axis, color, name in (("row", SERIES[0], "rows"), ("col", SERIES[1], "columns")):
        m = (channels["axis"] == axis).to_numpy()
        ax.scatter(channels["index"][m & ~flagged], shown[m & ~flagged], s=14, color=color,
                   linewidths=0, alpha=0.55, label=name)
        ax.scatter(channels["index"][m & flagged], shown[m & flagged], s=34, color=color,
                   edgecolors=TEXT, linewidths=0.8, zorder=3)
    with np.errstate(divide="ignore", invalid="ignore"):
        departure = np.where(flagged & np.isfinite(shown), np.abs(np.log2(shown)), -1.0)
    named = [i for i in np.argsort(-departure, kind="stable")[:MAX_CHANNEL_LABELS]
             if departure[i] > 0]
    # channels at the floor, or close enough to it that their labels would collide,
    # share one label
    floor = [i for i in named if shown[i] <= EFFICIENCY_FLOOR * 1.6]
    if len(floor) > 1:
        for axis in ("row", "col"):
            ids = sorted(int(channels.iloc[i]["index"]) for i in floor
                         if channels.iloc[i]["axis"] == axis)
            if ids:
                ax.annotate(f"{axis}s " + ", ".join(str(v) for v in ids)
                            if len(ids) > 1 else f"{axis} {ids[0]}",
                            (ids[-1], EFFICIENCY_FLOOR), textcoords="offset points",
                            xytext=(8, 10 if axis == "col" else 21), fontsize=7, color=TEXT_2)
        named = [i for i in named if i not in floor]
    for i in named:
        row = channels.iloc[i]
        low = shown[i] < 1
        ax.annotate(f"{row['axis']} {int(row['index'])}", (row["index"], shown[i]),
                    textcoords="offset points", xytext=(5, -9 if low else 5), fontsize=7,
                    color=TEXT_2)
    ax.axhline(1, color=AXIS, linewidth=0.8)
    ax.set_yscale("log")
    lo = EFFICIENCY_FLOOR if np.nanmin(shown) <= EFFICIENCY_FLOOR * 1.001 \
        else min(0.5, float(np.nanmin(shown)) / 1.5)
    hi = max(2.0, float(np.nanmax(shown))) * 6.0       # headroom for the legend
    ticks = [v for v in (0.01, 0.1, 0.5, 1, 2, 5, 10, 50, 100) if lo <= v <= hi]
    ax.yaxis.set_major_locator(FixedLocator(ticks))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_yticklabels([("≤0.01" if v == EFFICIENCY_FLOOR and lo == EFFICIENCY_FLOOR
                         else f"{v:g}") for v in ticks])
    ax.set(title="Channel efficiency", xlabel="Channel index",
           ylabel="Efficiency (1 = as expected)", ylim=(lo / 1.25, hi))
    n_flagged = int(flagged.sum())
    handles, labels = ax.get_legend_handles_labels()
    if n_flagged:
        from matplotlib.lines import Line2D
        handles.append(Line2D([], [], marker="o", linestyle="", markersize=6,
                              markerfacecolor="none", markeredgecolor=TEXT,
                              markeredgewidth=0.8))
        labels.append(f"flagged ({n_flagged})")
    ax.legend(handles, labels, loc="upper left", ncol=3, fontsize=7.5, handletextpad=0.2,
              columnspacing=0.9, borderaxespad=0.2)


def artifacts(outs: Path, path: Path) -> bool:
    plt = _plt()
    art = outs / "artifacts"
    channels = _table(art / "channel_qc.tsv")          # the table the report's chart shows
    if channels is None:
        channels = _table(art / "channel_model.tsv")
    t = _table(outs / "qc" / "spot_qc.tsv")
    spot = _table(art / "spot_artifacts.tsv")
    if t is None or "depth_residual_z" not in t.columns:
        t = spot
    classes = _table(art / "fragment_sharing_classes.tsv")
    if channels is None and t is None:
        return False
    panels = []
    if channels is not None and {"axis", "index", "efficiency"} <= set(channels.columns):
        panels.append("channels")
    if t is not None and "depth_residual_z" in t.columns:
        panels.append("residual")
    if t is not None and "size_factor" in t.columns:
        panels.append("factor")
    if classes is not None and len(classes) and "enrichment" in classes.columns:
        panels.append("sharing")
    if not panels:
        return False
    widths = {"channels": 3.7, "residual": 3.5, "factor": 3.5, "sharing": 3.7}
    fig, axes = plt.subplots(1, len(panels), figsize=(sum(widths[p] for p in panels), 3.3),
                             squeeze=False, layout="constrained",
                             gridspec_kw={"width_ratios": [widths[p] for p in panels]})
    div = _cmap(DIV, "div")
    for ax, panel in zip(axes[0], panels):
        if panel == "channels":
            _channel_panel(ax, channels)
        elif panel == "residual":
            _map(ax, fig, _grid(t, t["depth_residual_z"].clip(-6, 6)), "Depth residual",
                 div, vmin=-6, vmax=6, label="robust z")
        elif panel == "factor":
            f = np.log2(t["size_factor"].where(t["size_factor"] > 0))
            lim = max(0.5, float(np.nanmax(np.abs(f))) if np.isfinite(f).any() else 0.5)
            _map(ax, fig, _grid(t, f), "Channel size factor", div, vmin=-lim, vmax=lim,
                 label="log2")
        else:
            name = "class" if "class" in classes.columns else classes.columns[0]
            d = classes[classes["enrichment"].notna()].iloc[::-1]
            names = d[name].astype(str).str.replace("_", " ")
            ax.hlines(names, 1, d["enrichment"], color=SERIES[0], linewidth=2)
            ax.scatter(d["enrichment"], names, s=36, color=SERIES[0], linewidths=0, zorder=3)
            ax.axvline(1, color=AXIS, linewidth=0.8)
            ax.set(title="Shared fragments", xlabel="Rate relative to distant spots (fold)",
                   xscale="log")
            ax.grid(axis="y", visible=False)
    # constrained layout: each panel keeps the room its own labels need, so the long class
    # names of the last panel do not squeeze the maps
    fig.savefig(path)
    plt.close(fig)
    return True


def domains(outs: Path, path: Path) -> bool:
    plt = _plt()
    t = _table(outs / "analysis" / "spots.tsv")
    if t is None:
        return False
    col = next((c for c in ("domain_refined", "domain", "cluster") if c in t.columns
                and t[c].notna().any()), None)
    if col is None:
        return False
    colors = domain_colors(t[col])
    labels = {v: f"domain {v}" if col != "cluster" else f"cluster {v}" for v in colors}
    has_array = "array_row" in t.columns and t["array_row"].notna().all()
    has_umap = "umap_1" in t.columns and t["umap_1"].notna().any()
    n = int(has_array) + int(has_umap)
    if n == 0:
        return False
    fig, axes = plt.subplots(1, n, figsize=(4.4 * n + 0.8, 3.6), squeeze=False)
    k = 0
    if has_array:
        _category_map(axes[0][k], _grid(t, t[col]), "Domains on the array", colors, labels)
        if has_umap:
            axes[0][k].get_legend().remove()
        k += 1
    if has_umap:
        ax = axes[0][k]
        d = t[t[col].notna() & t["umap_1"].notna()]
        for value, color in colors.items():
            m = d[col] == value
            ax.scatter(d.loc[m, "umap_1"], d.loc[m, "umap_2"], s=7, color=color, linewidths=0,
                       label=labels[value])
        ax.set(title="Embedding", xlabel="UMAP 1", ylabel="UMAP 2", xticks=[], yticks=[])
        ax.grid(False)
        ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=8, markerscale=2,
                  borderaxespad=0)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return True


FIGURES = {"qc_overview": qc_overview, "spatial_qc": spatial_qc, "artifacts": artifacts,
           "domains": domains}


def write_all(outs: str | Path, *, log=print, fmt: str = "png") -> list[Path]:
    """Draw every figure the run has data for; returns the files written."""
    outs = Path(outs)
    out_dir = outs / "plots"
    out_dir.mkdir(parents=True, exist_ok=True)
    made = []
    for name, draw in FIGURES.items():
        path = out_dir / f"{name}.{fmt}"
        try:
            if draw(outs, path):
                made.append(path)
            else:
                path.unlink(missing_ok=True)
        except Exception as exc:                         # noqa: BLE001 - one figure, not the run
            log(f"figure {name} skipped: {exc}")
    return made


def main(argv=None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--outs-dir", required=True)
    ap.add_argument("--format", default="png", choices=("png", "pdf", "svg"))
    args = ap.parse_args(argv)
    for p in write_all(args.outs_dir, fmt=args.format):
        print(p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
