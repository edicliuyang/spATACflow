#!/usr/bin/env python3
"""
spatial/orientation.py — is the tissue image the right way round?

The image says which array positions are under tissue; the sequencing says
which barcodes have many fragments.  When the image shows the chip the way the
barcode layout describes it, the two agree.  A photograph that was taken, saved
or cropped turned or mirrored does not, and every tissue call made from it
lands on the wrong barcodes.

Two things live here:

1. The measurement.  score_orientations() gives the agreement (Pearson r
   between in-tissue and log(1 + unique fragments) over all spots) for the
   image as supplied and for the seven other ways a square array can be turned
   or mirrored (three for a rectangular one).  Spots in dead channels are left
   out: they are empty whatever lies under them.

2. The decision.  choose_orientation() turns the measurement into what tissue
   detection does with the image (step 4, after the fragments exist):

     confirmed              as supplied fits best, by a clear margin
     reoriented             another orientation fits clearly better
                            (r >= ORIENT_APPLY_MIN_R and at least
                            ORIENT_APPLY_GAIN above as supplied): the image is
                            used turned that way
     reoriented_ambiguous   as above, but a second orientation comes within
                            ORIENT_APPLY_LEAD of the best (symmetric tissue):
                            the best is used and the run says so loudly
     suspected              another orientation fits better, but not by enough
                            to act on: the image is used as supplied
     not_confirmed          nothing can be told apart from as supplied
                            (symmetric tissue, weak signal): used as supplied
     not_assessed           too few spots on or off the tissue, or no counts
     fixed / pinned         the user said how to use the image

   The barcode layout is never changed: the image is brought to the chip, so
   array positions mean the same in every sample.

Naming.  ORIENTATIONS is keyed by what would have to be done to the barcode
LAYOUT to fit the image as supplied (the flags of barcode_layout.py
--make-layout).  IMAGE_OPS gives, for each key, the operation on the IMAGE that
has the same effect, which is the inverse turn: a layout that fits when rotated
clockwise means the image has to be rotated counter-clockwise.

The thresholds are provisional.  Those for acting were set on simulated
arrays (random tissue shapes, tissue contrast from none to strong, a smooth
background that has nothing to do with the tissue, channel effects, dead
channels, imperfect tissue masks).  Requiring only r >= 0.30, 52 of 2,800
images that were the right way round were turned, nearly all of them with
little or no tissue signal; requiring r >= 0.50, 2 were, and both were flagged
as ambiguous.  The price is that a turned image with weak signal is reported
("suspected") instead of turned.

Stdlib only, except orient_array() (numpy arrays) and plot_orientation_maps()
(matplotlib), which import what they need when called.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

ORIENT_MIN_SPOTS = 20         # spots needed on and off tissue to say anything
ORIENT_MIN_R = 0.20           # report: a better-fitting orientation must reach this r ...
ORIENT_MISMATCH_GAIN = 0.10   # ... and beat the configured layout by this much
ORIENT_TIE = 0.05             # within this of each other: not distinguishable
ORIENT_APPLY_MIN_R = 0.50     # act: the orientation to switch to must reach this r ...
ORIENT_APPLY_GAIN = 0.20      # ... and beat the image as supplied by this much
ORIENT_APPLY_LEAD = 0.10      # ... a second one within this of it: used, but ambiguous

DECISION_FILE = "orientation.json"
MAPS_FILE = "orientation_maps.png"
ORIENTED_IMAGE_FILE = "image_oriented.png"

# (key, transpose, flip_rows, flip_cols, what it does to the barcodes on the image).
# The flags are those of `barcode_layout.py --make-layout` (transpose first).
ORIENTATIONS = (
    ("as_configured",                 False, False, False, "layout as configured"),
    ("flip_rows",                     False, True,  False, "mirrored top to bottom"),
    ("flip_cols",                     False, False, True,  "mirrored left to right"),
    ("flip_rows_flip_cols",           False, True,  True,  "rotated by 180 degrees"),
    ("transpose",                     True,  False, False, "rows and columns swapped"),
    ("transpose_flip_rows",           True,  True,  False,
     "rotated by 90 degrees counter-clockwise"),
    ("transpose_flip_cols",           True,  False, True,
     "rotated by 90 degrees clockwise"),
    ("transpose_flip_rows_flip_cols", True,  True,  True,
     "rows and columns swapped, then rotated by 180 degrees"),
)

# key -> (name of the image operation, what it does to the image)
IMAGE_OPS = {
    "as_configured":                 ("as_supplied",   "as supplied"),
    "flip_rows":                     ("flip_tb",       "mirrored top to bottom"),
    "flip_cols":                     ("flip_lr",       "mirrored left to right"),
    "flip_rows_flip_cols":           ("rot180",        "rotated by 180 degrees"),
    "transpose":                     ("transpose",
                                      "mirrored along the top-left to bottom-right diagonal"),
    "transpose_flip_rows":           ("rot90cw",       "rotated by 90 degrees clockwise"),
    "transpose_flip_cols":           ("rot90ccw",
                                      "rotated by 90 degrees counter-clockwise"),
    "transpose_flip_rows_flip_cols": ("antitranspose",
                                      "mirrored along the top-right to bottom-left diagonal"),
}

# What --orientation accepts: decide from the data, use the image as supplied,
# or one image operation chosen by hand.
OPERATIONS = tuple(IMAGE_OPS[key][0] for key, *_ in ORIENTATIONS[1:])
REQUESTS = ("auto", "fixed") + OPERATIONS

# How sure the run is of the orientation it used (metric image_orientation_unconfirmed).
UNCONFIRMED = {"not_confirmed": 1, "not_assessed": 1, "suspected": 1,
               "reoriented_ambiguous": 2}


def orientation_flags(key: str) -> str:
    """`--make-layout` flags that turn the configured layout into orientation `key`."""
    for name, transpose, flip_rows, flip_cols, _ in ORIENTATIONS:
        if name == key:
            flags = (["--transpose"] if transpose else []) \
                + (["--flip-rows"] if flip_rows else []) \
                + (["--flip-cols"] if flip_cols else [])
            return " ".join(flags)
    return ""


def _flags(key: str) -> tuple[bool, bool, bool]:
    """(transpose, flip_rows, flip_cols) of an orientation key."""
    for name, transpose, flip_rows, flip_cols, _ in ORIENTATIONS:
        if name == key:
            return transpose, flip_rows, flip_cols
    raise ValueError(f"unknown orientation {key!r}")


def swaps_axes(key: str) -> bool:
    """True when the operation exchanges height and width (the 90-degree turns
    and the two diagonal mirrors)."""
    return _flags(key)[0]


def operation_name(key: str) -> str:
    """Name of the image operation for an orientation key ("" for an unknown key)."""
    return IMAGE_OPS.get(key, ("", ""))[0]


def operation_text(key: str) -> str:
    return IMAGE_OPS.get(key, ("", ""))[1]


def key_of_operation(name: str) -> str:
    """Orientation key of an image operation name (also accepts "fixed")."""
    if name == "fixed":
        return "as_configured"
    for key, (op, _text) in IMAGE_OPS.items():
        if op == name:
            return key
    raise ValueError(f"unknown image operation {name!r}; one of: "
                     + ", ".join(("as_supplied",) + OPERATIONS))


# ── the image operation ───────────────────────────────────────────────────────
#
# If the layout turned by (transpose, flip_rows, flip_cols) fits the image as
# supplied, a barcode whose configured position is p sits at t(p) on the image,
# where t swaps the two indices (transpose) and then reverses them (flips).
# The image G* that the configured layout fits is therefore G*[p] = G[t(p)]:
# reverse the rows / columns of G as flagged, then swap its axes.

def orient_grid(grid: list[list], key: str) -> list[list]:
    """A per-spot grid (list of rows) of the image as supplied, turned by `key`."""
    transpose, flip_rows, flip_cols = _flags(key)
    n_r, n_c = len(grid), len(grid[0])
    out_r, out_c = (n_c, n_r) if transpose else (n_r, n_c)
    out = []
    for r in range(out_r):
        line = []
        for c in range(out_c):
            r1, c1 = (c, r) if transpose else (r, c)
            line.append(grid[n_r - 1 - r1 if flip_rows else r1]
                            [n_c - 1 - c1 if flip_cols else c1])
        out.append(line)
    return out


def compose_keys(first: str, then: str) -> str:
    """Key of the one operation that equals `first` followed by `then`.

    The check in step 6 looks at the image as the run used it; --orientation
    refers to the image as supplied.  For a run that used the image turned by
    `first`, an orientation `then` found by that check is this key for the
    supplied image.
    """
    probe = [[0, 1, 2], [3, 4, 5], [6, 7, 8]]
    target = orient_grid(orient_grid(probe, first), then)
    for key, *_ in ORIENTATIONS:
        if orient_grid(probe, key) == target:
            return key
    raise ValueError(f"cannot combine {first!r} and {then!r}")


def orient_array(a, key: str):
    """The same operation on a numpy array (H × W or H × W × channels).

    Returns a view; pass it through numpy.ascontiguousarray() before handing it
    to OpenCV.
    """
    transpose, flip_rows, flip_cols = _flags(key)
    if flip_rows:
        a = a[::-1]
    if flip_cols:
        a = a[:, ::-1]
    return a.swapaxes(0, 1) if transpose else a


# ── measurement ───────────────────────────────────────────────────────────────

def _pearson(xs: list[float], ys: list[float]) -> float | None:
    n = len(xs)
    if n < 2:
        return None
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    syy = sum((y - my) ** 2 for y in ys)
    if sxx <= 0 or syy <= 0:
        return None
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / math.sqrt(sxx * syy)


def score_orientations(layout, tissue: list[list[int]], counts: dict[str, int],
                       exclude: frozenset | set = frozenset()) -> dict:
    """Agreement between the tissue mask and the fragment map per orientation.

    layout   BarcodeLayout as configured
    tissue   n_rows × n_cols grid of 0/1 in image coordinates (1 = under tissue)
    counts   {barcode: unique fragments}
    exclude  barcodes left out under every orientation (spots in failed
             channels: they are empty whatever lies under them)

    Returns the orientation report (see image_metrics.check_orientation()).
    """
    n_rows, n_cols = layout.shape
    flat_tissue = [float(v) for line in tissue for v in line]
    n_in = int(sum(flat_tissue))
    n_out = len(flat_tissue) - n_in
    exclude = {bc for bc in exclude if layout.spot(bc) is not None}
    report: dict = {"tissue_spots": n_in, "off_tissue_spots": n_out,
                    "spots_excluded": len(exclude)}
    if min(n_in, n_out) < ORIENT_MIN_SPOTS:
        report.update(status="not_assessed",
                      reason=f"needs at least {ORIENT_MIN_SPOTS} spots on and off the "
                             f"tissue (have {n_in} on, {n_out} off)")
        return report

    scores: dict[str, float] = {}
    for key, transpose, flip_rows, flip_cols, _ in ORIENTATIONS:
        if transpose and n_rows != n_cols:
            continue                      # would not fit the image grid
        alt = layout if key == "as_configured" else layout.transformed(
            flip_rows=flip_rows, flip_cols=flip_cols, transpose=transpose)
        xs, ys = [], []
        for r in range(n_rows):
            for c in range(n_cols):
                bc = alt.barcode_at(r, c)
                if bc not in exclude:
                    xs.append(float(tissue[r][c]))
                    ys.append(math.log1p(counts.get(bc, 0)))
        r_val = _pearson(xs, ys)
        if r_val is not None:
            scores[key] = round(r_val, 4)
    if "as_configured" not in scores:
        report.update(status="not_assessed",
                      reason="fragment counts do not vary across the array")
        return report

    r_cfg = scores["as_configured"]
    others = {k: v for k, v in scores.items() if k != "as_configured"}
    best_key = max(others, key=others.get) if others else None
    best_r = others[best_key] if best_key else None
    gain = round(best_r - r_cfg, 4) if best_key else 0.0
    tied = sorted(k for k, v in others.items() if v > r_cfg - ORIENT_TIE)

    if best_key and best_r >= ORIENT_MIN_R and gain >= ORIENT_MISMATCH_GAIN:
        status = "mismatch"
    elif tied or r_cfg < ORIENT_MIN_R:
        status = "inconclusive"
    else:
        status = "supported"

    report.update(
        status=status,
        r_as_configured=r_cfg,
        best_alternative=best_key,
        best_alternative_r=best_r,
        best_alternative_flags=orientation_flags(best_key) if best_key else "",
        gain=gain,
        not_distinguishable=tied if status != "mismatch" else [],
        orientations=scores,
    )
    return report


def dead_channel_barcodes(layout, barcode_counts: dict) -> set[str]:
    """Barcodes of the spots in dead channels, from the counts alone.

    barcode_counts  {barcode: (unique fragments, read pairs)}, as
                    fragment_counts.load_barcode_counts() returns it

    Fits the channel model of spatacflow.artifacts.channel_qc (no tissue information needed) and
    returns the spots of the rows and columns it calls "failed".  A channel is
    a barcode, so the set is the same however the array is turned.
    """
    from spatacflow.artifacts.channel_qc import count_matrix, fit_channels   # noqa: PLC0415

    counts, info = count_matrix(layout, barcode_counts)
    if not info["unique_fragments_on_array"]:
        return set()
    fit = fit_channels(counts)
    dead: set[str] = set()
    for r, ch in enumerate(fit["rows"]):
        if ch["status"] == "failed":
            dead.update(layout.barcode_at(r, c) for c in range(layout.n_cols))
    for c, ch in enumerate(fit["cols"]):
        if ch["status"] == "failed":
            dead.update(layout.barcode_at(r, c) for r in range(layout.n_rows))
    return dead


# ── decision ──────────────────────────────────────────────────────────────────

def _r(value) -> str:
    return "n/a" if value is None else f"{value:.2f}"


def _message(d: dict) -> str:
    outcome, text = d["outcome"], d["operation_text"]
    r_sup, r_used = _r(d.get("r_as_supplied")), _r(d.get("r_used"))
    other = d.get("best_other")
    other_txt = (f"{d.get('best_other_text')} (r = {_r(d.get('best_other_r'))})"
                 if other else "")
    tied = ", ".join(f"{text} ({op})" for op, text in
                     zip(d.get("tied_with", []), d.get("tied_with_text", [])))
    if outcome == "confirmed":
        return (f"the image fits the sequencing data as supplied (r = {r_sup}; best other "
                f"orientation: {other_txt})")
    if outcome == "reoriented":
        return (f"the image does not fit the sequencing data as supplied (r = {r_sup}); "
                f"it is used {text} (r = {r_used})")
    if outcome == "reoriented_ambiguous":
        return (f"the image does not fit the sequencing data as supplied (r = {r_sup}); "
                f"it is used {text} (r = {r_used}), but it fits about as well {tied}. "
                f"Look at {MAPS_FILE} and set the right one with --orientation")
    if outcome == "suspected":
        return (f"the image may be the wrong way round: it fits better {other_txt} than as "
                f"supplied (r = {r_sup}), but not by enough to turn it automatically. "
                f"Image used as supplied; look at {MAPS_FILE} and, if it is turned, rerun "
                f"with --orientation {other}")
    if outcome == "not_confirmed":
        if d.get("weak_agreement") or not tied:
            best = max((v for v in d.get("scores", {}).values() if v is not None),
                       default=None)
            why = ("the tissue found on the image and the fragment map barely agree in "
                   f"any orientation (best r = {_r(best)})")
        else:
            why = f"it fits about as well {tied}"
        return (f"the orientation of the image could not be confirmed (r = {r_sup} as "
                f"supplied; {why}). Image used as supplied")
    if outcome == "not_assessed":
        return (f"the orientation of the image was not checked ({d.get('reason')}). "
                f"Image used as supplied")
    if outcome == "fixed":
        note = ""
        if other and d.get("check_status") == "mismatch":
            note = f"; the fragment map fits better with the image {other_txt}"
        return f"image used as supplied (--orientation fixed){note}"
    return f"image used {text} (--orientation {d['requested']}; r = {r_used})"


def choose_orientation(layout, tissue: list[list[int]], counts: dict[str, int] | None,
                       requested: str = "auto",
                       exclude: frozenset | set = frozenset()) -> dict:
    """Decide how the image is used (see the module docstring).

    layout     BarcodeLayout as configured (never changed)
    tissue     n_rows × n_cols grid of 0/1 from the image as supplied
    counts     {barcode: unique fragments}; None or empty when there are none
    requested  "auto", "fixed" or one of OPERATIONS
    exclude    barcodes of the spots in dead channels

    Returns the decision record (written to orientation.json):
      requested, outcome, operation (name of the image operation used,
      "as_supplied" for none), operation_text, orientation_key, reoriented,
      r_as_supplied, r_used, best_other / best_other_r / gain, tied_with,
      scores {operation: r}, tissue_spots, off_tissue_spots, spots_excluded,
      reason (not_assessed), message (one sentence for the log and the report).
    """
    if requested not in REQUESTS:
        raise ValueError(f"--orientation must be one of {', '.join(REQUESTS)}; "
                         f"got {requested!r}")
    if counts:
        report = score_orientations(layout, tissue, counts, exclude)
    else:
        n_in = sum(int(bool(v)) for line in tissue for v in line)
        report = {"status": "not_assessed", "reason": "no fragment counts",
                  "tissue_spots": n_in, "spots_excluded": 0,
                  "off_tissue_spots": sum(len(line) for line in tissue) - n_in}
    assessed = report["status"] != "not_assessed"
    by_key = report.get("orientations", {})
    best_key = report.get("best_alternative") if assessed else None
    best_r = report.get("best_alternative_r") if assessed else None

    key, tied_keys = "as_configured", []
    if requested == "fixed":
        outcome = "fixed"
    elif requested != "auto":
        key = key_of_operation(requested)
        if _flags(key)[0] and layout.n_rows != layout.n_cols:
            raise ValueError(
                f"--orientation {requested} swaps rows and columns, which a "
                f"{layout.n_rows}x{layout.n_cols} array does not allow; use flip_tb, "
                f"flip_lr or rot180")
        outcome = "pinned"
    elif not assessed:
        outcome = "not_assessed"
    elif (best_key and best_r >= ORIENT_APPLY_MIN_R
          and report["gain"] >= ORIENT_APPLY_GAIN):
        key = best_key
        tied_keys = sorted(k for k, v in by_key.items()
                           if k not in (best_key, "as_configured")
                           and v > best_r - ORIENT_APPLY_LEAD)
        outcome = "reoriented_ambiguous" if tied_keys else "reoriented"
    elif report["status"] == "mismatch":
        outcome = "suspected"
    elif report["status"] == "inconclusive":
        outcome = "not_confirmed"
        tied_keys = list(report.get("not_distinguishable", []))
    else:
        outcome = "confirmed"

    scores = {operation_name(k): v for k, v in by_key.items()}
    decision = {
        "requested":        requested,
        "outcome":          outcome,
        "operation":        operation_name(key),
        "operation_text":   operation_text(key),
        "orientation_key":  key,
        "reoriented":       key != "as_configured",
        "r_as_supplied":    scores.get("as_supplied"),
        "r_used":           scores.get(operation_name(key)),
        "best_other":       operation_name(best_key) if best_key else None,
        "best_other_text":  operation_text(best_key) if best_key else None,
        "best_other_r":     best_r,
        "gain":             report.get("gain") if assessed else None,
        "tied_with":        [operation_name(k) for k in tied_keys],
        "tied_with_text":   [operation_text(k) for k in tied_keys],
        "scores":           scores,
        # no orientation reaches the r that the check needs to say anything
        "weak_agreement":   bool(assessed and by_key
                                 and max(by_key.values()) < ORIENT_MIN_R),
        "check_status":     report["status"],
        "tissue_spots":     report.get("tissue_spots"),
        "off_tissue_spots": report.get("off_tissue_spots"),
        "spots_excluded":   report.get("spots_excluded", 0),
        "thresholds": {
            "min_spots": ORIENT_MIN_SPOTS, "tie": ORIENT_TIE,
            "apply_min_r": ORIENT_APPLY_MIN_R, "apply_gain": ORIENT_APPLY_GAIN,
            "apply_lead": ORIENT_APPLY_LEAD,
            "report_min_r": ORIENT_MIN_R, "report_gain": ORIENT_MISMATCH_GAIN,
        },
    }
    if not assessed:
        decision["reason"] = report.get("reason")
    decision["message"] = _message(decision)
    return decision


def unconfirmed_level(decision: dict | None) -> int:
    """0 = orientation settled, 1 = not confirmed, 2 = re-oriented but ambiguous."""
    return UNCONFIRMED.get((decision or {}).get("outcome"), 0)


def write_decision(tissue_dir: str | Path, decision: dict) -> Path:
    path = Path(tissue_dir) / DECISION_FILE
    path.write_text(json.dumps(decision, indent=2) + "\n")
    return path


def read_decision(tissue_dir: str | Path) -> dict | None:
    """The decision of the tissue detection in this directory, or None when it
    left none (runs made before the image was checked against the fragments:
    they used the image as supplied)."""
    path = Path(tissue_dir) / DECISION_FILE
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


# ── figure ────────────────────────────────────────────────────────────────────

def plot_orientation_maps(out_path: str | Path, layout, counts: dict[str, int],
                          tissue_supplied: list[list[int]],
                          tissue_used: list[list[int]], decision: dict,
                          exclude: frozenset | set = frozenset()) -> bool:
    """Fragment map next to the tissue grid of the image as supplied and as used.

    Returns False when matplotlib/numpy are missing or there are no counts.
    """
    if not counts:
        return False
    try:
        import matplotlib                                   # noqa: PLC0415
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt                     # noqa: PLC0415
        import numpy as np                                  # noqa: PLC0415
        from matplotlib.colors import ListedColormap        # noqa: PLC0415
    except ImportError:
        return False

    n_r, n_c = layout.shape
    frag = np.zeros((n_r, n_c))
    dead = np.zeros((n_r, n_c), dtype=bool)
    for r in range(n_r):
        for c in range(n_c):
            bc = layout.barcode_at(r, c)
            frag[r, c] = counts.get(bc, 0)
            dead[r, c] = bc in exclude
    supplied = np.asarray(tissue_supplied, dtype=float)
    used = np.asarray(tissue_used, dtype=float)
    turned = bool(decision.get("reoriented"))

    ink, muted, rule = "#1f2328", "#57606a", "#d0d7de"
    panels = 3 if turned else 2
    with plt.rc_context({"font.size": 9, "axes.edgecolor": rule, "axes.labelcolor": muted,
                         "xtick.color": muted, "ytick.color": muted}):
        fig, axes = plt.subplots(1, panels, figsize=(4.9 * panels + 0.6, 5.4),
                                 constrained_layout=True)
        seq = plt.get_cmap("Blues").copy()
        seq.set_bad("#d9d9d9")
        binary = ListedColormap(["#f3f4f6", "#6e7781"])

        ax = axes[0]
        im = ax.imshow(np.ma.masked_array(np.log10(1 + frag), dead), cmap=seq, vmin=0,
                       interpolation="nearest")
        if 0 < used.sum() < used.size:
            ax.contour(used, levels=[0.5], colors=[ink], linewidths=1.0)
        ax.set_title("Unique fragments per spot (sequencing)\n"
                     "outline: tissue from the image as used", loc="left", color=ink,
                     fontsize=10, fontweight="bold")
        cb = fig.colorbar(im, ax=ax, shrink=0.8, pad=0.02)
        cb.set_label("log10(1 + unique fragments)", color=muted)
        cb.outline.set_edgecolor(rule)

        def tissue_panel(ax, grid, head, r_val):
            ax.imshow(grid, cmap=binary, vmin=0, vmax=1, interpolation="nearest")
            ax.set_title(f"{head}\nr = {_r(r_val)} against the fragment map", loc="left",
                         color=ink, fontsize=10, fontweight="bold")

        tissue_panel(axes[1], supplied, "Tissue from the image as supplied",
                     decision.get("r_as_supplied"))
        if turned:
            tissue_panel(axes[2], used, f"Tissue from the image as used:\n"
                                        f"{decision.get('operation_text')}",
                         decision.get("r_used"))
        for ax in axes:
            ax.set_xticks([0, n_c - 1])
            ax.set_yticks([0, n_r - 1])
            ax.tick_params(length=0)
            ax.set_xlabel("array column (0 = left)")
        axes[0].set_ylabel("array row (0 = top)")

        scores = decision.get("scores") or {}
        ranked = "   ".join(f"{op} {r_val:.2f}" for op, r_val in
                            sorted(scores.items(), key=lambda kv: -kv[1]))
        notes = [f"r by orientation of the image:   {ranked}"] if ranked else []
        if dead.any():
            notes.append(f"grey: {int(dead.sum()):,} spots in dead channels, left out")
        fig.suptitle("\n".join(notes), x=0.005, ha="left", color=muted, fontsize=8.5)
        fig.savefig(out_path, dpi=110, facecolor="white", bbox_inches="tight",
                    pad_inches=0.15)
        plt.close(fig)
    return True
