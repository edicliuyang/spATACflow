"""Candidate barcode leakage from exactly shared fragments.

Two spots hold different cells, and Tn5 cuts each genome on its own, so the
same fragment - identical chromosome, start and end - should almost never turn
up under two barcodes.  When it does, either the coordinates are a recurrent
site (a hotspot every library hits) or the molecule got to two barcodes: free
DNA or barcodes carried along a channel, leakage between neighbouring
channels, chimeric PCR products.  Channel-borne leakage has a signature: the
pairs of spots that share fragments are on the same row, the same column or
next to each other more often than depth alone explains.

What is computed

  shared fragments   coordinates found under 2 or more barcodes.  Coordinates
                     found under more than `max_spots_per_site` barcodes are
                     recurrent sites: counted, reported and left out.
  pair classes       every pair of spots sharing a fragment is one of
                     adjacent_same_row, adjacent_same_col, adjacent_diagonal,
                     same_row, same_col (not adjacent) or distant.
  background         two spots with n_i and n_j fragments share by coincidence
                     in proportion to n_i x n_j.  The sharing rate of a class is
                     kappa = shared pairs / sum of n_i n_j over the pairs of the
                     class; kappa of the distant pairs is the background (depth
                     and remaining recurrent coordinates are in it).  The
                     enrichment of a class is kappa_class / kappa_distant.
  distance decay     kappa by distance along a row and along a column.
  per spot           for each shared fragment the barcode with the most read
                     pairs (ties: the deeper spot) is taken as its origin and
                     the others as recipients.  A spot's contamination score is
                     the share of its fragments received from spots on its row,
                     its column or next to it, minus what the background rate
                     predicts.
  tissue             the same rates for tissue-to-tissue, tissue-to-off-tissue
                     and off-to-off pairs, when tissue calls exist.

Reading the result: an enrichment near 1 means sharing is what depth predicts.
Adjacent spots hold similar cells and so share accessible sites, which raises
coincidental sharing a little; same-row and same-column pairs far apart have no
such excuse, so their enrichment is the cleaner evidence.  All of it is a
candidate contamination signal, not proof: it says where to look.
"""
from __future__ import annotations

import math
from itertools import combinations

import numpy as np
import pandas as pd

from spatacflow.utils.io import Fragments
from spatacflow.utils.spots import grid_shape

CLASSES = ["adjacent_same_row", "adjacent_same_col", "adjacent_diagonal",
           "same_row", "same_col", "distant"]
RELATED = CLASSES[:5]


def shared_groups(frags: Fragments, max_spots: int = 20):
    """Fragments whose coordinates occur under several barcodes.

    Returns (order, group_start, group_size, recurrent) where `order` sorts the
    fragments by coordinate, and the groups are runs of equal coordinates of size
    >= 2; `recurrent` describes the groups larger than max_spots.
    """
    order = np.lexsort((frags.end, frags.start, frags.chrom))
    ch, st, en = frags.chrom[order], frags.start[order], frags.end[order]
    new = np.ones(len(order), dtype=bool)
    if len(order) > 1:
        new[1:] = (ch[1:] != ch[:-1]) | (st[1:] != st[:-1]) | (en[1:] != en[:-1])
    starts = np.flatnonzero(new)
    sizes = np.diff(np.concatenate([starts, [len(order)]]))
    multi = sizes >= 2
    too_many = sizes > max_spots
    recurrent = {
        "sites": int(too_many.sum()),
        "fragments": int(sizes[too_many].sum()),
        "largest": int(sizes.max()) if len(sizes) else 0,
        "top": [],
    }
    if too_many.any():
        top = np.argsort(sizes)[::-1][:20]
        for g in top:
            if sizes[g] > max_spots:
                i = order[starts[g]]
                recurrent["top"].append({
                    "chrom": frags.chroms[int(frags.chrom[i])], "start": int(frags.start[i]),
                    "end": int(frags.end[i]), "spots": int(sizes[g])})
    keep = multi & ~too_many
    return order, starts[keep], sizes[keep], recurrent


def _class_of(dr: np.ndarray, dc: np.ndarray) -> np.ndarray:
    """Class index (into CLASSES) of spot pairs from their row / column offsets."""
    adr, adc = np.abs(dr), np.abs(dc)
    out = np.full(len(dr), 5, dtype=np.int8)                 # distant
    out[(adr == 0) & (adc > 1)] = 3                          # same_row
    out[(adc == 0) & (adr > 1)] = 4                          # same_col
    out[(adr == 1) & (adc == 1)] = 2
    out[(adr == 1) & (adc == 0)] = 1                         # vertical neighbour: same column
    out[(adr == 0) & (adc == 1)] = 0                         # horizontal neighbour: same row
    return out


def _class_products(n_grid: np.ndarray) -> dict:
    """Sum of n_i * n_j over all pairs of each class, in closed form."""
    n = n_grid.astype(np.float64)
    total = n.sum()
    sq = (n ** 2).sum()
    all_pairs = (total ** 2 - sq) / 2.0
    row_all = float(((n.sum(axis=1) ** 2).sum() - sq) / 2.0)
    col_all = float(((n.sum(axis=0) ** 2).sum() - sq) / 2.0)
    horiz = float((n[:, :-1] * n[:, 1:]).sum())
    vert = float((n[:-1, :] * n[1:, :]).sum())
    diag = float((n[:-1, :-1] * n[1:, 1:]).sum() + (n[:-1, 1:] * n[1:, :-1]).sum())
    return {
        "adjacent_same_row": horiz, "adjacent_same_col": vert, "adjacent_diagonal": diag,
        "same_row": row_all - horiz, "same_col": col_all - vert,
        "distant": all_pairs - row_all - col_all - diag,
    }


def _pair_counts(n_rows: int, n_cols: int) -> dict:
    """Number of spot pairs of each class on a full array."""
    N = n_rows * n_cols
    all_pairs = N * (N - 1) // 2
    row_all = n_rows * n_cols * (n_cols - 1) // 2
    col_all = n_cols * n_rows * (n_rows - 1) // 2
    horiz = n_rows * (n_cols - 1)
    vert = n_cols * (n_rows - 1)
    diag = 2 * (n_rows - 1) * (n_cols - 1)
    return {"adjacent_same_row": horiz, "adjacent_same_col": vert, "adjacent_diagonal": diag,
            "same_row": row_all - horiz, "same_col": col_all - vert,
            "distant": all_pairs - row_all - col_all - diag}


def analyse(frags: Fragments, spots: pd.DataFrame, *, max_spots_per_site: int = 20) -> dict:
    """Fragment sharing between the spots of an array.

    frags must be coded on spots["barcode"] (Fragments.reorder_barcodes).
    """
    n_spots = len(spots)
    if frags.n_barcodes != n_spots:
        raise ValueError("fragments must be coded on the spot table (reorder_barcodes)")
    n_rows, n_cols = grid_shape(spots)
    row = spots["array_row"].to_numpy()
    col = spots["array_col"].to_numpy()
    depth = np.bincount(frags.barcode, minlength=n_spots).astype(np.int64)
    n_grid = np.zeros((n_rows, n_cols))
    n_grid[row, col] = depth

    order, g_start, g_size, recurrent = shared_groups(frags, max_spots_per_site)
    bc_sorted = frags.barcode[order].astype(np.int64)
    cnt_sorted = frags.count[order].astype(np.int64)

    pair_shared = np.zeros(len(CLASSES), dtype=np.int64)
    received_related = np.zeros(n_spots, dtype=np.int64)
    received_distant = np.zeros(n_spots, dtype=np.int64)
    shared_related = np.zeros(n_spots, dtype=np.int64)       # fragments shared with a related spot
    shared_any = np.zeros(n_spots, dtype=np.int64)
    given_related = np.zeros(n_spots, dtype=np.int64)
    max_lag = max(n_rows, n_cols)
    row_lag = np.zeros(max_lag, dtype=np.int64)              # same-row pairs by |dc|
    col_lag = np.zeros(max_lag, dtype=np.int64)
    have_tissue = spots["in_tissue"].notna().any()
    tissue = (spots["in_tissue"].fillna(0).to_numpy() > 0) if have_tissue else None
    tissue_pairs = np.zeros((len(CLASSES), 3), dtype=np.int64)     # both, mixed, neither

    for m in np.unique(g_size):
        starts = g_start[g_size == m]
        idx = starts[:, None] + np.arange(m)[None, :]
        b = bc_sorted[idx]                                    # (groups, m) barcode codes
        k = cnt_sorted[idx]
        # origin: most read pairs, ties broken by spot depth
        score = k.astype(np.float64) + depth[b] / (depth.max() + 1.0) * 0.5
        origin_pos = np.argmax(score, axis=1)
        origin = b[np.arange(len(b)), origin_pos]
        related_member = np.zeros(b.shape, dtype=bool)
        for a_pos, b_pos in combinations(range(m), 2):
            i, j = b[:, a_pos], b[:, b_pos]
            cls = _class_of(row[i] - row[j], col[i] - col[j])
            pair_shared += np.bincount(cls, minlength=len(CLASSES))
            rel = cls != 5
            related_member[:, a_pos] |= rel
            related_member[:, b_pos] |= rel
            same_row = (cls == 0) | (cls == 3)
            same_col = (cls == 1) | (cls == 4)
            if same_row.any():
                row_lag += np.bincount(np.abs(col[i] - col[j])[same_row], minlength=max_lag)
            if same_col.any():
                col_lag += np.bincount(np.abs(row[i] - row[j])[same_col], minlength=max_lag)
            if have_tissue:
                t = tissue[i].astype(int) + tissue[j].astype(int)
                state = np.where(t == 2, 0, np.where(t == 1, 1, 2))
                np.add.at(tissue_pairs, (cls, state), 1)
        for pos in range(m):
            member = b[:, pos]
            shared_any += np.bincount(member, minlength=n_spots)
            shared_related += np.bincount(member[related_member[:, pos]], minlength=n_spots)
            not_origin = origin_pos != pos
            if not not_origin.any():
                continue
            rec, org = member[not_origin], origin[not_origin]
            cls = _class_of(row[rec] - row[org], col[rec] - col[org])
            rel = cls != 5
            received_related += np.bincount(rec[rel], minlength=n_spots)
            received_distant += np.bincount(rec[~rel], minlength=n_spots)
            given_related += np.bincount(org[rel], minlength=n_spots)

    # ── class rates and enrichment ───────────────────────────────────────────
    products = _class_products(n_grid)
    n_pairs = _pair_counts(n_rows, n_cols)
    kappa = {c: (pair_shared[i] / products[c] if products[c] > 0 else float("nan"))
             for i, c in enumerate(CLASSES)}
    k0, s0 = kappa["distant"], int(pair_shared[5])
    rows = []
    for i, c in enumerate(CLASSES):
        s = int(pair_shared[i])
        ratio = kappa[c] / k0 if k0 and k0 > 0 and np.isfinite(kappa[c]) else float("nan")
        lo = hi = float("nan")
        if s > 0 and s0 > 0 and np.isfinite(ratio):
            se = math.sqrt(1.0 / s + 1.0 / s0)
            lo, hi = ratio * math.exp(-1.96 * se), ratio * math.exp(1.96 * se)
        expected = k0 * products[c] if k0 and np.isfinite(k0) else float("nan")
        rows.append({"class": c, "spot_pairs": n_pairs[c], "shared_fragment_pairs": s,
                     "expected_from_background": expected,
                     "excess_shared_pairs": s - expected if np.isfinite(expected) else float("nan"),
                     "rate": kappa[c], "enrichment": ratio, "ci_low": lo, "ci_high": hi})
    classes = pd.DataFrame(rows)

    # ── distance decay along rows and columns ────────────────────────────────
    decay = []
    for axis, lag_counts, grid in (("row", row_lag, n_grid), ("col", col_lag, n_grid.T)):
        for d in range(1, grid.shape[1]):
            prod = float((grid[:, :-d] * grid[:, d:]).sum())
            s = int(lag_counts[d])
            rate = s / prod if prod > 0 else float("nan")
            decay.append({"axis": axis, "distance": d, "shared_fragment_pairs": s,
                          "rate": rate,
                          "enrichment": rate / k0 if k0 and k0 > 0 else float("nan")})
    decay = pd.DataFrame(decay)

    # ── per spot ─────────────────────────────────────────────────────────────
    # depth of the spots related to each spot: its row, its column and the four
    # diagonal neighbours (the horizontal / vertical neighbours are in the row / column)
    row_sum = n_grid.sum(axis=1)[row]
    col_sum = n_grid.sum(axis=0)[col]
    padded = np.pad(n_grid, 1)
    diag_sum = (padded[:-2, :-2] + padded[:-2, 2:] + padded[2:, :-2] + padded[2:, 2:])[row, col]
    related_depth = row_sum + col_sum - 2 * depth + diag_sum
    distant_depth = depth.sum() - depth - related_depth
    denom = float((depth * distant_depth).sum())
    kappa_recv = received_distant.sum() / denom if denom > 0 else 0.0
    expected_recv = kappa_recv * depth * related_depth
    with np.errstate(invalid="ignore", divide="ignore"):
        score = np.where(depth > 0, np.maximum(received_related - expected_recv, 0) / depth, np.nan)
        shared_frac = np.where(depth > 0, shared_related / np.maximum(depth, 1), np.nan)
    per_spot = pd.DataFrame({
        "barcode": spots["barcode"].to_numpy(),
        "array_row": row, "array_col": col,
        "fragments": depth,
        "shared_fragments": shared_any,
        "shared_with_related": shared_related,
        "shared_with_related_fraction": shared_frac,
        "received_from_related": received_related,
        "received_from_distant": received_distant,
        "given_to_related": given_related,
        "expected_received": expected_recv,
        "contamination_score": score,
    })

    summary = {
        "max_spots_per_site": max_spots_per_site,
        "fragments": int(len(frags)),
        "shared_sites": int(len(g_size)),
        "fragments_at_shared_sites": int(g_size.sum()),
        "fraction_of_fragments_shared": float(g_size.sum() / len(frags)) if len(frags) else None,
        "recurrent_sites": recurrent,
        "background_rate": k0,
        "enrichment": {r["class"]: r["enrichment"] for r in rows},
        "excess_shared_pairs_related": float(sum(
            r["excess_shared_pairs"] for r in rows
            if r["class"] != "distant" and np.isfinite(r["excess_shared_pairs"]))),
        "received_background_rate": kappa_recv,
    }
    related_pairs = int(pair_shared[:5].sum())
    summary["shared_pairs_related"] = related_pairs
    summary["shared_pairs_distant"] = s0
    # Fragments that are a second copy of a fragment of a related spot, beyond what
    # the background rate predicts: an estimate of the leaked share of the library.
    # It is a lower bound - a leaked molecule is seen only when both copies were
    # sequenced.
    excess_received = float(np.maximum(received_related.sum() - expected_recv.sum(), 0.0))
    summary["received_from_related"] = int(received_related.sum())
    summary["expected_received_from_related"] = float(expected_recv.sum())
    summary["excess_fraction_of_fragments"] = (
        excess_received / len(frags) if len(frags) else None)
    if have_tissue:
        names = ["tissue_tissue", "tissue_off", "off_off"]
        summary["shared_pairs_by_tissue"] = {
            c: {names[s]: int(tissue_pairs[i, s]) for s in range(3)}
            for i, c in enumerate(CLASSES)}
        off = ~tissue
        if off.any() and depth[off].sum() > 0:
            summary["off_tissue_received_fraction"] = float(
                received_related[off].sum() / depth[off].sum())
        if tissue.any() and depth[tissue].sum() > 0:
            summary["tissue_received_fraction"] = float(
                received_related[tissue].sum() / depth[tissue].sum())
    return {"classes": classes, "decay": decay, "spots": per_spot, "summary": summary}
