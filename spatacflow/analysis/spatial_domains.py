"""Spatial domains: clustering that knows which spots are neighbours on the array.

Three labelings are produced and all of them are kept:

    cluster          Leiden on the chromatin (SNN) graph alone.  No spatial
                     information: any spatial coherence it shows is in the data.
    domain           Leiden on a mixture of the chromatin graph and the array
                     adjacency graph,
                         W = (1 − w) · W_chromatin / |W_chromatin| + w · W_array / |W_array|
                     (w = analysis.spatial_weight).  Neighbouring spots are
                     pulled together, more so the larger w is.
    domain_refined   `domain` after majority smoothing over each spot's array
                     neighbourhood (optional, analysis.spatial_refine).

The array graph pulls neighbouring spots together.  It can merge a small domain
into the one next to it even when chromatin separates the two (on a simulated
array, domains of 13 and 26 spots that formed their own clusters became one
domain at the default weight), and it makes domains follow any artifact that is
spatially structured.  `cluster` is the labeling to check a surprising domain,
or a missing one, against.

When the chromatin graph has little structure, the array graph decides and the
result is a set of compact patches that look like domains on the array but
differ in nothing.  The marker peaks per domain say whether that happened
(`domain_support` in the analysis summary; a run-level warning when domains have
none); `domain_chromatin_support` describes how far the labels follow chromatin
similarity.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse

from spatacflow.analysis import clustering
from spatacflow.utils import spots as sp


def spatial_graph(spots: pd.DataFrame, mask: np.ndarray | None = None, *, diagonal: bool = True):
    """Array adjacency among the spots selected by `mask`, in their order."""
    A = sp.adjacency(spots, diagonal=diagonal, mask=mask)
    A = sparse.csr_matrix(A)
    if mask is not None and A.shape[0] == len(spots):
        idx = np.flatnonzero(np.asarray(mask, dtype=bool))
        A = A[idx][:, idx]
    return A.tocsr()


def mix_graphs(feature_graph, array_graph, weight: float):
    """Convex mixture of two graphs after scaling each to unit total weight."""
    if weight <= 0 or array_graph.nnz == 0:
        return feature_graph
    f_total, a_total = feature_graph.sum(), array_graph.sum()
    if f_total <= 0:
        return array_graph
    mixed = (1.0 - weight) * feature_graph / f_total + weight * array_graph / a_total
    return (mixed * f_total).tocsr()


def refine(labels: np.ndarray, array_graph, *, min_share: float = 0.5,
           iterations: int = 2) -> np.ndarray:
    """Majority smoothing: a spot takes the label most of its array neighbours share
    when its own label is in the minority among them."""
    labels = np.asarray(labels).copy()
    values = np.unique(labels)
    A = sparse.csr_matrix(array_graph)
    degree = np.asarray(A.sum(axis=1)).ravel()
    for _ in range(iterations):
        onehot = sparse.csr_matrix((np.ones(len(labels)),
                                    (np.arange(len(labels)), np.searchsorted(values, labels))),
                                   shape=(len(labels), len(values)))
        votes = np.asarray((A @ onehot).todense())
        own = votes[np.arange(len(labels)), np.searchsorted(values, labels)]
        best = votes.argmax(axis=1)
        best_votes = votes.max(axis=1)
        change = (degree >= 3) & (own < min_share * degree) & (best_votes > min_share * degree)
        change &= values[best] != labels
        if not change.any():
            break
        labels[change] = values[best[change]]
    return labels


def coherence(labels: np.ndarray, array_graph) -> dict:
    """Share of neighbouring spot pairs with the same label, against chance."""
    A = sparse.triu(sparse.csr_matrix(array_graph), k=1).tocoo()
    labels = np.asarray(labels)
    if A.nnz == 0:
        return {"neighbour_pairs": 0, "same_label_fraction": None, "expected_by_chance": None}
    same = float(np.mean(labels[A.row] == labels[A.col]))
    _, counts = np.unique(labels, return_counts=True)
    p = counts / counts.sum()
    n = counts.sum()
    chance = float(np.sum(counts * (counts - 1)) / (n * (n - 1))) if n > 1 else float(np.sum(p ** 2))
    return {"neighbour_pairs": int(A.nnz), "same_label_fraction": same,
            "expected_by_chance": chance}


def chromatin_support(labels: np.ndarray, embedding: np.ndarray, *, n_neighbors: int = 15) -> dict:
    """Do spots with similar chromatin share a label more often than chance?

    Share of chromatin nearest-neighbour pairs (in LSI space, array positions not
    used) that carry the same label, against the share expected from the label
    sizes.  An enrichment near 1 means the labeling ignores the chromatin signal.

    The number is descriptive, not a test: the labels were found on a graph that
    contains these neighbour pairs, and community detection finds groups with an
    enrichment well above 1 in a neighbour graph of pure noise too.  Use it to
    compare labelings of the same spots (other spatial weights, `cluster` against
    `domain`); whether a domain differs in accessibility is what the marker peaks
    say.
    """
    idx, _ = clustering.neighbours(embedding, n_neighbors)
    n, k = idx.shape
    graph = sparse.csr_matrix((np.ones(n * k), (np.repeat(np.arange(n), k), idx.ravel())),
                              shape=(n, n))
    out = coherence(labels, graph.maximum(graph.T))
    same, chance = out["same_label_fraction"], out["expected_by_chance"]
    out["enrichment"] = float(same / chance) if same is not None and chance else None
    return out


def find_domains(embedding: np.ndarray, spots: pd.DataFrame, mask: np.ndarray | None = None, *,
                 n_neighbors: int = 15, resolution: float = 0.8, spatial_weight: float = 0.3,
                 method: str = "leiden", do_refine: bool = False, seed: int = 0) -> dict:
    """Cluster, find spatial domains and (optionally) refine them.

    embedding rows correspond to the spots selected by `mask`.
    Returns {"cluster", "domain", "domain_refined" (or None), "graph", "array_graph",
             "summary"}.
    """
    idx, _ = clustering.neighbours(embedding, n_neighbors)
    graph = clustering.snn_graph(idx)
    cluster, used = clustering.cluster_graph(graph, embedding, method=method,
                                             resolution=resolution, seed=seed)
    array_graph = spatial_graph(spots, mask)
    summary = {"method": used, "resolution": resolution, "n_neighbors": int(idx.shape[1]),
               "spatial_weight": spatial_weight, "n_clusters": int(len(np.unique(cluster))),
               "cluster_coherence": coherence(cluster, array_graph)}
    if used.startswith("leiden") and spatial_weight > 0 and array_graph.nnz > 0:
        mixed = mix_graphs(graph, array_graph, spatial_weight)
        domain = clustering.relabel(clustering.leiden(mixed, resolution=resolution, seed=seed))
        summary["domain_method"] = "leiden on chromatin + array graph"
    elif spatial_weight > 0 and array_graph.nnz > 0:
        # without Leiden: smooth the embedding over the array graph, then k-means
        deg = np.asarray(array_graph.sum(axis=1)).ravel()
        smooth = sparse.diags(1.0 / np.maximum(deg, 1.0)) @ array_graph @ embedding
        blended = (1.0 - spatial_weight) * embedding + spatial_weight * np.asarray(smooth)
        domain = clustering.relabel(clustering.kmeans(blended, len(np.unique(cluster)), seed=seed))
        summary["domain_method"] = "k-means on the array-smoothed embedding"
    else:
        domain = cluster.copy()
        summary["domain_method"] = "same as cluster (no spatial graph)"
    summary["n_domains"] = int(len(np.unique(domain)))
    summary["domain_coherence"] = coherence(domain, array_graph)
    summary["cluster_domain_ari"] = clustering.adjusted_rand_index(cluster, domain)
    summary["domain_chromatin_support"] = chromatin_support(domain, embedding,
                                                            n_neighbors=n_neighbors)
    refined = None
    if do_refine and array_graph.nnz > 0:
        refined = refine(domain, array_graph)
        summary["refined_changed_spots"] = int(np.sum(refined != domain))
        summary["refined_coherence"] = coherence(refined, array_graph)
    return {"cluster": cluster, "domain": domain, "domain_refined": refined, "graph": graph,
            "array_graph": array_graph, "summary": summary}
