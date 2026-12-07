"""Dimensionality reduction and clustering of a spots × peaks matrix.

    counts ──TF-IDF──▶ LSI (truncated SVD) ──▶ kNN / SNN graph ──▶ Leiden
                                             └──▶ UMAP (for display only)

TF-IDF     log1p(TF × IDF × 1e4), TF = count / spot total, IDF = spots / peak total.
LSI        truncated SVD of the TF-IDF matrix; components that mainly follow
           sequencing depth (|Pearson r| with log depth above 0.75, usually the
           first one) are left out of everything downstream.  The remaining ones
           are centred and keep the spread their singular value gives them
           (analysis.scale_components: true brings each to unit variance instead).
Graph      k nearest neighbours in LSI space, weighted by the Jaccard overlap of
           neighbourhoods (shared-nearest-neighbour graph).
Clusters   Leiden on the SNN graph (modularity with a resolution parameter);
           k-means in LSI space when leidenalg is not installed or when
           clustering: kmeans is chosen.

Cluster labels are integers from 1, ordered by cluster size.
"""
from __future__ import annotations

import numpy as np
from scipy import sparse


def select_features(X, *, min_spots: int = 5, n_top: int | None = 50000,
                    max_fraction: float | None = None) -> np.ndarray:
    """Indices of the features to reduce on: seen in enough spots, most accessible first."""
    X = sparse.csr_matrix(X)
    n_spots = np.asarray((X > 0).sum(axis=0)).ravel()
    ok = n_spots >= max(1, min_spots)
    if max_fraction is not None:
        ok &= n_spots <= max_fraction * X.shape[0]
    idx = np.flatnonzero(ok)
    if n_top is not None and len(idx) > n_top:
        total = np.asarray(X.sum(axis=0)).ravel()[idx]
        idx = idx[np.argsort(-total, kind="stable")[:n_top]]
        idx.sort()
    return idx


def tfidf(X, *, scale: float = 1e4):
    """log1p(TF × IDF × scale) as CSR float32; empty rows and columns stay zero."""
    X = sparse.csr_matrix(X, dtype=np.float32)
    row = np.asarray(X.sum(axis=1)).ravel()
    col = np.asarray(X.sum(axis=0)).ravel()
    tf = sparse.diags(np.where(row > 0, 1.0 / np.where(row > 0, row, 1.0), 0.0).astype(np.float32))
    idf = np.where(col > 0, X.shape[0] / np.where(col > 0, col, 1.0), 0.0).astype(np.float32)
    out = (tf @ X @ sparse.diags(idf)).tocsr()
    out.data = np.log1p(out.data * scale)
    return out


def lsi(X, n_components: int = 30, *, seed: int = 0):
    """Truncated SVD: returns (U·S, V, S) with at most n_components components."""
    k = int(min(n_components, min(X.shape) - 1))
    if k < 1:
        raise ValueError(f"cannot reduce a {X.shape[0]} × {X.shape[1]} matrix")
    try:
        from sklearn.utils.extmath import randomized_svd

        U, S, Vt = randomized_svd(X, n_components=k, n_iter=5, random_state=seed)
    except ImportError:
        from scipy.sparse.linalg import svds

        U, S, Vt = svds(X.astype(np.float64), k=k, random_state=seed)
        order = np.argsort(-S)
        U, S, Vt = U[:, order], S[order], Vt[order]
    return U * S, Vt, S


def depth_components(embedding: np.ndarray, depth: np.ndarray, *,
                     threshold: float = 0.75) -> tuple[list[int], np.ndarray]:
    """Components following sequencing depth, and every component's correlation with it."""
    logd = np.log10(np.maximum(np.asarray(depth, dtype=float), 1.0))
    corr = np.zeros(embedding.shape[1])
    if np.std(logd) > 0:
        for j in range(embedding.shape[1]):
            if np.std(embedding[:, j]) > 0:
                corr[j] = np.corrcoef(embedding[:, j], logd)[0, 1]
    drop = [int(j) for j in np.flatnonzero(np.abs(corr) > threshold)]
    if len(drop) >= embedding.shape[1]:          # never drop everything
        drop = drop[:-1] if embedding.shape[1] > 1 else []
    return drop, corr


def scale_components(embedding: np.ndarray) -> np.ndarray:
    """Every component centred and brought to unit variance."""
    sd = embedding.std(axis=0)
    centred = embedding - embedding.mean(axis=0)
    return centred / np.where(sd > 0, sd, 1.0)


def centre_components(embedding: np.ndarray) -> np.ndarray:
    """Components centred and left at their own spread (U·S: weighted by singular value)."""
    return embedding - embedding.mean(axis=0)


def neighbours(embedding: np.ndarray, k: int = 15, *, metric: str = "euclidean"):
    """k nearest neighbours of every row (itself excluded): (indices, distances)."""
    from sklearn.neighbors import NearestNeighbors

    n = embedding.shape[0]
    k = int(min(k, n - 1))
    nn = NearestNeighbors(n_neighbors=k + 1, metric=metric).fit(embedding)
    dist, idx = nn.kneighbors(embedding)
    # the query itself is normally first; with duplicates it may not be
    out_i = np.empty((n, k), dtype=np.int64)
    out_d = np.empty((n, k), dtype=float)
    for i in range(n):
        keep = idx[i] != i
        if keep.sum() > k:
            keep[np.flatnonzero(keep)[k:]] = False
        elif keep.sum() < k:
            keep = np.ones(k + 1, dtype=bool)
            keep[-1] = False
        out_i[i] = idx[i][keep][:k]
        out_d[i] = dist[i][keep][:k]
    return out_i, out_d


def snn_graph(indices: np.ndarray, *, prune: float = 1.0 / 15.0):
    """Shared-nearest-neighbour graph: Jaccard overlap of kNN sets (each with itself)."""
    n, k = indices.shape
    rows = np.repeat(np.arange(n), k + 1)
    cols = np.concatenate([np.arange(n)[:, None], indices], axis=1).ravel()
    A = sparse.csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(n, n))
    shared = (A @ A.T).tocsr()
    shared.data = shared.data / (2.0 * (k + 1) - shared.data)
    shared.setdiag(0)
    shared.data[shared.data < prune] = 0
    shared.eliminate_zeros()
    return shared.maximum(shared.T).tocsr()


def have_leiden() -> bool:
    try:
        import igraph  # noqa: F401
        import leidenalg  # noqa: F401
        return True
    except ImportError:
        return False


def leiden(graph, *, resolution: float = 0.8, seed: int = 0) -> np.ndarray:
    """Leiden communities of a weighted, symmetric sparse graph (labels from 0)."""
    import igraph as ig
    import leidenalg

    upper = sparse.triu(graph, k=1).tocoo()
    g = ig.Graph(n=graph.shape[0], edges=list(zip(upper.row.tolist(), upper.col.tolist())),
                 directed=False)
    part = leidenalg.find_partition(
        g, leidenalg.RBConfigurationVertexPartition, weights=upper.data.astype(float).tolist(),
        resolution_parameter=float(resolution), seed=int(seed), n_iterations=-1)
    return np.asarray(part.membership, dtype=np.int64)


def kmeans(embedding: np.ndarray, k: int, *, seed: int = 0) -> np.ndarray:
    from sklearn.cluster import KMeans

    k = int(max(1, min(k, embedding.shape[0])))
    return KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(embedding).astype(np.int64)


def relabel(labels: np.ndarray) -> np.ndarray:
    """Labels 1..K, largest cluster first (ties broken by the first member)."""
    labels = np.asarray(labels)
    values, first, counts = np.unique(labels, return_index=True, return_counts=True)
    order = np.lexsort((first, -counts))
    lut = {values[o]: i + 1 for i, o in enumerate(order)}
    return np.array([lut[v] for v in labels], dtype=np.int64)


def cluster_graph(graph, embedding: np.ndarray, *, method: str = "leiden",
                  resolution: float = 0.8, n_clusters: int | None = None,
                  seed: int = 0) -> tuple[np.ndarray, str]:
    """Cluster with Leiden (graph) or k-means (embedding); returns (labels from 1, method)."""
    if method == "leiden" and have_leiden() and graph.nnz > 0:
        return relabel(leiden(graph, resolution=resolution, seed=seed)), "leiden"
    k = n_clusters or int(np.clip(round(np.sqrt(embedding.shape[0] / 50.0) + 3), 2, 20))
    used = "kmeans" if method == "kmeans" else "kmeans (leidenalg is not installed)"
    return relabel(kmeans(embedding, k, seed=seed)), used


def umap_embedding(embedding: np.ndarray, *, n_neighbors: int = 15, seed: int = 0,
                   metric: str = "euclidean") -> tuple[np.ndarray, str]:
    """2-D layout for display: UMAP, or the first two components without umap-learn."""
    n = embedding.shape[0]
    if n >= 4:
        try:
            import warnings

            import umap

            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                reducer = umap.UMAP(n_neighbors=int(min(n_neighbors, n - 1)), min_dist=0.3,
                                    metric=metric, random_state=seed)
                return np.asarray(reducer.fit_transform(embedding), dtype=np.float32), "umap"
        except ImportError:
            pass
    coords = np.zeros((n, 2), dtype=np.float32)
    m = min(2, embedding.shape[1])
    coords[:, :m] = embedding[:, :m]
    return coords, "lsi (umap-learn is not installed)"


def reduce(X, depth: np.ndarray, *, n_components: int = 30, min_spots: int = 5,
           n_top: int | None = 50000, scale: bool = False, seed: int = 0) -> dict:
    """Feature selection, TF-IDF and LSI in one call.

    Returns {"features", "embedding" (depth components removed, centred),
             "embedding_all", "singular_values", "depth_correlation",
             "dropped_components", "loadings"}.

    scale  False (default): components keep the spread their singular value gives
           them, so the few components that carry structure outweigh the many that
           are noise.  True: every component is brought to unit variance (the
           convention of Signac and ArchR), which gives noise components the same
           say as informative ones; on arrays with a handful of domains that merges
           domains (benchmarks/embedding_scaling.py: mean adjusted Rand index 0.32
           against 1.00 on three simulated 24 x 24 arrays with four domains).
    """
    feats = select_features(X, min_spots=min_spots, n_top=n_top)
    if len(feats) < 2:
        raise ValueError("fewer than two features pass the filters: nothing to reduce "
                         f"(analysis.min_spots_per_peak = {min_spots})")
    T = tfidf(sparse.csr_matrix(X)[:, feats])
    emb, Vt, S = lsi(T, n_components, seed=seed)
    drop, corr = depth_components(emb, depth)
    keep = [j for j in range(emb.shape[1]) if j not in drop]
    embedding = scale_components(emb[:, keep]) if scale else centre_components(emb[:, keep])
    return {"features": feats, "embedding": embedding, "scaled": bool(scale),
            "embedding_all": emb, "singular_values": S, "depth_correlation": corr,
            "dropped_components": drop, "kept_components": keep, "loadings": Vt}


def adjusted_rand_index(a, b) -> float:
    """Agreement of two labelings (1 = identical, ~0 = chance)."""
    a = np.unique(np.asarray(a), return_inverse=True)[1]
    b = np.unique(np.asarray(b), return_inverse=True)[1]
    n = len(a)
    if n < 2:
        return 1.0
    table = sparse.coo_matrix((np.ones(n), (a, b))).toarray()

    def comb2(x):
        return x * (x - 1) / 2.0

    index = comb2(table).sum()
    rows, cols = comb2(table.sum(axis=1)).sum(), comb2(table.sum(axis=0)).sum()
    expected = rows * cols / comb2(n)
    maximum = 0.5 * (rows + cols)
    if maximum == expected:
        return 1.0
    return float((index - expected) / (maximum - expected))
