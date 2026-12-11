"""Phase 5: Clustering — Leiden community detection, connected components, or greedy."""

import igraph as ig
import leidenalg
import numpy as np
from scipy import sparse

from clustkit.clustering_mode import (
    REFINE_MIN_COHESION,
    REFINE_MIN_COMPONENT_SIZE,
    REFINE_MIN_GAP,
)


def _leiden_clustering(
    graph: sparse.csr_matrix, resolution: float = 1.0, seed: int = 42
) -> np.ndarray:
    """Cluster sequences using the Leiden algorithm.

    Args:
        graph: (N, N) sparse CSR similarity graph.
        resolution: Resolution parameter for Leiden (higher = more clusters).
        seed: Random seed for the Leiden optimiser so repeated runs on the
            same graph produce the same partition.

    Returns:
        (N,) int32 array of cluster labels.
    """

    n = graph.shape[0]

    # Ensure the graph is symmetric and extract upper triangle to avoid duplicate edges
    sym = sparse.triu(graph, format="coo")

    # Build igraph Graph from edge list and weights
    edges = list(zip(sym.row.tolist(), sym.col.tolist()))
    weights = sym.data.tolist()

    g = ig.Graph(n=n, edges=edges, directed=False)
    g.es["weight"] = weights

    partition = leidenalg.find_partition(
        g,
        leidenalg.RBConfigurationVertexPartition,
        weights="weight",
        resolution_parameter=resolution,
        seed=seed,
    )

    labels = np.array(partition.membership, dtype=np.int32)
    return labels


def cluster_connected_components(graph: sparse.csr_matrix) -> np.ndarray:
    """Cluster sequences using connected components of the similarity graph.

    Args:
        graph: (N, N) sparse CSR similarity graph.

    Returns:
        (N,) int32 array of cluster labels (0-indexed).
    """
    n_components, labels = sparse.csgraph.connected_components(
        graph, directed=False, return_labels=True
    )
    return labels.astype(np.int32)


def cluster_greedy(
    graph: sparse.csr_matrix,
    lengths: np.ndarray,
) -> np.ndarray:
    """Greedy graph clustering: high-degree nodes become representatives first.

    Processes nodes by descending degree. Each unassigned node with neighbors
    becomes a representative and claims its unassigned neighbors.

    Args:
        graph: (N, N) sparse CSR similarity graph.
        lengths: (N,) sequence lengths (used for tiebreaking).

    Returns:
        (N,) int32 array of cluster labels.
    """
    n = graph.shape[0]
    degrees = np.array(graph.getnnz(axis=1)).flatten()

    # Sort by degree descending, then by length descending for tiebreaking
    order = np.lexsort((-lengths, -degrees))

    labels = np.full(n, -1, dtype=np.int32)
    next_label = 0

    for node in order:
        if labels[node] != -1:
            continue

        # This node becomes a representative
        labels[node] = next_label

        # Assign unassigned neighbors to this cluster
        neighbors = graph[node].indices
        for nb in neighbors:
            if labels[nb] == -1:
                labels[nb] = next_label

        next_label += 1

    return labels


def _threshold_shifted(graph: sparse.csr_matrix, threshold: float) -> sparse.csr_matrix:
    """Re-weight edges by identity excess over the threshold, scaled to [0, 1].

    Edges exactly at the threshold get zero weight and are dropped, so Leiden
    sees how much tighter than the requested identity each pair is.
    """
    shifted = graph.copy()
    scale = max(1.0 - threshold, 1e-6)
    shifted.data = np.maximum((shifted.data - threshold) / scale, 0.0).astype(np.float32)
    shifted.eliminate_zeros()
    return shifted


def partition_cohesion(
    graph: sparse.csr_matrix, labels: np.ndarray
) -> tuple[float, float]:
    """Mean identity of within-part edges and of between-part edges."""
    upper = sparse.triu(graph, k=1, format="coo")
    if upper.nnz == 0:
        return 0.0, 0.0
    same = labels[upper.row] == labels[upper.col]
    intra = upper.data[same]
    inter = upper.data[~same]
    intra_mean = float(intra.mean()) if len(intra) else 0.0
    inter_mean = float(inter.mean()) if len(inter) else 0.0
    return intra_mean, inter_mean


def cluster_connected_refined(
    graph: sparse.csr_matrix,
    min_component_size: int = REFINE_MIN_COMPONENT_SIZE,
    resolution: float = 1.0,
    seed: int = 42,
    threshold: float | None = None,
    min_cohesion: float = 0.0,
    min_gap: float = 0.0,
) -> np.ndarray:
    """Connected components, with Leiden applied inside large components only.

    Small components are kept intact (transitive linkage recovers sparse
    families). Components with more than ``min_component_size`` members are
    partitioned with Leiden. When ``threshold`` is given, Leiden weights each
    edge by its identity excess over the threshold, and the partition is kept
    only when its parts are much tighter than the threshold:
    ``(intra - threshold) / (1 - threshold) >= min_cohesion`` and
    ``intra - inter >= min_gap``, where ``intra`` and ``inter`` are the mean
    identities of within-part and between-part edges. Components whose
    members are all near the threshold (curated seed families) therefore stay
    whole, while chains of tight groups (many close orthologs joined by
    near-threshold edges) are split. With ``min_cohesion`` and ``min_gap`` at
    zero every large component is split unconditionally.
    """
    labels = cluster_connected_components(graph).astype(np.int64)
    sizes = np.bincount(labels)
    large = np.where(sizes > min_component_size)[0]
    if len(large) == 0:
        return labels.astype(np.int32)
    next_label = int(labels.max()) + 1
    for component in large:
        members = np.where(labels == component)[0]
        sub = graph[members][:, members].tocsr()
        weighted = sub
        if threshold is not None:
            shifted = _threshold_shifted(sub, threshold)
            if shifted.nnz > 0:
                weighted = shifted
        sub_labels = _leiden_clustering(weighted, resolution=resolution, seed=seed)
        if sub_labels.max() == 0:
            continue
        if threshold is not None and (min_cohesion > 0 or min_gap > 0):
            intra, inter = partition_cohesion(sub, sub_labels)
            cohesion = (intra - threshold) / max(1.0 - threshold, 1e-6)
            if cohesion < min_cohesion or intra - inter < min_gap:
                continue
        labels[members] = next_label + sub_labels
        next_label += int(sub_labels.max()) + 1
    _, labels = np.unique(labels, return_inverse=True)
    return labels.astype(np.int32)


def resolve_cluster_method(method: str, threshold: float) -> str:
    """Resolve automatic graph partitioning for an identity threshold."""
    if method != "auto":
        return method
    if 0.5 <= threshold < 0.9:
        return "refined"
    return "leiden"


def cluster_sequences(
    graph: sparse.csr_matrix,
    method: str = "connected",
    lengths: np.ndarray | None = None,
    resolution: float = 1.0,
    threshold: float | None = None,
    refine_min_size: int = REFINE_MIN_COMPONENT_SIZE,
    refine_min_cohesion: float = REFINE_MIN_COHESION,
    refine_min_gap: float = REFINE_MIN_GAP,
) -> np.ndarray:
    """Dispatch to the requested clustering method.

    Args:
        graph: (N, N) sparse CSR similarity graph.
        method: "connected", "greedy", "leiden", or "refined" (connected
            components, then Leiden inside components of more than
            ``refine_min_size`` members whose parts are much tighter than the
            identity threshold; see :func:`cluster_connected_refined`).
        lengths: Sequence lengths (required for greedy method).
        resolution: Leiden resolution parameter (ignored by other methods).
        threshold: Identity threshold of the run; enables threshold-aware
            weighting and cohesion gating for the "refined" method.
        refine_min_size: Component size above which "refined" applies Leiden.
        refine_min_cohesion: Minimum ``(intra - threshold) / (1 - threshold)``
            for a refined partition to be kept (0 disables the gate).
        refine_min_gap: Minimum ``intra - inter`` identity for a refined
            partition to be kept (0 disables the gate).

    Returns:
        (N,) int32 array of cluster labels.
    """
    if method == "connected":
        return cluster_connected_components(graph)
    elif method == "greedy":
        if lengths is None:
            raise ValueError("Greedy clustering requires sequence lengths.")
        return cluster_greedy(graph, lengths)
    elif method == "leiden":
        return _leiden_clustering(graph, resolution=resolution)
    elif method == "refined":
        return cluster_connected_refined(
            graph,
            min_component_size=refine_min_size,
            resolution=resolution,
            threshold=threshold,
            min_cohesion=refine_min_cohesion,
            min_gap=refine_min_gap,
        )
    else:
        raise ValueError(f"Unknown clustering method: {method}")
