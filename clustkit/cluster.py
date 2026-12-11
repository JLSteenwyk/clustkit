"""Phase 5: Clustering — Leiden community detection, connected components, or greedy."""

import igraph as ig
import leidenalg
import numpy as np
from scipy import sparse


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


def cluster_connected_refined(
    graph: sparse.csr_matrix,
    min_component_size: int = 100,
    resolution: float = 1.0,
    seed: int = 42,
) -> np.ndarray:
    """Connected components, with Leiden applied inside large components only.

    Small components are kept intact (transitive linkage recovers sparse
    families), while components with more than ``min_component_size`` members
    are partitioned with Leiden so that chains joining distinct groups are
    broken.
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
        sub_labels = _leiden_clustering(sub, resolution=resolution, seed=seed)
        labels[members] = next_label + sub_labels
        next_label += int(sub_labels.max()) + 1
    _, labels = np.unique(labels, return_inverse=True)
    return labels.astype(np.int32)


def resolve_cluster_method(method: str, threshold: float) -> str:
    """Resolve automatic graph partitioning for an identity threshold."""
    if method != "auto":
        return method
    if 0.5 <= threshold < 0.9:
        return "connected"
    return "leiden"


def cluster_sequences(
    graph: sparse.csr_matrix,
    method: str = "connected",
    lengths: np.ndarray | None = None,
    resolution: float = 1.0,
) -> np.ndarray:
    """Dispatch to the requested clustering method.

    Args:
        graph: (N, N) sparse CSR similarity graph.
        method: "connected", "greedy", "leiden", or "refined" (connected
            components with Leiden inside components of more than 100 members).
        lengths: Sequence lengths (required for greedy method).
        resolution: Leiden resolution parameter (ignored by other methods).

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
        return cluster_connected_refined(graph, resolution=resolution)
    else:
        raise ValueError(f"Unknown clustering method: {method}")
