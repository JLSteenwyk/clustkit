"""Phase 5: Clustering — Leiden community detection, connected components, or greedy."""

import numpy as np
from scipy import sparse

from clustkit.clustering_mode import (
    REFINE_MAX_DEPTH,
    REFINE_MIN_COHESION,
    REFINE_MIN_COMPONENT_SIZE,
    REFINE_MIN_GAP,
    REFINE_PEEL_MIN_COHESION,
    REFINE_PEEL_MIN_SIZE,
    REFINE_REDUNDANT_FRACTION,
    REFINE_REDUNDANT_IDENTITY,
    REFINE_REMAINDER_MODE,
    REFINE_REMAINDER_MODES,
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

    import igraph as ig
    import leidenalg

    n = graph.shape[0]

    # Ensure the graph is symmetric and extract upper triangle to avoid duplicate edges
    sym = sparse.triu(graph, format="coo")

    # Keep endpoints and weights in flat arrays. A list of Python tuples
    # adds several objects per edge on dense similarity graphs.
    endpoints = np.column_stack((sym.row,sym.col)).astype(np.int64,copy=False)
    g = ig.Graph(n=n, edges=endpoints, directed=False)
    del endpoints

    partition = leidenalg.find_partition(
        g,
        leidenalg.RBConfigurationVertexPartition,
        weights=sym.data.astype(np.float64,copy=False),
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


def part_cohesions(
    graph: sparse.csr_matrix, labels: np.ndarray, threshold: float
) -> np.ndarray:
    """Relative cohesion of each part: (mean within-part identity - threshold) / (1 - threshold).

    Parts without internal edges get -1.
    """
    upper = sparse.triu(graph, k=1, format="coo")
    k = int(labels.max()) + 1
    sums = np.zeros(k); counts = np.zeros(k)
    if upper.nnz:
        same = labels[upper.row] == labels[upper.col]
        np.add.at(sums, labels[upper.row[same]], upper.data[same])
        np.add.at(counts, labels[upper.row[same]], 1)
    scale = max(1.0 - threshold, 1e-6)
    with np.errstate(invalid="ignore", divide="ignore"):
        means = sums / counts
    cohesion = (means - threshold) / scale
    cohesion[counts == 0] = -1.0
    return cohesion


def near_duplicate_fraction(graph: sparse.csr_matrix, identity: float) -> float:
    """Fraction of nodes with at least one neighbour at or above ``identity``."""
    if graph.nnz == 0:
        return 0.0
    high = graph.copy()
    high.data = (high.data >= identity).astype(np.float32)
    high.eliminate_zeros()
    return float((np.asarray(high.getnnz(axis=1)).ravel() > 0).mean())


def _star_cover(graph: sparse.csr_matrix) -> np.ndarray:
    """Greedy set cover of a graph by stars around the node covering most uncovered neighbours."""
    n = graph.shape[0]
    binary = graph.tolil()
    adjacency = [set(row) for row in binary.rows]
    uncovered = np.ones(n, dtype=bool)
    labels = np.full(n, -1, dtype=np.int64)
    next_label = 0
    while uncovered.any():
        gains = np.array(
            [sum(1 for x in adjacency[i] if uncovered[x]) + 1 if uncovered[i] else -1 for i in range(n)]
        )
        centre = int(gains.argmax())
        members = [centre] + [x for x in adjacency[centre] if uncovered[x]]
        labels[members] = next_label
        uncovered[members] = False
        next_label += 1
    return labels


def _partition_remainder(
    graph: sparse.csr_matrix, threshold: float | None, mode: str, resolution: float, seed: int
) -> np.ndarray:
    if mode == "connected" or graph.shape[0] < 2 or graph.nnz == 0:
        return cluster_connected_components(graph).astype(np.int64)
    if mode == "leiden":
        weighted = graph
        if threshold is not None:
            shifted = _threshold_shifted(graph, threshold)
            if shifted.nnz > 0:
                weighted = shifted
        return _leiden_clustering(weighted, resolution=resolution, seed=seed).astype(np.int64)
    if mode == "star":
        return _star_cover(graph)
    raise ValueError(f"Unknown remainder mode: {mode}")


def cluster_connected_refined(
    graph: sparse.csr_matrix,
    min_component_size: int = REFINE_MIN_COMPONENT_SIZE,
    resolution: float = 1.0,
    seed: int = 42,
    threshold: float | None = None,
    min_cohesion: float = 0.0,
    min_gap: float = 0.0,
    peel_min_cohesion: float = 0.0,
    peel_min_size: int = REFINE_PEEL_MIN_SIZE,
    max_depth: int = 1,
    remainder_mode: str = REFINE_REMAINDER_MODE,
    redundant_fraction: float = 0.0,
    redundant_identity: float = REFINE_REDUNDANT_IDENTITY,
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
    near-threshold edges) are split.

    When a component fails that test and ``peel_min_cohesion`` is positive,
    each part with at least ``peel_min_size`` members whose own relative
    cohesion reaches ``peel_min_cohesion`` is still reported as a cluster, and
    the loose remainder is re-split into connected components. Parts produced
    by either step are examined again while they exceed
    ``min_component_size``, up to ``max_depth`` levels. ``remainder_mode``
    selects how the loose remainder of a peeled component is partitioned:
    connected components, threshold-shifted Leiden, or greedy set-cover
    stars. When ``redundant_fraction`` is positive, a component that fails
    the gate but in which at least that fraction of members has a neighbour
    at identity ``redundant_identity`` or above (redundant data such as many
    strains of one species) is split along its Leiden parts anyway. With
    ``min_cohesion``, ``min_gap`` and ``peel_min_cohesion`` at zero every
    large component is split unconditionally, as in earlier releases.
    """
    labels = cluster_connected_components(graph).astype(np.int64)
    sizes = np.bincount(labels)
    large = np.where(sizes > min_component_size)[0]
    if len(large) == 0:
        return labels.astype(np.int32)
    next_label = int(labels.max()) + 1
    gate_on = threshold is not None and (min_cohesion > 0 or min_gap > 0)
    peel_on = threshold is not None and peel_min_cohesion > 0
    stack = [(np.where(labels == component)[0], 0) for component in large]
    while stack:
        members, depth = stack.pop()
        sub = graph[members][:, members].tocsr()
        weighted = sub
        if threshold is not None:
            shifted = _threshold_shifted(sub, threshold)
            if shifted.nnz > 0:
                weighted = shifted
        sub_labels = _leiden_clustering(weighted, resolution=resolution, seed=seed)
        if sub_labels.max() == 0:
            continue
        passed = True
        if gate_on:
            intra, inter = partition_cohesion(sub, sub_labels)
            cohesion = (intra - threshold) / max(1.0 - threshold, 1e-6)
            passed = cohesion >= min_cohesion and intra - inter >= min_gap
            if (
                not passed
                and redundant_fraction > 0
                and near_duplicate_fraction(sub, redundant_identity) >= redundant_fraction
            ):
                passed = True
        if passed:
            for part in range(int(sub_labels.max()) + 1):
                part_members = members[sub_labels == part]
                labels[part_members] = next_label
                next_label += 1
                if depth + 1 < max_depth and len(part_members) > min_component_size:
                    stack.append((part_members, depth + 1))
        elif peel_on:
            cohesions = part_cohesions(sub, sub_labels, threshold)
            part_sizes = np.bincount(sub_labels)
            peeled = np.zeros(len(members), dtype=bool)
            for part in np.where(
                (part_sizes >= peel_min_size) & (cohesions >= peel_min_cohesion)
            )[0]:
                mask = sub_labels == part
                labels[members[mask]] = next_label
                next_label += 1
                peeled |= mask
                if depth + 1 < max_depth and int(mask.sum()) > min_component_size:
                    stack.append((members[mask], depth + 1))
            rest = members[~peeled]
            if peeled.any() and len(rest) > 0:
                rest_labels = _partition_remainder(
                    graph[rest][:, rest].tocsr(), threshold, remainder_mode, resolution, seed
                )
                labels[rest] = next_label + rest_labels
                next_label += int(rest_labels.max()) + 1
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
    refine_peel_cohesion: float = REFINE_PEEL_MIN_COHESION,
    refine_peel_size: int = REFINE_PEEL_MIN_SIZE,
    refine_max_depth: int = REFINE_MAX_DEPTH,
    refine_remainder_mode: str = REFINE_REMAINDER_MODE,
    refine_redundant_fraction: float = REFINE_REDUNDANT_FRACTION,
    refine_redundant_identity: float = REFINE_REDUNDANT_IDENTITY,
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
        refine_peel_cohesion: Relative cohesion at which an individual part of
            a component that failed the gate is still reported as its own
            cluster (0 disables peeling).
        refine_peel_size: Minimum members for such a peeled part.
        refine_max_depth: Levels of re-examination for parts larger than
            ``refine_min_size``.
        refine_remainder_mode: "connected", "leiden" or "star" for the loose
            remainder of a peeled component.
        refine_redundant_fraction: Fraction of members with a near-identical
            neighbour above which a component that failed the gate is split
            anyway (0 disables).
        refine_redundant_identity: Identity defining a near-identical neighbour.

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
            peel_min_cohesion=refine_peel_cohesion,
            peel_min_size=refine_peel_size,
            max_depth=refine_max_depth,
            remainder_mode=refine_remainder_mode,
            redundant_fraction=refine_redundant_fraction,
            redundant_identity=refine_redundant_identity,
        )
    else:
        raise ValueError(f"Unknown clustering method: {method}")
