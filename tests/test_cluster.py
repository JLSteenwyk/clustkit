"""Tests for Phase 5: Clustering and Phase 4: Graph construction."""

import numpy as np
import pytest
from scipy import sparse

from clustkit.cluster import cluster_connected_components, cluster_greedy, cluster_sequences, _leiden_clustering, resolve_cluster_method
from clustkit.graph import build_similarity_graph


class TestBuildSimilarityGraph:
    def test_basic_graph(self):
        pairs = np.array([[0, 1], [1, 2]], dtype=np.int32)
        sims = np.array([0.95, 0.90], dtype=np.float32)
        graph = build_similarity_graph(3, pairs, sims)

        assert graph.shape == (3, 3)
        assert graph.nnz == 4  # symmetric: each edge stored twice
        assert abs(graph[0, 1] - 0.95) < 1e-6
        assert abs(graph[1, 0] - 0.95) < 1e-6

    def test_empty_graph(self):
        pairs = np.empty((0, 2), dtype=np.int32)
        sims = np.empty(0, dtype=np.float32)
        graph = build_similarity_graph(5, pairs, sims)
        assert graph.shape == (5, 5)
        assert graph.nnz == 0

    def test_single_edge(self):
        pairs = np.array([[0, 4]], dtype=np.int32)
        sims = np.array([0.85], dtype=np.float32)
        graph = build_similarity_graph(5, pairs, sims)
        assert abs(graph[0, 4] - 0.85) < 1e-6
        assert abs(graph[4, 0] - 0.85) < 1e-6
        assert graph[0, 1] == 0.0


class TestClusterConnectedComponents:
    def test_two_components(self):
        # Component 1: {0, 1, 2}, Component 2: {3, 4}
        pairs = np.array([[0, 1], [1, 2], [3, 4]], dtype=np.int32)
        sims = np.array([0.9, 0.9, 0.9], dtype=np.float32)
        graph = build_similarity_graph(5, pairs, sims)

        labels = cluster_connected_components(graph)
        assert len(labels) == 5
        # 0, 1, 2 should share a label
        assert labels[0] == labels[1] == labels[2]
        # 3, 4 should share a different label
        assert labels[3] == labels[4]
        assert labels[0] != labels[3]

    def test_all_singletons(self):
        graph = sparse.csr_matrix((5, 5), dtype=np.float32)
        labels = cluster_connected_components(graph)
        assert len(np.unique(labels)) == 5

    def test_single_cluster(self):
        pairs = np.array([[0, 1], [1, 2], [2, 3]], dtype=np.int32)
        sims = np.array([0.9, 0.9, 0.9], dtype=np.float32)
        graph = build_similarity_graph(4, pairs, sims)
        labels = cluster_connected_components(graph)
        assert len(np.unique(labels)) == 1


class TestClusterGreedy:
    def test_basic_greedy(self):
        pairs = np.array([[0, 1], [0, 2], [3, 4]], dtype=np.int32)
        sims = np.array([0.9, 0.9, 0.9], dtype=np.float32)
        graph = build_similarity_graph(5, pairs, sims)
        lengths = np.array([100, 50, 50, 80, 40], dtype=np.int32)

        labels = cluster_greedy(graph, lengths)
        assert len(labels) == 5
        # Node 0 has highest degree (2), should be a rep
        assert labels[0] == labels[1] == labels[2]
        assert labels[3] == labels[4]


class TestClusterDispatch:
    def test_unknown_method_raises(self):
        graph = sparse.csr_matrix((3, 3), dtype=np.float32)
        with pytest.raises(ValueError, match="Unknown clustering method"):
            cluster_sequences(graph, method="invalid")

    def test_leiden_dispatch(self):
        leidenalg = pytest.importorskip("leidenalg")
        graph = sparse.csr_matrix((3, 3), dtype=np.float32)
        labels = cluster_sequences(graph, method="leiden")
        assert len(labels) == 3
    def test_auto_method_is_threshold_aware(self):
        assert resolve_cluster_method("auto", 0.3) == "leiden"
        assert resolve_cluster_method("auto", 0.5) == "refined"
        assert resolve_cluster_method("auto", 0.7) == "refined"
        assert resolve_cluster_method("connected", 0.5) == "connected"
        assert resolve_cluster_method("auto", 0.9) == "leiden"
        assert resolve_cluster_method("leiden", 0.5) == "leiden"

    def test_leiden_resolution_is_forwarded(self, monkeypatch):
        graph = sparse.csr_matrix((3, 3), dtype=np.float32)
        expected = np.array([0, 1, 2], dtype=np.int32)
        observed = {}

        def fake_leiden(graph, resolution=1.0):
            observed["resolution"] = resolution
            return expected

        monkeypatch.setattr("clustkit.cluster._leiden_clustering", fake_leiden)
        labels = cluster_sequences(graph, method="leiden", resolution=0.5)
        assert observed["resolution"] == 0.5
        np.testing.assert_array_equal(labels, expected)


class TestLeidenClustering:
    def test_basic_leiden(self):
        leidenalg = pytest.importorskip("leidenalg")
        # Two clear components: {0,1,2} and {3,4}
        pairs = np.array([[0, 1], [1, 2], [3, 4]], dtype=np.int32)
        sims = np.array([0.9, 0.9, 0.9], dtype=np.float32)
        graph = build_similarity_graph(5, pairs, sims)

        labels = _leiden_clustering(graph)
        assert len(labels) == 5
        # Nodes in same component should share a label
        assert labels[0] == labels[1] == labels[2]
        assert labels[3] == labels[4]
        assert labels[0] != labels[3]

    def test_all_singletons(self):
        leidenalg = pytest.importorskip("leidenalg")
        graph = sparse.csr_matrix((5, 5), dtype=np.float32)
        labels = _leiden_clustering(graph)
        assert len(labels) == 5
        # Each node should be its own cluster
        assert len(np.unique(labels)) == 5

    def test_single_cluster(self):
        leidenalg = pytest.importorskip("leidenalg")
        # Use a complete graph (clique) — a chain can be legitimately split
        # by modularity-based algorithms like Leiden
        pairs = np.array(
            [[0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]], dtype=np.int32
        )
        sims = np.array([0.9, 0.9, 0.9, 0.9, 0.9, 0.9], dtype=np.float32)
        graph = build_similarity_graph(4, pairs, sims)
        labels = _leiden_clustering(graph)
        assert len(labels) == 4
        # Fully connected clique should be one cluster
        assert len(np.unique(labels)) == 1


class TestLeidenDeterminism:
    def test_repeated_runs_identical(self):
        pytest.importorskip("leidenalg")
        rng = np.random.default_rng(0)
        n = 120
        rows, cols, sims = [], [], []
        for block in range(4):
            members = np.arange(block * 30, (block + 1) * 30)
            for _ in range(200):
                a, b = rng.choice(members, size=2, replace=False)
                rows.append(a); cols.append(b); sims.append(rng.uniform(0.3, 0.9))
        for _ in range(60):  # noisy inter-block edges
            a, b = rng.choice(n, size=2, replace=False)
            rows.append(a); cols.append(b); sims.append(rng.uniform(0.3, 0.5))
        pairs = np.array(list(zip(rows, cols)), dtype=np.int32)
        graph = build_similarity_graph(n, pairs, np.array(sims, dtype=np.float32))
        first = _leiden_clustering(graph)
        for _ in range(3):
            np.testing.assert_array_equal(_leiden_clustering(graph), first)


class TestConnectedRefined:
    def test_small_components_untouched_large_ones_split(self):
        pytest.importorskip("leidenalg")
        from clustkit.cluster import cluster_connected_refined

        rng = np.random.default_rng(1)
        rows, cols = [], []
        # two dense groups of 60 joined by a single bridge edge -> one component of 120
        for block in range(2):
            members = np.arange(block * 60, (block + 1) * 60)
            for _ in range(600):
                a, b = rng.choice(members, size=2, replace=False)
                rows.append(a); cols.append(b)
        rows.append(0); cols.append(60)
        # a small chain component of 5 that Leiden alone might split
        for a in range(120, 124):
            rows.append(a); cols.append(a + 1)
        pairs = np.array(list(zip(rows, cols)), dtype=np.int32)
        sims = np.full(len(pairs), 0.6, dtype=np.float32)
        graph = build_similarity_graph(125, pairs, sims)
        labels = cluster_connected_refined(graph, min_component_size=100)
        # the chain stays one cluster
        assert len(set(labels[120:125].tolist())) == 1
        # the bridged component is split into its two dense groups
        assert labels[0] != labels[60]
        assert len(set(labels[:60].tolist())) == 1 and len(set(labels[60:120].tolist())) == 1
        # dispatch works
        np.testing.assert_array_equal(cluster_sequences(graph, method="refined"), labels)


class TestCohesionGate:
    @staticmethod
    def _bridged_groups(internal_identity, bridge_identity, n=60, seed=1):
        rng = np.random.default_rng(seed)
        edges = {}
        for block in range(2):
            members = np.arange(block * n, (block + 1) * n)
            for _ in range(10 * n):
                a, b = sorted(rng.choice(members, size=2, replace=False).tolist())
                edges[(a, b)] = internal_identity  # unique pairs only
        edges[(0, n)] = bridge_identity
        pairs = np.array(list(edges), dtype=np.int32)
        sims = np.array([edges[tuple(p)] for p in pairs.tolist()], dtype=np.float32)
        return build_similarity_graph(2 * n, pairs, sims)

    def test_tight_groups_joined_near_threshold_are_split(self):
        pytest.importorskip("leidenalg")
        from clustkit.cluster import cluster_connected_refined
        graph = self._bridged_groups(0.85, 0.52)
        labels = cluster_connected_refined(
            graph, min_component_size=100, threshold=0.5, min_cohesion=0.3, min_gap=0.08
        )
        assert labels[0] != labels[60]
        assert len(set(labels[:60].tolist())) == 1 and len(set(labels[60:].tolist())) == 1

    def test_component_near_threshold_stays_whole(self):
        pytest.importorskip("leidenalg")
        from clustkit.cluster import cluster_connected_refined
        # same topology, but every edge is close to the threshold: nothing is tighter than asked for
        graph = self._bridged_groups(0.56, 0.52)
        gated = cluster_connected_refined(
            graph, min_component_size=100, threshold=0.5, min_cohesion=0.3, min_gap=0.08
        )
        assert len(set(gated.tolist())) == 1
        ungated = cluster_connected_refined(
            graph, min_component_size=100, threshold=0.5, min_cohesion=0.0, min_gap=0.0
        )
        assert ungated[0] != ungated[60]

    def test_partition_cohesion_values(self):
        from clustkit.cluster import partition_cohesion
        graph = self._bridged_groups(0.85, 0.52)
        labels = np.array([0] * 60 + [1] * 60)
        intra, inter = partition_cohesion(graph, labels)
        assert intra == pytest.approx(0.85, abs=1e-6)
        assert inter == pytest.approx(0.52, abs=1e-6)

    def test_cluster_sequences_forwards_gate(self):
        pytest.importorskip("leidenalg")
        graph = self._bridged_groups(0.56, 0.52)
        whole = cluster_sequences(graph, method="refined", threshold=0.5)
        assert len(set(whole.tolist())) == 1
        split = cluster_sequences(
            graph, method="refined", threshold=0.5, refine_min_cohesion=0.0, refine_min_gap=0.0
        )
        assert split[0] != split[60]


class TestPeelingAndRecursion:
    @staticmethod
    def _graph(blocks, inner, cross):
        """blocks: list of sizes; inner: identity inside each block; cross: list of (block_a, block_b, identity, n_edges)."""
        rng = np.random.default_rng(3)
        offsets = np.cumsum([0] + list(blocks)); edges = {}
        for b, size in enumerate(blocks):
            members = np.arange(offsets[b], offsets[b + 1])
            for _ in range(12 * size):
                a, c = sorted(rng.choice(members, size=2, replace=False).tolist())
                edges[(a, c)] = inner[b]
        for a_block, b_block, ident, n in cross:
            for i in range(n):
                edges[(int(offsets[a_block]) + i, int(offsets[b_block]) + i)] = ident
        pairs = np.array(list(edges), dtype=np.int32)
        sims = np.array([edges[tuple(p)] for p in pairs.tolist()], dtype=np.float32)
        return build_similarity_graph(int(offsets[-1]), pairs, sims)

    def test_tight_part_is_peeled_from_a_loose_component(self):
        pytest.importorskip("leidenalg")
        from clustkit.cluster import cluster_connected_refined
        # two loose groups near the threshold plus one tight group of 30, all in one component of 150
        graph = self._graph([60, 60, 30], [0.56, 0.56, 0.85], [(0, 1, 0.52, 1), (1, 2, 0.52, 1)])
        gated_only = cluster_connected_refined(
            graph, min_component_size=100, threshold=0.5, min_cohesion=0.3, min_gap=0.08, peel_min_cohesion=0.0
        )
        assert len(set(gated_only.tolist())) == 1  # the component as a whole fails the gate
        peeled = cluster_connected_refined(
            graph, min_component_size=100, threshold=0.5, min_cohesion=0.3, min_gap=0.08,
            peel_min_cohesion=0.4, peel_min_size=20, remainder_mode="connected",
        )
        tight = set(peeled[120:150].tolist()); loose = set(peeled[:120].tolist())
        assert len(tight) == 1 and tight.isdisjoint(loose)
        assert len(loose) == 1  # with remainder_mode="connected" the loose remainder stays one component

    def test_small_or_loose_parts_are_not_peeled(self):
        pytest.importorskip("leidenalg")
        from clustkit.cluster import cluster_connected_refined
        graph = self._graph([60, 60, 15], [0.56, 0.56, 0.85], [(0, 1, 0.52, 1), (1, 2, 0.52, 1)])
        labels = cluster_connected_refined(
            graph, min_component_size=100, threshold=0.5, min_cohesion=0.3, min_gap=0.08,
            peel_min_cohesion=0.4, peel_min_size=20,
        )
        assert len(set(labels.tolist())) == 1  # tight part too small to peel

    def test_recursion_re_examines_large_parts(self, monkeypatch):
        import clustkit.cluster as cluster_mod
        # deterministic stand-in for Leiden: split every subgraph into index halves
        monkeypatch.setattr(cluster_mod, "_leiden_clustering",
                            lambda g, resolution=1.0, seed=42: (np.arange(g.shape[0]) >= g.shape[0] // 2).astype(np.int32))
        graph = self._graph([60, 60, 60, 60], [0.9, 0.9, 0.9, 0.9],
                            [(0, 1, 0.6, 3), (2, 3, 0.6, 3), (1, 2, 0.52, 1)])
        depth1 = cluster_mod.cluster_connected_refined(
            graph, min_component_size=100, threshold=0.5, min_cohesion=0.3, min_gap=0.08, max_depth=1)
        depth2 = cluster_mod.cluster_connected_refined(
            graph, min_component_size=100, threshold=0.5, min_cohesion=0.3, min_gap=0.08, max_depth=2)
        assert len(set(depth1.tolist())) == 2
        assert len(set(depth2.tolist())) == 4
        for start in (0, 60, 120, 180):
            assert len(set(depth2[start:start + 60].tolist())) == 1

    def test_part_cohesions(self):
        from clustkit.cluster import part_cohesions
        graph = self._graph([30, 30], [0.9, 0.6], [(0, 1, 0.52, 1)])
        labels = np.array([0] * 30 + [1] * 30)
        coh = part_cohesions(graph, labels, 0.5)
        assert coh[0] == pytest.approx(0.8, abs=1e-6) and coh[1] == pytest.approx(0.2, abs=1e-6)

    def test_all_parts_peeled_leaves_no_remainder(self):
        pytest.importorskip("leidenalg")
        from clustkit.cluster import cluster_connected_refined
        # two tight groups joined by many fairly tight edges: the gap test fails, every part is tight
        graph = self._graph([60, 60], [0.9, 0.9], [(0, 1, 0.85, 40)])
        labels = cluster_connected_refined(
            graph, min_component_size=100, threshold=0.5, min_cohesion=0.3, min_gap=0.08,
            peel_min_cohesion=0.4, peel_min_size=20,
        )
        assert len(labels) == 120 and labels.min() == 0
        assert len(set(labels.tolist())) in (1, 2)

    def test_remainder_modes_partition_the_loose_rest(self):
        pytest.importorskip("leidenalg")
        from clustkit.cluster import cluster_connected_refined
        # tight group of 30 peeled from two loose groups that are joined by one bridge
        graph = self._graph([60, 60, 30], [0.56, 0.56, 0.85], [(0, 1, 0.52, 1), (1, 2, 0.52, 1)])
        kw = dict(min_component_size=100, threshold=0.5, min_cohesion=0.3, min_gap=0.08, peel_min_cohesion=0.4, peel_min_size=20)
        connected = cluster_connected_refined(graph, remainder_mode="connected", **kw)
        leiden = cluster_connected_refined(graph, remainder_mode="leiden", **kw)
        star = cluster_connected_refined(graph, remainder_mode="star", **kw)
        for labels in (connected, leiden, star):
            assert len(set(labels[120:150].tolist())) == 1 and set(labels[120:150].tolist()).isdisjoint(set(labels[:120].tolist()))
        assert len(set(connected[:120].tolist())) == 1
        assert len(set(leiden[:120].tolist())) >= 2  # the bridge is the only link between the two loose groups
        assert len(set(star[:120].tolist())) >= 2
        with pytest.raises(ValueError):
            cluster_connected_refined(graph, remainder_mode="nonsense", **kw)

    def test_redundant_component_is_split_despite_failing_gate(self):
        pytest.importorskip("leidenalg")
        from clustkit.cluster import cluster_connected_refined, near_duplicate_fraction
        # two loose groups (fail the gate) ...
        loose = self._graph([60, 60], [0.56, 0.56], [(0, 1, 0.52, 1)])
        assert near_duplicate_fraction(loose, 0.9) == 0.0
        kw = dict(min_component_size=100, threshold=0.5, min_cohesion=0.3, min_gap=0.08)
        assert len(set(cluster_connected_refined(loose, redundant_fraction=0.25, **kw).tolist())) == 1
        # ... versus the same groups where most members also carry a near-identical partner edge
        redundant = self._graph([60, 60], [0.56, 0.56], [(0, 1, 0.52, 1)]).tolil()
        for i in range(0, 120, 2):
            redundant[i, i + 1] = 0.95; redundant[i + 1, i] = 0.95
        redundant = redundant.tocsr()
        assert near_duplicate_fraction(redundant, 0.9) == 1.0
        assert len(set(cluster_connected_refined(redundant, redundant_fraction=0.25, **kw).tolist())) >= 2
        assert len(set(cluster_connected_refined(redundant, redundant_fraction=0.0, **kw).tolist())) == 1
