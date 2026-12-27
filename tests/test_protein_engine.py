"""Default protein engine, native alignments and representative constraints."""

import csv
import json
from itertools import combinations

import numpy as np
import pytest
from Bio import Align
from scipy import sparse
from typer.testing import CliRunner

from clustkit.adaptive import accepted_pairs, applicable, median_representatives
from clustkit.agreement import agreement_partition
from clustkit.cli import app
from clustkit.io import PROTEIN_ALPHABET, read_sequences
from clustkit.links import (
    GLOBAL_OPEN_FIVE,
    GLOBAL_OPEN_TWO,
    LOCAL,
    MAX_SEQUENCE_LENGTH,
    N_FIELDS,
    ProteinLinks,
    canonical_order,
    exact_copies,
    library_path,
)
from clustkit.substitution import BLOSUM62


needs_native = pytest.mark.skipif(library_path() is None, reason="Optional CPU extension unavailable")


def fasta(tmp_path, sequences):
    path = tmp_path / "input.fasta"
    path.write_text("".join(f">p{i}\n{seq}\n" for i, seq in enumerate(sequences)))
    return path


def ordered(tmp_path, sequences):
    dataset = read_sequences(fasta(tmp_path, sequences), "protein")
    return dataset.subset(canonical_order(dataset))


def cluster(tmp_path, sequences, t):
    source = fasta(tmp_path, sequences)
    dest = tmp_path / "results"
    result = CliRunner().invoke(
        app, ["-i", str(source), "-o", str(dest), "--threads", "2", "-t", str(t)]
    )
    assert result.exit_code == 0, (result.output, result.exception)
    with (dest / "clusters.tsv").open() as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    info = json.loads((dest / "run_info.json").read_text())
    assert len(rows) == len(sequences) == info["num_sequences"]
    assert len({row["sequence_id"] for row in rows}) == len(sequences)
    assert len({row["cluster_id"] for row in rows}) == info["num_clusters"]
    return rows, info


@needs_native
def test_native_kernel_loaded():
    assert library_path().is_file()


@pytest.mark.parametrize("missing", [True, False])
def test_unavailable_native_engine_returns_control_to_pipeline(tmp_path, monkeypatch, missing):
    from clustkit import adaptive

    path = fasta(tmp_path, [PROTEIN_ALPHABET * 3, PROTEIN_ALPHABET * 4])
    config = dict(threshold=0.5, mode="protein", input=path, threads=1)
    monkeypatch.setattr(adaptive, "library_path", lambda: None if missing else path)

    def broken_library(*args):
        assert not missing
        raise OSError("Simulated missing OpenMP runtime")

    def reject_write(*args):
        pytest.fail("Fallback must leave output to the configurable pipeline")

    monkeypatch.setattr(adaptive, "ProteinLinks", broken_library)
    assert adaptive.run_balanced(config, 0, reject_write) is False
    assert "protein_engine" not in config


def test_matrix_in_clustkit_order():
    reference = Align.substitution_matrices.load("BLOSUM62")
    expected = [[reference[a, b] for b in PROTEIN_ALPHABET] for a in PROTEIN_ALPHABET]
    assert np.array_equal(BLOSUM62, expected)
    assert np.array_equal(BLOSUM62, BLOSUM62.T)


@pytest.mark.parametrize(
    "change",
    [
        dict(cluster_method="greedy"),
        dict(representative="centroid"),
        dict(alignment="kmer"),
        dict(device="gpu"),
        dict(use_c_ext=False),
        dict(min_coverage=0.9),
        dict(block="off"),
        dict(coverage_mode="longer"),
        dict(identity_mode="columns"),
        dict(refine_min_size=5),
        dict(kmer_index_k=8),
        dict(augment_min_candidates=0),
        dict(candidate_spaced_seed="101"),
        dict(graph_prune_min_degree=3),
        dict(refine_global_margin=0.1),
        dict(leiden_resolution=0.5),
        dict(cascade="on"),
        dict(mode="nucleotide"),
        dict(threshold=0.2),
        dict(band_width=5),
    ],
)
def test_explicit_options_do_not_use_default_index(change):
    config = dict(threshold=0.5, mode="protein")
    assert applicable(config)
    assert not applicable({**config, **change})


@pytest.mark.parametrize("t", [0.3, 0.5, 0.7, 0.9])
@needs_native
def test_preserve_each_copy_and_weighted_median(tmp_path, t):
    seq = PROTEIN_ALPHABET * 5
    # The unique sequences have upper median 103 but most copies have length 100.
    sequences = [seq + "ACY", seq.lower()] + [seq] * 400
    rows, info = cluster(tmp_path, sequences, t)
    assert int(info["parameters"]["indexed_sequences"]) == 2
    assert info["parameters"]["partition"] == ("agreement" if t >= 0.7 else "leiden")
    assert info["parameters"]["cluster_method_resolved"] == ("refined" if t >= 0.7 else "leiden")
    assert (info["parameters"]["secondary_alignment"] == "off") == (t >= 0.7)
    assert info["num_clusters"] == 1
    assert [r["sequence_id"] for r in rows if r["is_representative"] == "True"] == ["p1"]


@pytest.mark.parametrize("t", [0.3, 0.7, 0.9])
@needs_native
def test_all_identical_and_isolated(tmp_path, t):
    seq = PROTEIN_ALPHABET * 8
    rows, info = cluster(tmp_path, [seq] * 1200, t)
    assert int(info["parameters"]["indexed_sequences"]) == 1
    assert info["num_clusters"] == 1
    assert sum(r["is_representative"] == "True" for r in rows) == 1


@needs_native
def test_insignificant_and_ambiguous_self_matches(tmp_path):
    seqs = ["AA"] * 3 + ["X" * 80] * 2 + ["W" * 4] * 3
    dataset = read_sequences(fasta(tmp_path, seqs), "protein")
    keep, restore = exact_copies(dataset, canonical_order(dataset))
    assert len(keep) == 6 and np.bincount(restore).tolist() == [1, 1, 1, 3, 1, 1]
    rows, info = cluster(tmp_path, seqs, 0.9)
    assert info["num_clusters"] == 6
    assert len(set(r["cluster_id"] for r in rows[:5])) == 5


def test_median_ties_use_longer_then_first():
    labels = np.array([1, 0, 0, 1, 0], dtype=np.int32)
    lengths = np.array([52, 60, 72, 31, 60], dtype=np.int32)
    assert median_representatives(labels, lengths).tolist() == [1, 0]


@needs_native
def test_lcs_bound_across_word_boundaries(tmp_path):
    rng = np.random.default_rng(1438)
    lengths = [62, 63, 64, 65, 66, 124, 127, 128, 129, 130]
    seqs = []
    for length in lengths:
        base = rng.choice(list(PROTEIN_ALPHABET), length)
        for p in (0, 0.08, 0.28, 0.48):
            row = base.copy()
            mask = rng.random(length) < p
            row[mask] = rng.choice(list(PROTEIN_ALPHABET), mask.sum())
            seqs.append("".join(row))
    data = ordered(tmp_path, seqs)
    index = ProteinLinks(data, 2)
    # Unit matches and free gaps compute the length of a longest common subsequence.
    aligner = Align.PairwiseAligner(
        mode="global", match_score=1, mismatch_score=0, open_gap_score=0, extend_gap_score=0
    )
    possible = {
        (i, j): aligner.score(a.sequence, b.sequence) / a.length
        for (i, a), (j, b) in combinations(enumerate(data.records), 2)
        if a.length >= 0.45 * b.length
    }
    for t in (0.45, 0.5, 0.7, 0.9, 1):
        assert list(map(tuple, index.candidates(t))) == [
            p for p, lcs in possible.items() if lcs >= t
        ]


@pytest.mark.parametrize("t", [0.7, 0.9])
@needs_native
def test_boundary_identity_and_shorter_span(tmp_path, t):
    # A/S substitution score is positive, so the full length remains optimal.
    k = int(100 * t)
    seqs = ["A" * 100, "A" * k + "S" * (100 - k), "A" * (k - 1) + "S" * (101 - k), "A" * 145]
    idx = ProteinLinks(ordered(tmp_path, seqs), 2)
    accepted, _, _ = accepted_pairs(idx, np.array([[0, 1], [0, 2], [0, 3]]), t)
    assert accepted.tolist() == [[0, 1]]


@needs_native
def test_unknown_letters_never_match_or_inflate_lcs(tmp_path):
    ds = ordered(tmp_path, ["X" * 65, "X" * 65, "Y" * 65, "Y" * 65])
    idx = ProteinLinks(ds, 1)
    assert idx.candidates(1).tolist() == [[2, 3]]
    assert idx.align([[0, 1]])[0, 1] == 0
    assert idx.align([[2, 3]])[0, 1] == 65


@pytest.mark.parametrize("mode", [LOCAL, GLOBAL_OPEN_FIVE, GLOBAL_OPEN_TWO])
@needs_native
def test_vector_traceback_equals_individual_alignments(tmp_path, mode):
    rng = np.random.default_rng(912)
    seqs = ["".join(rng.choice(list(PROTEIN_ALPHABET + "XX"), 80 + i % 16)) for i in range(42)]
    ds = ordered(tmp_path, seqs)
    idx = ProteinLinks(ds, 2)
    pairs = np.column_stack(np.triu_indices(ds.num_sequences, 1)).astype(np.int32)
    batched = idx.align(pairs, mode)
    assert batched.shape == (len(pairs), N_FIELDS)
    assert np.array_equal(batched, np.concatenate([idx.align([p], mode) for p in pairs]))


@needs_native
def test_invalid_native_arguments_are_rejected(tmp_path):
    ds = ordered(tmp_path, ["ACDE", "ACDEF"])
    with pytest.raises(ValueError):
        ProteinLinks(ds, 0)
    idx = ProteinLinks(ds, 2)
    for pairs in ([[1, 0]], [[0, 0]], [[-1, 1]], [[0, 2]], [[0.0, 1.0]], [[0, 2**32 + 1]], [0, 1]):
        with pytest.raises(ValueError):
            idx.align(pairs)
    for qs in ([-1], [1, 0], [0, 0], [2], [1.1]):
        with pytest.raises(ValueError):
            idx.supplement(0.5, qs)
    with pytest.raises(ValueError):
        idx.align([[0, 1]], -1)
    with pytest.raises(ValueError):
        idx.candidates(float("nan"))
    assert idx.supplement(0.7, []).shape == (0, 2)
    assert idx.align(np.empty((0, 2), int)).shape == (0, N_FIELDS)
    ds.offsets[-1] = len(ds.flat_sequences)
    with pytest.raises(ValueError):
        ProteinLinks(ds, 1)
    ds.lengths[-1] = MAX_SEQUENCE_LENGTH + 1
    with pytest.raises(ValueError):
        ProteinLinks(ds, 1)


@pytest.mark.parametrize("n", [1, 2, 3, 8, 10, 11, 32, 96, 97, 145, 192, 193])
def test_partition_always_has_a_covering_center(n):
    rng = np.random.default_rng(811 + n)
    a = rng.random((n, n)) < 0.22
    a = np.triu(a, 1)
    a[np.arange(n - 1), np.arange(1, n)] = True
    graph = sparse.csr_matrix(a | a.T)
    lengths = rng.integers(30, 250, n)
    labels, reps = agreement_partition(graph, lengths)
    assert np.array_equal(np.unique(labels), np.arange(len(reps)))
    assert np.array_equal(labels[reps], np.arange(len(reps)))
    for part, rep in enumerate(reps):
        members = np.flatnonzero(labels == part)
        assert graph[rep, members].nnz == len(members) - 1


def test_chain_with_a_nonterminal_representative():
    graph = sparse.csr_matrix([[0, 1, 0], [1, 0, 1], [0, 1, 0]])
    labels, reps = agreement_partition(graph, np.array([70, 90, 71]))
    assert labels.tolist() == [0, 0, 0] and reps.tolist() == [1]


@needs_native
def test_score_screen_skips_only_insignificant_hits(tmp_path):
    from clustkit.adaptive import screen

    rng = np.random.default_rng(17)
    family = rng.choice(list(PROTEIN_ALPHABET), 124)
    seqs = []
    for i in range(76):
        n = 80 + i % 43
        row = family[:n].copy()
        mask = rng.random(n) < (i % 7) / 6
        row[mask] = rng.choice(list(PROTEIN_ALPHABET + "XX"), mask.sum())
        seqs.append("".join(row))
    index = ProteinLinks(ordered(tmp_path, seqs), 2)
    pairs = np.column_stack(np.triu_indices(index.n, 1)).astype(np.int32)
    raw = index.align(pairs)[:, 0]
    scores = index.local_scores(pairs)
    assert np.array_equal(raw[scores < 251], scores[scores < 251])
    assert np.all(scores[raw >= 251] >= 251)
    for left, right in zip(
        accepted_pairs(index, pairs, 0.3), accepted_pairs(index, screen(index, pairs), 0.3)
    ):
        assert np.array_equal(left, right)


@needs_native
def test_frequent_seeds_recover_a_dense_group(tmp_path):
    rng = np.random.default_rng(366)
    ancestor = rng.choice(list(PROTEIN_ALPHABET), 106)
    sequences = []
    for i in range(512):
        variant = ancestor.copy()
        site = i % len(variant)
        alternatives = PROTEIN_ALPHABET.replace(variant[site], "")
        variant[site] = alternatives[i // len(variant)]
        sequences.append("".join(variant))
    assert len(set(sequences)) == len(sequences)
    ds = ordered(tmp_path, sequences)
    pairs = ProteinLinks(ds, 1).candidates(0.9, cap=384)
    np.testing.assert_array_equal(pairs, ProteinLinks(ds, 3).candidates(0.9, cap=384))
    degrees = np.bincount(pairs.ravel(), minlength=len(sequences))
    assert degrees.min() >= 200
    rows, info = cluster(tmp_path, sequences, 0.9)
    assert info["num_clusters"] == 1
    assert sum(r["is_representative"] == "True" for r in rows) == 1


def test_truncated_matches_require_a_common_unaligned_end():
    from clustkit.adaptive import PartialEvidence

    pairs = np.array([[0, i] for i in range(1, 7)], dtype=np.int32)
    lens = np.full((6, 2), 100, np.int32)
    raw = np.zeros((6, N_FIELDS), dtype=np.int32)
    raw[:, 1], raw[:, 4] = 30, 60
    raw[:, 5:9] = [
        [30, 30, 0, 0],
        [0, 0, 35, 25],
        [0, 20, 20, 0],
        [30, 30, 0, 0],
        [30, 30, 0, 0],
        [30, 30, 0, 0],
    ]
    bits = np.full(6, 100.0)
    bits[3] = 30.0
    span = np.full(6, 0.7)
    span[4] = 0.1
    accepted = np.array([False] * 5 + [True])
    evidence = PartialEvidence()
    evidence.collect(pairs, raw, lens, bits, span, accepted, np.ones(6))
    assert np.concatenate(evidence.partial).tolist() == [[0, 1], [0, 2]]


@pytest.mark.parametrize("symmetric,exposure", [(True, 1.0), (False, 1.0), (True, 0.0)])
@pytest.mark.parametrize("tail", [0, 6, 20])
def test_conflicts_only_downweight_exposed_bilateral_edges(symmetric, exposure, tail):
    from clustkit.adaptive import PartialEvidence
    from clustkit.graph import build_similarity_graph

    edges = np.array([[0, 1], [0, 2], [1, 3], [0, 4], [1, 4]], np.int32)
    w = np.full(len(edges), 0.5, dtype=np.float32)
    graph = build_similarity_graph(5, edges, w)
    evidence = PartialEvidence()
    evidence.partial.append(np.array([[1, 2], [0, 3]] if symmetric else [[1, 2]], np.int32))
    raw = np.zeros((len(edges), N_FIELDS), np.int32)
    raw[0, 5] = tail
    evidence.collect(
        edges,
        raw,
        np.full((len(edges), 2), 200),
        np.full(len(edges), 120.0),
        np.ones(len(edges)),
        np.ones(len(edges), bool),
        np.full(len(edges), exposure),
    )
    changed = evidence.reweight(graph, edges, w.copy(), np.ones(len(edges), dtype=bool))
    expected = 0.5 / (2.0 + (tail / 16.0) ** 2) ** 2
    assert changed[0, 1] == pytest.approx(expected if symmetric and exposure else 0.5)
    assert changed[0, 2] == 0.5 and changed[1, 3] == 0.5
    assert (changed != changed.T).nnz == 0
    assert (changed.astype(bool) != graph.astype(bool)).nnz == 0


@pytest.mark.parametrize("threshold", [0.7, 0.9])
@needs_native
def test_missing_edge_checks_use_primary_alignment(tmp_path, threshold):
    from clustkit.adaptive import verify_links
    from clustkit.graph import build_similarity_graph

    rng = np.random.default_rng(65)
    base = rng.choice(list(PROTEIN_ALPHABET), 64)
    seqs = []
    for i in range(46):
        variant = base.copy()
        variant[rng.choice(len(base), i // 2, replace=False)] = "Y"
        seqs.append("".join(variant))
    ds = ordered(tmp_path, seqs)
    search = ProteinLinks(ds, 2)
    comparisons = np.column_stack(np.triu_indices(ds.num_sequences, 1)).astype(np.int32)
    edges, similarities, _ = accepted_pairs(search, comparisons, threshold)
    expected = build_similarity_graph(search.n, edges, similarities).toarray() > 0
    np.fill_diagonal(expected, True)
    reduced = build_similarity_graph(search.n, edges[::4], similarities[::4])
    probes = np.array([23, 31, 10, 40, 29, 17], dtype=np.int32)
    candidates = rng.permutation(np.arange(search.n, dtype=np.int32))
    actual = verify_links(search, reduced, threshold, probes, candidates)
    assert np.array_equal(actual, expected[np.ix_(probes, candidates)])


def test_sparse_cliques_are_verified_before_splitting():
    n = 330
    groups = np.arange(n) // 165
    same = groups[:, None] == groups
    graph = np.zeros_like(same)
    graph[0, 1:165] = True
    graph[165, 166:] = True
    graph[0, 165] = True
    graph |= graph.T
    # Both hubs match one another but not the other hub's neighbors.
    full = same | graph
    checked = []

    def confirm(anchors, members):
        checked.append(len(anchors) * len(members))
        return full[np.ix_(anchors, members)]

    labels, reps = agreement_partition(
        sparse.csr_matrix(graph, dtype=np.float32), np.full(n, 90), confirm=confirm, budget=64
    )
    assert np.array_equal(labels[:, None] == labels, same)
    assert full[reps[labels], np.arange(n)].all()
    assert sum(checked) <= 2 * 17 * n


@needs_native
def test_native_launch_skips_standard_engine_imports(tmp_path):
    import subprocess
    import sys

    source = fasta(tmp_path, [PROTEIN_ALPHABET * 6, PROTEIN_ALPHABET * 7])
    code = """
import sys
from clustkit.cli import app
app(standalone_mode=False)
assert 'clustkit.adaptive' in sys.modules
for name in ('clustkit.sketch', 'clustkit.kmer_index', 'clustkit.pairwise', 'numba', 'cupy'):
    assert name not in sys.modules, name
"""
    subprocess.run(
        [
            sys.executable,
            "-c",
            code,
            "-i",
            str(source),
            "-o",
            str(tmp_path / "out"),
            "--threads",
            "1",
            "-t",
            "0.9",
        ],
        check=True,
        capture_output=True,
        text=True,
    )


def test_short_rechecks_still_need_global_support():
    class Fixture:
        lengths = np.array([100, 100, 100, 100, 100], np.int32)
        background = (np.full((5, 21), 1.0 / 21), np.ones((5, 21)))

        def align(self, pairs, mode=LOCAL):
            stats = np.zeros((len(pairs), N_FIELDS), np.int32)
            if mode == LOCAL:
                stats[:, 0] = 90
                stats[:, 1] = 28
                stats[:, 2:5] = 75
                stats[:, 5:7] = 25
                stats[-1, 0] = 53
            else:
                assert mode == GLOBAL_OPEN_FIVE
                assert np.array_equal(pairs[:, 1], [1, 2, 3])
                stats[:, 1] = [30, 29, 30]
                stats[:, 4] = [70, 80, 69]
            return stats

    pairs = np.array([[0, 1], [0, 2], [0, 3], [0, 4]], np.int32)
    kept, weights, uncertain = accepted_pairs(Fixture(), pairs, 0.3)
    assert kept.tolist() == [[0, 1]]
    assert weights[0] > 0 and not uncertain[0]


def test_direct_link_with_poor_substitution_support_requires_a_neighbor():
    from clustkit.adaptive import build_graph

    class Example:
        n = 5
        lengths = np.full(5, 400, np.int32)
        background = (np.full((5, 21), 1.0 / 21), np.ones((5, 21)))

        def candidates(self, t, cap):
            return np.array([[0, 1], [0, 2], [1, 2], [2, 3], [3, 4]], np.int32)

        def local_scores(self, pairs):
            return np.full(len(pairs), 255, np.uint8)

        def align(self, pairs, mode=LOCAL):
            assert mode == LOCAL
            s = np.zeros((len(pairs), N_FIELDS), np.int32)
            s[:, 0] = [120, 250, 250, 120, 152]
            s[:, 1] = 120
            s[:, 2:5] = 380
            s[:, 5:9] = 10
            return s

    g = build_graph(Example(), 0.3)
    assert g[0, 1] > 0 and g[0, 2] > 0 and g[1, 2] > 0
    assert g[2, 3] == 0
    assert g[3, 4] > 0


def test_structural_tie_break_recovers_more_pair_agreement():
    from clustkit.agreement import _merge_parts, _multi_start, _objective

    rows = np.triu(np.random.default_rng(1015).random((11, 11)) < 0.36, 1)
    graph = rows | rows.T
    neighbors = [sum(1 << int(j) for j in np.flatnonzero(row)) for row in graph]
    initial = _merge_parts(neighbors)
    observed = _multi_start(neighbors)
    assert _objective(observed, neighbors) > _objective(initial, neighbors)
    assert _objective(observed, neighbors) == 121
    assert sorted(sum(observed, [])) == list(range(len(rows)))
    for group in observed:
        assert (graph[np.ix_(group, group)].sum(axis=0) == len(group) - 1).any()


def test_incremental_gains_have_no_duplicate_joins():
    from clustkit.agreement import _merge_parts, _objective

    # Four overlapping triads. One high-degree node is shared by all four.
    # Disjoint leaf sets each contribute one supported edge irrespective
    # of which triad first takes the hub.
    groups = [[0, i, i + 1] for i in range(1, 8, 2)]
    nb = [0] * 9
    for group in groups:
        for i, j in combinations(group, 2):
            nb[i] |= 1 << j
            nb[j] |= 1 << i
    for alt in (False, True):
        parts = _merge_parts(nb, compare_profiles=alt)
        assert sorted(map(len, parts)) == [2, 2, 2, 3]
        assert sorted(sum(parts, [])) == list(range(9))
        assert _objective(parts, nb) == 66


@needs_native
def test_background_expectations_include_ambiguity_without_identity(tmp_path):
    data = ordered(tmp_path, ["XAD", "DEAR", "DDDDD", "AWXYZX"])
    links = ProteinLinks(data, 1)
    freq, expectation = links.background
    expected = np.full((21, 21), -1.0)
    expected[:20, :20] = BLOSUM62
    for i, record in enumerate(data.records):
        np.testing.assert_allclose(
            freq[i], np.bincount(record.encoded, minlength=21) / record.length
        )
        manual = np.exp(0.267 * expected[:, record.encoded]).mean(axis=1)
        np.testing.assert_allclose(expectation[i], manual)


def test_composition_sensitive_match_information_and_gap_run_cost():
    from clustkit.adaptive import composition_support

    freq = np.zeros((5, 21))
    freq[:, :5] = 0.2
    raw = np.zeros((4, N_FIELDS), np.int32)
    raw[:, 1] = [20, 40, 40, 99]
    raw[:, 2:5] = 100
    # Equal identity fractions with many gap placements are less informative.
    raw[2, 2:4] = 110
    raw[2, 10] = 12
    pairs = np.column_stack((np.zeros(4, int), np.arange(1, 5)))
    margin = np.log2(125.0**2) * np.ones(4)
    good = composition_support((freq, np.ones_like(freq)), pairs, raw, margin + 100, margin)
    np.testing.assert_array_equal(good, [False, True, False, True])
    # With typical composition the ordinary significance margin suffices.
    freq[:, :20] = 0.05
    good = composition_support((freq, np.ones_like(freq)), pairs, raw, margin + 100, margin)
    assert good.all()


@pytest.mark.parametrize("t", [0.3, 0.5, 0.7, 0.9])
@needs_native
def test_nearly_identical_low_complexity_members_survive(tmp_path, t):
    rows, _ = cluster(tmp_path, ["A" * 100, "A" * 95 + "S" * 5, "C" * 100], t)
    assert rows[0]["cluster_id"] == rows[1]["cluster_id"] != rows[2]["cluster_id"]


def test_abundant_end_of_chain_changes_optimal_partition():
    graph = sparse.csr_matrix([[0, 1, 0], [1, 0, 1], [0, 1, 0]])
    lengths = np.array([80, 81, 85])
    original, _ = agreement_partition(graph, lengths)
    assert len(set(original)) == 1
    labels, reps = agreement_partition(graph, lengths, copies=np.array([50, 1, 3]))
    assert labels[0] == labels[1] != labels[2]
    assert reps[labels[0]] == 0


def test_weighted_agreement_exact_solver_against_all_six_protein_partitions():
    from clustkit.agreement import _objective, _population, _small_parts

    def partitions(nodes):
        if not nodes:
            yield []
            return
        x, *others = nodes
        for tail in partitions(others):
            yield [[x], *tail]
            for k, part in enumerate(tail):
                yield [*tail[:k], [x, *part], *tail[k + 1 :]]

    rng = np.random.default_rng(7281)
    for case in range(10):
        n = 6
        a = np.triu(rng.random((n, n)) < 0.5, 1)
        graph = a | a.T
        neighbors = [sum(1 << int(j) for j in np.flatnonzero(row)) for row in graph]
        sizes = list(map(int, rng.integers(1, 9, size=n)))
        if case == 0:
            sizes[2] = 2**35 + 1
        count = _population(sizes)
        for mask in range(1 << n):
            assert count(mask) == sum(v for i, v in enumerate(sizes) if (1 << i) & mask)

        def score(groups):
            for g in groups:
                if not any(all(i == j or graph[i, j] for j in g) for i in g):
                    return -1
            return sum(
                (11 if graph[i, j] else -9) * sizes[i] * sizes[j]
                for g in groups
                for i, j in combinations(g, 2)
            )

        parts = _small_parts(neighbors, sizes)
        assert score(parts) == max(map(score, partitions(list(range(n)))))
        assert score(parts) == _objective(parts, neighbors, sizes)


@pytest.mark.parametrize("n", [11, 20, 96, 192])
def test_weighted_heuristic_preserves_center_and_cannot_lose_to_unweighted_start(n):
    from clustkit.agreement import _multi_start, _objective

    rng = np.random.default_rng(38 + n)
    g = np.triu(rng.random((n, n)) < 0.23, 1)
    g[np.arange(n - 1), np.arange(1, n)] = True
    g = g | g.T
    nb = [sum(1 << int(j) for j in np.flatnonzero(row)) for row in g]
    copies = list(map(int, rng.integers(1, 30, size=n)))
    weighted = _multi_start(nb, copies)
    assert sorted(sum(weighted, [])) == list(range(n))
    assert _objective(weighted, nb, copies) >= _objective(_multi_start(nb), nb, copies)
    for group in weighted:
        assert (g[np.ix_(group, group)].sum(axis=0) == len(group) - 1).any()


def test_short_second_search_omits_exhaustive_queries():
    from clustkit.adaptive import supplemental_queries

    def selected(lengths):
        return supplemental_queries(lengths, np.zeros(len(lengths), int)).tolist()

    assert selected(np.full(480, 100, np.int32)) == []
    assert selected(np.full(481, 100, np.int32)) == list(range(481))
    assert selected(np.full(3072, 95, np.int32)) == []
    assert selected(np.full(3073, 95, np.int32)) == list(range(3073))
    lengths = np.array([40] * 3081 + [96, 97, 128, 129], np.int32)
    assert selected(lengths) == list(range(3081)) + [3082, 3083]
    degree = np.zeros(len(lengths), int)
    degree[3082:] = 4
    # The largest eligible query fixes the target index's word frequency limit.
    assert supplemental_queries(lengths, degree).tolist() == list(range(3082))
    degree[:3081] = 4
    assert not supplemental_queries(lengths, degree).size


@pytest.mark.parametrize("t", [0.30, 0.45, 0.50, 0.65])
@needs_native
def test_short_second_search_preserves_all_novel_proposals(tmp_path, t):
    from clustkit.adaptive import supplemental_queries

    rng = np.random.default_rng(65193)
    # A mix of exhaustive and indexed queries, with ambiguous residues,
    # repeated triplet seeds and triplet lists over the frequency limit.
    lengths = [54, 71, 95, 96, 97, 113, 128, 129] * 70
    seqs = ["".join(rng.choice(list("AQFIVTRPASNDYXL"), n)) for n in lengths]
    seqs[::14] = ["SAAP" * 20] * len(seqs[::14])
    ds = ordered(tmp_path, seqs)
    engine = ProteinLinks(ds, 2)
    all_queries = np.flatnonzero(ds.lengths <= 128)
    few = supplemental_queries(ds.lengths, np.zeros(engine.n, int))
    assert 0 < len(few) < len(all_queries)
    primary = set(map(tuple, engine.candidates(t)))
    before = set(map(tuple, engine.supplement(t, all_queries)))
    after = set(map(tuple, engine.supplement(t, few)))
    assert before - primary == after - primary


@pytest.mark.parametrize("n,weighted", [(193, False), (311, True), (512, False), (1024, True)])
def test_star_reassignment_keeps_centers_and_gains_pair_agreement(n, weighted):
    from clustkit.agreement import _large_parts

    rng = np.random.default_rng(21521 + n)
    chain = np.eye(n, k=1, dtype=bool)
    for delta in range(2, 6):
        indexes = np.flatnonzero(rng.random(n - delta) < 0.6 / delta)
        chain[indexes, indexes + delta] = True
    seq = np.arange(n)
    graph = sparse.csr_matrix((chain | chain.T).astype(np.float32))
    degree = np.diff(graph.indptr)
    original = [g for g, _ in _large_parts(graph, seq, degree)]
    copies = rng.integers(1, 6, size=n) if weighted else None
    labels, reps = agreement_partition(graph, 100 + seq // 5, copies)
    output = [np.flatnonzero(labels == i).tolist() for i in range(len(reps))]
    assert sorted(i for part in output for i in part) == seq.tolist()
    for part, center in zip(output, reps):
        assert center in part
        assert all(i == center or graph[i, center] for i in part)

    def direct_score(parts):
        # Count pairs independently of the solver's bit-set representation.
        value = 0
        for group in parts:
            for i, j in combinations(group, 2):
                scale = 1 if copies is None else int(copies[i]) * int(copies[j])
                value += scale * (11 if chain[i, j] or chain[j, i] else -9)
        return value

    assert direct_score(output) > direct_score(original)


@needs_native
def test_second_search_adds_novel_edges_only_once(tmp_path, monkeypatch):
    from clustkit.adaptive import build_graph

    # Cross the 48,000-residue threshold for a second search. Control which
    # edges are proposed, then score them with the native alignment engine.
    ds = ordered(tmp_path, [PROTEIN_ALPHABET * 5] * 481)
    links = ProteinLinks(ds, 1)
    primary = np.array([[0, 1], [1, 2]], dtype=np.int32)
    secondary = np.array([[0, 1], [0, 2], [2, 3]], dtype=np.int32)

    def supplement(threshold, queries, cap):
        np.testing.assert_array_equal(queries, np.arange(481))
        return secondary

    monkeypatch.setattr(links, "candidates", lambda threshold, cap: primary)
    monkeypatch.setattr(links, "supplement", supplement)
    graph = build_graph(links, 0.5)
    assert graph.nnz == 8
    assert graph[0, 1] == graph[1, 2] == graph[0, 2] == graph[2, 3] > 0
