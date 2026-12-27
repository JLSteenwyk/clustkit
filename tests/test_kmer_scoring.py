"""Check inverted-index kernels against direct enumeration on short strings."""

from collections import Counter

import numpy as np
import pytest

from clustkit import kmer_index as km
from clustkit.io import encode_sequence
from clustkit.substitution import BLOSUM62


def compact(strings, mode="nucleotide"):
    lengths = np.array(list(map(len, strings)), dtype=np.int32)
    offsets = np.cumsum([0, *lengths[:-1]], dtype=np.int64)
    return encode_sequence("".join(strings), mode), offsets, lengths


def words(seq, pattern):
    """String oracle independent of the integer encoding and posting lists."""
    for i in range(len(seq) - len(pattern) + 1):
        word = "".join(seq[i + j] for j, bit in enumerate(pattern) if bit == "1")
        if "N" not in word:
            yield i, word


TARGETS = ["TACGTACGT", "ACGTNAC", "ACGGAT", "N", "TTTTTT"]


@pytest.mark.parametrize("pattern", ["11", "101", "1101"])
def test_postings_include_each_occurrence_and_ignore_only_selected_unknowns(pattern):
    data = compact(TARGETS)
    if "0" in pattern:
        offsets, entries, freqs, selected, weight, span = km.build_kmer_index_spaced(
            *data, pattern, "nucleotide"
        )
        assert (weight, span) == (pattern.count("1"), len(pattern))
        assert selected.tolist() == [i for i, bit in enumerate(pattern) if bit == "1"]
    else:
        offsets, entries, freqs = km.build_kmer_index(*data, len(pattern), "nucleotide")

    assert len(freqs) == 4 ** pattern.count("1")
    assert offsets[0] == 0 and offsets[-1] == len(entries)
    np.testing.assert_array_equal(np.diff(offsets), freqs)
    observed = []
    for code in np.flatnonzero(freqs):
        for entry in entries[offsets[code]:offsets[code + 1]]:
            target, pos = divmod(int(entry), 2**32)
            observed.append((target, pos, code))
    expected = []
    for target, seq in enumerate(TARGETS):
        for pos, word in words(seq, pattern):
            code = np.ravel_multi_index(encode_sequence(word, "nucleotide"), (4,) * len(word))
            expected.append((target, pos, code))
    assert sorted(observed) == expected


def counts(query, pattern, cap, diagonal):
    """Count matching word pairs or the strongest exact diagonal per target."""
    freq = Counter(w for seq in TARGETS for _, w in words(seq, pattern))
    result = {}
    for i, target in enumerate(TARGETS):
        offsets = Counter(
            t - q
            for q, key in words(query, pattern) if freq[key] <= cap
            for t, word in words(target, pattern) if word == key
        )
        score = max(offsets.values(), default=0) if diagonal else sum(offsets.values())
        if score >= 2:
            result[i] = score
    return result


@pytest.mark.parametrize("query,cap", [("ACGTNAC", 100), ("ACGTNAC", 3), ("NNNN", 2), ("T", 2)])
def test_count_diagonal_and_weighted_scoring_agree_with_enumeration(query, cap):
    index = km.build_kmer_index(*compact(TARGETS), 2, "nucleotide")
    q = encode_sequence(query, "nucleotide")
    args = (q, len(q), 2, 4, *index, cap, len(TARGETS), 2)
    unit_weights = np.ones(16, dtype=np.float32)
    ids, scores = km._score_query_phase_a(*args)
    assert dict(zip(ids, scores)) == counts(query, "11", cap, diagonal=False)
    expected = counts(query, "11", cap, diagonal=True)
    for ids, scores in (
        km._score_query_with_diag(*args, 2, 1),
        km._score_query_two_stage(*args, 2, 1, len(TARGETS)),
        km._score_query_two_stage_idf(*args, 2, 1, len(TARGETS), unit_weights),
    ):
        assert len(ids) == len(expected)
        assert dict(zip(ids, scores)) == expected


def test_weighted_shortlist_favors_rare_words_before_diagonal_check():
    # AA occurs three times. The less frequent AC and CG occur just once each.
    index = km.build_kmer_index(*compact(["AAAA", "ACG"]), 2, "nucleotide")
    q = encode_sequence("AAAACG", "nucleotide")
    args = (q, len(q), 2, 4, *index, 100, 2, 2)
    weights = np.where(index[2] == 1, 6, 1).astype(np.float32)
    ids, scores = km._score_query_two_stage(*args, 1, 1, 2)
    assert dict(zip(ids, scores)) == {0: 9, 1: 2}
    ids, scores = km._score_query_two_stage_idf(*args, 1, 1, 2, weights)
    assert dict(zip(ids, scores)) == {0: 9, 1: 12}
    targets = np.empty((1, 1), dtype=np.int32)
    sizes = np.empty(1, dtype=np.int32)
    km._batch_score_queries_idf(
        *compact(["AAAACG"]), 2, 4, *index, 100, 2, 2, 1, 1, 1, 2, weights, targets, sizes
    )
    assert sizes.tolist() == [1] and targets.tolist() == [[1]]
    # The top candidate changes with weighting. Diagonal counts remain unweighted.
    ids, scores = km._score_query_two_stage(*args, 2, 1, 1)
    assert dict(zip(ids, scores)) == {0: 3}
    ids, scores = km._score_query_two_stage_idf(*args, 2, 1, 1, weights)
    assert dict(zip(ids, scores)) == {1: 2}


@pytest.mark.parametrize("pattern", ["11", "101"])
@pytest.mark.parametrize("limit,diagonal", [(5, True), (1, True), (5, False)])
def test_batch_scoring_preserves_query_boundaries_and_best_hits(pattern, limit, diagonal):
    queries = ["ACGTNAC", "NNNNN", "T", "TTTT"]
    q = compact(queries)
    if pattern == "101":
        off, ent, freq, seed, weight, span = km.build_kmer_index_spaced(
            *compact(TARGETS), pattern, "nucleotide"
        )
        args = (*q, seed, weight, span, 4, off, ent, freq)
        score = km._batch_score_queries_spaced_with_scores
        select = km._batch_score_queries_spaced
    else:
        args = (*q, 2, 4, *km.build_kmer_index(*compact(TARGETS), 2, "nucleotide"))
        score = km._batch_score_queries_with_scores
        select = km._batch_score_queries
    args = (*args, 100, len(TARGETS), 2, 2 if diagonal else 1, 1, limit, len(TARGETS))
    targets = np.full((len(queries), limit), -1, dtype=np.int32)
    sizes = np.zeros(len(queries), dtype=np.int32)
    scores = np.zeros_like(targets)
    score(*args, targets, sizes, scores)
    ids_only = np.full_like(targets, -1)
    selected = np.zeros_like(sizes)
    select(*args, ids_only, selected)
    np.testing.assert_array_equal(selected, sizes)
    for i, (query, size) in enumerate(zip(queries, sizes)):
        expected = counts(query, pattern, 100, diagonal)
        assert size == min(limit, len(expected))
        assert len(set(targets[i, :size])) == size
        best = sorted(expected.values(), reverse=True)[:limit]
        assert sorted(scores[i, :size], reverse=True) == best
        np.testing.assert_array_equal(targets[i, :size], ids_only[i, :size])
        for target, value in zip(targets[i, :size], scores[i, :size]):
            assert expected[target] == value


def test_similar_five_mers_match_exhaustive_substitution_scores():
    targets = ["WWWWW", "WWWWY", "WWWWF", "AAAAA"]
    index = km.build_kmer_index(*compact(targets, "protein"), 5, "protein")
    q = encode_sequence("WWWWW", "protein")
    # At 46 points the first two pass. Only the exact match passes at 55.
    for threshold in [46, 55, 56]:
        expected = {}
        for i, target in enumerate(targets):
            score = int(BLOSUM62[q, encode_sequence(target, "protein")].sum())
            if score >= threshold:
                expected[i] = score
        ids, scores = km._score_query_similar_k5(
            q, len(q), *index, 100, len(targets), 1, BLOSUM62, threshold
        )
        assert dict(zip(ids, scores)) == expected

    batch = compact(["WWWWW", "XWWWW", "WWW"], "protein")
    for limit in [1, 4]:
        ids = np.empty((3, limit), dtype=np.int32)
        sizes = np.empty(3, dtype=np.int32)
        km._batch_score_queries_similar(
            *batch, *index, 100, len(targets), 1, limit, BLOSUM62, 46, ids, sizes
        )
        assert sizes.tolist() == [min(limit, 2), 0, 0]
        assert ids[0, :sizes[0]].tolist() == [0, 1][:limit]


def test_spaced_seed_frequency_filter_precedes_shortlisting():
    index = km.build_kmer_index_spaced(*compact(TARGETS), "101", "nucleotide")
    off, ent, freq, seed, weight, span = index
    query = "TTTTTACGT"
    q = encode_sequence(query, "nucleotide")
    # The low-complexity target wins by raw count until TT is filtered out.
    for cap in (100, 3):
        totals = counts(query, "101", cap, diagonal=False)
        winner = max(totals, key=totals.get)
        diagonal = counts(query, "101", cap, diagonal=True)
        ids, scores = km._score_query_two_stage_spaced(
            q, len(q), seed, weight, span, 4, off, ent, freq, cap, len(TARGETS), 2, 2, 1, 1,
        )
        assert dict(zip(ids, scores)) == {winner: diagonal[winner]}
