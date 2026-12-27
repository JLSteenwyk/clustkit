"""Search contracts for prebuilt indexes, candidate filters and ranking."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from clustkit import kmer_index as km
from clustkit.database import build_database, load_database, save_database
from clustkit.io import encode_sequence, read_sequences
from clustkit.search import (
    _extract_cross_pairs_for_table,
    _jaccard_prefilter_cross,
    search_sequences,
    search_with_index,
)
from clustkit.substitution import BLOSUM62


QUERY = "ACDEFGHIKLMNPQRSTVWY"
# A substitution every third position breaks every contiguous 3-mer.
# All six substitutions preserve their class in the reduced alphabet.
RELATED = "ACEEFAHIRLMQPQKSTIWY"
OTHER = "YWSRTQPMLKHGFDCA"
NATIVE = Path(km.__file__).parent / "csrc"
requires_native_search = pytest.mark.skipif(
    not all((NATIVE / lib).exists() for lib in ("kmer_score.so", "sw_align.so")),
    reason="Optional C index and alignment libraries required",
)


def fasta(path, sequences):
    path.write_text("".join(f">{key}\n{seq}\n" for key, seq in sequences.items()))
    return path


@pytest.fixture
def database(tmp_path):
    path = fasta(tmp_path / "db.fa", {
        "reduced": RELATED,
        "short": QUERY[:8],
        "exact": QUERY,
        "different": OTHER,
    })
    return build_database(path, kmer_size=3, sketch_size=32, threshold=0.5)


@pytest.fixture
def queries(tmp_path):
    path = fasta(tmp_path / "query.fa", {"a": QUERY, "b": OTHER, "c": "XX"})
    return read_sequences(path, "protein")


def hit_ids(results):
    return [[hit.target_id for hit in row] for row in results.hits]


@pytest.mark.parametrize("inverted", [True, False], ids=["kmer", "legacy-lsh"])
def test_search_index_round_trip(database, queries, tmp_path, inverted):
    if not inverted:
        database = replace(database, kmer_offsets=None, kmer_entries=None, kmer_freqs=None)
    save_database(database, tmp_path / "saved")
    for db in (database, load_database(tmp_path / "saved")):
        assert (db.kmer_offsets is not None) == inverted
        results = search_with_index(db, queries, top_k=1, threshold=0.95)
        assert (results.num_queries, results.num_targets) == (3, 4)
        assert hit_ids(results) == [["exact"], ["different"], []]
        for row, query in zip(results.hits[:2], ["a", "b"]):
            assert row[0].query_id == query
            assert row[0].identity == 1
            assert row[0].query_length == row[0].target_length
        empty = queries.subset(np.array([], dtype=np.int32))
        assert search_with_index(db, empty).hits == []


def test_cross_pairs_match_bucket_membership():
    # Repeated buckets, interleaved targets and unmatched queries.
    q = np.array([3, 4, 1, 3], dtype=np.uint64)
    t = np.array([1, 7, 3, 1], dtype=np.uint64)
    packed = _extract_cross_pairs_for_table(q, t, len(q), len(t), 100)
    assert sorted(divmod(int(p), len(t)) for p in packed) == [(0, 2), (2, 0), (2, 3), (3, 2)]
    assert len(_extract_cross_pairs_for_table(q, t[:0], len(q), 0, 100)) == 0


def test_search_no_matches_and_storage_requirements(database, queries):
    short = queries.subset(np.array([2]))
    results = km.search_kmer_index(database, short)
    assert results.hits == [[]]
    assert results.num_candidates == results.num_aligned == 0
    with pytest.raises(ValueError, match="compact"):
        km.search_kmer_index(database, replace(queries, flat_sequences=None))


@pytest.mark.parametrize("local,normalize", [(True, False), (True, True), (False, False)])
def test_index_alignment_score_units(database, queries, local, normalize):
    results = km.search_kmer_index(
        database, queries, local_alignment=local, evalue_normalize=normalize, top_k=1
    )
    assert hit_ids(results) == [["exact"], ["different"], []]
    for row, seq in zip(results.hits, [QUERY, OTHER]):
        x = encode_sequence(seq, "protein")
        expected = int(BLOSUM62[x, x].sum())
        if normalize:
            expected = 0.267 * expected - np.log(len(seq) ** 2)
        assert row[0].score == pytest.approx(expected)


@pytest.mark.parametrize("options", [
    {"reduced_alphabet": True, "reduced_k": [4, 5]},
    {"reduced_alphabet": True, "reduced_k": 4, "use_idf": True},
    {"spaced_seeds": ["11011", "110011"]},
    {"extra_alphabets": [("dayhoff", km.DAYHOFF6_ALPHA, km.DAYHOFF6_ALPHA_SIZE, [3])]},
], ids=["reduced", "idf", "spaced", "dayhoff"])
def test_additional_seed_families_find_unique_hits(database, queries, options, tmp_path):
    plain = km.search_kmer_index(database, queries)
    assert hit_ids(plain) == [["exact", "short"], ["different"], []]
    # The prebuilt index, lazy builder and cache should produce the same union.
    lazy = replace(database, reduced_indices=None, reduced_flat=None)
    save_database(database, tmp_path / "index")
    for db in (database, load_database(tmp_path / "index"), lazy, lazy):
        result = km.search_kmer_index(db, queries, **options)
        assert hit_ids(result) == [["exact", "reduced", "short"], ["different"], []]
        assert result.hits[0][1].identity == pytest.approx(0.7)
        assert result.num_candidates == result.num_aligned == 4


def test_reduced_search_is_independent_of_other_queries(tmp_path, queries):
    # No exact 3-mer match anywhere in this one-query batch.
    single = queries.subset(np.array([0]))
    path = fasta(tmp_path / "db.fa", {"reduced": RELATED, "different": OTHER})
    db = build_database(path, kmer_size=3, sketch_size=32, threshold=0.5)
    assert km.search_kmer_index(db, single).num_candidates == 0
    for batch in (single, queries):
        result = km.search_kmer_index(db, batch, reduced_alphabet=True)
        assert hit_ids(result)[0] == ["reduced"]


class SharedWordModel:
    """A deterministic predictor using the shared 3-mer count."""

    def predict(self, features):
        return features[:, 0]


def test_prefilter_margin_and_feature_values(tmp_path):
    query = read_sequences(fasta(tmp_path / "q.fa", {"q": "ACDX"}), "protein")
    target = read_sequences(fasta(tmp_path / "t.fa", {"a": "ACDACD", "b": "AXD"}), "protein")
    pairs = np.array([[0, 0], [0, 1]], dtype=np.int32)
    keys = km._build_query_kmer_sets(query.flat_sequences, query.offsets, query.lengths, 3, 20)
    assert keys.sum() == 1
    features = km._compute_prefilter_features(
        pairs, keys, query.lengths, target.flat_sequences, target.offsets, target.lengths, 3, 20
    )
    np.testing.assert_allclose(features, [[2, 4 / 6, 2, 2 / 5], [0, 3 / 4, 1, 0]])
    # Score 2 plus the 1.5-point margin is exactly on the cutoff.
    keep = km.ml_prefilter_candidates(pairs, query, target, SharedWordModel(), 1, 3.5)
    np.testing.assert_array_equal(keep, [True, False])


@pytest.mark.parametrize("kwargs", [
    {"min_ungapped_score": 60},
    {"ml_prefilter_model": (SharedWordModel(), 1, 12)},
])
def test_search_prefilters_drop_fragment_before_alignment(database, queries, kwargs):
    result = km.search_kmer_index(database, queries, **kwargs)
    assert result.num_aligned == 2
    assert hit_ids(result) == [["exact"], ["different"], []]


@requires_native_search
@pytest.mark.parametrize("options", [
    {"reduced_alphabet": True, "reduced_k": 4, "spaced_seeds": ["10101"]},
    {"extra_alphabets": [("dayhoff", km.DAYHOFF6_ALPHA, km.DAYHOFF6_ALPHA_SIZE, [3])]},
], ids=["reduced-and-spaced", "extra-alphabet"])
def test_c_search_matches_python_for_merged_seed_hits(database, queries, options):
    reference = km.search_kmer_index(database, queries, **options)
    result = km.search_kmer_index(database, queries, use_c_scoring=True, use_c_sw=True, **options)
    assert hit_ids(reference) == [["exact", "reduced", "short"], ["different"], []]
    assert result.hits == reference.hits


@pytest.mark.parametrize("padded", [False, True])
def test_nucleotide_search_across_storage_formats(tmp_path, padded):
    sequence = "ACGATGCGTATCGTCGTA"
    path = fasta(tmp_path / "nt.fa", {"hit": sequence, "other": "T" * 10})
    query = read_sequences(fasta(tmp_path / "query.fa", {"q": sequence}), "nucleotide")
    db = build_database(path, mode="nucleotide", kmer_size=3, sketch_size=32)
    if padded:
        dataset = replace(
            db.dataset, _encoded_sequences=db.dataset.encoded_sequences,
            flat_sequences=None, offsets=None,
        )
        db = replace(db, dataset=dataset)
    save_database(db, tmp_path / "index")
    loaded = load_database(tmp_path / "index")
    assert (loaded.dataset.flat_sequences is None) == padded
    for result in (
        search_with_index(loaded, query, threshold=0.9),
        search_with_index(replace(loaded, kmer_offsets=None), query, threshold=0.9),
        search_sequences(query, loaded.dataset, mode="nucleotide", threshold=0.9, kmer_size=13),
    ):
        assert hit_ids(result) == [["hit"]]
        assert result.hits[0][0].identity == 1.0


def test_no_results_preserve_query_rows(queries, database):
    empty = queries.subset([])
    assert search_sequences(empty, database.dataset).hits == []
    result = search_sequences(queries, empty)
    assert hit_ids(result) == [[], [], []]
    assert result.num_aligned == result.num_candidates == 0
    legacy = replace(database, kmer_offsets=None)
    no_words = queries.subset([2])
    for result in (
        search_sequences(no_words, database.dataset, kmer_size=3),
        search_with_index(legacy, no_words),
    ):
        assert result.hits == [[]]
        assert result.num_aligned == 0


@requires_native_search
def test_native_diagonals_stay_with_filtered_pairs(database, queries):
    options = dict(
        reduced_alphabet=True, reduced_k=4, min_ungapped_score=60,
        ml_prefilter_model=(SharedWordModel(), 1, 12),
    )
    reference = km.search_kmer_index(database, queries, **options)
    native = km.search_kmer_index(database, queries, use_c_sw=True, use_c_scoring=True, **options)
    assert hit_ids(reference) == [["exact"], ["different"], []]
    assert native.num_aligned == 2
    assert native.hits == reference.hits


def test_collisions_in_sketch_padding_do_not_trigger_alignment(tmp_path):
    # Disjoint single-word sketches still share 127 padding positions.
    query = read_sequences(fasta(tmp_path / "q.fa", {"q": "AAA"}), "protein")
    db = build_database(fasta(tmp_path / "t.fa", {"t": "YYY"}), kmer_size=3)
    for result in (
        search_sequences(query, db.dataset, kmer_size=3),
        search_with_index(replace(db, kmer_offsets=None), query),
    ):
        assert result.num_candidates == 1
        assert result.num_aligned == 0
        assert result.hits == [[]]

    padding = np.full((1, 3), np.iinfo(np.uint64).max, dtype=np.uint64)
    pair = np.array([[0, 0]], dtype=np.int32)
    assert not _jaccard_prefilter_cross(pair, padding, padding, 0.5).any()
    assert _jaccard_prefilter_cross(pair[:0], padding, padding, 0.5).size == 0


def test_similar_word_search_ranks_by_alignment(tmp_path):
    path = fasta(tmp_path / "short.fa", {"similar": "WWWWY", "exact": "WWWWW", "other": "AAAAA"})
    db = build_database(path, kmer_size=5)
    ds = db.dataset
    offsets, entries, freqs = km.build_kmer_index(
        ds.flat_sequences, ds.offsets, ds.lengths, 5, "protein"
    )
    # The normal prebuilt protein index uses triplets. Supply a five-mer index.
    five = replace(
        db, params={**db.params, "kmer_index_k": 5}, kmer_offsets=offsets,
        kmer_entries=entries, kmer_freqs=freqs, kmer_entries_compact=None,
    )
    query = ds.subset([1])
    result = km.search_kmer_index(
        five, query, min_total_hits=1, kmer_score_thresh=46, evalue_normalize=False,
    )
    assert hit_ids(result) == [["exact", "similar"]]
    assert [hit.score for hit in result.hits[0]] == [55, 46]


def test_candidate_union_preserves_signed_hints_and_zeros_new_pairs():
    old = np.array([[1, 0], [0, 2]], dtype=np.int32)
    hints = np.array([-7, 3], dtype=np.int32)
    # Old and new seeds both find (0, 2). Two other pairs have no hint.
    additional = [np.array([0, 2, 1]), np.array([1, 2])]
    pairs, merged_hints = km._merge_candidates(old, additional, 3, hints)
    assert pairs.tolist() == [[0, 0], [0, 1], [0, 2], [1, 0]]
    assert merged_hints.tolist() == [0, 0, 3, -7]
