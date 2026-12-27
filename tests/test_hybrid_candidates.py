"""Exercise hybrid candidate unions without relying on chance LSH collisions."""

import numpy as np
import pytest

from clustkit.candidates import clustering_candidates, kmer_index_candidates
from clustkit.io import read_sequences


@pytest.fixture
def dataset(tmp_path):
    path = tmp_path / "sample.fa"
    path.write_text(
        ">first\nACDEFGHIKLMN\n>second\nACDEFGHIKLMN\n"
        ">third\nACDEFGHIKLMN\n>tiny\nM\n"
    )
    return read_sequences(path, "protein")


def hybrid(dataset, sketches, **options):
    return clustering_candidates(
        dataset, sketches, strategy="hybrid", mode="protein",
        threshold=0.7, k_lsh=3, sensitivity="medium", **options,
    )


def test_hybrid_unites_lsh_and_both_indexes(dataset):
    # Give only the last two items a shared sketch. The first three share words.
    sketches = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9], [7, 8, 9]], dtype=np.uint64)
    base = hybrid(dataset, sketches, augment_min_candidates=0)
    assert base.tolist() == [[2, 3]]
    pairs = hybrid(dataset, sketches, augment_max_sequences=1)
    assert pairs.tolist() == [[0, 1], [0, 2], [2, 3]]
    all_pairs = hybrid(dataset, sketches)
    assert all_pairs.tolist() == [[0, 1], [0, 2], [1, 2], [2, 3]]


def test_spaced_seeds_are_sufficient_and_respect_length_limit(dataset):
    sketches = np.arange(12, dtype=np.uint64).reshape(4, 3)
    # A high enough hit floor removes the contiguous words (k=5, 8 hits).
    # The spaced pattern spans four positions, yielding 9 diagonal hits.
    options = dict(augment_min_total_hits=9, spaced_seed="1101")
    pairs = hybrid(dataset, sketches, **options)
    assert pairs.tolist() == [[0, 1], [0, 2], [1, 2]]
    skipped = hybrid(dataset, sketches, spaced_max_query_length=11, **options)
    assert skipped.shape == (0, 2) and skipped.dtype == np.int32


def test_empty_and_invalid_candidate_requests(dataset):
    with pytest.raises(ValueError, match="require sketches"):
        hybrid(dataset, None)
    with pytest.raises(ValueError, match="Unknown candidate alphabet"):
        kmer_index_candidates(dataset, threshold=0.7, alphabet="unknown")
    small = dataset.subset([3, 3])
    sketches = np.arange(6, dtype=np.uint64).reshape(2, 3)
    assert hybrid(small, sketches).shape == (0, 2)
    assert kmer_index_candidates(small, threshold=0.7, short_length=0).shape == (0, 2)


def test_dayhoff_recovers_equivalent_pairs(dataset):
    pairs = kmer_index_candidates(
        dataset, threshold=0.5, alphabet="dayhoff6", k=3, short_length=0
    )
    assert pairs.tolist() == [[0, 1], [0, 2], [1, 2]]
