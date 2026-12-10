"""CLI helper tests."""

from clustkit.clustering_mode import resolve_clustering_mode
from clustkit.utils import (
    auto_clustering_lsh_params,
    auto_kmer_for_clustering,
    auto_kmer_for_lsh,
    auto_lsh_params,
)


def test_balanced_mode_defaults():
    sketch_size, sensitivity = resolve_clustering_mode(
        "balanced", 0.4, None, None
    )
    assert sketch_size == 128
    assert sensitivity == "medium"


def test_accurate_mode_is_threshold_aware():
    low_t = resolve_clustering_mode("accurate", 0.3, None, None)
    high_t = resolve_clustering_mode("accurate", 0.4, None, None)

    assert low_t == (128, "high")
    assert high_t == (256, "high")


def test_fast_mode_defaults():
    sketch_size, sensitivity = resolve_clustering_mode("fast", 0.5, None, None)
    assert sketch_size == 128
    assert sensitivity == "low"


def test_clustering_kmer_is_threshold_aware_without_changing_search():
    assert auto_kmer_for_clustering(0.3, "protein", 5) == 2
    assert auto_kmer_for_clustering(0.5, "protein", 5) == 3
    assert auto_kmer_for_clustering(0.7, "protein", 5) == 5
    assert auto_kmer_for_clustering(0.9, "protein", 5) == 2
    assert auto_kmer_for_lsh(0.3, "protein", 5) == 3
    assert auto_kmer_for_lsh(0.5, "protein", 5) == 4
    assert auto_kmer_for_lsh(0.9, "protein", 5) == 5


def test_high_identity_clustering_lsh_does_not_change_search():
    clustering = auto_clustering_lsh_params(0.9, "medium", k=2)
    search = auto_lsh_params(0.9, "medium", k=2)
    assert clustering["num_tables"] == 32
    assert clustering["num_bands"] == 1
    assert search["num_tables"] == 8
    assert search["num_bands"] == 3


def test_explicit_values_override_mode_defaults():
    sketch_size, sensitivity = resolve_clustering_mode(
        "accurate", 0.4, 64, "medium"
    )
    assert sketch_size == 64
    assert sensitivity == "medium"
