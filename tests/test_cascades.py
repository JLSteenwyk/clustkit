"""Exercise label propagation, including representatives crossing shuffled blocks."""

import csv
import json
from collections import Counter, defaultdict

import numpy as np
import pytest
from Bio import SeqIO

from clustkit import pipeline as pl


def settings(tmp_path, sequences, **options):
    path = tmp_path / "groups.fa"
    path.write_text("".join(f">p{i}\n{s}\n" for i, s in enumerate(sequences)))
    return {
        "input": path,
        "output": tmp_path / "out",
        "mode": "protein",
        "threads": 1,
        "threshold": 0.6,
        "cluster_method": "connected",
        "representative": "longest",
        "alignment": "align",
        "sketch_size": 32,
        "kmer_size": 3,
        "sensitivity": "medium",
        "format": "tsv",
        **options,
    }


def assert_partition(config, sequences, expected):
    """Check the three output files together, independent of label numbering."""
    out = config["output"]
    info = json.loads((out / "run_info.json").read_text())
    assert info["num_clusters"] == len(expected)
    assert info["num_sequences"] == len(sequences)
    groups = defaultdict(list)
    representatives = {}
    with (out / "clusters.tsv").open() as f:
        for row in csv.DictReader(f, delimiter="\t"):
            label = int(row["cluster_id"])
            i = int(row["sequence_id"][1:])
            groups[label].append(i)
            if row["is_representative"] == "True":
                assert label not in representatives
                representatives[label] = i
    assert sorted(map(sorted, groups.values())) == expected
    assert set(groups) == set(representatives) == set(range(len(expected)))
    for label, members in groups.items():
        assert len(sequences[representatives[label]]) == max(len(sequences[i]) for i in members)
    records = list(SeqIO.parse(out / "representatives.fasta", "fasta"))
    assert Counter((record.id, str(record.seq)) for record in records) == Counter(
        (f"p{i}", sequences[i]) for i in representatives.values()
    )


@pytest.mark.parametrize("options", [
    {"cascade": True},
    {"block": True, "block_size": 3},
    {"cascade": True, "alignment": "kmer"},
    {"block": True, "block_size": 1, "alignment": "kmer"},
], ids=["cascade", "block", "cascade-jaccard", "block-jaccard"])
def test_duplicates_across_rounds_and_blocks(tmp_path, options):
    a = "ACDEFGHIKLMNPQRSTVWY"
    b = "YYWPFNQMRSETILGAKHDC"
    sequences = [a, b, a, b, a, b, "LGLGLGLGLGLG"]
    config = settings(tmp_path, sequences, **options)
    pl.run_pipeline(config)
    assert_partition(config, sequences, [[0, 2, 4], [1, 3, 5], [6]])


@pytest.mark.parametrize("options", [{"cascade": True}, {"block": True, "block_size": 2}])
def test_final_pass_after_no_high_identity_merges(tmp_path, options):
    # Each pair differs at three of twelve positions, below the first cutoff.
    sequences = ["ACLKFDHMQPGT", "YWVSRACLKMFD", "ACLRFEHLQPGT", "YWISKACLRMFD"]
    config = settings(tmp_path, sequences, cascade_thresholds=[0.8, 0.95], **options)
    pl.run_pipeline(config)
    assert_partition(config, sequences, [[0, 2], [1, 3]])


def test_cascade_singleton(tmp_path):
    sequences = ["ACDEFGHIK"]
    config = settings(tmp_path, sequences, cascade=True)
    pl.run_pipeline(config)
    assert_partition(config, sequences, [[0]])


def test_empty_file_has_no_detectable_format(tmp_path):
    config = settings(tmp_path, [], cascade=True)
    with pytest.raises(ValueError, match="Cannot detect format"):
        pl.run_pipeline(config)
    assert not (config["output"] / "clusters.tsv").exists()


def test_schedule_and_auto_dispatch_boundaries():
    assert pl._compute_cascade_schedule(0.4, {}) == [0.9, 0.7, 0.5, 0.4]
    assert pl._compute_cascade_schedule(0.4, {"cascade_thresholds": [0.4, 0.85]}) == [0.85, 0.4]
    for predicate, option, boundary in (
        (pl._should_cascade, "cascade", 50_000),
        (pl._should_block, "block", 100_000),
    ):
        assert not predicate({}, 0.5, boundary - 1)
        assert predicate({}, 0.5, boundary)
        assert not predicate({}, 0.51, boundary)
        assert not predicate({option: "off"}, 0.4, boundary)
    assert [pl._compute_block_size({}, t) for t in (0.3, 0.5, 0.7)] == [50_000, 100_000, 200_000]


def test_labels_propagate_through_permuted_representatives():
    # Representatives are local indices. The last member of each tuple maps to
    # original positions, and can be in a different order at every level.
    chain = [
        ([1, 2, 0, 3, 1, 0], [5, 0, 1, 3], [0, 1, 2, 3, 4, 5]),
        ([0, 1, 0, 2], [2, 1, 3], [5, 0, 1, 3]),
        ([1, 0, 0], [1, 0], [1, 0, 3]),
    ]
    rounds = [tuple(np.array(v) for v in r) for r in chain]
    np.testing.assert_array_equal(pl._propagate_labels(rounds, 6), [0, 1, 1, 0, 0, 1])


@pytest.mark.parametrize("device", ["auto", "0"])
def test_cpu_fallback_in_single_round(tmp_path, device, monkeypatch):
    monkeypatch.setattr(pl, "gpu_available", lambda: False)
    sequences = ["ACDEFGHIKLMNPQ"] * 3 + ["WWWWWWWWWWWW"]
    config = settings(
        tmp_path, sequences, graph_prune_similarity=0.7,
        graph_prune_shared_neighbors=1, device=device,
    )
    pl.run_pipeline(config)
    assert_partition(config, sequences, [[0, 1, 2], [3]])
