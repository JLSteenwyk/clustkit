import importlib.util
import itertools
import sys
from pathlib import Path

import numpy as np
import pytest


MODULE_DIR = Path(__file__).parents[1] / "benchmarks" / "multidb"
sys.path.insert(0, str(MODULE_DIR))


def load(name, filename):
    spec = importlib.util.spec_from_file_location(name, MODULE_DIR / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


prepare = load("multidb_threshold_prepare", "prepare_threshold_fidelity.py")
reference = load("multidb_threshold_reference", "build_alignment_reference.py")
evaluation = load("multidb_threshold_evaluate", "evaluate_threshold_fidelity.py")


def test_controlled_variants_preserve_length_and_identity():
    sequence = "A" * 100
    mutated, identity, positions = prepare.mutate(sequence, 0.92, 1)
    assert len(mutated) == len(sequence)
    assert len(positions) == 8
    assert identity == 0.92


def test_exact_alignment_identity_and_symmetric_coverage():
    aligner = reference.make_aligner()
    identity, coverage, _, matches, columns = reference.alignment_metrics(
        aligner, "AAAA", "TTAAAATT"
    )
    assert identity == 1.0
    assert coverage == 0.5
    assert matches == 4
    assert columns == 4


def test_threshold_partition_metrics(tmp_path):
    ids = ["a", "b", "c", "d"]
    pairs = np.array(list(itertools.combinations(range(4), 2)), dtype=np.int32)
    values = {(0, 1): 0.95, (0, 2): 0.9}
    identities = np.array([values.get(tuple(pair), 0.2) for pair in pairs])
    reference_path = tmp_path / "reference.npz"
    np.savez_compressed(
        reference_path,
        sequence_ids=np.array(ids),
        pairs=pairs,
        identities=identities,
        coverages=np.ones(len(pairs)),
        scores=identities * 100,
        matches=(identities * 100).astype(np.int32),
        aligned_columns=np.full(len(pairs), 100),
    )
    clusters = tmp_path / "clusters.tsv"
    clusters.write_text(
        "sequence_id\tcluster_id\tis_representative\n"
        "a\t0\tTrue\n"
        "b\t0\tFalse\n"
        "c\t1\tTrue\n"
        "d\t2\tTrue\n"
    )
    metrics = evaluation.evaluate_threshold(
        reference_path, "clustkit", clusters, 0.9, 0.8
    )
    assert metrics["eligible_pairs"] == 2
    assert metrics["threshold_tp"] == 1
    assert metrics["threshold_fn"] == 1
    assert metrics["within_cluster_precision"] == 1.0
    assert metrics["eligible_pair_recall"] == 0.5
    assert metrics["threshold_f1"] == pytest.approx(2 / 3)
    assert metrics["representatives_with_missed_merge"] == 2
    assert metrics["representative_distance_errors"] == 0
