import importlib.util
from pathlib import Path

import pytest


MODULE_PATH = Path(__file__).parents[1] / "benchmarks" / "multidb" / "evaluation.py"
SPEC = importlib.util.spec_from_file_location("multidb_evaluation", MODULE_PATH)
evaluation = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(evaluation)


def labels():
    return {
        "a1": "A",
        "a2": "A",
        "a3": "A",
        "b1": "B",
        "b2": "B",
        "b3": "B",
    }


def test_perfect_partition_has_perfect_scores():
    predicted = {sequence_id: label for sequence_id, label in labels().items()}
    metrics = evaluation.evaluate_partition(labels(), predicted, "clustkit")
    assert metrics["pairwise_tp"] == 6
    assert metrics["pairwise_tn"] == 9
    assert metrics["pairwise_f1"] == 1.0
    assert metrics["family_macro_f1"] == 1.0
    assert metrics["v_measure"] == 1.0
    assert metrics["family_ari"] == 1.0


def test_split_family_penalizes_recall_without_false_merges():
    predicted = {
        "a1": "a-first",
        "a2": "a-first",
        "a3": "a-second",
        "b1": "b",
        "b2": "b",
        "b3": "b",
    }
    metrics = evaluation.evaluate_partition(labels(), predicted, "clustkit")
    assert metrics["pairwise_fp"] == 0
    assert metrics["pairwise_fn"] == 2
    assert metrics["pairwise_precision"] == 1.0
    assert metrics["pairwise_recall"] == pytest.approx(2 / 3)
    assert metrics["pairwise_f1"] == pytest.approx(0.8)
    assert metrics["family_macro_f1"] == pytest.approx(0.75)


def test_assignment_mismatch_is_rejected():
    predicted = labels()
    predicted.pop("a1")
    predicted["extra"] = "A"
    with pytest.raises(ValueError, match="1 missing, 1 unexpected"):
        evaluation.evaluate_partition(labels(), predicted, "clustkit")


def test_duplicate_assignments_are_rejected(tmp_path):
    clusters = tmp_path / "clusters.tsv"
    clusters.write_text(
        "sequence_id\tcluster_id\trepresentative\n"
        "a1\t0\t1\n"
        "a1\t1\t1\n"
    )
    with pytest.raises(ValueError, match="Duplicate assignment for a1"):
        evaluation.read_clustkit(clusters)


def test_truth_supports_named_label_columns(tmp_path):
    truth_path = tmp_path / "truth.tsv"
    truth_path.write_text(
        "sequence_id\tfamily\tsuperfamily\n"
        "a1\tA\tSF1\n"
        "b1\tB\tSF1\n"
    )
    assert evaluation.read_truth(truth_path, "superfamily") == {
        "a1": "SF1",
        "b1": "SF1",
    }
