import importlib.util
import sys
from pathlib import Path

import pytest


MODULE_DIR = Path(__file__).parents[1] / "benchmarks" / "multidb"
sys.path.insert(0, str(MODULE_DIR))


def load(name, filename):
    spec = importlib.util.spec_from_file_location(name, MODULE_DIR / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


prepare = load("multidb_prepare_multidomain", "prepare_multidomain.py")
evaluation = load("multidb_evaluate_multidomain", "evaluate_multidomain.py")


def constructs():
    truth = {
        "ab1": "AB", "ab2": "AB", "ac1": "AC", "ac2": "AC",
        "de1": "DE", "de2": "DE",
    }
    families = {
        "ab1": frozenset("AB"), "ab2": frozenset("AB"),
        "ac1": frozenset("AC"), "ac2": frozenset("AC"),
        "de1": frozenset("DE"), "de2": frozenset("DE"),
    }
    superfamilies = {
        sequence_id: frozenset(f"sf{family}" for family in sequence_families)
        for sequence_id, sequence_families in families.items()
    }
    return truth, families, superfamilies


def test_domain_length_constraint():
    assert prepare.domain_length_is_valid("A" * 80, "B" * 20, 0.8)
    assert not prepare.domain_length_is_valid("A" * 81, "B" * 20, 0.8)
    assert prepare.domain_length_is_valid("A" * 50, "B" * 50, 0.8)


def test_shared_family_merges_and_domain_recall():
    truth, families, superfamilies = constructs()
    predicted = {
        "ab1": "x", "ab2": "x", "ac1": "x", "ac2": "y",
        "de1": "z", "de2": "z",
    }
    errors = evaluation.architecture_errors(truth, predicted, families, superfamilies)
    assert errors["shared_family_false_merge_pairs"] == 2
    assert errors["unrelated_false_merge_pairs"] == 0
    recall = evaluation.domain_recall(predicted, families)
    assert recall["domain_positive_pairs"] == 10
    assert recall["domain_recovered_pairs"] == 6
    assert recall["domain_pair_recall"] == 0.6
    assert recall["domain_family_macro_recall"] == pytest.approx(0.7)


def test_unrelated_architecture_merges_are_counted_separately():
    truth, families, superfamilies = constructs()
    predicted = {sequence_id: "merged" for sequence_id in truth}
    errors = evaluation.architecture_errors(truth, predicted, families, superfamilies)
    assert errors["cross_architecture_pairs"] == 12
    assert errors["shared_family_false_merge_pairs"] == 4
    assert errors["unrelated_false_merge_pairs"] == 8
    assert errors["unrelated_false_merge_fraction"] == pytest.approx(2 / 3)
