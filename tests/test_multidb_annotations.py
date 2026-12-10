import importlib.util
import sys
from pathlib import Path

import pytest


MODULE_DIR = Path(__file__).parents[1] / "benchmarks" / "multidb"
sys.path.insert(0, str(MODULE_DIR))
SPEC = importlib.util.spec_from_file_location(
    "multidb_annotations", MODULE_DIR / "evaluate_annotations.py"
)
annotations = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(annotations)


def labels():
    return {
        "a": {"pfam_ids": {"PF1", "PF2"}, "go_mf_all": {"G1", "G2"}, "go_mf_experimental": {"G1"}},
        "b": {"pfam_ids": {"PF1", "PF2"}, "go_mf_all": {"G2", "G3"}, "go_mf_experimental": set()},
        "c": {"pfam_ids": {"PF1"}, "go_mf_all": {"G1"}, "go_mf_experimental": {"G1"}},
        "d": {"pfam_ids": {"PF9"}, "go_mf_all": {"G9"}, "go_mf_experimental": set()},
    }


def test_representative_member_consistency():
    metrics = annotations.evaluate_annotations(
        labels(),
        {"a": "x", "b": "x", "c": "x", "d": "y"},
        {"x": "a", "y": "d"},
    )
    assert metrics["pfam_exact"]["member_mean"] == 0.5
    assert metrics["pfam_exact"]["mean_of_cluster_worst"] == 0.0
    assert metrics["pfam_jaccard"]["member_mean"] == pytest.approx(0.75)
    assert metrics["go_all_jaccard"]["member_mean"] == pytest.approx(5 / 12)
    assert metrics["go_experimental_jaccard"]["member_mean"] == 0.5
    assert metrics["go_experimental_jaccard"]["num_comparisons"] == 2
    assert metrics["num_input_sequences"] == 4


def test_empty_experimental_pairs_are_excluded():
    data = labels()
    data["a"]["go_mf_experimental"] = set()
    metrics = annotations.evaluate_annotations(
        data,
        {"a": "x", "b": "x", "c": "x", "d": "y"},
        {"x": "a", "y": "d"},
    )
    assert metrics["go_experimental_jaccard"]["num_comparisons"] == 1
    assert metrics["excluded_empty_experimental_comparisons"] == 1


def test_clustkit_representative_parser_enforces_one_per_cluster(tmp_path):
    path = tmp_path / "clusters.tsv"
    path.write_text(
        "sequence_id\tcluster_id\tis_representative\n"
        "a\t0\tTrue\n"
        "b\t0\tFalse\n"
        "c\t1\tTrue\n"
    )
    assert annotations.read_representatives("clustkit", path) == {"0": "a", "1": "c"}
    path.write_text(
        "sequence_id\tcluster_id\tis_representative\n"
        "a\t0\tTrue\n"
        "b\t0\tTrue\n"
    )
    with pytest.raises(ValueError, match="Multiple representatives"):
        annotations.read_representatives("clustkit", path)
