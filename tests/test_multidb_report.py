import importlib.util
from pathlib import Path


MODULE_PATH = (
    Path(__file__).parents[1] / "benchmarks" / "multidb" / "consolidate_validation.py"
)
SPEC = importlib.util.spec_from_file_location("multidb_report", MODULE_PATH)
report = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(report)


def test_threshold_metrics_use_reference_specific_names():
    metrics = {
        "within_cluster_precision": 0.8,
        "eligible_pair_recall": 0.6,
        "threshold_f1": 0.7,
    }
    assert report.metric_values(metrics, threshold_kind=True) == {
        "precision": 0.8,
        "recall": 0.6,
        "f1": 0.7,
        "macro_f1": None,
        "ari": None,
    }


def test_small_nonzero_values_remain_visible():
    assert report.format_number(0.00000002) == "2.00e-08"
    assert report.format_number(-0.00000002) == "-2.00e-08"
    assert report.format_number(0.0) == "0.0000"
    assert report.format_number(None) == "—"
    assert report.format_number(0.5) == "0.5000"
