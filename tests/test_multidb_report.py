import importlib.util
import json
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


def test_partial_tigrfam_summary_is_not_complete(tmp_path, monkeypatch):
    monkeypatch.setattr(report, "ROOT", tmp_path)
    output = tmp_path / "tigrfam_candidate"
    output.mkdir()
    metric = {"mean": 0.5, "ci95": [0.4, 0.6], "num_families": 40}
    labels = {
        label: {
            "family_ami": metric,
            "family_nmi": metric,
            "family_macro_f1": metric,
        }
        for label in ("tax_class", "tax_family", "tax_genus")
    }
    (output / "summary.json").write_text(json.dumps({
        "results": {
            "mmseqs2/0.3": {
                "status": "completed",
                "num_families": 40,
                "metrics": labels,
            }
        }
    }))
    result = report.collect_tigrfam()
    assert result["status"] == "pending"
    assert result["results"]["clustkit/0.3"]["status"] == "pending"
