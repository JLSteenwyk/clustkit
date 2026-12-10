import importlib.util
from pathlib import Path

import pytest


MODULE_PATH = Path(__file__).parents[1] / "benchmarks" / "multidb" / "promotion_audit.py"
SPEC = importlib.util.spec_from_file_location("multidb_promotion", MODULE_PATH)
promotion = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(promotion)


def metrics(f1, precision=0.9, macro_f1=None):
    return {
        "family_pairwise": {
            "A": {"f1": f1, "precision": precision},
            "B": {"f1": f1, "precision": precision},
        },
        "family_macro_f1": f1 if macro_f1 is None else macro_f1,
        "pairwise_precision": precision,
        "pairwise_recall": f1,
    }


def test_promotion_audit_accepts_consistent_improvement():
    result = promotion.audit([
        ("one", metrics(0.4), metrics(0.5, precision=0.95)),
        ("two", metrics(0.6), metrics(0.7, precision=0.95)),
    ], seed=1, replicates=1000)
    assert result["promotion_pass"]
    assert result["mean_family_f1_delta"] == pytest.approx(0.1)
    assert result["family_bootstrap_ci95"][0] > 0
    assert result["worst_cell_macro_f1_delta"] == pytest.approx(0.1)


def test_promotion_audit_rejects_large_cell_regression():
    result = promotion.audit([
        ("one", metrics(0.4), metrics(0.7)),
        ("two", metrics(0.6), metrics(0.7, macro_f1=0.58)),
    ], seed=1, replicates=1000)
    assert not result["checks"]["no_cell_regression_above_0_01"]
    assert not result["promotion_pass"]
