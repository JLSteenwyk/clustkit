"""Round-2 promotion audit and paired competitor comparisons for the untouched validation suites."""

import json
import os
import sys
from pathlib import Path

import numpy as np

from compare_partitions import family_bootstrap
from promotion_audit import audit

ROOT = Path(os.environ.get(
    "CLUSTKIT_VALIDATION_ROOT",
    Path(__file__).resolve().parent / "final_validation_round2",
))
CELLS = {
    "pfam_g": ("pfam_final_g", "metrics_family.json"),
    "pfam_h": ("pfam_final_h", "metrics_family.json"),
    "scope_family": ("scope", "metrics_family.json"),
    "scope_superfamily": ("scope", "metrics_superfamily.json"),
    "multidomain": ("multidomain", "metrics_multidomain.json"),
    "swissprot": ("swissprot", "metrics_pfam_architecture.json"),
}
THRESHOLDS = (0.3, 0.5, 0.7, 0.9)
COMPETITORS = ("cd-hit", "linclust", "mmseqs2")


def load(path):
    return json.loads(path.read_text()) if path.exists() else None


def main():
    cells = []
    comparisons = {}
    missing = []
    for name, (prefix, filename) in CELLS.items():
        for threshold in THRESHOLDS:
            baseline = load(ROOT / f"{prefix}_baseline" / "clustkit" / str(threshold) / filename)
            candidate = load(ROOT / f"{prefix}_candidate" / "clustkit" / str(threshold) / filename)
            if baseline is None or candidate is None:
                missing.append(f"{name}_{threshold}")
                continue
            cells.append((f"{name}_{threshold}", baseline, candidate))
            cell = {
                "candidate": {k: candidate[k] for k in ("pairwise_precision", "pairwise_recall", "pairwise_f1", "family_macro_f1", "family_ari")},
                "baseline": {k: baseline[k] for k in ("pairwise_precision", "pairwise_recall", "pairwise_f1", "family_macro_f1", "family_ari")},
                "candidate_minus_baseline_bootstrap": family_bootstrap(baseline, candidate, seed=200),
                "competitors": {},
            }
            for method in COMPETITORS:
                metrics = load(ROOT / f"{prefix}_candidate" / method / str(threshold) / filename)
                if metrics is None:
                    cell["competitors"][method] = {"status": "not_applicable"}
                    continue
                cell["competitors"][method] = {
                    "pairwise_f1": metrics["pairwise_f1"],
                    "family_macro_f1": metrics["family_macro_f1"],
                    "pairwise_precision": metrics["pairwise_precision"],
                    "pairwise_recall": metrics["pairwise_recall"],
                    "clustkit_minus_competitor_f1": candidate["pairwise_f1"] - metrics["pairwise_f1"],
                    "clustkit_minus_competitor_macro_f1": candidate["family_macro_f1"] - metrics["family_macro_f1"],
                    "paired_family_bootstrap": family_bootstrap(metrics, candidate, seed=201),
                }
            comparisons[f"{name}_{threshold}"] = cell
    result = {
        "promotion_audit": audit(cells, seed=0) if cells else None,
        "cells": comparisons,
        "missing_cells": missing,
    }
    out = ROOT / "full_matrix_promotion_audit.json"
    out.write_text(json.dumps(result["promotion_audit"], indent=2) + "\n")
    (ROOT / "round2_cell_comparisons.json").write_text(json.dumps(result, indent=2) + "\n")
    audit_result = result["promotion_audit"]
    if audit_result:
        print(json.dumps({k: audit_result[k] for k in ("num_cells", "mean_family_f1_delta", "family_bootstrap_ci95", "mean_pairwise_precision_delta", "worst_cell_macro_f1_delta", "checks", "promotion_pass")}, indent=1))
        worst = sorted(audit_result["cells"].items(), key=lambda kv: kv[1]["family_macro_f1_delta"])[:5]
        print("worst cells:", [(k, round(v["family_macro_f1_delta"], 4)) for k, v in worst])
    if missing:
        print("missing:", missing)
        sys.exit(1)


if __name__ == "__main__":
    main()
