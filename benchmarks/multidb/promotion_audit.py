"""Audit a candidate against the multi-database promotion guardrails."""

import argparse
import json
from pathlib import Path

import numpy as np


def audit(cells, seed=0, replicates=10000):
    all_f1_deltas = []
    all_precision_deltas = []
    cell_metrics = {}
    for name, baseline, candidate in cells:
        families = sorted(set(baseline["family_pairwise"]) & set(candidate["family_pairwise"]))
        f1_delta = np.array([
            candidate["family_pairwise"][family]["f1"]
            - baseline["family_pairwise"][family]["f1"]
            for family in families
        ])
        precision_delta = np.array([
            candidate["family_pairwise"][family]["precision"]
            - baseline["family_pairwise"][family]["precision"]
            for family in families
        ])
        all_f1_deltas.extend(f1_delta)
        all_precision_deltas.extend(precision_delta)
        cell_metrics[name] = {
            "num_families": len(families),
            "family_macro_f1_delta": (
                candidate["family_macro_f1"] - baseline["family_macro_f1"]
            ),
            "pairwise_precision_delta": (
                candidate["pairwise_precision"] - baseline["pairwise_precision"]
            ),
            "pairwise_recall_delta": (
                candidate["pairwise_recall"] - baseline["pairwise_recall"]
            ),
        }
    f1 = np.asarray(all_f1_deltas)
    precision = np.asarray(all_precision_deltas)
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(f1), size=(replicates, len(f1)))
    samples = f1[indices].mean(axis=1)
    ci95 = [float(value) for value in np.quantile(samples, [0.025, 0.975])]
    mean_pairwise_precision_delta = float(np.mean([
        values["pairwise_precision_delta"] for values in cell_metrics.values()
    ]))
    worst_regression = min(
        values["family_macro_f1_delta"] for values in cell_metrics.values()
    )
    checks = {
        "positive_macro_f1": bool(f1.mean() > 0),
        "bootstrap_ci_excludes_zero": bool(ci95[0] > 0),
        "no_mean_pairwise_precision_loss": mean_pairwise_precision_delta >= 0,
        "no_cell_regression_above_0_01": worst_regression >= -0.01,
    }
    return {
        "num_cells": len(cells),
        "num_families": len(f1),
        "mean_family_f1_delta": float(f1.mean()),
        "family_bootstrap_ci95": ci95,
        "mean_family_precision_delta": float(precision.mean()),
        "mean_pairwise_precision_delta": mean_pairwise_precision_delta,
        "worst_cell_macro_f1_delta": worst_regression,
        "checks": checks,
        "promotion_pass": all(checks.values()),
        "cells": cell_metrics,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cell", action="append", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cells = []
    for specification in args.cell:
        name, paths = specification.split("=", 1)
        baseline_path, candidate_path = paths.split(",", 1)
        cells.append((
            name,
            json.loads(Path(baseline_path).read_text()),
            json.loads(Path(candidate_path).read_text()),
        ))
    result = audit(cells, args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
