"""Compare frozen and candidate clustering metrics with a family bootstrap."""

import argparse
import json
from pathlib import Path

import numpy as np

THRESHOLDS = (0.3, 0.5, 0.7, 0.9)


def load_results(root):
    results = {}
    for threshold in THRESHOLDS:
        path = root / str(threshold) / "accuracy.json"
        results[threshold] = json.loads(path.read_text())
    return results


def macro_family_scores(results, metric):
    families = results[THRESHOLDS[0]]["family_pairwise"].keys()
    return np.array([
        np.mean([
            results[threshold]["family_pairwise"][family][metric]
            for threshold in THRESHOLDS
        ])
        for family in families
    ])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--iterations", type=int, default=10000)
    args = parser.parse_args()

    baseline = load_results(args.baseline)
    candidate = load_results(args.candidate)
    baseline_f1 = macro_family_scores(baseline, "f1")
    candidate_f1 = macro_family_scores(candidate, "f1")
    if len(baseline_f1) != len(candidate_f1):
        raise ValueError("Family labels differ between baseline and candidate")
    deltas = candidate_f1 - baseline_f1
    rng = np.random.default_rng(42)
    bootstrap = np.empty(args.iterations)
    for index in range(args.iterations):
        sample = rng.integers(0, len(deltas), len(deltas))
        bootstrap[index] = deltas[sample].mean()

    report = {
        "baseline_macro_pairwise_f1": float(np.mean([
            baseline[t]["pairwise_f1"] for t in THRESHOLDS
        ])),
        "candidate_macro_pairwise_f1": float(np.mean([
            candidate[t]["pairwise_f1"] for t in THRESHOLDS
        ])),
        "macro_pairwise_f1_delta": float(np.mean([
            candidate[t]["pairwise_f1"] - baseline[t]["pairwise_f1"]
            for t in THRESHOLDS
        ])),
        "baseline_mean_pairwise_precision": float(np.mean([
            baseline[t]["pairwise_precision"] for t in THRESHOLDS
        ])),
        "candidate_mean_pairwise_precision": float(np.mean([
            candidate[t]["pairwise_precision"] for t in THRESHOLDS
        ])),
        "mean_family_f1_delta": float(deltas.mean()),
        "family_bootstrap_ci95": [
            float(np.percentile(bootstrap, 2.5)),
            float(np.percentile(bootstrap, 97.5)),
        ],
        "family_bootstrap_positive_probability": float(np.mean(bootstrap > 0)),
        "thresholds": {
            str(t): {
                metric + "_delta": candidate[t][metric] - baseline[t][metric]
                for metric in (
                    "pairwise_precision", "pairwise_recall", "pairwise_f1",
                    "family_ari", "homogeneity", "completeness",
                )
            }
            for t in THRESHOLDS
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
