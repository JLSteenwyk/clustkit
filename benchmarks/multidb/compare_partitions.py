"""Compare baseline, candidate, and competitor partition metrics with uncertainty."""

import argparse
import json
from pathlib import Path

import numpy as np

DELTA_KEYS = (
    "pairwise_precision", "pairwise_recall", "pairwise_f1",
    "family_macro_precision", "family_macro_recall", "family_macro_f1",
    "family_ari", "homogeneity", "completeness", "v_measure",
)


def deltas(candidate, reference):
    return {key: candidate[key] - reference[key] for key in DELTA_KEYS}


def family_bootstrap(baseline, candidate, seed=0, replicates=5000):
    families = sorted(set(baseline["family_pairwise"]) & set(candidate["family_pairwise"]))
    if not families:
        return {"mean_f1_delta": None, "ci95": None, "num_families": 0}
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
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(families), size=(replicates, len(families)))
    samples = f1_delta[indices].mean(axis=1)
    return {
        "mean_f1_delta": float(f1_delta.mean()),
        "mean_precision_delta": float(precision_delta.mean()),
        "ci95": [float(value) for value in np.quantile(samples, [0.025, 0.975])],
        "num_families": len(families),
    }


def compare(baseline, candidate, competitors, seed):
    return {
        "baseline": {key: baseline[key] for key in DELTA_KEYS},
        "candidate": {key: candidate[key] for key in DELTA_KEYS},
        "candidate_minus_baseline": deltas(candidate, baseline),
        "candidate_minus_competitors": {
            name: deltas(candidate, metrics) for name, metrics in competitors.items()
        },
        "family_bootstrap": family_bootstrap(baseline, candidate, seed=seed),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--competitor", action="append", default=[])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    baseline = json.loads(args.baseline.read_text())
    candidate = json.loads(args.candidate.read_text())
    competitors = {}
    for specification in args.competitor:
        name, path = specification.split("=", 1)
        competitors[name] = json.loads(Path(path).read_text())
    result = compare(baseline, candidate, competitors, args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
