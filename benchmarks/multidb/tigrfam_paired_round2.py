"""Paired per-family comparisons of TIGRFAM taxonomy AMI for the round-2 candidate."""

import json
import os
from pathlib import Path

import numpy as np

ROOT = Path(os.environ.get(
    "CLUSTKIT_VALIDATION_ROOT",
    Path(__file__).resolve().parent / "final_validation_round2",
))
RANKS = ("tax_class", "tax_family", "tax_genus")
THRESHOLDS = (0.3, 0.5, 0.7, 0.9)
METHODS = ("baseline", "cd-hit", "linclust", "mmseqs2")


def family_metric(root, family, method, threshold, rank, key="family_ami"):
    path = root / family / method / str(threshold) / f"metrics_{rank}.json"
    if not path.exists():
        return None
    return json.loads(path.read_text())[key]


def paired(values_a, values_b, seed):
    delta = np.asarray(values_a) - np.asarray(values_b)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(delta), size=(5000, len(delta)))
    samples = delta[idx].mean(axis=1)
    return {"delta": float(delta.mean()), "ci95": [float(v) for v in np.quantile(samples, [0.025, 0.975])], "num_families": int(len(delta))}


def main():
    candidate_root = ROOT / "tigrfam_candidate"
    baseline_root = ROOT / "tigrfam_baseline"
    families = sorted(p.name for p in candidate_root.iterdir() if p.is_dir() and p.name.startswith("TIGR"))
    output = {}
    for threshold in THRESHOLDS:
        for rank in RANKS:
            cand = [family_metric(candidate_root, f, "clustkit", threshold, rank) for f in families]
            if any(v is None for v in cand):
                output[f"{threshold}/{rank}"] = {"status": "pending"}
                continue
            entry = {"candidate_mean": float(np.mean(cand)), "comparisons": {}}
            for method in METHODS:
                root = baseline_root if method == "baseline" else candidate_root
                name = "clustkit" if method == "baseline" else method
                other = [family_metric(root, f, name, threshold, rank) for f in families]
                if any(v is None for v in other):
                    entry["comparisons"][method] = {"status": "not_applicable"}
                    continue
                entry["comparisons"][method] = {"other_mean": float(np.mean(other)), **paired(cand, other, seed=900 + int(threshold * 10))}
            output[f"{threshold}/{rank}"] = entry
    (ROOT / "tigrfam_paired_round2.json").write_text(json.dumps(output, indent=2) + "\n")
    # Shape expected by consolidate_validation.py for the 0.9 summary table.
    high = {}
    for rank in RANKS:
        entry = output.get(f"0.9/{rank}")
        if not entry or "candidate_mean" not in entry:
            continue
        baseline = entry["comparisons"].get("baseline", {})
        high[rank] = {
            "baseline_mean": baseline.get("other_mean"),
            "candidate_mean": entry["candidate_mean"],
            "comparisons": {
                method: {"delta": comp["delta"], "ci95": comp["ci95"]}
                for method, comp in entry["comparisons"].items() if "delta" in comp
            },
        }
    if high:
        (ROOT / "tigrfam_high_paired.json").write_text(json.dumps(high, indent=2) + "\n")
    for key, entry in output.items():
        if "candidate_mean" not in entry:
            print(key, "pending"); continue
        parts = [f"{key}: ClustKIT AMI={entry['candidate_mean']:.4f}"]
        for method, comp in entry["comparisons"].items():
            if "delta" in comp:
                parts.append(f"{method}={comp['other_mean']:.4f} Δ={comp['delta']:+.4f} CI[{comp['ci95'][0]:+.4f},{comp['ci95'][1]:+.4f}]")
        print(" | ".join(parts))


if __name__ == "__main__":
    main()
