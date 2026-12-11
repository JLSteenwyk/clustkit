"""Summarize untouched high-identity competitor scores and paired uncertainty."""

import json
from pathlib import Path

from compare_partitions import family_bootstrap

import os

ROOT = Path(os.environ.get(
    "CLUSTKIT_VALIDATION_ROOT",
    Path(__file__).resolve().parent / "final_validation",
))
CELLS = {
    "pfam_g": ("pfam_final_g", "metrics_family.json"),
    "pfam_h": ("pfam_final_h", "metrics_family.json"),
    "scope_family": ("scope", "metrics_family.json"),
    "scope_superfamily": ("scope", "metrics_superfamily.json"),
    "multidomain": ("multidomain", "metrics_multidomain.json"),
    "swissprot": ("swissprot", "metrics_pfam_architecture.json"),
}
METHODS = ("cd-hit", "linclust", "mmseqs2")


def main():
    output = {"cells": {}, "cross_dataset": {}}
    scores = {method: [] for method in ("clustkit", *METHODS)}
    for name, (prefix, filename) in CELLS.items():
        candidate = json.loads(
            (ROOT / f"{prefix}_candidate" / "clustkit" / "0.9" / filename).read_text()
        )
        cell = {
            "clustkit": {
                "family_macro_f1": candidate["family_macro_f1"],
                "pairwise_precision": candidate["pairwise_precision"],
                "pairwise_recall": candidate["pairwise_recall"],
                "pairwise_f1": candidate["pairwise_f1"],
            },
            "comparisons": {},
        }
        scores["clustkit"].append(candidate["family_macro_f1"])
        for method in METHODS:
            metrics = json.loads(
                (ROOT / f"{prefix}_candidate" / method / "0.9" / filename).read_text()
            )
            scores[method].append(metrics["family_macro_f1"])
            bootstrap = family_bootstrap(metrics, candidate, seed=900)
            cell["comparisons"][method] = {
                "family_macro_f1": metrics["family_macro_f1"],
                "pairwise_precision": metrics["pairwise_precision"],
                "pairwise_recall": metrics["pairwise_recall"],
                "pairwise_f1": metrics["pairwise_f1"],
                "clustkit_minus_competitor_macro_f1": (
                    candidate["family_macro_f1"] - metrics["family_macro_f1"]
                ),
                "paired_family_bootstrap": bootstrap,
            }
        output["cells"][name] = cell
    for method, values in scores.items():
        output["cross_dataset"][method] = {
            "mean_macro_f1_across_six_cells": sum(values) / len(values),
            "cell_scores": dict(zip(CELLS, values)),
        }
    output["interpretation"] = (
        "Arithmetic mean across six heterogeneous cells is descriptive only; "
        "per-cell scores and paired intervals govern comparisons."
    )
    path = ROOT / "high_identity_competitor_summary.json"
    path.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output["cross_dataset"]))


if __name__ == "__main__":
    main()
