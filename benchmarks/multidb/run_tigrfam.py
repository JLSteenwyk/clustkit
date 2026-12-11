"""Run and aggregate within-family TIGRFAM taxonomy benchmarks."""

import argparse
import json
from pathlib import Path

import numpy as np

from run_matrix import METHODS, run_one, write_json

LABEL_COLUMNS = ("tax_class", "tax_family", "tax_genus")
SUMMARY_KEYS = (
    "family_ari", "family_ami", "family_nmi", "homogeneity", "completeness",
    "v_measure", "pairwise_precision", "pairwise_recall", "pairwise_f1",
    "family_macro_precision", "family_macro_recall", "family_macro_f1",
)


def mean_and_ci(values, seed):
    values = np.asarray(values, dtype=np.float64)
    if not len(values):
        return {"mean": None, "ci95": None, "num_families": 0}
    rng = np.random.default_rng(seed)
    samples = rng.choice(values, size=(2000, len(values)), replace=True).mean(axis=1)
    return {
        "mean": float(values.mean()),
        "ci95": [float(value) for value in np.quantile(samples, [0.025, 0.975])],
        "num_families": len(values),
    }


def aggregate(records, seed):
    summary = {}
    for label_column in LABEL_COLUMNS:
        label_records = records[label_column]
        summary[label_column] = {
            key: mean_and_ci([
                metrics[key] for metrics in label_records
            ], seed + index)
            for index, key in enumerate(SUMMARY_KEYS)
        }
        summary[label_column]["total_pairwise_tp"] = sum(
            metrics["pairwise_tp"] for metrics in label_records
        )
        summary[label_column]["total_pairwise_fp"] = sum(
            metrics["pairwise_fp"] for metrics in label_records
        )
        summary[label_column]["total_pairwise_fn"] = sum(
            metrics["pairwise_fn"] for metrics in label_records
        )
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", choices=("development", "validation"), required=True)
    parser.add_argument("--families", nargs="+")
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    parser.add_argument("--thresholds", nargs="+", type=float, default=[0.3, 0.5, 0.7, 0.9])
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--coverage", type=float)
    parser.add_argument("--borderline-refinement", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--seed", type=int, default=411)
    parser.add_argument("--clustkit-args", default="")
    args = parser.parse_args()
    clustkit_args = args.clustkit_args.split() if args.clustkit_args else None

    family_dirs = sorted(path for path in (args.data / args.split).iterdir() if path.is_dir())
    if args.families:
        requested = set(args.families)
        family_dirs = [path for path in family_dirs if path.name in requested]
        if {path.name for path in family_dirs} != requested:
            raise ValueError("A requested TIGRFAM family is absent")
    if not family_dirs:
        raise ValueError("No TIGRFAM family directories selected")

    failures = []
    for family_dir in family_dirs:
        for threshold in args.thresholds:
            for method in args.methods:
                try:
                    result = run_one(
                        method, family_dir / "sequences.fasta", family_dir / "labels.tsv",
                        args.output / family_dir.name,
                        f"tigrfam_{args.split}/{family_dir.name}", threshold,
                        LABEL_COLUMNS, args.threads, args.borderline_refinement,
                        args.force, False, False, None, 0.8, args.coverage,
                        clustkit_args,
                    )
                    print(json.dumps({"family": family_dir.name, **result}), flush=True)
                except Exception as exc:
                    failures.append({
                        "family": family_dir.name,
                        "method": method,
                        "threshold": threshold,
                        "error": str(exc),
                    })
                    print(json.dumps(failures[-1]), flush=True)

    aggregated = {}
    for threshold in args.thresholds:
        for method in args.methods:
            key = f"{method}/{threshold}"
            run_dir = args.output / family_dirs[0].name / method / str(threshold) / "run.json"
            if run_dir.exists():
                run_metadata = json.loads(run_dir.read_text())
                if run_metadata["status"] == "not_applicable":
                    aggregated[key] = {"status": "not_applicable"}
                    continue
            records = {label: [] for label in LABEL_COLUMNS}
            complete = True
            for family_dir in family_dirs:
                paths = [
                    args.output / family_dir.name / method / str(threshold) /
                    f"metrics_{label}.json" for label in LABEL_COLUMNS
                ]
                if not all(path.exists() for path in paths):
                    complete = False
                    break
                for label, path in zip(LABEL_COLUMNS, paths):
                    records[label].append(json.loads(path.read_text()))
            aggregated[key] = {
                "status": "completed" if complete else "incomplete",
                "num_families": len(records[LABEL_COLUMNS[0]]),
                "metrics": aggregate(records, args.seed) if complete else None,
            }
    write_json(args.output / "summary.json", {
        "split": args.split,
        "families": [path.name for path in family_dirs],
        "methods": args.methods,
        "thresholds": args.thresholds,
        "competitor_coverage": args.coverage,
        "failures": failures,
        "results": aggregated,
    })
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
