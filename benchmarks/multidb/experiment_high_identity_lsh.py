"""Run an isolated high-identity LSH candidate-generation experiment."""

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[2]))

from clustkit import candidates, utils
from clustkit.clustering_mode import resolve_clustering_mode
from clustkit.pipeline import run_pipeline
from evaluate_threshold_fidelity import evaluate_threshold
from evaluation import evaluate_partition, read_assignments, read_truth


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--truth", type=Path)
    parser.add_argument("--label-column", default="family")
    parser.add_argument("--threshold", type=float, default=0.9)
    parser.add_argument("--kmer-size", type=int, default=2)
    parser.add_argument("--num-tables", type=int, default=32)
    parser.add_argument("--num-bands", type=int, default=1)
    parser.add_argument("--min-coverage", type=float, default=0.8)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--ledger", type=Path, required=True)
    args = parser.parse_args()
    if args.reference is None and args.truth is None:
        parser.error("--reference or --truth is required")

    sketch_size, sensitivity = resolve_clustering_mode("balanced", args.threshold)
    config = {
        "input": args.input,
        "output": args.output,
        "threshold": args.threshold,
        "clustering_mode": "balanced",
        "mode": "protein",
        "alignment": "align",
        "sketch_size": sketch_size,
        "kmer_size": args.kmer_size,
        "sensitivity": sensitivity,
        "cluster_method": "auto",
        "representative": "longest",
        "device": "cpu",
        "threads": args.threads,
        "format": "tsv",
    }
    experiment = {
        "name": "high_identity_lsh",
        "kmer_size": args.kmer_size,
        "num_tables": args.num_tables,
        "num_bands": args.num_bands,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "experiment.json").write_text(json.dumps({
        "pipeline": config,
        "experiment": experiment,
    }, indent=2, default=str) + "\n")

    original = utils.auto_lsh_params
    original_candidates = candidates.auto_clustering_lsh_params

    def experimental_params(threshold, method_sensitivity, k=5):
        params = original(threshold, method_sensitivity, k=k)
        if threshold == args.threshold:
            params["num_tables"] = args.num_tables
            params["num_bands"] = args.num_bands
        return params

    utils.auto_lsh_params = experimental_params
    candidates.auto_clustering_lsh_params = experimental_params
    try:
        run_pipeline(config)
    finally:
        utils.auto_lsh_params = original
        candidates.auto_lsh_params = original_candidates

    if args.reference is not None:
        metrics = evaluate_threshold(
            args.reference, "clustkit", args.output / "clusters.tsv",
            args.threshold, args.min_coverage,
        )
        metrics_name = "metrics_threshold.json"
    else:
        truth = read_truth(args.truth, args.label_column)
        predicted = read_assignments("clustkit", args.output / "clusters.tsv")
        metrics = evaluate_partition(
            truth, predicted, "clustkit", args.label_column
        )
        metrics["threshold"] = args.threshold
        metrics_name = f"metrics_{args.label_column}.json"
    (args.output / metrics_name).write_text(
        json.dumps(metrics, indent=2) + "\n"
    )
    entry = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "experiment": experiment,
        "input": str(args.input),
        "reference": str(args.reference) if args.reference else None,
        "truth": str(args.truth) if args.truth else None,
        "threshold": args.threshold,
        "metrics": metrics,
        "decision": "pending_replication",
    }
    args.ledger.parent.mkdir(parents=True, exist_ok=True)
    with args.ledger.open("a") as handle:
        handle.write(json.dumps(entry) + "\n")
    print(json.dumps(metrics))


if __name__ == "__main__":
    main()
