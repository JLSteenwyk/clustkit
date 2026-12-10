"""Run a configurable ClustKIT development experiment and append its metrics."""

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[2]))

from clustkit.clustering_mode import resolve_clustering_mode
from clustkit.pipeline import run_pipeline
from evaluate_annotations import (
    evaluate_annotations,
    read_annotations,
    read_representatives,
)
from evaluate_multidomain import evaluate as evaluate_multidomain
from evaluate_threshold_fidelity import evaluate_threshold
from evaluation import evaluate_partition, read_assignments, read_truth


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--truth", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--ledger", type=Path, required=True)
    parser.add_argument("--threshold", type=float, required=True)
    parser.add_argument("--label-column", default="family")
    parser.add_argument("--overrides", default="{}")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--multidomain", action="store_true")
    parser.add_argument("--annotation-consistency", action="store_true")
    parser.add_argument("--threshold-reference", type=Path)
    parser.add_argument("--min-coverage", type=float, default=0.8)
    args = parser.parse_args()

    sketch_size, sensitivity = resolve_clustering_mode("balanced", args.threshold)
    config = {
        "input": args.input,
        "output": args.output,
        "threshold": args.threshold,
        "clustering_mode": "balanced",
        "mode": "protein",
        "alignment": "align",
        "sketch_size": sketch_size,
        "kmer_size": 5,
        "sensitivity": sensitivity,
        "cluster_method": "auto",
        "representative": "longest",
        "device": "cpu",
        "threads": args.threads,
        "format": "tsv",
    }
    overrides = json.loads(args.overrides)
    config.update(overrides)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "experiment.json").write_text(json.dumps({
        "name": args.name,
        "config": config,
    }, indent=2, default=str) + "\n")
    run_pipeline(config)
    clusters = args.output / "clusters.tsv"

    if args.threshold_reference:
        metrics = evaluate_threshold(
            args.threshold_reference, "clustkit", clusters,
            args.threshold, args.min_coverage,
        )
    elif args.multidomain:
        metrics = evaluate_multidomain(args.truth, clusters, "clustkit")
    elif args.annotation_consistency:
        metrics = evaluate_annotations(
            read_annotations(args.truth),
            read_assignments("clustkit", clusters),
            read_representatives("clustkit", clusters),
        )
    else:
        metrics = evaluate_partition(
            read_truth(args.truth, args.label_column),
            read_assignments("clustkit", clusters),
            "clustkit", args.label_column,
        )
    metrics["threshold"] = args.threshold
    (args.output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    entry = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "experiment": {"name": args.name, "overrides": overrides},
        "input": str(args.input),
        "truth": str(args.truth),
        "threshold": args.threshold,
        "metrics": metrics,
        "decision": "pending_replication",
    }
    args.ledger.parent.mkdir(parents=True, exist_ok=True)
    with args.ledger.open("a") as handle:
        handle.write(json.dumps(entry) + "\n")
    print(json.dumps({
        key: value for key, value in metrics.items()
        if key not in ("family_pairwise", "domain_family_recall")
    }))


if __name__ == "__main__":
    main()
