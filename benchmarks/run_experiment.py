"""Run a configurable ClustKIT experiment without changing benchmark labels."""

import argparse
import json
from pathlib import Path

from clustkit.clustering_mode import resolve_clustering_mode
from clustkit.pipeline import run_pipeline


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threshold", type=float, required=True)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--overrides", default="{}")
    args = parser.parse_args()

    sketch_size, sensitivity = resolve_clustering_mode("balanced", args.threshold)
    config = {
        "input": args.data / "pfam.fasta",
        "output": args.output,
        "threshold": args.threshold,
        "clustering_mode": "balanced",
        "mode": "protein",
        "alignment": "align",
        "sketch_size": sketch_size,
        "kmer_size": 5,
        "sensitivity": sensitivity,
        "cluster_method": "leiden",
        "representative": "longest",
        "device": "cpu",
        "threads": args.threads,
        "format": "tsv",
    }
    overrides = json.loads(args.overrides)
    config.update(overrides)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "experiment.json").write_text(json.dumps(config, indent=2, default=str) + "\n")
    run_pipeline(config)


if __name__ == "__main__":
    main()
