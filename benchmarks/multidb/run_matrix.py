"""Run a reproducible clustering-method matrix and evaluate every assignment."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from evaluation import evaluate_partition, read_assignments, read_truth
from evaluate_multidomain import evaluate as evaluate_multidomain
from evaluate_annotations import (
    evaluate_annotations,
    read_annotations,
    read_representatives,
)
from evaluate_threshold_fidelity import evaluate_threshold

METHODS = ("clustkit", "cd-hit", "linclust", "mmseqs2")
CDHIT = Path(__file__).parents[1] / "tools" / "cdhit" / "cd-hit"
CLUSTKIT_ENTRYPOINT = "from clustkit.cli import app; app()"


def cdhit_word_length(threshold):
    if threshold >= 0.7:
        return 5
    if threshold >= 0.6:
        return 4
    if threshold >= 0.5:
        return 3
    if threshold >= 0.4:
        return 2
    return None


def command_for(method, input_path, output, threshold, threads, borderline, coverage=None,
                clustkit_args=None):
    if method == "clustkit":
        command = [
            sys.executable, "-c", CLUSTKIT_ENTRYPOINT,
            "--input", str(input_path),
            "--output", str(output),
            "--threshold", str(threshold),
            "--threads", str(threads),
        ]
        if borderline:
            command.append("--borderline-refinement")
        if clustkit_args:
            command.extend(clustkit_args)
        return command, output / "clusters.tsv"
    if method == "cd-hit":
        command = [
            str(CDHIT), "-i", str(input_path), "-o", str(output / "result"),
            "-c", str(threshold), "-n", str(cdhit_word_length(threshold)),
            "-T", str(threads), "-M", "0", "-d", "0",
        ]
        if coverage is not None:
            command.extend(["-aS", str(coverage), "-aL", str(coverage)])
        return command, output / "result.clstr"
    if method in ("linclust", "mmseqs2"):
        workflow = "easy-linclust" if method == "linclust" else "easy-cluster"
        prefix = output / "result"
        command = [
            "mmseqs", workflow, str(input_path), str(prefix), str(output / "tmp"),
            "--min-seq-id", str(threshold), "--threads", str(threads),
        ]
        if coverage is not None:
            command.extend(["--cov-mode", "0", "-c", str(coverage)])
        return command, output / "result_cluster.tsv"
    raise ValueError(f"Unsupported method: {method}")


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def run_one(method, input_path, truth_path, output, suite, threshold, label_columns,
            threads, borderline, force, multidomain, annotation_consistency,
            threshold_reference, min_coverage, coverage=None, clustkit_args=None):
    run_dir = output / method / str(threshold)
    run_dir.mkdir(parents=True, exist_ok=True)
    metadata_path = run_dir / "run.json"
    if method == "cd-hit" and cdhit_word_length(threshold) is None:
        write_json(metadata_path, {
            "method": method,
            "suite": suite,
            "threshold": threshold,
            "input": str(input_path),
            "truth": str(truth_path),
            "status": "not_applicable",
            "reason": "Standard CD-HIT protein clustering supports thresholds >= 0.4",
        })
        return {"method": method, "threshold": threshold, "status": "not_applicable"}

    expected_outputs = [metadata_path] + [
        run_dir / f"metrics_{label}.json" for label in label_columns
    ]
    if multidomain:
        expected_outputs.append(run_dir / "metrics_multidomain.json")
    if annotation_consistency:
        expected_outputs.append(run_dir / "metrics_annotations.json")
    if threshold_reference is not None:
        expected_outputs.append(run_dir / "metrics_threshold.json")
    if not force and all(path.exists() for path in expected_outputs):
        metadata = json.loads(metadata_path.read_text())
        if metadata.get("status") == "completed":
            return {
                "method": method,
                "threshold": threshold,
                "status": "completed",
                "cached": True,
            }

    command, assignments_path = command_for(
        method, input_path.resolve(), run_dir.resolve(), threshold, threads, borderline,
        coverage, clustkit_args,
    )
    repository_root = Path(__file__).parents[2].resolve()
    clustkit_source = Path(os.environ.get(
        "CLUSTKIT_BENCHMARK_SOURCE", str(repository_root)
    )).resolve()
    metadata = {
        "method": method,
        "suite": suite,
        "threshold": threshold,
        "input": str(input_path),
        "truth": str(truth_path),
        "label_columns": list(label_columns),
        "command": command,
        "clustkit_source": str(clustkit_source) if method == "clustkit" else None,
        "borderline_refinement": borderline if method == "clustkit" else None,
        "multidomain": multidomain,
        "annotation_consistency": annotation_consistency,
        "threshold_reference": str(threshold_reference) if threshold_reference else None,
        "min_coverage": min_coverage,
        "competitor_coverage": coverage,
        "clustkit_extra_args": list(clustkit_args) if (method == "clustkit" and clustkit_args) else None,
        "clustkit_coverage_semantics": (
            "local-SW identity = identical residues / shorter sequence length; "
            "pairs accepted only when the alignment spans >= 80% (threshold < 0.5) "
            "or >= 70% (threshold >= 0.5) of both sequences and, for shorter "
            "sequences < 60 residues, scores >= 20 bits; between 50% and 90% "
            "identity connected components of more than 100 members are refined "
            "with Leiden only when within-part identity exceeds the threshold by "
            ">= 30% of the remaining range and the between-part identity by "
            ">= 0.08; parts of >= 20 members with within-part identity excess "
            ">= 40% are peeled from components that fail that test (remainder "
            "partitioned with Leiden), components with >= 25% of members having a "
            ">= 90%-identical neighbour are split anyway, and parts > 100 members "
            "are re-examined up to 2 levels; k-mer candidates beyond the 256 budget "
            "are kept up to 1024 at >= 0.5 identity when their diagonal score reaches "
            "8 hits (no extension below 0.5), frequency filter at the 99.9th percentile "
            "(round-7 defaults)"
            if method == "clustkit" else None
        ),
        "status": "running",
    }
    write_json(metadata_path, metadata)
    started = time.perf_counter()
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(clustkit_source)
    completed = subprocess.run(
        command,
        text=True,
        capture_output=True,
        cwd=clustkit_source if method == "clustkit" else repository_root,
        env=environment,
    )
    elapsed = time.perf_counter() - started
    (run_dir / "stdout.log").write_text(completed.stdout)
    (run_dir / "stderr.log").write_text(completed.stderr)
    metadata["runtime_seconds"] = elapsed
    if completed.returncode:
        metadata["status"] = "failed"
        metadata["returncode"] = completed.returncode
        write_json(metadata_path, metadata)
        raise RuntimeError(
            f"{method} failed at {threshold} with exit code {completed.returncode}; "
            f"see {run_dir / 'stderr.log'}"
        )
    if not assignments_path.exists():
        metadata["status"] = "failed"
        metadata["reason"] = "Expected assignment output was not created"
        write_json(metadata_path, metadata)
        raise RuntimeError(f"Missing assignments: {assignments_path}")

    predicted = read_assignments(method, assignments_path)
    for label_column in label_columns:
        truth = read_truth(truth_path, label_column)
        metrics = evaluate_partition(truth, predicted, method, label_column)
        metrics["suite"] = suite
        metrics["threshold"] = threshold
        write_json(run_dir / f"metrics_{label_column}.json", metrics)
    if multidomain:
        metrics = evaluate_multidomain(truth_path, assignments_path, method)
        metrics["suite"] = suite
        metrics["threshold"] = threshold
        write_json(run_dir / "metrics_multidomain.json", metrics)
    if annotation_consistency:
        metrics = evaluate_annotations(
            read_annotations(truth_path), predicted,
            read_representatives(method, assignments_path),
        )
        metrics.update({"method": method, "suite": suite, "threshold": threshold})
        write_json(run_dir / "metrics_annotations.json", metrics)
    if threshold_reference is not None:
        metrics = evaluate_threshold(
            threshold_reference, method, assignments_path, threshold, min_coverage
        )
        metrics["suite"] = suite
        write_json(run_dir / "metrics_threshold.json", metrics)
    metadata["status"] = "completed"
    metadata["assignments_sha256"] = hashlib.sha256(
        assignments_path.read_bytes()
    ).hexdigest()
    write_json(metadata_path, metadata)
    return {
        "method": method,
        "threshold": threshold,
        "status": "completed",
        "runtime_seconds": elapsed,
    }


def collect_existing_results(output, input_path, truth_path):
    results = []
    for method in METHODS:
        method_dir = output / method
        if not method_dir.exists():
            continue
        run_dirs = sorted(
            (path for path in method_dir.iterdir() if path.is_dir()),
            key=lambda path: float(path.name),
        )
        for run_dir in run_dirs:
            metadata_path = run_dir / "run.json"
            if not metadata_path.exists():
                continue
            metadata = json.loads(metadata_path.read_text())
            if metadata.get("input") != str(input_path):
                continue
            if metadata.get("truth") != str(truth_path):
                continue
            results.append({
                "method": method,
                "threshold": metadata["threshold"],
                "status": metadata["status"],
                "runtime_seconds": metadata.get("runtime_seconds"),
            })
    return results


def tool_versions():
    mmseqs = subprocess.run(
        ["mmseqs", "version"], text=True, capture_output=True, check=True
    ).stdout.strip()
    cdhit_help = subprocess.run(
        [str(CDHIT), "-h"], text=True, capture_output=True
    )
    cdhit_output = (cdhit_help.stdout + cdhit_help.stderr).strip()
    cdhit = cdhit_output.splitlines()[0].strip()
    return {"mmseqs2": mmseqs, "cd-hit": cdhit, "python": sys.version}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--truth", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--suite", required=True)
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    parser.add_argument(
        "--thresholds", nargs="+", type=float, default=[0.3, 0.5, 0.7, 0.9]
    )
    parser.add_argument("--label-columns", nargs="+", default=["family"])
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--borderline-refinement", action="store_true")
    parser.add_argument("--multidomain", action="store_true")
    parser.add_argument("--annotation-consistency", action="store_true")
    parser.add_argument("--threshold-reference", type=Path)
    parser.add_argument("--min-coverage", type=float, default=0.8)
    parser.add_argument("--coverage", type=float)
    parser.add_argument("--force", action="store_true")
    parser.add_argument(
        "--clustkit-args", default="",
        help="Extra ClustKIT CLI arguments for experiments, e.g. '--cluster-method refined'",
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    clustkit_args = args.clustkit_args.split() if args.clustkit_args else None

    results = []
    failures = []
    for threshold in args.thresholds:
        for method in args.methods:
            try:
                result = run_one(
                    method, args.input, args.truth, args.output, args.suite,
                    threshold, args.label_columns, args.threads,
                    args.borderline_refinement, args.force, args.multidomain,
                    args.annotation_consistency, args.threshold_reference,
                    args.min_coverage, args.coverage, clustkit_args,
                )
                results.append(result)
                print(json.dumps(result), flush=True)
            except Exception as exc:
                failure = {
                    "method": method,
                    "threshold": threshold,
                    "status": "failed",
                    "error": str(exc),
                }
                failures.append(failure)
                results.append(failure)
                print(json.dumps(failure), flush=True)
    write_json(args.output / "summary.json", {
        "suite": args.suite,
        "input": str(args.input),
        "truth": str(args.truth),
        "label_columns": args.label_columns,
        "multidomain": args.multidomain,
        "annotation_consistency": args.annotation_consistency,
        "threshold_reference": (
            str(args.threshold_reference) if args.threshold_reference else None
        ),
        "min_coverage": args.min_coverage,
        "competitor_coverage": args.coverage,
        "thresholds": args.thresholds,
        "tool_versions": tool_versions(),
        "results": collect_existing_results(args.output, args.input, args.truth),
    })
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
