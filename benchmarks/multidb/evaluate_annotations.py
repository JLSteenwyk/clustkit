"""Evaluate representative-to-member Pfam and GO annotation consistency."""

import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path

from evaluation import read_assignments, safe_divide


def split_labels(value):
    return frozenset(item for item in value.split(";") if item)


def read_annotations(path):
    annotations = {}
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        required = {"sequence_id", "pfam_ids", "go_mf_all", "go_mf_experimental"}
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError("Swiss-Prot label table lacks required columns")
        for row in reader:
            sequence_id = row["sequence_id"]
            if sequence_id in annotations:
                raise ValueError(f"Duplicate annotation: {sequence_id}")
            annotations[sequence_id] = {
                key: split_labels(row[key])
                for key in ("pfam_ids", "go_mf_all", "go_mf_experimental")
            }
    return annotations


def read_representatives(method, path):
    representatives = {}
    if method == "clustkit":
        with path.open(newline="") as handle:
            for row in csv.DictReader(handle, delimiter="\t"):
                if row["is_representative"].lower() == "true":
                    cluster_id = row["cluster_id"]
                    if cluster_id in representatives:
                        raise ValueError(f"Multiple representatives for cluster {cluster_id}")
                    representatives[cluster_id] = row["sequence_id"]
    elif method == "cd-hit":
        cluster_id = None
        with path.open() as handle:
            for line in handle:
                if line.startswith(">Cluster"):
                    cluster_id = line[1:].strip()
                    continue
                match = re.search(r">([^\s]+)", line)
                if match and line.rstrip().endswith("*"):
                    if cluster_id in representatives:
                        raise ValueError(f"Multiple representatives for cluster {cluster_id}")
                    representatives[cluster_id] = match.group(1).removesuffix("...")
    elif method in ("linclust", "mmseqs2"):
        with path.open(newline="") as handle:
            for row in csv.reader(handle, delimiter="\t"):
                if len(row) >= 2 and row[0] in representatives and representatives[row[0]] != row[0]:
                    raise ValueError(f"Inconsistent representative {row[0]}")
                if len(row) >= 2:
                    representatives[row[0]] = row[0]
    else:
        raise ValueError(f"Unsupported method: {method}")
    return representatives


def jaccard(left, right):
    union = left | right
    if not union:
        return None
    return len(left & right) / len(union)


def summarize_scores(cluster_scores, comparison_scores):
    return {
        "member_mean": safe_divide(sum(comparison_scores), len(comparison_scores)),
        "mean_of_cluster_means": safe_divide(
            sum(scores["mean"] for scores in cluster_scores), len(cluster_scores)
        ),
        "mean_of_cluster_worst": safe_divide(
            sum(scores["worst"] for scores in cluster_scores), len(cluster_scores)
        ),
        "num_comparisons": len(comparison_scores),
        "num_clusters": len(cluster_scores),
    }


def evaluate_annotations(annotations, predicted, representatives):
    if set(predicted) != set(annotations):
        missing = set(annotations) - set(predicted)
        extra = set(predicted) - set(annotations)
        raise ValueError(
            f"Assignment mismatch: {len(missing)} missing, {len(extra)} unexpected"
        )
    clusters = defaultdict(list)
    for sequence_id, cluster_id in predicted.items():
        clusters[cluster_id].append(sequence_id)
    if set(clusters) != set(representatives):
        raise ValueError("Representative and predicted cluster IDs differ")

    score_types = (
        "pfam_exact", "pfam_jaccard", "go_all_jaccard", "go_experimental_jaccard"
    )
    cluster_scores = {key: [] for key in score_types}
    comparison_scores = {key: [] for key in score_types}
    excluded_empty_experimental = 0
    for cluster_id, members in clusters.items():
        representative = representatives[cluster_id]
        if representative not in members:
            raise ValueError(f"Representative {representative} is absent from its cluster")
        representative_annotations = annotations[representative]
        scores = defaultdict(list)
        for member in members:
            if member == representative:
                continue
            member_annotations = annotations[member]
            scores["pfam_exact"].append(float(
                representative_annotations["pfam_ids"] == member_annotations["pfam_ids"]
            ))
            scores["pfam_jaccard"].append(jaccard(
                representative_annotations["pfam_ids"], member_annotations["pfam_ids"]
            ))
            scores["go_all_jaccard"].append(jaccard(
                representative_annotations["go_mf_all"], member_annotations["go_mf_all"]
            ))
            experimental = jaccard(
                representative_annotations["go_mf_experimental"],
                member_annotations["go_mf_experimental"],
            )
            if experimental is None:
                excluded_empty_experimental += 1
            else:
                scores["go_experimental_jaccard"].append(experimental)
        for score_type in score_types:
            values = scores[score_type]
            if not values:
                continue
            if any(value is None for value in values):
                raise ValueError(f"Unexpected empty {score_type} comparison")
            cluster_scores[score_type].append({
                "cluster_id": cluster_id,
                "mean": sum(values) / len(values),
                "worst": min(values),
            })
            comparison_scores[score_type].extend(values)

    metrics = {
        score_type: summarize_scores(
            cluster_scores[score_type], comparison_scores[score_type]
        )
        for score_type in score_types
    }
    metrics["num_input_sequences"] = len(annotations)
    metrics["num_input_clusters"] = len(clusters)
    metrics["excluded_empty_experimental_comparisons"] = excluded_empty_experimental
    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", required=True)
    parser.add_argument("--truth", type=Path, required=True)
    parser.add_argument("--clusters", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--suite", default="swissprot")
    parser.add_argument("--threshold", type=float)
    args = parser.parse_args()
    annotations = read_annotations(args.truth)
    predicted = read_assignments(args.method, args.clusters)
    representatives = read_representatives(args.method, args.clusters)
    metrics = evaluate_annotations(annotations, predicted, representatives)
    metrics.update({
        "method": args.method,
        "suite": args.suite,
        "threshold": args.threshold,
    })
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics))


if __name__ == "__main__":
    main()
