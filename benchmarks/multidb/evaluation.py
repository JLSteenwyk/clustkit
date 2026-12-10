"""Evaluate sequence-cluster assignments against a labeled reference partition."""

import argparse
import csv
import json
import re
import warnings
from collections import Counter
from pathlib import Path

from sklearn.metrics import (
    adjusted_mutual_info_score,
    adjusted_rand_score,
    completeness_score,
    homogeneity_score,
    normalized_mutual_info_score,
    v_measure_score,
)


def read_truth(path, label_column="family"):
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        if not reader.fieldnames or "sequence_id" not in reader.fieldnames:
            raise ValueError("Truth table must contain a sequence_id column")
        if label_column not in reader.fieldnames:
            raise ValueError(f"Truth table has no {label_column!r} column")
        truth = {}
        for row in reader:
            sequence_id = row["sequence_id"]
            label = row[label_column]
            if not sequence_id or not label:
                raise ValueError("Sequence identifiers and labels must be nonempty")
            if sequence_id in truth:
                raise ValueError(f"Duplicate truth sequence: {sequence_id}")
            truth[sequence_id] = label
    if not truth:
        raise ValueError("Truth table contains no sequences")
    return truth


def store_assignment(assignments, sequence_id, cluster_id, source):
    if sequence_id in assignments:
        raise ValueError(f"Duplicate assignment for {sequence_id} in {source}")
    assignments[sequence_id] = cluster_id


def read_clustkit(path):
    assignments = {}
    with path.open(newline="") as handle:
        reader = csv.reader(handle, delimiter="\t")
        header = next(reader, None)
        if not header or header[0] != "sequence_id":
            raise ValueError(f"Invalid ClustKIT assignment header in {path}")
        for row in reader:
            if len(row) < 2:
                raise ValueError(f"Incomplete ClustKIT assignment row in {path}")
            store_assignment(assignments, row[0], row[1], path)
    return assignments


def read_cdhit(path):
    assignments = {}
    cluster_id = None
    with path.open() as handle:
        for line in handle:
            if line.startswith(">Cluster"):
                cluster_id = line[1:].strip()
                continue
            match = re.search(r">([^\s]+)", line)
            if match:
                if cluster_id is None:
                    raise ValueError(f"CD-HIT member precedes a cluster in {path}")
                sequence_id = match.group(1).removesuffix("...")
                store_assignment(assignments, sequence_id, cluster_id, path)
    return assignments


def read_mmseqs(path):
    assignments = {}
    with path.open(newline="") as handle:
        reader = csv.reader(handle, delimiter="\t")
        for row in reader:
            if len(row) < 2:
                raise ValueError(f"Incomplete MMseqs assignment row in {path}")
            store_assignment(assignments, row[1], row[0], path)
    return assignments


def read_assignments(method, path):
    readers = {
        "clustkit": read_clustkit,
        "cd-hit": read_cdhit,
        "linclust": read_mmseqs,
        "mmseqs2": read_mmseqs,
    }
    if method not in readers:
        raise ValueError(f"Unsupported method: {method}")
    return readers[method](path)


def pair_count(counts):
    return sum(count * (count - 1) // 2 for count in counts)


def safe_divide(numerator, denominator):
    return numerator / denominator if denominator else 0.0


def f1_score(precision, recall):
    return safe_divide(2 * precision * recall, precision + recall)


def partition_metrics(expected, observed):
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="The number of unique classes is greater than 50%.*",
            category=UserWarning,
        )
        return {
            "family_ari": adjusted_rand_score(expected, observed),
            "family_ami": adjusted_mutual_info_score(expected, observed),
            "family_nmi": normalized_mutual_info_score(expected, observed),
            "homogeneity": homogeneity_score(expected, observed),
            "completeness": completeness_score(expected, observed),
            "v_measure": v_measure_score(expected, observed),
        }


def evaluate_partition(truth, predicted, method, label_column="family"):
    if set(predicted) != set(truth):
        missing = set(truth) - set(predicted)
        extra = set(predicted) - set(truth)
        raise ValueError(
            f"Assignment mismatch: {len(missing)} missing, {len(extra)} unexpected"
        )

    sequence_ids = list(truth)
    expected = [truth[sequence_id] for sequence_id in sequence_ids]
    observed = [predicted[sequence_id] for sequence_id in sequence_ids]
    family_counts = Counter(expected)
    cluster_counts = Counter(observed)
    joint_counts = Counter(zip(expected, observed))
    positive_pairs = pair_count(family_counts.values())
    predicted_pairs = pair_count(cluster_counts.values())
    true_positive = pair_count(joint_counts.values())
    false_positive = predicted_pairs - true_positive
    false_negative = positive_pairs - true_positive
    total_pairs = len(sequence_ids) * (len(sequence_ids) - 1) // 2
    true_negative = total_pairs - true_positive - false_positive - false_negative
    precision = safe_divide(true_positive, predicted_pairs)
    recall = safe_divide(true_positive, positive_pairs)

    family_pairwise = {}
    for family, family_size in family_counts.items():
        family_tp = pair_count(
            count for (expected_family, _), count in joint_counts.items()
            if expected_family == family
        )
        family_positive = family_size * (family_size - 1) // 2
        family_fp = 0
        for (expected_family, cluster_id), count in joint_counts.items():
            if expected_family == family:
                family_fp += count * (cluster_counts[cluster_id] - count)
        family_fn = family_positive - family_tp
        family_precision = safe_divide(family_tp, family_tp + family_fp)
        family_recall = safe_divide(family_tp, family_positive)
        family_pairwise[family] = {
            "num_sequences": family_size,
            "tp": family_tp,
            "fp": family_fp,
            "fn": family_fn,
            "precision": family_precision,
            "recall": family_recall,
            "f1": f1_score(family_precision, family_recall),
        }

    num_families = len(family_pairwise)
    return {
        "method": method,
        "label_column": label_column,
        "num_sequences": len(sequence_ids),
        "num_families": num_families,
        "num_clusters": len(cluster_counts),
        "num_singletons": sum(count == 1 for count in cluster_counts.values()),
        **partition_metrics(expected, observed),
        "pairwise_tp": true_positive,
        "pairwise_fp": false_positive,
        "pairwise_fn": false_negative,
        "pairwise_tn": true_negative,
        "pairwise_precision": precision,
        "pairwise_recall": recall,
        "pairwise_f1": f1_score(precision, recall),
        "family_macro_precision": safe_divide(
            sum(metrics["precision"] for metrics in family_pairwise.values()),
            num_families,
        ),
        "family_macro_recall": safe_divide(
            sum(metrics["recall"] for metrics in family_pairwise.values()),
            num_families,
        ),
        "family_macro_f1": safe_divide(
            sum(metrics["f1"] for metrics in family_pairwise.values()),
            num_families,
        ),
        "false_merge_pairs": false_positive,
        "false_split_pairs": false_negative,
        "family_pairwise": family_pairwise,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", required=True)
    parser.add_argument("--truth", type=Path, required=True)
    parser.add_argument("--label-column", default="family")
    parser.add_argument("--clusters", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--suite")
    parser.add_argument("--threshold")
    args = parser.parse_args()

    truth = read_truth(args.truth, args.label_column)
    predicted = read_assignments(args.method, args.clusters)
    metrics = evaluate_partition(truth, predicted, args.method, args.label_column)
    metrics["suite"] = args.suite
    metrics["threshold"] = float(args.threshold) if args.threshold is not None else None
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps({key: value for key, value in metrics.items() if key != "family_pairwise"}))


if __name__ == "__main__":
    main()
