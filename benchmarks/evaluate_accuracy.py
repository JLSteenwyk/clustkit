"""Evaluate protein-family clustering accuracy without performance measurements."""

import argparse
import json
import re
from collections import Counter
from pathlib import Path

from sklearn.metrics import (
    adjusted_rand_score,
    completeness_score,
    homogeneity_score,
)


def read_truth(path):
    truth = {}
    with path.open() as handle:
        next(handle)
        for line in handle:
            sequence_id, family = line.rstrip().split("\t")
            truth[sequence_id] = family
    return truth


def read_clustkit(path):
    assignments = {}
    with path.open() as handle:
        next(handle)
        for line in handle:
            sequence_id, cluster_id, _ = line.rstrip().split("\t")
            assignments[sequence_id] = cluster_id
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
                sequence_id = match.group(1).removesuffix("...")
                assignments[sequence_id] = cluster_id
    return assignments


def read_mmseqs(path):
    assignments = {}
    with path.open() as handle:
        for line in handle:
            representative, member = line.rstrip().split("\t")[:2]
            assignments[member] = representative
    return assignments


def pair_count(counts):
    return sum(count * (count - 1) // 2 for count in counts)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", required=True)
    parser.add_argument("--threshold", required=True)
    parser.add_argument("--truth", type=Path, required=True)
    parser.add_argument("--clusters", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    readers = {
        "clustkit": read_clustkit,
        "cd-hit": read_cdhit,
        "linclust": read_mmseqs,
        "mmseqs2": read_mmseqs,
    }
    truth = read_truth(args.truth)
    predicted = readers[args.method](args.clusters)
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
    precision = true_positive / predicted_pairs if predicted_pairs else 0.0
    recall = true_positive / positive_pairs if positive_pairs else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )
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
        family_precision = (
            family_tp / (family_tp + family_fp)
            if family_tp + family_fp
            else 0.0
        )
        family_recall = family_tp / family_positive if family_positive else 0.0
        family_f1 = (
            2 * family_precision * family_recall
            / (family_precision + family_recall)
            if family_precision + family_recall
            else 0.0
        )
        family_pairwise[family] = {
            "tp": family_tp,
            "fp": family_fp,
            "fn": family_fn,
            "precision": family_precision,
            "recall": family_recall,
            "f1": family_f1,
        }
    metrics = {
        "method": args.method,
        "threshold": float(args.threshold),
        "num_sequences": len(sequence_ids),
        "num_clusters": len(cluster_counts),
        "num_singletons": sum(count == 1 for count in cluster_counts.values()),
        "family_ari": adjusted_rand_score(expected, observed),
        "homogeneity": homogeneity_score(expected, observed),
        "completeness": completeness_score(expected, observed),
        "pairwise_tp": true_positive,
        "pairwise_fp": false_positive,
        "pairwise_fn": false_negative,
        "pairwise_tn": true_negative,
        "pairwise_precision": precision,
        "pairwise_recall": recall,
        "pairwise_f1": f1,
        "false_merge_pairs": false_positive,
        "false_split_pairs": false_negative,
        "family_pairwise": family_pairwise,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics))


if __name__ == "__main__":
    main()
