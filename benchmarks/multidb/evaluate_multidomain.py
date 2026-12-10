"""Evaluate exact architectures and domain-level errors in synthetic constructs."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

from evaluation import (
    evaluate_partition,
    pair_count,
    read_assignments,
    safe_divide,
)


def read_constructs(path):
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    required = {
        "sequence_id", "architecture", "left_family", "right_family",
        "left_superfamily", "right_superfamily",
    }
    if not rows or not required.issubset(rows[0]):
        raise ValueError("Invalid multi-domain label table")
    truth = {}
    families = {}
    superfamilies = {}
    for row in rows:
        sequence_id = row["sequence_id"]
        if sequence_id in truth:
            raise ValueError(f"Duplicate construct: {sequence_id}")
        truth[sequence_id] = row["architecture"]
        families[sequence_id] = frozenset(
            (row["left_family"], row["right_family"])
        )
        superfamilies[sequence_id] = frozenset(
            (row["left_superfamily"], row["right_superfamily"])
        )
    return truth, families, superfamilies


def architecture_errors(truth, predicted, families, superfamilies):
    architecture_families = {
        architecture: families[sequence_id]
        for sequence_id, architecture in truth.items()
    }
    architecture_superfamilies = {
        architecture: superfamilies[sequence_id]
        for sequence_id, architecture in truth.items()
    }
    clusters = defaultdict(Counter)
    for sequence_id, architecture in truth.items():
        clusters[predicted[sequence_id]][architecture] += 1

    shared_family = 0
    shared_superfamily_only = 0
    unrelated = 0
    for members in clusters.values():
        architectures = sorted(members)
        for index, left in enumerate(architectures):
            for right in architectures[index + 1:]:
                pairs = members[left] * members[right]
                if architecture_families[left] & architecture_families[right]:
                    shared_family += pairs
                elif architecture_superfamilies[left] & architecture_superfamilies[right]:
                    shared_superfamily_only += pairs
                else:
                    unrelated += pairs
    total = shared_family + shared_superfamily_only + unrelated
    return {
        "cross_architecture_pairs": total,
        "shared_family_false_merge_pairs": shared_family,
        "shared_superfamily_only_false_merge_pairs": shared_superfamily_only,
        "unrelated_false_merge_pairs": unrelated,
        "shared_family_false_merge_fraction": safe_divide(shared_family, total),
        "unrelated_false_merge_fraction": safe_divide(unrelated, total),
    }


def domain_recall(predicted, families):
    occurrences = defaultdict(list)
    for sequence_id, sequence_families in families.items():
        for family in sequence_families:
            occurrences[family].append(sequence_id)
    total_pairs = 0
    recovered_pairs = 0
    per_family = {}
    for family, sequence_ids in occurrences.items():
        cluster_counts = Counter(predicted[sequence_id] for sequence_id in sequence_ids)
        positive = pair_count([len(sequence_ids)])
        recovered = pair_count(cluster_counts.values())
        total_pairs += positive
        recovered_pairs += recovered
        per_family[family] = {
            "num_occurrences": len(sequence_ids),
            "positive_pairs": positive,
            "recovered_pairs": recovered,
            "recall": safe_divide(recovered, positive),
        }
    return {
        "domain_pair_recall": safe_divide(recovered_pairs, total_pairs),
        "domain_family_macro_recall": safe_divide(
            sum(metrics["recall"] for metrics in per_family.values()),
            len(per_family),
        ),
        "domain_positive_pairs": total_pairs,
        "domain_recovered_pairs": recovered_pairs,
        "domain_family_recall": per_family,
    }


def evaluate(path, clusters, method):
    truth, families, superfamilies = read_constructs(path)
    predicted = read_assignments(method, clusters)
    metrics = evaluate_partition(truth, predicted, method, "architecture")
    metrics.update(architecture_errors(truth, predicted, families, superfamilies))
    metrics.update(domain_recall(predicted, families))
    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", required=True)
    parser.add_argument("--truth", type=Path, required=True)
    parser.add_argument("--clusters", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--suite", default="scope_multidomain")
    parser.add_argument("--threshold", type=float)
    args = parser.parse_args()
    metrics = evaluate(args.truth, args.clusters, args.method)
    metrics["suite"] = args.suite
    metrics["threshold"] = args.threshold
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps({
        key: value for key, value in metrics.items()
        if key not in ("family_pairwise", "domain_family_recall")
    }))


if __name__ == "__main__":
    main()
