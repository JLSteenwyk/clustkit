"""Evaluate clustering partitions against an exhaustive alignment reference."""

import argparse
import json
from pathlib import Path

import numpy as np

from evaluate_annotations import read_representatives
from evaluation import read_assignments, safe_divide


def load_reference(path):
    data = np.load(path, allow_pickle=False)
    ids = list(data["sequence_ids"])
    index = {sequence_id: position for position, sequence_id in enumerate(ids)}
    size = len(ids)
    identities = np.eye(size, dtype=np.float64)
    coverages = np.eye(size, dtype=np.float64)
    scores = np.zeros((size, size), dtype=np.float64)
    pairs = data["pairs"]
    left = pairs[:, 0]
    right = pairs[:, 1]
    for matrix, key in ((identities, "identities"), (coverages, "coverages"), (scores, "scores")):
        matrix[left, right] = data[key]
        matrix[right, left] = data[key]
    return ids, index, identities, coverages, scores


def evaluate_threshold(reference, method, assignments_path, threshold, min_coverage):
    ids, index, identities, coverages, scores = load_reference(reference)
    predicted_by_id = read_assignments(method, assignments_path)
    representatives_by_cluster = read_representatives(method, assignments_path)
    if set(predicted_by_id) != set(ids):
        missing = set(ids) - set(predicted_by_id)
        extra = set(predicted_by_id) - set(ids)
        raise ValueError(
            f"Assignment mismatch: {len(missing)} missing, {len(extra)} unexpected"
        )
    cluster_names = {cluster_id: position for position, cluster_id in enumerate(
        sorted(set(predicted_by_id.values()))
    )}
    labels = np.array([
        cluster_names[predicted_by_id[sequence_id]] for sequence_id in ids
    ])
    representative_ids = [
        representatives_by_cluster[cluster_id]
        for cluster_id in sorted(cluster_names, key=cluster_names.get)
    ]
    representative_indices = np.array([index[value] for value in representative_ids])
    cluster_representatives = np.array([
        index[representatives_by_cluster[predicted_by_id[sequence_id]]]
        for sequence_id in ids
    ])

    eligible = (identities >= threshold) & (coverages >= min_coverage)
    np.fill_diagonal(eligible, False)
    left, right = np.triu_indices(len(ids), 1)
    eligible_pairs = eligible[left, right]
    co_clustered = labels[left] == labels[right]
    tp = int(np.sum(eligible_pairs & co_clustered))
    fp = int(np.sum(~eligible_pairs & co_clustered))
    fn = int(np.sum(eligible_pairs & ~co_clustered))
    tn = int(np.sum(~eligible_pairs & ~co_clustered))
    precision = safe_divide(tp, tp + fp)
    recall = safe_divide(tp, tp + fn)

    distance_errors = 0
    suboptimal_assignments = 0
    assignment_opportunities = 0
    for sequence_position, sequence_id in enumerate(ids):
        assigned = cluster_representatives[sequence_position]
        if assigned == sequence_position:
            continue
        if not eligible[sequence_position, assigned]:
            distance_errors += 1
        eligible_representatives = representative_indices[
            eligible[sequence_position, representative_indices]
        ]
        if not len(eligible_representatives):
            continue
        assignment_opportunities += 1
        best = np.max(identities[sequence_position, eligible_representatives])
        if (not eligible[sequence_position, assigned]) or (
            identities[sequence_position, assigned] < best - 1e-12
        ):
            suboptimal_assignments += 1

    representative_missed = 0
    for position, representative in enumerate(representative_indices):
        others = np.delete(representative_indices, position)
        if len(others) and np.any(eligible[representative, others]):
            representative_missed += 1

    return {
        "method": method,
        "threshold": threshold,
        "min_coverage": min_coverage,
        "num_sequences": len(ids),
        "num_clusters": len(cluster_names),
        "eligible_pairs": int(np.sum(eligible_pairs)),
        "predicted_co_clustered_pairs": int(np.sum(co_clustered)),
        "threshold_tp": tp,
        "threshold_fp": fp,
        "threshold_fn": fn,
        "threshold_tn": tn,
        "within_cluster_precision": precision,
        "eligible_pair_recall": recall,
        "threshold_f1": safe_divide(2 * precision * recall, precision + recall),
        "missed_eligible_pairs": fn,
        "invalid_within_cluster_pairs": fp,
        "representative_distance_errors": distance_errors,
        "representative_distance_error_rate": safe_divide(
            distance_errors, len(ids) - len(representative_indices)
        ),
        "suboptimal_assignments": suboptimal_assignments,
        "suboptimal_assignment_rate": safe_divide(
            suboptimal_assignments, assignment_opportunities
        ),
        "assignment_opportunities": assignment_opportunities,
        "representatives_with_missed_merge": representative_missed,
        "representative_missed_merge_fraction": safe_divide(
            representative_missed, len(representative_indices)
        ),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--method", required=True)
    parser.add_argument("--clusters", type=Path, required=True)
    parser.add_argument("--threshold", type=float, required=True)
    parser.add_argument("--min-coverage", type=float, default=0.8)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    metrics = evaluate_threshold(
        args.reference, args.method, args.clusters, args.threshold, args.min_coverage
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics))


if __name__ == "__main__":
    main()
