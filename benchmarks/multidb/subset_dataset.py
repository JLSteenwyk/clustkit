"""Create a deterministic, label-stratified subset of a benchmark dataset."""

import argparse
import csv
import hashlib
import json
import random
import textwrap
from collections import defaultdict
from pathlib import Path

from Bio import SeqIO


def sha256_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--truth", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--label-column", default="family")
    parser.add_argument("--max-labels", type=int, required=True)
    parser.add_argument("--max-per-label", type=int, required=True)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    with args.truth.open(newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        fieldnames = reader.fieldnames
        if not fieldnames or args.label_column not in fieldnames:
            parser.error(f"Truth table lacks {args.label_column!r}")
        rows = list(reader)
    by_id = {row["sequence_id"]: row for row in rows}
    if len(by_id) != len(rows):
        parser.error("Truth table contains duplicate sequence identifiers")

    grouped = defaultdict(list)
    for row in rows:
        grouped[row[args.label_column]].append(row)
    labels = sorted(grouped)
    random.Random(f"{args.seed}:labels").shuffle(labels)
    selected_labels = sorted(labels[:args.max_labels])
    selected_rows = []
    for label in selected_labels:
        members = sorted(grouped[label], key=lambda row: row["sequence_id"])
        random.Random(f"{args.seed}:{label}").shuffle(members)
        selected_rows.extend(members[:args.max_per_label])
    selected_ids = {row["sequence_id"] for row in selected_rows}

    args.output.mkdir(parents=True, exist_ok=True)
    fasta_path = args.output / "sequences.fasta"
    count = 0
    with fasta_path.open("w") as fasta:
        for record in SeqIO.parse(args.input, "fasta"):
            if record.id not in selected_ids:
                continue
            fasta.write(f">{record.id}\n")
            fasta.write("\n".join(textwrap.wrap(str(record.seq), 80)) + "\n")
            count += 1
    if count != len(selected_ids):
        raise ValueError(
            f"FASTA contains {count} selected IDs; expected {len(selected_ids)}"
        )

    labels_path = args.output / "labels.tsv"
    with labels_path.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=fieldnames, delimiter="\t", lineterminator="\n"
        )
        writer.writeheader()
        for row in sorted(selected_rows, key=lambda item: item["sequence_id"]):
            writer.writerow(row)
    metadata = {
        "source_input": str(args.input),
        "source_truth": str(args.truth),
        "source_input_sha256": sha256_file(args.input),
        "source_truth_sha256": sha256_file(args.truth),
        "label_column": args.label_column,
        "max_labels": args.max_labels,
        "max_per_label": args.max_per_label,
        "seed": args.seed,
        "selected_labels": selected_labels,
        "num_sequences": len(selected_rows),
        "fasta_sha256": sha256_file(fasta_path),
        "labels_sha256": sha256_file(labels_path),
    }
    (args.output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps({"num_sequences": count, "num_labels": len(selected_labels)}))


if __name__ == "__main__":
    main()
