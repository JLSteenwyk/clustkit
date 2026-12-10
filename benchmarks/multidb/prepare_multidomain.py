"""Generate SCOP-derived two-domain architecture stress-test datasets."""

import argparse
import csv
import hashlib
import itertools
import json
import random
import statistics
import textwrap
from collections import defaultdict
from pathlib import Path

from Bio import SeqIO


def sha256_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def domain_length_is_valid(left, right, max_domain_fraction):
    total = len(left) + len(right)
    return max(len(left), len(right)) / total <= max_domain_fraction


def read_source(fasta_path, labels_path, min_family_size):
    with labels_path.open(newline="") as handle:
        labels = {
            row["sequence_id"]: row
            for row in csv.DictReader(handle, delimiter="\t")
        }
    sequences = {}
    for record in SeqIO.parse(fasta_path, "fasta"):
        if record.id in labels:
            sequences[record.id] = str(record.seq).upper()
    families = defaultdict(list)
    for sequence_id, sequence in sequences.items():
        families[labels[sequence_id]["family"]].append(sequence_id)
    eligible = {
        family: sorted(members)
        for family, members in families.items()
        if len(members) >= min_family_size
    }
    return labels, sequences, eligible


def valid_constructs(left_family, right_family, eligible, labels, sequences,
                     max_domain_fraction, replicates, rng):
    left_label = labels[eligible[left_family][0]]
    right_label = labels[eligible[right_family][0]]
    if left_label["superfamily"] == right_label["superfamily"]:
        return []
    pairs = list(itertools.product(eligible[left_family], eligible[right_family]))
    rng.shuffle(pairs)
    constructs = []
    for left_id, right_id in pairs:
        left = sequences[left_id]
        right = sequences[right_id]
        if not domain_length_is_valid(left, right, max_domain_fraction):
            continue
        constructs.append((left_id, right_id, left + right))
        if len(constructs) == replicates:
            return constructs
    return []


def generate(labels, sequences, eligible, num_triplets, replicates,
             max_domain_fraction, seed, split):
    family_names = sorted(eligible)
    rng = random.Random(seed)
    rng.shuffle(family_names)
    records = []
    selected_triplets = []
    skipped_triplets = 0
    for offset in range(0, len(family_names) - 2, 3):
        triplet = family_names[offset:offset + 3]
        architecture_constructs = {}
        triplet_rng = random.Random(f"{seed}:{offset}:{':'.join(triplet)}")
        for left, right in itertools.combinations(sorted(triplet), 2):
            constructs = valid_constructs(
                left, right, eligible, labels, sequences,
                max_domain_fraction, replicates, triplet_rng,
            )
            if not constructs:
                break
            architecture_constructs[(left, right)] = constructs
        if len(architecture_constructs) != 3:
            skipped_triplets += 1
            continue
        triplet_index = len(selected_triplets)
        selected_triplets.append(triplet)
        for (left, right), constructs in architecture_constructs.items():
            left_label = labels[eligible[left][0]]
            right_label = labels[eligible[right][0]]
            architecture = f"{left}|{right}"
            for replicate, (left_id, right_id, sequence) in enumerate(constructs):
                records.append({
                    "sequence_id": (
                        f"{split}_{triplet_index:04d}_{architecture.replace('.', '-')}_"
                        f"{replicate:03d}"
                    ),
                    "architecture": architecture,
                    "left_family": left,
                    "right_family": right,
                    "left_superfamily": left_label["superfamily"],
                    "right_superfamily": right_label["superfamily"],
                    "left_source_id": left_id,
                    "right_source_id": right_id,
                    "sequence": sequence,
                })
        if len(selected_triplets) == num_triplets:
            break
    if len(selected_triplets) != num_triplets:
        raise RuntimeError(
            f"Requested {num_triplets} valid family triplets but found "
            f"{len(selected_triplets)}; reduce --num-triplets or --replicates"
        )
    return records, selected_triplets, skipped_triplets


def write_dataset(output, records, metadata):
    output.mkdir(parents=True, exist_ok=True)
    fasta_path = output / "sequences.fasta"
    labels_path = output / "labels.tsv"
    fieldnames = [
        "sequence_id", "architecture", "left_family", "right_family",
        "left_superfamily", "right_superfamily", "left_source_id", "right_source_id",
    ]
    with fasta_path.open("w") as fasta, labels_path.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=fieldnames, delimiter="\t", lineterminator="\n"
        )
        writer.writeheader()
        for record in records:
            fasta.write(f">{record['sequence_id']}\n")
            fasta.write("\n".join(textwrap.wrap(record["sequence"], 80)) + "\n")
            writer.writerow({key: record[key] for key in fieldnames})
    lengths = [len(record["sequence"]) for record in records]
    metadata.update({
        "num_sequences": len(records),
        "num_architectures": len({record["architecture"] for record in records}),
        "num_constituent_families": len({
            family
            for record in records
            for family in (record["left_family"], record["right_family"])
        }),
        "length_min": min(lengths),
        "length_median": statistics.median(lengths),
        "length_max": max(lengths),
        "fasta_sha256": sha256_file(fasta_path),
        "labels_sha256": sha256_file(labels_path),
    })
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--truth", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", choices=("development", "validation"), required=True)
    parser.add_argument("--num-triplets", type=int, default=30)
    parser.add_argument("--replicates", type=int, default=20)
    parser.add_argument("--min-family-size", type=int, default=5)
    parser.add_argument("--max-domain-fraction", type=float, default=0.8)
    parser.add_argument("--seed", type=int, default=208)
    args = parser.parse_args()
    if min(args.num_triplets, args.replicates, args.min_family_size) < 1:
        parser.error("Dataset sizes must be positive")
    if not 0.5 <= args.max_domain_fraction <= 1:
        parser.error("--max-domain-fraction must be between 0.5 and 1")

    labels, sequences, eligible = read_source(
        args.input, args.truth, args.min_family_size
    )
    records, triplets, skipped = generate(
        labels, sequences, eligible, args.num_triplets, args.replicates,
        args.max_domain_fraction, args.seed, args.split,
    )
    metadata = {
        "source_input": str(args.input),
        "source_truth": str(args.truth),
        "source_input_sha256": sha256_file(args.input),
        "source_truth_sha256": sha256_file(args.truth),
        "split": args.split,
        "parameters": {
            "num_triplets": args.num_triplets,
            "replicates": args.replicates,
            "min_family_size": args.min_family_size,
            "max_domain_fraction": args.max_domain_fraction,
            "seed": args.seed,
            "different_superfamilies_required": True,
            "linker": None,
        },
        "eligible_families": len(eligible),
        "skipped_triplets": skipped,
        "selected_family_triplets": triplets,
    }
    write_dataset(args.output, records, metadata)
    print(json.dumps({
        "num_sequences": len(records),
        "num_architectures": len(records) // args.replicates,
        "num_triplets": len(triplets),
    }))


if __name__ == "__main__":
    main()
