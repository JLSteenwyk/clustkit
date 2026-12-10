"""Prepare empirical backbones and controlled near-variants for threshold tests."""

import argparse
import csv
import hashlib
import json
import random
import textwrap
from pathlib import Path

from Bio import SeqIO

AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"


def sha256_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rank(seed, value):
    digest = hashlib.sha256(f"{seed}:{value}".encode()).digest()
    return int.from_bytes(digest[:8], "big")


def mutate(sequence, target_identity, seed):
    length = len(sequence)
    mutations = max(1, round((1 - target_identity) * length))
    rng = random.Random(seed)
    positions = sorted(rng.sample(range(length), mutations))
    residues = list(sequence)
    for position in positions:
        alternatives = AMINO_ACIDS.replace(residues[position], "")
        residues[position] = rng.choice(alternatives)
    mutated = "".join(residues)
    actual_identity = sum(
        left == right for left, right in zip(sequence, mutated)
    ) / length
    return mutated, actual_identity, positions


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--truth", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--num-bases", type=int, default=60)
    parser.add_argument("--min-length", type=int, default=120)
    parser.add_argument("--seed", type=int, default=92085)
    args = parser.parse_args()

    with args.truth.open(newline="") as handle:
        labels = {
            row["sequence_id"]: row
            for row in csv.DictReader(handle, delimiter="\t")
        }
    candidates = []
    seen_architectures = set()
    records = sorted(SeqIO.parse(args.input, "fasta"), key=lambda record: record.id)
    records.sort(key=lambda record: (rank(args.seed, record.id), record.id))
    for record in records:
        sequence = str(record.seq).upper()
        if len(sequence) < args.min_length:
            continue
        architecture = labels[record.id]["pfam_architecture"]
        if architecture in seen_architectures:
            continue
        candidates.append((record.id, architecture, sequence))
        seen_architectures.add(architecture)
        if len(candidates) == args.num_bases:
            break
    if len(candidates) != args.num_bases:
        raise RuntimeError(
            f"Requested {args.num_bases} backbones but found {len(candidates)}"
        )

    output_records = []
    for sequence_id, architecture, sequence in candidates:
        output_records.append({
            "sequence_id": sequence_id,
            "base_id": sequence_id,
            "variant": "original",
            "pfam_architecture": architecture,
            "actual_identity_to_base": 1.0,
            "mutated_positions": "",
            "sequence": sequence,
        })
        for name, target in (("variant92", 0.92), ("variant85", 0.85)):
            mutated, actual, positions = mutate(
                sequence, target, f"{args.seed}:{sequence_id}:{name}"
            )
            output_records.append({
                "sequence_id": f"{sequence_id}_{name}",
                "base_id": sequence_id,
                "variant": name,
                "pfam_architecture": architecture,
                "actual_identity_to_base": actual,
                "mutated_positions": ";".join(map(str, positions)),
                "sequence": mutated,
            })

    args.output.mkdir(parents=True, exist_ok=True)
    fasta_path = args.output / "sequences.fasta"
    labels_path = args.output / "labels.tsv"
    fieldnames = [
        "sequence_id", "base_id", "variant", "pfam_architecture",
        "actual_identity_to_base", "mutated_positions",
    ]
    with fasta_path.open("w") as fasta, labels_path.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=fieldnames, delimiter="\t", lineterminator="\n"
        )
        writer.writeheader()
        for record in output_records:
            fasta.write(f">{record['sequence_id']}\n")
            fasta.write("\n".join(textwrap.wrap(record["sequence"], 80)) + "\n")
            writer.writerow({key: record[key] for key in fieldnames})
    metadata = {
        "source_input": str(args.input),
        "source_truth": str(args.truth),
        "source_input_sha256": sha256_file(args.input),
        "source_truth_sha256": sha256_file(args.truth),
        "parameters": {
            "num_bases": args.num_bases,
            "min_length": args.min_length,
            "seed": args.seed,
            "variants": {"variant92": 0.92, "variant85": 0.85},
            "mutation_type": "substitutions only; full length and coverage preserved",
            "selection": "one deterministic backbone per Pfam architecture",
        },
        "num_sequences": len(output_records),
        "fasta_sha256": sha256_file(fasta_path),
        "labels_sha256": sha256_file(labels_path),
    }
    (args.output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps({
        "num_bases": len(candidates),
        "num_sequences": len(output_records),
    }))


if __name__ == "__main__":
    main()
