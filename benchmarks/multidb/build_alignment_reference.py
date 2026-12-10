"""Build an exhaustive unbanded local-alignment reference for threshold tests."""

import argparse
import hashlib
import itertools
import json
from pathlib import Path

import Bio
import numpy as np
from Bio import SeqIO
from Bio.Align import PairwiseAligner, substitution_matrices


def sha256_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make_aligner():
    aligner = PairwiseAligner()
    aligner.mode = "local"
    aligner.substitution_matrix = substitution_matrices.load("BLOSUM62")
    aligner.open_gap_score = -11
    aligner.extend_gap_score = -1
    return aligner


def alignment_metrics(aligner, left, right):
    alignment = aligner.align(left, right)[0]
    left_blocks, right_blocks = alignment.aligned
    if not len(left_blocks):
        return 0.0, 0.0, 0.0, 0, 0
    identities = 0
    aligned_columns = 0
    left_aligned = 0
    right_aligned = 0
    for (left_start, left_end), (right_start, right_end) in zip(
        left_blocks, right_blocks
    ):
        block_length = left_end - left_start
        left_segment = left[left_start:left_end]
        right_segment = right[right_start:right_end]
        identities += sum(a == b for a, b in zip(left_segment, right_segment))
        aligned_columns += block_length
        left_aligned += block_length
        right_aligned += block_length
    left_span = left_blocks[-1, 1] - left_blocks[0, 0]
    right_span = right_blocks[-1, 1] - right_blocks[0, 0]
    gap_columns = (left_span - left_aligned) + (right_span - right_aligned)
    aligned_columns += gap_columns
    identity = identities / aligned_columns if aligned_columns else 0.0
    coverage = min(left_aligned / len(left), right_aligned / len(right))
    return float(identity), float(coverage), float(alignment.score), identities, aligned_columns


def build_reference(fasta_path, output, min_coverage):
    records = sorted(SeqIO.parse(fasta_path, "fasta"), key=lambda record: record.id)
    ids = [record.id for record in records]
    sequences = [str(record.seq).upper() for record in records]
    if len(set(ids)) != len(ids):
        raise ValueError("FASTA contains duplicate sequence identifiers")
    pairs = np.array(list(itertools.combinations(range(len(records)), 2)), dtype=np.int32)
    identities = np.empty(len(pairs), dtype=np.float64)
    coverages = np.empty(len(pairs), dtype=np.float64)
    scores = np.empty(len(pairs), dtype=np.float64)
    matches = np.empty(len(pairs), dtype=np.int32)
    columns = np.empty(len(pairs), dtype=np.int32)
    aligner = make_aligner()
    for index, (left, right) in enumerate(pairs):
        identity, coverage, score, match_count, column_count = alignment_metrics(
            aligner, sequences[left], sequences[right]
        )
        identities[index] = identity
        coverages[index] = coverage
        scores[index] = score
        matches[index] = match_count
        columns[index] = column_count
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        sequence_ids=np.array(ids),
        pairs=pairs,
        identities=identities,
        coverages=coverages,
        scores=scores,
        matches=matches,
        aligned_columns=columns,
    )
    return {
        "num_sequences": len(records),
        "num_pairs": len(pairs),
        "min_coverage": min_coverage,
        "identity_denominator": "alignment columns including internal gap columns",
        "coverage": "minimum of aligned residues / full length for either sequence",
        "aligner": "Biopython PairwiseAligner exact unbanded local alignment",
        "substitution_matrix": "BLOSUM62",
        "gap_open": -11,
        "gap_extend": -1,
        "biopython_version": Bio.__version__,
        "eligible_pairs": {
            str(threshold): int(np.sum(
                (identities >= threshold) & (coverages >= min_coverage)
            ))
            for threshold in (0.3, 0.5, 0.7, 0.9)
        },
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--min-coverage", type=float, default=0.8)
    args = parser.parse_args()
    metadata = build_reference(args.input, args.output, args.min_coverage)
    metadata["input"] = str(args.input)
    metadata["input_sha256"] = sha256_file(args.input)
    metadata["reference_sha256"] = sha256_file(args.output)
    metadata_path = args.output.with_suffix(".json")
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(metadata))


if __name__ == "__main__":
    main()
