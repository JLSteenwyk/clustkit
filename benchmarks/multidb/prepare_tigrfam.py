"""Prepare deterministic within-family TIGRFAM taxonomy benchmarks."""

import argparse
import csv
import gzip
import hashlib
import json
import tarfile
import textwrap
from collections import Counter
from pathlib import Path

from Bio import SeqIO

SOURCE_URL = "https://zenodo.org/api/records/10019584/files/TIGRFAM_large.tar.gz/content"
EXPECTED_MD5 = "318b8819b27396b9ebd02067f98b9846"


def file_digest(path, algorithm):
    digest = hashlib.new(algorithm)
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def rank(seed, value):
    digest = hashlib.sha256(f"{seed}:{value}".encode()).digest()
    return int.from_bytes(digest[:8], "big")


def parse_header(description):
    fields = description.split(";")
    taxonomy = {}
    for field in fields:
        if not field.endswith(")") or "(" not in field:
            continue
        name, rank_name = field.rsplit("(", 1)
        rank_name = rank_name[:-1]
        if rank_name in ("class", "family", "genus"):
            taxonomy[rank_name] = name
    return taxonomy


def family_from_member(member):
    if not member.isfile() or not member.name.endswith(".fas.gz"):
        return None
    if member.name.startswith("._") or "/._" in member.name:
        return None
    return Path(member.name).name.removesuffix(".fas.gz")


def write_family(output, family, records, source_count, excluded):
    output.mkdir(parents=True, exist_ok=True)
    fasta_path = output / "sequences.fasta"
    labels_path = output / "labels.tsv"
    with fasta_path.open("w") as fasta, labels_path.open("w", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerow([
            "sequence_id", "tigrfam", "tax_class", "tax_family", "tax_genus"
        ])
        for record in records:
            fasta.write(f">{record['sequence_id']}\n")
            fasta.write("\n".join(textwrap.wrap(record["sequence"], 80)) + "\n")
            writer.writerow([
                record["sequence_id"], family, record["class"],
                record["family"], record["genus"],
            ])
    return {
        "num_sequences": len(records),
        "source_records": source_count,
        "excluded": dict(excluded),
        "num_tax_classes": len({record["class"] for record in records}),
        "num_tax_families": len({record["family"] for record in records}),
        "num_tax_genera": len({record["genus"] for record in records}),
        "fasta_sha256": file_digest(fasta_path, "sha256"),
        "labels_sha256": file_digest(labels_path, "sha256"),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--development-families", type=int, default=40)
    parser.add_argument("--validation-families", type=int, default=40)
    parser.add_argument("--max-per-family", type=int, default=2000)
    parser.add_argument("--min-length", type=int, default=30)
    parser.add_argument("--seed", type=int, default=411)
    args = parser.parse_args()

    actual_md5 = file_digest(args.archive, "md5")
    if actual_md5 != EXPECTED_MD5:
        raise ValueError(f"Archive MD5 mismatch: {actual_md5}")
    with tarfile.open(args.archive, "r:gz") as archive:
        families = sorted({
            family for member in archive
            if (family := family_from_member(member)) is not None
        })
    if len(families) != 411:
        raise ValueError(f"Expected 411 TIGRFAM families, found {len(families)}")
    selected = sorted(families, key=lambda family: (rank(args.seed, family), family))
    development = set(selected[:args.development_families])
    validation = set(selected[
        args.development_families:args.development_families + args.validation_families
    ])
    selected_all = development | validation
    metadata = {
        "source": "Clusterize TIGRFAM_large benchmark, Zenodo record 10019584",
        "source_url": SOURCE_URL,
        "archive": str(args.archive),
        "archive_md5": actual_md5,
        "archive_sha256": file_digest(args.archive, "sha256"),
        "num_source_families": len(families),
        "all_source_families": families,
        "parameters": {
            "development_families": args.development_families,
            "validation_families": args.validation_families,
            "max_per_family": args.max_per_family,
            "min_length": args.min_length,
            "seed": args.seed,
            "selection": "stable hash by TIGRFAM identifier before parsing outcomes",
        },
        "development_families": sorted(development),
        "validation_families": sorted(validation),
        "family_metadata": {},
    }

    with tarfile.open(args.archive, "r:gz") as archive:
        for member in archive:
            family = family_from_member(member)
            if family not in selected_all:
                continue
            split = "development" if family in development else "validation"
            records = []
            source_count = 0
            excluded = Counter()
            seen_ids = set()
            with gzip.open(archive.extractfile(member), "rt") as handle:
                for record in SeqIO.parse(handle, "fasta"):
                    source_count += 1
                    if len(record.seq) < args.min_length:
                        excluded["short"] += 1
                        continue
                    taxonomy = parse_header(record.description)
                    if set(taxonomy) != {"class", "family", "genus"}:
                        excluded["missing_taxonomy"] += 1
                        continue
                    if record.id in seen_ids:
                        raise ValueError(f"Duplicate ID {record.id} in {family}")
                    seen_ids.add(record.id)
                    records.append({
                        "sequence_id": record.id,
                        "class": taxonomy["class"],
                        "family": taxonomy["family"],
                        "genus": taxonomy["genus"],
                        "sequence": str(record.seq).upper(),
                    })
            records.sort(key=lambda record: (
                rank(args.seed, record["sequence_id"]), record["sequence_id"]
            ))
            records = records[:args.max_per_family]
            family_metadata = write_family(
                args.output / split / family, family, records, source_count, excluded
            )
            metadata["family_metadata"][family] = {
                "split": split, **family_metadata
            }
            print(json.dumps({
                "family": family, "split": split,
                "num_sequences": len(records),
                "num_tax_genera": family_metadata["num_tax_genera"],
            }), flush=True)

    if set(metadata["family_metadata"]) != selected_all:
        raise RuntimeError("Not every selected family was extracted")
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps({
        "development_families": len(development),
        "validation_families": len(validation),
        "development_sequences": sum(
            value["num_sequences"] for value in metadata["family_metadata"].values()
            if value["split"] == "development"
        ),
        "validation_sequences": sum(
            value["num_sequences"] for value in metadata["family_metadata"].values()
            if value["split"] == "validation"
        ),
    }))


if __name__ == "__main__":
    main()
