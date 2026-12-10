"""Prepare reproducible SCOPe/ASTRAL family and superfamily benchmarks."""

import argparse
import hashlib
import json
import random
import textwrap
import time
import urllib.request
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

from Bio import SeqIO

RELEASE = "2.08-stable"
FASTA_URL = (
    "https://scop.berkeley.edu/downloads/scopeseq-2.08/"
    "astral-scopedom-seqres-gd-sel-gs-bib-95-2.08.fa"
)
CLASSIFICATION_URL = (
    "https://scop.berkeley.edu/downloads/parse/"
    "dir.cla.scope.2.08-stable.txt"
)


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download(url, output):
    if output.exists() and output.stat().st_size:
        return
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".part")
    for attempt in range(3):
        try:
            request = urllib.request.Request(
                url, headers={"User-Agent": "ClustKIT-benchmark/1.0"}
            )
            with urllib.request.urlopen(request, timeout=120) as response:
                with temporary.open("wb") as handle:
                    while chunk := response.read(1024 * 1024):
                        handle.write(chunk)
            temporary.replace(output)
            return
        except Exception:
            temporary.unlink(missing_ok=True)
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)


def read_classifications(path):
    classifications = {}
    with path.open() as handle:
        for line in handle:
            if not line.strip() or line.startswith("#"):
                continue
            fields = line.rstrip("\n").split("\t")
            if len(fields) != 6:
                raise ValueError(f"Invalid SCOPe classification row: {line!r}")
            sid, _, _, sccs, domain_sunid, ancestors = fields
            levels = sccs.split(".")
            if len(levels) != 4:
                raise ValueError(f"Unexpected SCOPe SCCS for {sid}: {sccs}")
            classifications[sid] = {
                "class": levels[0],
                "fold": ".".join(levels[:2]),
                "superfamily": ".".join(levels[:3]),
                "family": sccs,
                "domain_sunid": domain_sunid,
                "ancestors": ancestors,
            }
    return classifications


def split_for_superfamily(superfamily, seed, validation_fraction):
    digest = hashlib.sha256(f"{seed}:{superfamily}".encode()).digest()
    value = int.from_bytes(digest[:8], "big") / 2 ** 64
    return "validation" if value < validation_fraction else "development"


def write_partition(output, records):
    output.mkdir(parents=True, exist_ok=True)
    fasta_path = output / "sequences.fasta"
    labels_path = output / "labels.tsv"
    with fasta_path.open("w") as fasta, labels_path.open("w") as labels:
        labels.write(
            "sequence_id\tclass\tfold\tsuperfamily\tfamily\tdomain_sunid\n"
        )
        for record in sorted(records, key=lambda item: item["sequence_id"]):
            fasta.write(f">{record['sequence_id']}\n")
            fasta.write("\n".join(textwrap.wrap(record["sequence"], 80)) + "\n")
            labels.write(
                "{sequence_id}\t{class}\t{fold}\t{superfamily}\t{family}\t"
                "{domain_sunid}\n".format(**record)
            )
    return {
        "num_sequences": len(records),
        "num_families": len({record["family"] for record in records}),
        "num_superfamilies": len({record["superfamily"] for record in records}),
        "fasta_sha256": sha256_file(fasta_path),
        "labels_sha256": sha256_file(labels_path),
    }


def prepare(output, max_per_family, min_length, validation_fraction, seed):
    raw = output / "raw"
    fasta_path = raw / FASTA_URL.rsplit("/", 1)[1]
    classification_path = raw / CLASSIFICATION_URL.rsplit("/", 1)[1]
    download(FASTA_URL, fasta_path)
    download(CLASSIFICATION_URL, classification_path)
    classifications = read_classifications(classification_path)

    stats = Counter()
    by_sequence = defaultdict(list)
    for fasta_record in SeqIO.parse(fasta_path, "fasta"):
        stats["fasta_records"] += 1
        sid = fasta_record.id
        sequence = str(fasta_record.seq).upper()
        if len(sequence) < min_length:
            stats["excluded_short"] += 1
            continue
        if sid not in classifications:
            stats["excluded_missing_classification"] += 1
            continue
        classification = classifications[sid]
        by_sequence[sequence].append({"sequence_id": sid, **classification})

    eligible = []
    ambiguous_ids = []
    for sequence, records in by_sequence.items():
        families = {record["family"] for record in records}
        superfamilies = {record["superfamily"] for record in records}
        if len(families) > 1 or len(superfamilies) > 1:
            stats["excluded_ambiguous_sequences"] += 1
            stats["excluded_ambiguous_records"] += len(records)
            ambiguous_ids.extend(record["sequence_id"] for record in records)
            continue
        stats["duplicate_records_collapsed"] += len(records) - 1
        record = min(records, key=lambda item: item["sequence_id"])
        eligible.append({"sequence": sequence, **record})

    grouped = defaultdict(list)
    for record in eligible:
        split = split_for_superfamily(
            record["superfamily"], seed, validation_fraction
        )
        grouped[(split, record["family"])].append(record)

    partitions = {"development": [], "validation": []}
    for (split, family), records in sorted(grouped.items()):
        records.sort(key=lambda item: item["sequence_id"])
        random.Random(f"{seed}:{family}").shuffle(records)
        partitions[split].extend(records[:max_per_family])
        stats[f"{split}_families_capped"] += len(records) > max_per_family
        stats[f"{split}_sequences_capped"] += max(0, len(records) - max_per_family)

    partition_metadata = {}
    for split, records in partitions.items():
        partition_metadata[split] = write_partition(output / split, records)
        partition_metadata[split].update({
            "num_classes": len({record["class"] for record in records}),
            "num_folds": len({record["fold"] for record in records}),
        })

    metadata = {
        "release": RELEASE,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "sources": {
            "fasta": {"url": FASTA_URL, "sha256": sha256_file(fasta_path)},
            "classification": {
                "url": CLASSIFICATION_URL,
                "sha256": sha256_file(classification_path),
            },
        },
        "parameters": {
            "max_per_family": max_per_family,
            "min_length": min_length,
            "validation_fraction": validation_fraction,
            "seed": seed,
            "split_unit": "superfamily",
            "subset": "ASTRAL genetic-domain SEQRES, less than 95% identity",
        },
        "processing": dict(stats),
        "ambiguous_sequence_ids": sorted(ambiguous_ids),
        "partitions": partition_metadata,
    }
    metadata_path = output / "metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(partition_metadata, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output", type=Path, default=Path("benchmarks/data/scope_2.08")
    )
    parser.add_argument("--max-per-family", type=int, default=200)
    parser.add_argument("--min-length", type=int, default=30)
    parser.add_argument("--validation-fraction", type=float, default=0.4)
    parser.add_argument("--seed", type=int, default=208)
    args = parser.parse_args()
    if not 0 < args.validation_fraction < 1:
        parser.error("--validation-fraction must be between zero and one")
    if args.max_per_family < 1 or args.min_length < 1:
        parser.error("--max-per-family and --min-length must be positive")
    prepare(
        args.output,
        args.max_per_family,
        args.min_length,
        args.validation_fraction,
        args.seed,
    )


if __name__ == "__main__":
    main()
