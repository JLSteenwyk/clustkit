"""Prepare full-length reviewed Swiss-Prot proteins with Pfam and GO labels."""

import argparse
import csv
import gzip
import hashlib
import json
import textwrap
import time
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

from Bio import SwissProt

DAT_URL = (
    "https://ftp.uniprot.org/pub/databases/uniprot/current_release/"
    "knowledgebase/complete/uniprot_sprot.dat.gz"
)
RELNOTES_URL = (
    "https://ftp.uniprot.org/pub/databases/uniprot/current_release/relnotes.txt"
)
EXPERIMENTAL_GO_EVIDENCE = frozenset({
    "EXP", "IDA", "IPI", "IMP", "IGI", "IEP",
    "HTP", "HDA", "HMP", "HGI", "HEP",
})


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


def stable_rank(seed, value):
    digest = hashlib.sha256(f"{seed}:{value}".encode()).digest()
    return int.from_bytes(digest[:8], "big")


def split_for_architecture(architecture, seed, validation_fraction):
    value = stable_rank(f"{seed}:split", architecture) / 2 ** 64
    return "validation" if value < validation_fraction else "development"


def annotations(record):
    pfam = set()
    go_all = set()
    go_experimental = set()
    for reference in record.cross_references:
        if reference[0] == "Pfam":
            pfam.add(reference[1])
        elif reference[0] == "GO" and reference[2].startswith("F:"):
            go_id = reference[1]
            go_all.add(go_id)
            evidence = reference[3].split(":", 1)[0]
            if evidence in EXPERIMENTAL_GO_EVIDENCE:
                go_experimental.add(go_id)
    return pfam, go_all, go_experimental


def read_eligible(path, min_length):
    groups = defaultdict(list)
    stats = Counter()
    with gzip.open(path, "rt") as handle:
        for record in SwissProt.parse(handle):
            stats["records"] += 1
            if record.data_class != "Reviewed":
                stats["excluded_not_reviewed"] += 1
                continue
            sequence = str(record.sequence).upper()
            if len(sequence) < min_length:
                stats["excluded_short"] += 1
                continue
            pfam, go_all, go_experimental = annotations(record)
            if not pfam:
                stats["excluded_no_pfam"] += 1
                continue
            if not go_all:
                stats["excluded_no_go_mf"] += 1
                continue
            accession = record.accessions[0]
            architecture = ";".join(sorted(pfam))
            groups[architecture].append({
                "sequence_id": accession,
                "entry_name": record.entry_name,
                "taxonomy_id": record.taxonomy_id[0] if record.taxonomy_id else "",
                "pfam_ids": architecture,
                "pfam_architecture": architecture,
                "go_mf_all": ";".join(sorted(go_all)),
                "go_mf_experimental": ";".join(sorted(go_experimental)),
                "sequence": sequence,
            })
            stats["eligible"] += 1
            if go_experimental:
                stats["eligible_with_experimental_go"] += 1
    return groups, stats


def select_records(groups, max_architectures, max_per_architecture, seed,
                   validation_fraction):
    architectures = sorted(groups)
    architectures.sort(key=lambda value: (stable_rank(seed, value), value))
    selected_architectures = sorted(architectures[:max_architectures])
    if len(selected_architectures) < max_architectures:
        raise RuntimeError(
            f"Requested {max_architectures} architectures but only "
            f"{len(selected_architectures)} are eligible"
        )
    partitions = {"development": [], "validation": []}
    for architecture in selected_architectures:
        split = split_for_architecture(architecture, seed, validation_fraction)
        members = sorted(
            groups[architecture],
            key=lambda record: (
                stable_rank(seed, record["sequence_id"]), record["sequence_id"]
            ),
        )
        partitions[split].extend(members[:max_per_architecture])
    return partitions, selected_architectures


def write_partition(output, records):
    output.mkdir(parents=True, exist_ok=True)
    fasta_path = output / "sequences.fasta"
    labels_path = output / "labels.tsv"
    fieldnames = [
        "sequence_id", "entry_name", "taxonomy_id", "pfam_ids",
        "pfam_architecture", "go_mf_all", "go_mf_experimental",
    ]
    with fasta_path.open("w") as fasta, labels_path.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=fieldnames, delimiter="\t", lineterminator="\n"
        )
        writer.writeheader()
        for record in sorted(records, key=lambda item: item["sequence_id"]):
            fasta.write(f">{record['sequence_id']}\n")
            fasta.write("\n".join(textwrap.wrap(record["sequence"], 80)) + "\n")
            writer.writerow({key: record[key] for key in fieldnames})
    return {
        "num_sequences": len(records),
        "num_architectures": len({record["pfam_architecture"] for record in records}),
        "num_sequences_with_experimental_go": sum(
            bool(record["go_mf_experimental"]) for record in records
        ),
        "fasta_sha256": sha256_file(fasta_path),
        "labels_sha256": sha256_file(labels_path),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("benchmarks/data/swissprot"))
    parser.add_argument("--max-architectures", type=int, default=2000)
    parser.add_argument("--max-per-architecture", type=int, default=20)
    parser.add_argument("--min-length", type=int, default=30)
    parser.add_argument("--validation-fraction", type=float, default=0.4)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    if not 0 < args.validation_fraction < 1:
        parser.error("--validation-fraction must be between zero and one")

    raw = args.output / "raw"
    dat_path = raw / "uniprot_sprot.dat.gz"
    relnotes_path = raw / "relnotes.txt"
    download(DAT_URL, dat_path)
    download(RELNOTES_URL, relnotes_path)
    groups, stats = read_eligible(dat_path, args.min_length)
    partitions, architectures = select_records(
        groups, args.max_architectures, args.max_per_architecture,
        args.seed, args.validation_fraction,
    )
    metadata = {
        "source": {
            "dat_url": DAT_URL,
            "dat_sha256": sha256_file(dat_path),
            "relnotes_url": RELNOTES_URL,
            "relnotes_sha256": sha256_file(relnotes_path),
            "release": relnotes_path.read_text().splitlines()[0],
        },
        "parameters": {
            "max_architectures": args.max_architectures,
            "max_per_architecture": args.max_per_architecture,
            "min_length": args.min_length,
            "validation_fraction": args.validation_fraction,
            "seed": args.seed,
            "split_unit": "complete Pfam architecture",
            "experimental_go_evidence": sorted(EXPERIMENTAL_GO_EVIDENCE),
        },
        "processing": dict(stats),
        "selected_architectures": architectures,
        "partitions": {},
    }
    for split, records in partitions.items():
        metadata["partitions"][split] = write_partition(
            args.output / split, records
        )
    (args.output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(metadata["partitions"], indent=2))


if __name__ == "__main__":
    main()
