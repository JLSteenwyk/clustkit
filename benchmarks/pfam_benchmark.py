"""Prepare and run a small empirical Pfam-family clustering benchmark."""

import argparse
import gzip
import io
import json
import random
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from Bio import AlignIO
from sklearn.metrics import adjusted_rand_score

from clustkit.clustering_mode import resolve_clustering_mode
from clustkit.pipeline import run_pipeline

FAMILIES = [
    "PF00001", "PF00004", "PF00005", "PF00069", "PF00076",
    "PF00096", "PF00106", "PF00111", "PF00249", "PF00300",
    "PF00400", "PF00520", "PF00560", "PF00646", "PF01042",
    "PF01344", "PF01426", "PF01535", "PF01753", "PF02171",
]
BASE_URL = "https://www.ebi.ac.uk/interpro/api/entry/pfam/{}/?annotation=alignment:seed&download"


def download_family(family, max_per_family):
    request = urllib.request.Request(BASE_URL.format(family))
    for attempt in range(3):
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                compressed = response.read()
            break
        except urllib.error.HTTPError as exc:
            if attempt == 2:
                if exc.code in (404, 410):
                    return family, []
                raise
            time.sleep(2 ** attempt)
    if compressed.strip() == b"{}":
        return family, []
    with gzip.GzipFile(fileobj=io.BytesIO(compressed)) as handle:
        text = handle.read().decode("utf-8")
    alignment = AlignIO.read(io.StringIO(text), "stockholm")

    records = []
    seen = set()
    for record in alignment:
        sequence = str(record.seq).replace("-", "").replace(".", "").upper()
        if len(sequence) < 30 or sequence in seen:
            continue
        seen.add(sequence)
        records.append((record.id.replace("/", "_"), sequence))
    random.Random(family).shuffle(records)
    return family, records[:max_per_family]


def prepare(output, max_per_family, families=None):
    families = families or FAMILIES
    output.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=4) as executor:
        results = list(executor.map(
            lambda family: download_family(family, max_per_family), families
        ))

    fasta_path = output / "pfam.fasta"
    labels_path = output / "family_labels.tsv"
    count = 0
    with fasta_path.open("w") as fasta, labels_path.open("w") as labels:
        labels.write("sequence_id\tfamily\n")
        for family, records in results:
            for record_id, sequence in records:
                sequence_id = f"{family}|{record_id}"
                fasta.write(f">{sequence_id}\n{sequence}\n")
                labels.write(f"{sequence_id}\t{family}\n")
                count += 1

    available_families = [family for family, records in results if records]
    metadata = {
        "source": "InterPro Pfam seed alignments",
        "url_pattern": BASE_URL,
        "families": available_families,
        "requested_families": families,
        "max_per_family": max_per_family,
        "num_sequences": count,
    }
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Prepared {count} sequences from {len(available_families)} Pfam families")


def run(data_dir, output, threshold, threads):
    sketch_size, sensitivity = resolve_clustering_mode("balanced", threshold)
    config = {
        "input": data_dir / "pfam.fasta",
        "output": output,
        "threshold": threshold,
        "clustering_mode": "balanced",
        "mode": "protein",
        "alignment": "align",
        "sketch_size": sketch_size,
        "kmer_size": 5,
        "sensitivity": sensitivity,
        "cluster_method": "leiden",
        "representative": "longest",
        "device": "cpu",
        "threads": threads,
        "format": "tsv",
    }
    start = time.perf_counter()
    run_pipeline(config)
    elapsed = time.perf_counter() - start

    truth = {}
    with (data_dir / "family_labels.tsv").open() as handle:
        next(handle)
        for line in handle:
            sequence_id, family = line.rstrip().split("\t")
            truth[sequence_id] = family
    predicted = []
    expected = []
    with (output / "clusters.tsv").open() as handle:
        next(handle)
        for line in handle:
            sequence_id, cluster_id, _ = line.rstrip().split("\t")
            predicted.append(int(cluster_id))
            expected.append(truth[sequence_id])

    metrics = {
        "runtime_seconds": elapsed,
        "num_sequences": len(predicted),
        "num_clusters": len(set(predicted)),
        "family_ari": adjusted_rand_score(expected, predicted),
    }
    print("BENCHMARK " + json.dumps(metrics))
    return metrics


def main():
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)
    prepare_parser = subparsers.add_parser("prepare")
    prepare_parser.add_argument("--output", type=Path, default=Path("benchmarks/data/pfam"))
    prepare_parser.add_argument("--max-per-family", type=int, default=300)
    prepare_parser.add_argument("--families", nargs="+")
    run_parser = subparsers.add_parser("run")
    run_parser.add_argument("--data", type=Path, default=Path("benchmarks/data/pfam"))
    run_parser.add_argument("--output", type=Path, required=True)
    run_parser.add_argument("--threshold", type=float, default=0.5)
    run_parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.output, args.max_per_family, args.families)
    else:
        run(args.data, args.output, args.threshold, args.threads)


if __name__ == "__main__":
    main()
