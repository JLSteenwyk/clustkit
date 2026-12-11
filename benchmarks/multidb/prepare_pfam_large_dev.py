"""Build the Pfam large-family development set used from round 4 onwards.

Downloads InterPro Pfam seed alignments for a range of accessions, excludes every
family already used by another ``benchmarks/data/pfam*`` set, prepares sequences the
same way as ``benchmarks/pfam_benchmark.py`` (>= 30 residues, deduplicated, at most
300 per family after a seeded shuffle), and keeps only families that still have at
least ``--min-members`` sequences. The resulting set forms the large, single-family
connected components at 50-70% identity that Pfam dev2 never forms, so linkage
changes can be tested on development data before validation.

Example (round 4): PF00401-PF00649 excluding 220 used families -> 48 families,
11,945 sequences.
"""

import argparse
import gzip
import hashlib
import io
import json
import random
import time
import urllib.error
import urllib.request
from pathlib import Path

from Bio import AlignIO

BASE_URL = "https://www.ebi.ac.uk/interpro/api/entry/pfam/{}/?annotation=alignment:seed&download"


def used_families(data_root):
    used = set()
    for meta in data_root.glob("pfam*/metadata.json"):
        d = json.loads(meta.read_text())
        used |= set(d.get("requested_families", [])) | set(d.get("families", []))
    return used


def fetch(family, max_per_family, cache):
    cached = cache / f"{family}.json"
    if cached.exists():
        return json.loads(cached.read_text())
    raw = b"{}"
    for attempt in range(8):
        try:
            with urllib.request.urlopen(urllib.request.Request(BASE_URL.format(family)), timeout=120) as r:
                raw = r.read()
            break
        except urllib.error.HTTPError as exc:
            if exc.code in (204, 404, 410):
                raw = b"{}"
                break
            if exc.code == 429 or exc.code >= 500:
                wait = float(exc.headers.get("Retry-After", 0) or 0) or 5 * 2 ** attempt
                time.sleep(wait)
                continue
            raise
        except (urllib.error.URLError, TimeoutError):
            time.sleep(5 * 2 ** attempt)
    else:
        raise RuntimeError(f"{family}: repeated download failures")
    records = []
    if raw.strip() != b"{}":
        with gzip.GzipFile(fileobj=io.BytesIO(raw)) as handle:
            text = handle.read().decode("utf-8")
        alignment = AlignIO.read(io.StringIO(text), "stockholm")
        seen = set()
        for record in alignment:
            sequence = str(record.seq).replace("-", "").replace(".", "").upper()
            if len(sequence) < 30 or sequence in seen:
                continue
            seen.add(sequence)
            records.append((record.id.replace("/", "_"), sequence))
        random.Random(family).shuffle(records)
        records = records[:max_per_family]
    cached.write_text(json.dumps(records))
    time.sleep(1.0)  # stay under the InterPro rate limit
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-root", type=Path, default=Path("../data"))
    parser.add_argument("--output", type=Path, default=Path("../data/pfam_large_dev"))
    parser.add_argument("--first", type=int, default=400, help="first Pfam accession number (inclusive)")
    parser.add_argument("--last", type=int, default=649, help="last Pfam accession number (inclusive)")
    parser.add_argument("--max-per-family", type=int, default=300)
    parser.add_argument("--min-members", type=int, default=150)
    parser.add_argument("--cache", type=Path, default=Path("../data/pfam_large_dev_cache"))
    args = parser.parse_args()

    used = used_families(args.data_root)
    candidates = [f"PF{n:05d}" for n in range(args.first, args.last + 1) if f"PF{n:05d}" not in used]
    args.cache.mkdir(parents=True, exist_ok=True)
    results = [(family, fetch(family, args.max_per_family, args.cache)) for family in candidates]
    sizes = {family: len(records) for family, records in results}
    kept = [(family, records) for family, records in results if len(records) >= args.min_members]

    args.output.mkdir(parents=True, exist_ok=True)
    count = 0
    with (args.output / "pfam.fasta").open("w") as fasta, (args.output / "family_labels.tsv").open("w") as labels:
        labels.write("sequence_id\tfamily\n")
        for family, records in kept:
            for record_id, sequence in records:
                sequence_id = f"{family}|{record_id}"
                fasta.write(f">{sequence_id}\n{sequence}\n")
                labels.write(f"{sequence_id}\t{family}\n")
                count += 1
    metadata = {
        "source": "InterPro Pfam seed alignments", "url_pattern": BASE_URL,
        "purpose": "development set of large seed families (>= %d members after the %d-per-family cap) for linkage "
                   "experiments at 0.5-0.7; disjoint from every other benchmarks/data/pfam* family" % (args.min_members, args.max_per_family),
        "families": [family for family, _ in kept], "candidate_families": candidates, "excluded_used_families": len(used),
        "candidate_seed_sizes_after_cap": sizes, "max_per_family": args.max_per_family, "min_members": args.min_members,
        "min_length": 30, "num_sequences": count,
    }
    (args.output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    (args.output / "checksums.sha256").write_text("".join(
        f"{hashlib.sha256((args.output / name).read_bytes()).hexdigest()}  {name}\n" for name in ("pfam.fasta", "family_labels.tsv")))
    print(f"kept {len(kept)} of {len(candidates)} families, {count} sequences")


if __name__ == "__main__":
    main()
