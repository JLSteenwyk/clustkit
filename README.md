<p align="center">
  <a href="https://github.com/JLSteenwyk/ClustKIT">
    <img src="https://raw.githubusercontent.com/JLSteenwyk/ClustKIT/main/logo.png" alt="Logo" width="400">
  </a>
  <p align="center">
    <a href="https://jlsteenwyk.com/clustkit/">Docs</a>
    ·
    <a href="https://github.com/JLSteenwyk/ClustKIT/issues">Report Bug</a>
    ·
    <a href="https://github.com/JLSteenwyk/ClustKIT/issues">Request Feature</a>
  </p>
    <p align="center">
        <a href="https://github.com/JLSteenwyk/ClustKIT/actions" alt="Build">
            <img src="https://img.shields.io/github/actions/workflow/status/JLSteenwyk/ClustKIT/docs.yml?branch=main">
        </a>
        <a href="https://github.com/JLSteenwyk/ClustKIT/graphs/contributors" alt="Contributors">
            <img src="https://img.shields.io/github/contributors/JLSteenwyk/ClustKIT">
        </a>
        <a href="https://bsky.app/profile/jlsteenwyk.bsky.social" target="_blank" rel="noopener noreferrer">
          <img src="https://img.shields.io/badge/Bluesky-0285FF?logo=bluesky&logoColor=fff">
        </a>
        <br />
        <a href="https://pepy.tech/badge/clustkit">
          <img src="https://static.pepy.tech/personalized-badge/clustkit?period=total&units=international_system&left_color=grey&right_color=blue&left_text=PyPi%20Downloads">
        </a>
        <a href="https://lbesson.mit-license.org/" alt="License">
            <img src="https://img.shields.io/badge/License-MIT-blue.svg">
        </a>
        <br />
        <a href="https://pypi.org/project/clustkit/" alt="PyPI - Python Version">
            <img src="https://img.shields.io/pypi/pyversions/clustkit">
        </a>
    </p>
</p>

ClustKIT is a bioinformatics tool for protein sequence clustering. It combines a diagonal-aware k-mer index for candidate generation, banded Smith-Waterman alignment with BLOSUM62 scoring, coverage-aware edge acceptance, and Leiden community detection to achieve high clustering accuracy at all identity thresholds, including the challenging low-identity regime (30-50%) where greedy heuristic methods lose sensitivity.

## Features

- **Accurate at low identity**: Smith-Waterman alignment with BLOSUM62 scoring and Leiden graph partitioning produce well-connected clusters, especially at thresholds below 50%
- **Architecture-aware**: pairs are linked only when the alignment covers most of both sequences (80% below 50% identity, 70% above, by default), so proteins that merely share one domain, and short fragments, do not merge; `--coverage-mode shorter` keeps fragments with their full-length parents
- **Explicit identity semantics**: identity is identical residues over the shorter sequence (the CD-HIT convention); `--identity-mode alignment` switches to alignment columns (the BLAST/MMseqs2 convention)
- **Fast**: A k-mer index with diagonal scoring ranks candidates per sequence, and a length-ratio filter removes pairs that cannot satisfy the coverage rule before alignment
- **Scalable**: C/OpenMP alignment kernel with configurable thread count; optional GPU acceleration via CuPy
- **Flexible clustering**: Threshold-aware automatic partitioning, Leiden community detection, connected components, or greedy

## Installation

```bash
pip install clustkit
```

With GPU acceleration (requires CUDA 12.x):

```bash
pip install clustkit[gpu]
```

From source:

```bash
git clone https://github.com/JLSteenwyk/ClustKIT.git
cd ClustKIT
pip install -e ".[dev]"
```

## Quick start

```bash
# Cluster proteins at 50% identity using 8 threads
clustkit -i proteins.fasta -o output/ -t 0.5 --threads 8

# Use connected components instead of Leiden
clustkit -i proteins.fasta -o output/ -t 0.7 --cluster-method connected --threads 4

# Fragment-tolerant clustering: require coverage of the shorter sequence only
clustkit -i proteins.fasta -o output/ -t 0.9 --coverage-mode shorter --threads 4

# GPU-accelerated alignment
clustkit -i proteins.fasta -o output/ -t 0.3 --device 0 --threads 8
```

Output files:
- `output/clusters.tsv` — Cluster assignments (sequence_id, cluster_id, is_representative)
- `output/representatives.fasta` — Representative sequences
- `output/run_info.json` — Run parameters and statistics
- `output/cluster_size_distribution.png` — Size distribution plot (with `--plot`)

## Pipeline overview

ClustKIT clusters sequences through six phases:

1. **Read** — Parse FASTA/FASTQ, integer-encode sequences
2. **Index** — Build a k-mer index over all sequences (exact 5-mers at ≥70% identity, reduced-alphabet 5-mers at 50–70%, reduced-alphabet 4-mers below 50%)
3. **Candidates** — Rank targets per sequence by diagonal-consistent shared k-mers, keeping the best 256 plus, at ≥50% identity, any further target with strong k-mer evidence (up to 1024) so dense families are not truncated; compare short sequences exhaustively against length-compatible sequences
4. **Align** — Banded Smith-Waterman with BLOSUM62 scoring and affine gap penalties; accept pairs whose identity (identical residues / shorter length) reaches the threshold, whose alignment spans ≥80% (below 50% identity) or ≥70% (otherwise) of both sequences, and that score ≥20 bits when the shorter sequence is under 60 residues
5. **Graph** — Sparse similarity graph construction
6. **Cluster** — Threshold-aware partitioning: Leiden community detection below 50% and at ≥90% identity; in between, connected components refined with Leiden only where a component of more than 100 members contains groups much tighter than the threshold, with individually tight groups peeled from loose components, redundant components (many near-identical members) split along their groups, and large parts re-examined (or an explicit method)

## CLI reference

```
clustkit   Cluster sequences by identity threshold
```

### Options

| Option | Description | Default |
|--------|-------------|---------|
| `-i, --input` | Input FASTA/FASTQ file | required |
| `-o, --output` | Output directory | required |
| `-t, --threshold` | Identity threshold (0.0-1.0) | 0.9 |
| `--threads` | Number of CPU threads | 1 |
| `--device` | `cpu`, `auto`, or GPU device ID (e.g., `0`) | `cpu` |
| `--cluster-method` | `auto` (default), `leiden`, `connected`, `greedy`, or `refined` | `auto` |
| `--refine-min-size` | Component size above which `refined` applies Leiden | 100 |
| `--refine-min-cohesion` | Keep a refinement only when within-part identity exceeds the threshold by this fraction of the remaining range (0 disables) | 0.30 |
| `--refine-min-gap` | Keep a refinement only when within-part identity exceeds between-part identity by this much (0 disables) | 0.08 |
| `--refine-peel-cohesion` | Still report a part of a component that failed the gate when its own within-part identity exceeds the threshold by this fraction of the remaining range (0 disables) | 0.40 |
| `--refine-peel-size` | Minimum members for such a peeled part | 20 |
| `--refine-max-depth` | Levels of re-examination for parts larger than `--refine-min-size` | 2 |
| `--refine-remainder-mode` | `connected`, `leiden` or `star` for the loose remainder of a peeled component | `leiden` |
| `--refine-redundant-fraction` | Split a component that failed the gate anyway when this fraction of members has a near-identical neighbour (0 disables) | 0.25 |
| `--refine-redundant-identity` | Identity defining a near-identical neighbour | 0.9 |
| `--alignment` | `align` (SW, accurate) or `kmer` (fast) | `align` |
| `--identity-mode` | Identity denominator: the `shorter` sequence (CD-HIT) or `alignment` columns (BLAST/MMseqs2) | `shorter` |
| `--min-coverage` | Minimum fraction of sequence length the alignment must span (0 disables) | 0.8 below 50% identity, 0.7 otherwise |
| `--coverage-mode` | Apply `--min-coverage` to `both` sequences or the `shorter` one only | `both` |
| `--borderline-refinement` | Recover and globally confirm borderline alignment pairs | off |
| `--clustering-mode` | Presets: `balanced`, `accurate`, or `fast` (candidates per sequence and short-sequence exhaustive floor) | `balanced` |
| `--sensitivity` | LSH sensitivity for `--alignment kmer`: `low`, `medium`, `high` | per mode |
| `--sketch-size` | MinHash sketch size for `--alignment kmer` | 128 |
| `-k, --kmer-size` | K-mer size for sketching (`--alignment kmer`) | 5 |
| `--representative` | `longest`, `centroid`, or `most_connected` | `longest` |
| `--format` | Output format: `tsv` or `cdhit` | `tsv` |
| `--plot` | Generate cluster size distribution plot | off |

## Dependencies

**Core** (installed automatically):

| Package | Purpose |
|---------|---------|
| numpy | Array operations |
| numba | JIT-compiled fallback kernels |
| biopython | FASTA/FASTQ parsing |
| scipy | Sparse graph, connected components |
| leidenalg | Leiden community detection |
| python-igraph | Graph representation for Leiden |
| typer + rich | CLI framework |
| matplotlib + pypubfigs | Cluster size distribution plot (`--plot`) |

**Optional**:

| Package | Install | Purpose |
|---------|---------|---------|
| cupy-cuda12x | `pip install clustkit[gpu]` | GPU-accelerated Smith-Waterman alignment |

## License

MIT License. See [LICENSE](LICENSE) for details.
