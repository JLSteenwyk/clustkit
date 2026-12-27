<p align="center">
  <a href="https://jlsteenwyk.com/clustkit/">
    <img src="https://raw.githubusercontent.com/JLSteenwyk/clustkit/main/logo.png" alt="ClustKIT" width="400">
  </a>
</p>

<p align="center">
  <a href="https://jlsteenwyk.com/clustkit/">Docs</a> ·
  <a href="https://github.com/JLSteenwyk/clustkit/issues">Report a bug or request a feature</a> ·
  <a href="https://github.com/JLSteenwyk/clustkit/graphs/contributors">Contributors</a>
</p>

<p align="center">
  <a href="https://github.com/JLSteenwyk/clustkit/actions/workflows/docs.yml"><img src="https://github.com/JLSteenwyk/clustkit/actions/workflows/docs.yml/badge.svg?branch=main" alt="Documentation build"></a>
  <a href="https://app.codecov.io/gh/JLSteenwyk/clustkit"><img src="https://codecov.io/gh/JLSteenwyk/clustkit/branch/main/graph/badge.svg?precision=1" alt="Python test coverage on main"></a>
  <a href="https://bsky.app/profile/jlsteenwyk.bsky.social"><img src="https://img.shields.io/badge/Bluesky-0285FF?logo=bluesky&amp;logoColor=fff" alt="Bluesky"></a>
  <a href="https://x.com/jlsteenwyk"><img src="https://raw.githubusercontent.com/JLSteenwyk/clustkit/main/.github/badges/x.svg" alt="@jlsteenwyk on X"></a>
  <br />
  <a href="https://pepy.tech/projects/clustkit"><img src="https://static.pepy.tech/personalized-badge/clustkit?period=total&amp;units=international_system&amp;left_color=grey&amp;right_color=blue&amp;left_text=PyPi%20Downloads" alt="Total PyPI downloads"></a>
  <a href="https://pypi.org/project/clustkit/"><img src="https://raw.githubusercontent.com/JLSteenwyk/clustkit/main/.github/badges/pypi.svg" alt="ClustKIT on PyPI"></a>
  <a href="https://github.com/JLSteenwyk/clustkit/blob/main/LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="MIT license"></a>
  <br />
  <a href="https://pypi.org/project/clustkit/#files"><img src="https://raw.githubusercontent.com/JLSteenwyk/clustkit/main/.github/badges/python-versions.svg" alt="Supported Python versions: 3.10, 3.11, 3.12, 3.13, and 3.14"></a>
</p>

ClustKIT is a command-line tool for protein sequence clustering. It reads FASTA or FASTQ and writes cluster assignments, representative proteins and a JSON run summary. At 70% identity and above, the indexed CPU engine verifies each member against its representative.

## Automation and AI agents

Start with [AGENTS.md](AGENTS.md) for a checkout or use the [automation guide](https://jlsteenwyk.com/clustkit/agents/) for a standalone Python check. After installation, run this example from the repository root.

```bash
clustkit -i docs/getting_started/example.fasta -o example-results -t 0.9 --threads 2
```

Expect three clusters from six proteins. Compare against the [expected groups](docs/getting_started/example.json).

[Documentation index](https://jlsteenwyk.com/clustkit/llms.txt) · [Full Markdown documentation](https://jlsteenwyk.com/clustkit/llms-full.txt) · [Software citation](CITATION.cff)

## Choosing a threshold

| Goal | Suggested command option | How to interpret the result |
| --- | --- | --- |
| Recover protein families | `-t 0.3` or `-t 0.5` | Weighted Leiden groups sequences by evidence across the graph. Members can fall below the local identity threshold to each other or to the median-length representative. |
| Group similar proteins | `-t 0.7` or `-t 0.9` | Each member has a qualifying alignment to the selected representative. Two other members may fail the cutoff with each other. |
| Keep short fragments with a longer protein | `--coverage-mode shorter` | Switches to the configurable pipeline. One shared region can link otherwise different proteins. |

The first two behaviors require the indexed CPU engine. Check `parameters.protein_engine` in `run_info.json` for `indexed-affine`. See the [clustering guide](https://jlsteenwyk.com/clustkit/advanced/) for the settings that select each pipeline.

## Installation

Use Python 3.10 or newer. Linux x86-64 wheels for CPython 3.10 through 3.14 include the indexed engine. Building it from source requires a C++17 compiler with OpenMP support.

```bash
python -m pip install clustkit
python -c 'from clustkit.links import library_path; print(library_path())'
```

The last command prints the native library path. A result of `None` means the optional build was skipped. Check compiler support for `-std=c++17` and `-fopenmp`, then reinstall from source. Without the extension ClustKIT can still run the configurable pipeline. Use `python -m pip install "clustkit[gpu]"` for optional CuPy support with CUDA 12.x.

## Quick start

```bash
# Cluster proteins at 50% identity using 8 threads
clustkit -i proteins.fasta -o output/ -t 0.5 --threads 8

# Use the configurable pipeline with connected components
clustkit -i proteins.fasta -o output/ -t 0.7 --cluster-method connected --threads 4

# Fragment-tolerant clustering: require coverage of the shorter sequence only
clustkit -i proteins.fasta -o output/ -t 0.9 --coverage-mode shorter --threads 4

# GPU-accelerated alignment
clustkit -i proteins.fasta -o output/ -t 0.3 --device 0 --threads 8
```

Look for these files in the output directory.
- `output/clusters.tsv` — Cluster assignments (sequence_id, cluster_id, is_representative)
- `output/representatives.fasta` — Representative sequences
- `output/run_info.json` — Run settings and statistics. Check `parameters.protein_engine` for `indexed-affine` and `parameters.partition` for `leiden` or `agreement`.
- `output/cluster_size_distribution.png` — Size distribution plot (with `--plot`)

## Pipeline overview

The indexed engine runs on the CPU at thresholds from 0.30 through 1.0 with the default `balanced`, `align`, `auto` and `median` settings. It requires two or more nonempty proteins, at most 32,768 residues per sequence and fewer than 2,147,483,647 total residues.

1. **Find candidate pairs.** Sort by sequence length and residues, combine eligible exact copies, then search a word index of the full collection. Short or sparsely linked proteins get extra comparisons. This bounded search can miss eligible pairs.
2. **Check alignments.** Score proposals with unbanded Smith–Waterman, BLOSUM62 and affine gaps (open 11, extend 1). Direct matches require at least the requested number of identities divided by the shorter length, alignment spans covering 80% of both proteins below 0.50 or 70% otherwise, and at least 20 bits if the shorter protein has fewer than 60 residues.
3. **Group proteins.** Below 0.70 the engine checks terminal support, composition and conflicting partial matches. It can accept a near miss if an end-to-end alignment meets the identity and overlap tests. This reduces shared-domain errors without eliminating them. From 0.70 it uses only direct matches and chooses a representative with verified links to every member.
4. **Write results.** Restore all input records. Among identical copies the representative ID can depend on input order.

Explicit GPU or `--device auto` selection, manual clustering methods, other representative strategies, alternative identity or coverage rules, refinement overrides, and inputs outside the index limits use the configurable pipeline. That path has its own search and partition rules. Switching a setting can therefore change both membership and representative sequences. The indexed engine keeps one collection at 50,000 and 100,000 sequences, where the configurable path can switch to cascades or blocks.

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
| `--borderline-refinement` | Use the configurable pipeline's global recheck. The indexed engine has a separate near-miss test below 0.70. | off |
| `--clustering-mode` | `balanced`, `accurate` or `fast`. The latter two use the configurable pipeline. | `balanced` |
| `--sensitivity` | LSH sensitivity for `--alignment kmer`: `low`, `medium`, `high` | per mode |
| `--sketch-size` | MinHash sketch size for `--alignment kmer` | 128 |
| `-k, --kmer-size` | K-mer size for sketching (`--alignment kmer`) | 5 |
| `--representative` | `median` (nearest median length, restricted to verified centers at high identity), `longest`, `centroid` or `most_connected` | `median` |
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

## Tests and coverage

Run `python -m pytest` from a development checkout. To reproduce the
[GitHub Actions coverage report](https://github.com/JLSteenwyk/clustkit/actions/workflows/coverage.yml)
on Linux, use a Python 3.12 virtual environment with GCC, G++ and OpenMP.

```sh
python -m pip install -e ".[dev]"
python -c 'from clustkit.links import library_path; assert library_path()'
gcc -O3 -fopenmp -shared -fPIC -o clustkit/csrc/sw_align.so clustkit/csrc/sw_align.c -lm
gcc -O3 -fopenmp -shared -fPIC -o clustkit/csrc/kmer_score.so clustkit/csrc/kmer_score.c -lm
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=4 bash tests/run_coverage.sh
```

The script runs the full suite with Numba enabled. It then repeats small
kernel tests with `NUMBA_DISABLE_JIT=1` so coverage.py can trace their Python
source. Each line counts once in the combined `coverage.xml` report. CI requires
more than 90% Python line coverage.

The percentage covers the Python package, including GPU dispatch. It does
not measure native C, C++ or CUDA source lines. With the `gpu` extra and a
CUDA device, `python -m pytest tests/test_cuda.py` compares GPU results with
CPU results. Multi-GPU checks require two devices.

## License

MIT License. See [LICENSE](https://github.com/JLSteenwyk/clustkit/blob/main/LICENSE) for details.
