# Cluster protein sequences

ClustKIT is an open-source command-line tool for protein sequence
clustering. It reads FASTA or FASTQ files and writes cluster assignments
and one representative protein per cluster.

[Browse clustering options](https://jlsteenwyk.com/clustkit/advanced/index.html)

## Quick Start

Use Python 3.10 or newer. Download the [`example proteins`](https://jlsteenwyk.com/clustkit/_downloads/530f3243ffa05e82f8bb6a64a7baa3b3/example.fasta)
and run these commands in the directory containing the file.

```shell
python -m pip install clustkit
clustkit -i example.fasta -o results/ -t 0.9 --threads 2
```

At 90% identity, the six proteins form three clusters. Open
`results/clusters.tsv` to see `seq1` through `seq3` together,
`seq4` and `seq5` together, and `seq6` on its own.

See the [installation guide](https://jlsteenwyk.com/clustkit/getting_started/index.html) for virtual
environments, GPU support, and the indexed CPU engine in ClustKIT 0.2.0.

## Which sequence identity threshold should I use?

To group similar proteins, start with the default 90% identity threshold
(`-t 0.9`). At 70% and above, the indexed CPU engine checks each protein
against its representative. Two members of the same cluster can still
[fall below the cutoff with each other](https://jlsteenwyk.com/clustkit/frequently_asked_questions/index.html#pairwise-cutoff).

To explore more distant protein families, try 30% or 50% identity
(`-t 0.3` or `-t 0.5`). Below 70%, the indexed engine uses weighted
Leiden clustering. Indirect links can connect proteins that fall below the
cutoff. See the [low-identity tutorial](https://jlsteenwyk.com/clustkit/tutorials/index.html) for examples.

## Explore the docs

[Automate with scripts or agents](https://jlsteenwyk.com/clustkit/agents/index.html)
:   Run a known example and verify cluster assignments with Python.

[Follow a tutorial](https://jlsteenwyk.com/clustkit/tutorials/index.html)
:   Cluster your own proteins and inspect the results.

[Choose clustering options](https://jlsteenwyk.com/clustkit/advanced/index.html)
:   Set identity and coverage thresholds and choose representatives.

[Review performance](https://jlsteenwyk.com/clustkit/performance_assessment/index.html)
:   See how clustering quality and thread scaling were measured.

[Find answers](https://jlsteenwyk.com/clustkit/frequently_asked_questions/index.html)
:   Learn how to interpret cluster membership and plan memory use.

## Citation

Cite the version used in your analysis. Run `clustkit --version` to
check the installed version.

> Steenwyk, Jacob L. *ClustKIT* (version 0.2.0). Computer software.
> [GitHub](https://github.com/JLSteenwyk/clustkit).

Find the [ClustKIT package on PyPI](https://pypi.org/project/clustkit/)
or check the [benchmark version and dependencies](https://jlsteenwyk.com/clustkit/performance_assessment/index.html#benchmark-version)
when reproducing an analysis.

[Source](https://jlsteenwyk.com/clustkit/)
