# Installation and first run

Note

ClustKIT 0.2.0 includes the indexed CPU engine in Linux x86-64 wheels
for CPython 3.10 through 3.14. Other platforms may require a source
build with C++17 and OpenMP. Check `run_info.json` for `indexed-affine`.

## Install from PyPI

Use Python 3.10 or newer. On macOS or Linux, create a virtual environment
and activate it before installing ClustKIT.

```shell
python -m venv .venv
source .venv/bin/activate
python -m pip install clustkit
```

Run the activation command again in each new terminal. Use `deactivate`
when you finish.

For GPU alignment with CUDA 12.x, install the GPU dependencies with
`python -m pip install "clustkit[gpu]"`.

## Run an example

Download [`example.fasta`](https://jlsteenwyk.com/clustkit/_downloads/530f3243ffa05e82f8bb6a64a7baa3b3/example.fasta) and run the following
command from the directory where you saved it.

```shell
clustkit -i example.fasta -o results/ -t 0.9 --threads 2
```

This example produces three clusters. The `results/` directory contains
three files.

`clusters.tsv`
:   Each row gives the sequence ID, cluster ID, and representative flag.
    Cluster numbers can vary between versions.

`representatives.fasta`
:   One protein sequence per cluster.

`run_info.json`
:   Parameters and statistics for the run.

For your own data, replace `example.fasta` with your FASTA or FASTQ file
and choose a new output directory. See [Tutorials](https://jlsteenwyk.com/clustkit/tutorials/index.html) for examples.

## Install from source

```shell
git clone https://github.com/JLSteenwyk/ClustKIT.git
cd ClustKIT
python -m pip install -e ".[dev]"
```

The indexed CPU engine described in [Clustering options](https://jlsteenwyk.com/clustkit/advanced/index.html) requires a
C++17 compiler with OpenMP support when built from source. Installation can succeed even if
the extension is skipped. After running the example, check that
`parameters.protein_engine` in `results/run_info.json` is `indexed-affine`
to confirm that the indexed engine ran.

[Source](https://jlsteenwyk.com/clustkit/getting_started/)
