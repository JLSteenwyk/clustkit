# ClustKIT guide for agents

ClustKIT clusters protein sequences from FASTA or FASTQ files and selects one
representative protein per cluster. Use the `clustkit` command for automation.

## Run a known example

Use Python 3.10 or newer in a virtual environment. From the repository root,
run the following commands in a shell. Choose a fresh output directory for each run.

```sh
python -m pip install clustkit
clustkit --version
clustkit -i docs/getting_started/example.fasta -o example-results -t 0.9 --threads 2
```

Without a clone, download the [same six proteins](https://jlsteenwyk.com/clustkit/example.fasta)
and use `-i example.fasta`. The expected groups are `seq1, seq2, seq3`,
`seq4, seq5` and `seq6`. Compare sets of sequence IDs because numeric
cluster labels can change. See the [machine-readable example](https://jlsteenwyk.com/clustkit/example.json).

## Interpret the output

- `clusters.tsv` has columns `sequence_id`, `cluster_id` and `is_representative`. Read it as tab-delimited text. The flag is the string `True` or `False`.
- `representatives.fasta` contains one record per cluster.
- `run_info.json` includes `version`, `num_sequences`, `num_clusters` and `parameters`. Record the command, version and actual engine with each result.

The indexed CPU engine reports `parameters.protein_engine` as `indexed-affine`.
At 70% identity or higher it verifies each member against the representative.
Two members can still fall below the threshold with each other. Below 70%,
weighted Leiden clustering can link proteins indirectly. GPU requests, manual
method choices or a missing native extension can select a different pipeline.
Check [command options](https://jlsteenwyk.com/clustkit/advanced/) before comparing results.

## Work on the repository

Install the checkout with `python -m pip install -e ".[dev]"` in a separate
environment. The optional indexed engine needs C++17 and OpenMP. Check
`python -c "from clustkit.links import library_path; print(library_path())"`.
A result of `None` means the native library is unavailable.

- CLI options live in `clustkit/cli.py`. Engine selection and output are in `clustkit/pipeline.py`.
- Indexed clustering uses `clustkit/adaptive.py`, `clustkit/agreement.py`, `clustkit/links.py` and `clustkit/csrc/links.cpp`.
- Run `python -m pytest tests/test_cli.py tests/test_protein_engine.py` for targeted checks and `python -m pytest` for the full suite. Check skipped native tests.
- Follow the [coverage instructions](https://github.com/JLSteenwyk/clustkit/blob/main/README.md#tests-and-coverage) to build the CPU libraries and run `bash tests/run_coverage.sh`. The combined compiled and interpreted report must exceed 90% Python line coverage.
- Edit Sphinx sources in `docs/`. Install `python -m pip install -r docs/requirements.txt` and build with `python -m sphinx -W -E -b html docs docs/_build/html`. Page summaries and generated Markdown exports live in `docs/discovery.py`.

## Evidence and citation

Check [benchmark provenance](https://jlsteenwyk.com/clustkit/performance_assessment/#benchmark-version)
before attributing performance to a release. The indexed engine first shipped
in 0.2.0. The benchmark snapshot still reported 0.1.2 and differed from the
published 0.1.2 package. Cite the version actually used.

[Documentation index](https://jlsteenwyk.com/clustkit/llms.txt) ·
[Full documentation](https://jlsteenwyk.com/clustkit/llms-full.txt) ·
[Source](https://github.com/JLSteenwyk/clustkit) ·
[Package](https://pypi.org/project/clustkit/)
