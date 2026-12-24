# Automate protein clustering with ClustKIT

Use the ClustKIT command-line interface in scripts, workflows and AI agents.
This example checks an installation using six proteins with known groups.
It needs Python 3.10 or newer.

## Run the example without a checkout

In a virtual environment, run these commands from a new directory.

```shell
python -m pip install clustkit
clustkit --version
curl -fsSLO https://jlsteenwyk.com/clustkit/example.fasta
clustkit -i example.fasta -o example-results -t 0.9 --threads 2
```

The [JSON example](https://jlsteenwyk.com/clustkit/example.json)
contains the input URL, command arguments and expected groups. The six
proteins should form three clusters. Numeric cluster IDs can vary, so
compare the sets of sequence IDs.

## Verify the output with Python

This check uses the Python standard library. Run it in the directory
containing `example-results`.

```python
import csv
import json
from collections import defaultdict
from pathlib import Path

out = Path("example-results")
info = json.loads((out / "run_info.json").read_text())
groups = defaultdict(list)
representatives = []
with (out / "clusters.tsv").open(newline="") as handle:
    for row in csv.DictReader(handle, delimiter="\t"):
        groups[row["cluster_id"]].append(row["sequence_id"])
        if row["is_representative"] == "True":
            representatives.append(row["cluster_id"])

assert info["num_sequences"] == 6 and info["num_clusters"] == 3
assert sorted(map(sorted, groups.values())) == [
    ["seq1", "seq2", "seq3"], ["seq4", "seq5"], ["seq6"]
]
assert sorted(representatives) == sorted(groups)
print(info["version"], info["parameters"].get("protein_engine"))
```

Read `representatives.fasta` for one protein per cluster. Save the input,
command and `run_info.json` with your analysis. An engine value of
`indexed-affine` confirms that the indexed CPU engine ran.
See [Clustering options](https://jlsteenwyk.com/clustkit/advanced/index.html) for other configurations and
[Does every pair in a cluster meet the cutoff?](https://jlsteenwyk.com/clustkit/frequently_asked_questions/index.html#pairwise-cutoff) for the meaning of the identity threshold.

## Choose a resource for your agent

- [AGENTS.md](https://jlsteenwyk.com/clustkit/AGENTS.md) covers setup, source files and tests.
- [llms.txt](https://jlsteenwyk.com/clustkit/llms.txt) links individual Markdown guides.
- [llms-full.txt](https://jlsteenwyk.com/clustkit/llms-full.txt) contains the complete documentation in one file.
- [Software metadata](https://jlsteenwyk.com/clustkit/software.jsonld) identifies the package, repository and license.
- [CITATION.cff](https://jlsteenwyk.com/clustkit/CITATION.cff) gives the software citation. Check the [benchmark version](https://jlsteenwyk.com/clustkit/performance_assessment/index.html#benchmark-version) before citing performance results.

[Source](https://jlsteenwyk.com/clustkit/agents/)
