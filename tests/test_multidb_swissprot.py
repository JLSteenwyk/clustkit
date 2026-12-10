import importlib.util
from pathlib import Path


MODULE_PATH = (
    Path(__file__).parents[1] / "benchmarks" / "multidb" / "prepare_swissprot.py"
)
SPEC = importlib.util.spec_from_file_location("multidb_swissprot", MODULE_PATH)
swissprot = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(swissprot)


class Record:
    cross_references = [
        ("Pfam", "PF00001", "Family", "1"),
        ("GO", "GO:0000001", "F:experimental", "IDA:UniProtKB"),
        ("GO", "GO:0000002", "F:high throughput", "HDA:UniProtKB"),
        ("GO", "GO:0000003", "F:phylogenetic", "IBA:GO_Central"),
        ("GO", "GO:0000004", "F:electronic", "IEA:InterPro"),
        ("GO", "GO:0000005", "P:process", "IDA:UniProtKB"),
    ]


def test_go_molecular_function_evidence_is_separated():
    pfam, go_all, go_experimental = swissprot.annotations(Record())
    assert pfam == {"PF00001"}
    assert go_all == {"GO:0000001", "GO:0000002", "GO:0000003", "GO:0000004"}
    assert go_experimental == {"GO:0000001", "GO:0000002"}


def test_selection_and_split_hashes_are_independent():
    groups = {
        f"PF{index:05d}": [
            {"sequence_id": f"P{index:05d}{member}"} for member in range(2)
        ]
        for index in range(10000)
    }
    partitions, selected = swissprot.select_records(
        groups, max_architectures=1000, max_per_architecture=2,
        seed=2026, validation_fraction=0.4,
    )
    assert len(selected) == 1000
    assert partitions["development"]
    assert partitions["validation"]
    development_architectures = {
        record["sequence_id"][:-1] for record in partitions["development"]
    }
    validation_architectures = {
        record["sequence_id"][:-1] for record in partitions["validation"]
    }
    assert not development_architectures & validation_architectures
    assert 500 <= len(partitions["validation"]) <= 1500
