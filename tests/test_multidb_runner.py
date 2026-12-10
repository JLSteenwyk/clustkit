import importlib.util
import sys
from pathlib import Path


MODULE_DIR = Path(__file__).parents[1] / "benchmarks" / "multidb"
sys.path.insert(0, str(MODULE_DIR))
SPEC = importlib.util.spec_from_file_location("multidb_runner", MODULE_DIR / "run_matrix.py")
runner = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(runner)


def test_cdhit_word_lengths_follow_documented_ranges():
    assert runner.cdhit_word_length(0.9) == 5
    assert runner.cdhit_word_length(0.7) == 5
    assert runner.cdhit_word_length(0.6) == 4
    assert runner.cdhit_word_length(0.5) == 3
    assert runner.cdhit_word_length(0.4) == 2
    assert runner.cdhit_word_length(0.3) is None


def test_mmseqs_workflows_have_distinct_commands(tmp_path):
    linclust, linclust_output = runner.command_for(
        "linclust", Path("input.fa"), tmp_path, 0.5, 8, False
    )
    mmseqs, mmseqs_output = runner.command_for(
        "mmseqs2", Path("input.fa"), tmp_path, 0.5, 8, False
    )
    assert linclust[1] == "easy-linclust"
    assert mmseqs[1] == "easy-cluster"
    assert linclust_output.name == "result_cluster.tsv"
    assert mmseqs_output.name == "result_cluster.tsv"


def test_clustkit_borderline_flag_is_explicit(tmp_path):
    command, output = runner.command_for(
        "clustkit", Path("input.fa"), tmp_path, 0.7, 8, True
    )
    assert "--borderline-refinement" in command
    assert command[0] == sys.executable
    assert output == tmp_path / "clusters.tsv"


def test_partial_run_discovery_preserves_existing_results(tmp_path):
    input_path = Path("input.fa")
    truth_path = Path("labels.tsv")
    for method, threshold in (("clustkit", 0.3), ("mmseqs2", 0.9)):
        run_dir = tmp_path / method / str(threshold)
        run_dir.mkdir(parents=True)
        runner.write_json(run_dir / "run.json", {
            "method": method,
            "threshold": threshold,
            "input": str(input_path),
            "truth": str(truth_path),
            "status": "completed",
            "runtime_seconds": 1.0,
        })
    other = tmp_path / "cd-hit" / "0.5"
    other.mkdir(parents=True)
    runner.write_json(other / "run.json", {
        "method": "cd-hit",
        "threshold": 0.5,
        "input": "other.fa",
        "truth": str(truth_path),
        "status": "completed",
    })
    results = runner.collect_existing_results(tmp_path, input_path, truth_path)
    assert [(result["method"], result["threshold"]) for result in results] == [
        ("clustkit", 0.3),
        ("mmseqs2", 0.9),
    ]


def test_competitor_coverage_options_are_explicit(tmp_path):
    cdhit, _ = runner.command_for(
        "cd-hit", Path("input.fa"), tmp_path, 0.7, 8, False, coverage=0.8
    )
    mmseqs, _ = runner.command_for(
        "mmseqs2", Path("input.fa"), tmp_path, 0.7, 8, False, coverage=0.8
    )
    assert cdhit[-4:] == ["-aS", "0.8", "-aL", "0.8"]
    assert mmseqs[-4:] == ["--cov-mode", "0", "-c", "0.8"]
