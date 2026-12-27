"""CLI helper tests."""

import json
import re

import pytest
from typer.testing import CliRunner

from clustkit import __version__
from clustkit.cli import app
from clustkit.clustering_mode import resolve_clustering_mode
from clustkit.utils import (
    auto_clustering_lsh_params,
    auto_kmer_for_clustering,
    auto_kmer_for_lsh,
    auto_lsh_params,
)


def test_balanced_mode_defaults():
    sketch_size, sensitivity = resolve_clustering_mode(
        "balanced", 0.4, None, None
    )
    assert sketch_size == 128
    assert sensitivity == "medium"


def test_accurate_mode_is_threshold_aware():
    low_t = resolve_clustering_mode("accurate", 0.3, None, None)
    high_t = resolve_clustering_mode("accurate", 0.4, None, None)

    assert low_t == (128, "high")
    assert high_t == (256, "high")


def test_fast_mode_defaults():
    sketch_size, sensitivity = resolve_clustering_mode("fast", 0.5, None, None)
    assert sketch_size == 128
    assert sensitivity == "low"


def test_clustering_kmer_is_threshold_aware_without_changing_search():
    assert auto_kmer_for_clustering(0.3, "protein", 5) == 2
    assert auto_kmer_for_clustering(0.5, "protein", 5) == 3
    assert auto_kmer_for_clustering(0.7, "protein", 5) == 5
    assert auto_kmer_for_clustering(0.9, "protein", 5) == 2
    assert auto_kmer_for_lsh(0.3, "protein", 5) == 3
    assert auto_kmer_for_lsh(0.5, "protein", 5) == 4
    assert auto_kmer_for_lsh(0.9, "protein", 5) == 5


def test_high_identity_clustering_lsh_does_not_change_search():
    clustering = auto_clustering_lsh_params(0.9, "medium", k=2)
    search = auto_lsh_params(0.9, "medium", k=2)
    assert clustering["num_tables"] == 32
    assert clustering["num_bands"] == 1
    assert search["num_tables"] == 8
    assert search["num_bands"] == 3


def test_explicit_values_override_mode_defaults():
    sketch_size, sensitivity = resolve_clustering_mode(
        "accurate", 0.4, 64, "medium"
    )
    assert sketch_size == 64
    assert sensitivity == "medium"


def test_coverage_defaults_are_exposed():
    from clustkit.clustering_mode import (
        COVERAGE_MODES,
        DEFAULT_COVERAGE_MODE,
        DEFAULT_MIN_COVERAGE,
    )

    assert 0.0 < DEFAULT_MIN_COVERAGE <= 1.0
    assert DEFAULT_COVERAGE_MODE in COVERAGE_MODES
    assert set(COVERAGE_MODES) == {"both", "shorter"}


def _plain_output(result):
    # Typer adds ANSI styling within option names on GitHub Actions.
    return re.sub(r"\x1b\[[0-9;]*m", "", result.output)


def test_cli_rejects_unknown_coverage_mode(tmp_path):
    fasta = tmp_path / "in.fasta"
    fasta.write_text(">a\nMKTAYIAKQRQISFVKSHFSRQ\n>b\nMKTAYIAKQRQISFVKSHFSRQ\n")
    result = CliRunner().invoke(
        app, ["-i", str(fasta), "-o", str(tmp_path / "out"), "--coverage-mode", "longest"]
    )
    assert result.exit_code != 0
    assert "coverage-mode" in _plain_output(result)


def test_cli_runs_with_coverage_options(tmp_path):
    fasta = tmp_path / "in.fasta"
    fasta.write_text(
        ">a\nMKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRQQ\n"
        ">b\nMKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRQA\n"
        ">c\nGCDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY\n"
    )
    out = tmp_path / "out"
    result = CliRunner().invoke(
        app, ["-i", str(fasta), "-o", str(out), "-t", "0.9",
              "--min-coverage", "0.9", "--coverage-mode", "shorter"]
    )
    assert result.exit_code == 0, result.output
    info = json.loads((out / "run_info.json").read_text())
    assert info["parameters"]["min_coverage"] == "0.9"
    assert info["parameters"]["coverage_mode"] == "shorter"
    assert info["num_sequences"] == 3
    assert info["num_clusters"] == 2


def test_min_coverage_default_is_threshold_aware():
    from clustkit.clustering_mode import (
        HIGH_IDENTITY_MIN_COVERAGE,
        LOW_IDENTITY_MIN_COVERAGE,
        resolve_min_coverage,
    )

    assert resolve_min_coverage(0.3) == LOW_IDENTITY_MIN_COVERAGE
    assert resolve_min_coverage(0.5) == HIGH_IDENTITY_MIN_COVERAGE
    assert resolve_min_coverage(0.7) == HIGH_IDENTITY_MIN_COVERAGE
    assert resolve_min_coverage(0.9) == HIGH_IDENTITY_MIN_COVERAGE
    assert LOW_IDENTITY_MIN_COVERAGE > HIGH_IDENTITY_MIN_COVERAGE > 0.5
    assert resolve_min_coverage(0.3, 0.0) == 0.0
    assert resolve_min_coverage(0.9, 0.95) == 0.95


def test_cli_identity_mode_option(tmp_path):
    fasta = tmp_path / "in.fasta"
    fasta.write_text(
        ">a\nMKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRQQ\n"
        ">b\nMKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRQA\n"
    )
    bad = CliRunner().invoke(app, ["-i", str(fasta), "-o", str(tmp_path / "o1"), "--identity-mode", "longer"])
    assert bad.exit_code != 0 and "identity-mode" in _plain_output(bad)
    out = tmp_path / "o2"
    good = CliRunner().invoke(app, ["-i", str(fasta), "-o", str(out), "-t", "0.9", "--identity-mode", "alignment"])
    assert good.exit_code == 0, good.output
    info = json.loads((out / "run_info.json").read_text())
    assert info["parameters"]["identity_mode"] == "alignment"
    assert info["parameters"]["min_coverage"] == "0.7"
    default = CliRunner().invoke(app, ["-i", str(fasta), "-o", str(tmp_path / "o3"), "-t", "0.9"])
    assert default.exit_code == 0, default.output
    assert json.loads((tmp_path / "o3" / "run_info.json").read_text())["parameters"]["identity_mode"] == "shorter"
    assert info["num_clusters"] == 1


def test_cli_refinement_options(tmp_path):
    fasta = tmp_path / "in.fasta"
    fasta.write_text(">a\nMKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRQTLGQHDFSAGEGLYTHMKALRPDEDRLSPLHSVYVDQWDWERVMGDGERQFSTLKSTVEAIWAGIKATEAAVSEEFGLAPFLPDQIHFVHSQELLSRYPDLDAKGRERAIAKDLGAVFLVGIGGKLSDGHRHDVRAPDYDDWSTPSELGHAGLNGDILVWNPVLEDAFELSSMGIRVDADTLKHQLALTGDEDRLELEWHQALLRGEMPQTIGGGIGQSRLTMLLLQLPHIGQVQAGVWPAAVRESVPSLL\n>b\nMKTAYIAKQRQISFVKSHFSRQ\n")
    bad = CliRunner().invoke(app, ["-i", str(fasta), "-o", str(tmp_path / "o1"), "--refine-min-cohesion", "1.5"])
    assert bad.exit_code != 0
    out = tmp_path / "o2"
    good = CliRunner().invoke(
        app,
        ["-i", str(fasta), "-o", str(out), "-t", "0.5", "--refine-min-size", "50", "--refine-min-cohesion", "0.2", "--refine-min-gap", "0.05"],
    )
    assert good.exit_code == 0, good.output
    params = json.loads((out / "run_info.json").read_text())["parameters"]
    assert params["cluster_method_resolved"] == "refined"
    assert params["refine_min_size"] == "50"
    assert params["refine_min_cohesion"] == "0.2"
    assert params["refine_min_gap"] == "0.05"
    default = CliRunner().invoke(app, ["-i", str(fasta), "-o", str(tmp_path / "o3"), "-t", "0.7"])
    assert default.exit_code == 0, default.output
    params = json.loads((tmp_path / "o3" / "run_info.json").read_text())["parameters"]
    assert params["cluster_method_resolved"] == "refined"
    assert params["refine_min_size"] == "100"
    assert params["refine_min_cohesion"] == "0.3"
    assert params["refine_min_gap"] == "0.08"
    assert params["refine_peel_cohesion"] == "0.4"
    assert params["refine_peel_size"] == "20"
    assert params["refine_max_depth"] == "2"
    bad_peel = CliRunner().invoke(app, ["-i", str(fasta), "-o", str(tmp_path / "o4"), "--refine-peel-cohesion", "2"])
    assert bad_peel.exit_code != 0
    assert params["refine_remainder_mode"] == "leiden"
    assert params["refine_redundant_fraction"] == "0.25"
    assert params["refine_redundant_identity"] == "0.9"
    bad_mode = CliRunner().invoke(app, ["-i", str(fasta), "-o", str(tmp_path / "o5"), "--refine-remainder-mode", "random"])
    assert bad_mode.exit_code != 0
    good_mode = CliRunner().invoke(app, ["-i", str(fasta), "-o", str(tmp_path / "o6"), "-t", "0.5", "--refine-remainder-mode", "leiden", "--refine-redundant-fraction", "0.3"])
    assert good_mode.exit_code == 0, good_mode.output
    params = json.loads((tmp_path / "o6" / "run_info.json").read_text())["parameters"]
    assert params["refine_remainder_mode"] == "leiden" and params["refine_redundant_fraction"] == "0.3"


def test_cli_representative_default_and_options(tmp_path):
    fasta = tmp_path / "in.fasta"
    fasta.write_text(
        ">a\nMKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRQQ\n"
        ">b\nMKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRQA\n"
        ">c\nGCDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY\n"
    )
    out = tmp_path / "out"
    result = CliRunner().invoke(app, ["-i", str(fasta), "-o", str(out), "-t", "0.9"])
    assert result.exit_code == 0, result.output
    assert json.loads((out / "run_info.json").read_text())["parameters"]["representative"] == "median"

    result = CliRunner().invoke(
        app, ["-i", str(fasta), "-o", str(tmp_path / "o2"), "-t", "0.9", "--representative", "longest"]
    )
    assert result.exit_code == 0, result.output
    assert json.loads((tmp_path / "o2" / "run_info.json").read_text())["parameters"]["representative"] == "longest"

    result = CliRunner().invoke(
        app, ["-i", str(fasta), "-o", str(tmp_path / "o3"), "-t", "0.9", "--representative", "shortest"]
    )
    assert result.exit_code != 0
    assert "--representative" in _plain_output(result)


def test_version_is_available_without_input_or_output():
    result = CliRunner().invoke(app, ["--version"])
    assert result.exit_code == 0
    assert _plain_output(result).strip() == f"clustkit {__version__}"


def test_missing_required_paths():
    result = CliRunner().invoke(app, [])
    assert result.exit_code == 1
    assert "--input" in _plain_output(result) and "--output" in _plain_output(result)


@pytest.mark.parametrize("option,value,diagnostic", [
    ("--clustering-mode", "unknown", "Clustering mode"),
    ("--refine-min-size", "0", "refine-min-size"),
    ("--refine-min-gap", "1.1", "refine-min-gap"),
    ("--refine-peel-cohesion", "-0.1", "refine-peel-cohesion"),
    ("--refine-max-depth", "0", "refine-max-depth"),
    ("--refine-remainder-mode", "invalid", "refine-remainder-mode"),
    ("--refine-redundant-identity", "0", "refine-redundant-identity"),
])
def test_invalid_option_fails_before_clustering(synthetic_fasta_path, tmp_path, option, value, diagnostic):
    dest = tmp_path / "invalid"
    result = CliRunner().invoke(app, [
        "-i", str(synthetic_fasta_path), "-o", str(dest), option, value
    ])
    assert result.exit_code == 2
    assert diagnostic in _plain_output(result)
    assert not dest.exists()
