import importlib.util
import sys
from pathlib import Path


MODULE_DIR = Path(__file__).parents[1] / "benchmarks" / "multidb"
sys.path.insert(0, str(MODULE_DIR))
MODULE_PATH = MODULE_DIR / "prepare_tigrfam.py"
SPEC = importlib.util.spec_from_file_location("multidb_tigrfam", MODULE_PATH)
tigrfam = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(tigrfam)


def test_clusterize_header_taxonomy_parsing():
    description = (
        "WP_000017228.1 dehydrogenase [Acinetobacter baumannii];"
        "TIGR00557(group);cellular organisms(no rank);Bacteria(superkingdom);"
        "Proteobacteria(phylum);Gammaproteobacteria(class);"
        "Moraxellales(order);Moraxellaceae(family);Acinetobacter(genus);"
        "Acinetobacter baumannii(species)"
    )
    assert tigrfam.parse_header(description) == {
        "class": "Gammaproteobacteria",
        "family": "Moraxellaceae",
        "genus": "Acinetobacter",
    }


def test_apple_double_members_are_ignored():
    class Member:
        def __init__(self, name):
            self.name = name

        def isfile(self):
            return True

    assert tigrfam.family_from_member(Member("TIGRFAM_large/._TIGR00001.fas.gz")) is None
    assert tigrfam.family_from_member(Member("TIGRFAM_large/TIGR00001.fas.gz")) == "TIGR00001"


RUNNER_SPEC = importlib.util.spec_from_file_location(
    "multidb_tigrfam_runner", MODULE_DIR / "run_tigrfam.py"
)
tigrfam_runner = importlib.util.module_from_spec(RUNNER_SPEC)
RUNNER_SPEC.loader.exec_module(tigrfam_runner)


def test_family_bootstrap_summary_is_deterministic():
    first = tigrfam_runner.mean_and_ci([0.2, 0.4, 0.6, 0.8], 411)
    second = tigrfam_runner.mean_and_ci([0.2, 0.4, 0.6, 0.8], 411)
    assert first == second
    assert first["mean"] == 0.5
    assert first["num_families"] == 4
    assert first["ci95"][0] >= 0.2
    assert first["ci95"][1] <= 0.8
