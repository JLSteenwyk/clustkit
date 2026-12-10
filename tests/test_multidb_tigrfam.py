import importlib.util
from pathlib import Path


MODULE_PATH = Path(__file__).parents[1] / "benchmarks" / "multidb" / "prepare_tigrfam.py"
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
