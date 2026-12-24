"""Threshold-aware clustering mode defaults."""

# Alignment acceptance defaults. A pair is accepted when its local alignment
# identity (identical residues / shorter sequence length) reaches the
# threshold AND the alignment spans at least the minimum coverage of each
# sequence ("both") or of the shorter sequence only ("shorter").
#
# The default coverage is threshold-aware: below 50% identity, chance local
# alignments between short sequences are common and 80% coverage is needed to
# suppress them; at 50% identity and above they are rare, and 70% coverage
# still separates multi-domain architectures while tolerating the domain
# boundary variation and truncated members found in curated families.
LOW_IDENTITY_MIN_COVERAGE = 0.8
HIGH_IDENTITY_MIN_COVERAGE = 0.7
DEFAULT_MIN_COVERAGE = LOW_IDENTITY_MIN_COVERAGE
DEFAULT_COVERAGE_MODE = "both"
COVERAGE_MODES = ("both", "shorter")

# Identity denominator. "shorter" divides identical residues by the shorter
# sequence length (CD-HIT convention; the default); "alignment" divides by
# alignment columns including gap columns (BLAST / MMseqs2 convention). The
# column denominator improved development sets but lost 0.02-0.03 macro F1 on
# held-out Pfam seed families, so it remains an option.
IDENTITY_MODES = ("shorter", "alignment")
DEFAULT_IDENTITY_MODE = "shorter"

# Pairs whose shorter sequence is below SHORT_SEQUENCE_BITS_LENGTH residues
# must also reach SHORT_SEQUENCE_MIN_BITS bits (BLOSUM62 11/1 Karlin-Altschul
# statistics): at low identity, chance alignments between short sequences
# satisfy identity and coverage but score only 14-23 bits.
SHORT_SEQUENCE_MIN_BITS = 20.0
SHORT_SEQUENCE_BITS_LENGTH = 60

# Refinement of large connected components between 50% and 90% identity.
# A component with more than REFINE_MIN_COMPONENT_SIZE members is partitioned
# with Leiden (edge weights = identity excess over the threshold) only when the
# resulting parts are much tighter than the requested threshold: the mean
# within-part identity must exceed the threshold by REFINE_MIN_COHESION of the
# remaining identity range and exceed the mean between-part identity by
# REFINE_MIN_GAP. Curated seed families chained near the threshold stay intact;
# families of many close orthologs joined by near-threshold edges are split.
REFINE_MIN_COMPONENT_SIZE = 100
REFINE_MIN_COHESION = 0.30
REFINE_MIN_GAP = 0.08
# When a large component fails the gate above, individual Leiden parts that are
# themselves much tighter than the threshold (relative cohesion of at least
# REFINE_PEEL_MIN_COHESION, at least REFINE_PEEL_MIN_SIZE members) are reported
# as their own clusters and the loose remainder is re-split into connected
# components; 0 disables peeling. Parts produced by a refinement are examined
# again, up to REFINE_MAX_DEPTH levels (deeper recursion resolves genera at the
# expense of coarser ranks).
REFINE_PEEL_MIN_COHESION = 0.40
REFINE_PEEL_MIN_SIZE = 20
REFINE_MAX_DEPTH = 2
# How the loose remainder of a peeled component is partitioned: "connected"
# (connected components), "leiden" (threshold-shifted Leiden) or "star"
# (greedy set-cover stars around representatives).
REFINE_REMAINDER_MODES = ("connected", "leiden", "star")
REFINE_REMAINDER_MODE = "leiden"
# A component that fails the gate is nevertheless split along its Leiden parts
# when at least this fraction of its members has a neighbour at identity
# >= REFINE_REDUNDANT_IDENTITY (redundant data such as many strains of one
# species); 0 disables the rule. Curated seed sets have almost no such pairs.
REFINE_REDUNDANT_FRACTION = 0.25
REFINE_REDUNDANT_IDENTITY = 0.9


def resolve_min_coverage(threshold: float, requested: float | None = None) -> float:
    """Return the minimum alignment coverage for an identity threshold.

    ``requested`` overrides the threshold-aware default when it is not None.
    """
    if requested is not None:
        return float(requested)
    if threshold >= 0.5:
        return HIGH_IDENTITY_MIN_COVERAGE
    return LOW_IDENTITY_MIN_COVERAGE


# Representative selection. "median" picks the member whose length is closest
# to the cluster's median length (ties to the longer sequence): the typical
# member. "longest" (the CD-HIT convention) picks the longest member, which in
# clusters mixing domain architectures is the one carrying an extra domain.
REPRESENTATIVE_METHODS = ("median", "longest", "centroid", "most_connected")
DEFAULT_REPRESENTATIVE = "median"


def resolve_clustering_mode(
    clustering_mode: str,
    threshold: float,
    sketch_size: int | None = None,
    sensitivity: str | None = None,
) -> tuple[int, str]:
    """Resolve sketch size and sensitivity for a clustering mode."""
    mode = clustering_mode.lower()
    if mode not in {"balanced", "accurate", "fast"}:
        raise ValueError(
            "Clustering mode must be 'balanced', 'accurate', or 'fast'."
        )

    if mode == "balanced":
        resolved_sketch = 128
        resolved_sensitivity = "medium"
    elif mode == "accurate":
        resolved_sensitivity = "high"
        resolved_sketch = 128 if threshold <= 0.35 else 256
    else:
        resolved_sketch = 128
        resolved_sensitivity = "low"

    if sketch_size is not None:
        resolved_sketch = sketch_size
    if sensitivity is not None:
        resolved_sensitivity = sensitivity

    return resolved_sketch, resolved_sensitivity
