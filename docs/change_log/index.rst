.. _change_log:


Change log
==========

^^^^^

**Unreleased**

- Coverage-aware edge acceptance: pairs are linked only when the best local
  alignment spans at least ``--min-coverage`` of both sequences (default 0.8
  below 50% identity, 0.7 at 50% and above); ``--coverage-mode shorter`` keeps
  fragments with their full-length parents. This removes spurious merges
  between short sequences and between multi-domain proteins that share one
  domain.
- Pairs whose shorter sequence is under 60 residues must also reach 20 bits
  (BLOSUM62 11/1 Karlin-Altschul statistics), which removes chance alignments
  between short peptides at low thresholds.
- ``--identity-mode alignment`` offers identity over alignment columns
  including gaps (BLAST/MMseqs2 convention) as an alternative to the default
  CD-HIT-style identity over the shorter sequence.
- Between 50% and 90% identity the automatic clustering method is now
  ``refined``: connected components, with Leiden applied inside components of
  more than 100 members only when the parts are much tighter than the requested
  threshold (mean within-part identity at least 30% of the remaining identity
  range above the threshold and 0.08 above the between-part identity). Curated
  seed families chained near the threshold stay whole; families of close
  orthologs joined by near-threshold edges are split into taxonomy-consistent
  groups. When a component fails those tests, parts of at least 20 members
  whose own within-part identity exceeds the threshold by 40% of the
  remaining range are still reported as clusters and the loose remainder is
  partitioned with the same threshold-weighted Leiden
  (``--refine-remainder-mode``); a component that fails the tests is split
  along its Leiden parts anyway when at least 25% of its members have a
  neighbour at 90% identity or above (``--refine-redundant-fraction``,
  ``--refine-redundant-identity``); parts larger than 100 members are
  re-examined recursively (``--refine-max-depth``, default 2).
  ``--refine-min-size``, ``--refine-min-cohesion``, ``--refine-min-gap``,
  ``--refine-peel-cohesion`` and ``--refine-peel-size`` expose the remaining
  rules; ``--cluster-method connected`` restores plain connected components.
- At 50% identity and above, candidates ranked beyond the per-sequence budget
  are kept, up to a ceiling (1024 in ``balanced`` mode), when their diagonal
  k-mer score reaches 8 shared k-mers, and the k-mer frequency filter moved
  from the 99th to the 99.9th percentile. Dense families (hundreds of true neighbours per
  sequence) previously lost up to a fifth of their true pairs at 50% identity
  and 4% at 70%; diverse inputs gain at most a few percent more candidates.
- Candidate generation now uses a diagonal-aware k-mer index over all sequences
  (exact 5-mers at >=70% identity, reduced-alphabet 5-mers at 50-70%, reduced
  4-mers below 50%) plus exhaustive comparison of short sequences, replacing
  MinHash/LSH buckets for alignment mode. Near-identical pairs are no longer
  missed at 90% identity and low-identity runs are several times faster.
- The C, Numba, and GPU Smith-Waterman kernels report the aligned span of both
  sequences and give identical results.
- Leiden partitioning uses a fixed random seed so repeated runs are reproducible.
- Fixed a buffer overflow in the k-mer index scorer on long, low-complexity
  sequences, and a reduced-alphabet encoding mismatch in hybrid candidate
  augmentation.

^^^^^

**0.1.0**

- Initial release
- Six-phase pipeline: MinHash sketching, LSH, banded Smith-Waterman alignment, graph construction, Leiden community detection, representative selection
- Optional local-to-global borderline refinement across identity thresholds
- Threshold-aware clustering k-mers and high-identity candidate generation with 2-mers and single-position LSH tables
- Threshold-aware automatic clustering with Leiden, connected components, or greedy available explicitly
- Clustering mode presets: balanced, accurate, fast
- GPU-accelerated Smith-Waterman alignment via CuPy (optional)
- C/OpenMP alignment kernel with multi-threaded execution
- Output formats: TSV and CD-HIT-compatible
- Representative selection: longest, centroid, most_connected

^^^^^
