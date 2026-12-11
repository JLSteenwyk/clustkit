.. _advanced:


Advanced usage
==============

^^^^^

ClustKIT clusters protein sequences through a six-phase pipeline: k-mer index
candidate generation, banded Smith-Waterman alignment, coverage-aware edge
acceptance, similarity graph construction, graph partitioning, and representative
selection. Many aspects of this pipeline can be tuned via command-line options.

|

General usage
-------------

.. code-block:: shell

	clustkit -i <input.fasta> -o <output_dir> [options]

|

Identity threshold
------------------

The ``-t`` / ``--threshold`` option sets the sequence identity threshold (0.0-1.0).
Pairs with identity below this threshold are excluded from the similarity graph.

.. code-block:: shell

	# cluster at 30% identity (low-identity regime)
	clustkit -i proteins.fasta -o output/ -t 0.3

	# cluster at 90% identity (high-identity regime)
	clustkit -i proteins.fasta -o output/ -t 0.9

Default: ``0.9``

Identity is the number of identical aligned residues in the best local alignment
divided by the length of the shorter sequence, the same definition used by CD-HIT.
``--identity-mode alignment`` divides by the number of alignment columns including
gap columns instead (the BLAST and MMseqs2 convention); it is stricter for gapped
alignments and more lenient for partial ones, and on held-out Pfam seed families it
recovered fewer family pairs, so it is not the default. A pair is linked only when it
also satisfies the alignment coverage rule described below, and pairs whose shorter
sequence is under 60 residues must additionally score at least 20 bits so that
chance alignments between short peptides are not linked at low thresholds.

.. code-block:: shell

	# BLAST/MMseqs2-style identity over alignment columns
	clustkit -i proteins.fasta -o output/ -t 0.5 --identity-mode alignment

Default: ``--identity-mode shorter``

|

Alignment coverage
------------------

Local alignments can score well on a shared domain or a short fragment while
leaving most of one sequence unaligned. ``--min-coverage`` sets the fraction of
sequence length that the best local alignment must span for two sequences to be
linked. Its default is threshold-aware: 0.8 below 50% identity, where chance
local alignments between short sequences are common, and 0.7 at 50% identity
and above, where they are rare and the rule only needs to separate multi-domain
architectures while tolerating domain-boundary variation. ``--coverage-mode``
controls which sequences the rule applies to:

- ``both`` -- The alignment must cover at least ``--min-coverage`` of both
  sequences (default). Two-domain proteins that share one domain are kept apart,
  and short fragments do not merge with full-length sequences.
- ``shorter`` -- The alignment must cover at least ``--min-coverage`` of the
  shorter sequence only. Fragments cluster with their full-length parents, but
  shared domains can link different architectures.

.. code-block:: shell

	# default: 70% coverage of both sequences at 50% identity
	clustkit -i proteins.fasta -o output/ -t 0.5

	# stricter, MMseqs2-like 80% coverage at any threshold
	clustkit -i proteins.fasta -o output/ -t 0.7 --min-coverage 0.8

	# fragment-tolerant clustering
	clustkit -i proteins.fasta -o output/ -t 0.9 --coverage-mode shorter

	# disable the coverage requirement entirely
	clustkit -i proteins.fasta -o output/ -t 0.5 --min-coverage 0

Default: ``--min-coverage`` 0.8 below 50% identity and 0.7 otherwise, ``--coverage-mode both``

|

Candidate generation
--------------------

Before alignment, every sequence is scored against a k-mer index of the whole
input. Shared k-mers that fall on a consistent alignment diagonal rank the
targets, and the best-scoring targets per query become alignment candidates. The
alphabet and k-mer size follow the identity threshold: exact 5-mers at 70%
identity and above, 5-mers on a 9-letter reduced alphabet between 50% and 70%,
and reduced-alphabet 4-mers below 50%. K-mers above the 99.9th percentile of
index frequency are skipped when scoring.

The per-sequence candidate budget (256 in ``balanced`` mode) can saturate in
dense families, where one sequence has several hundred true neighbours at the
threshold. Targets ranked beyond the budget are therefore still kept, up to a
ceiling (1024 in ``balanced`` mode), when their diagonal k-mer score reaches 8
shared k-mers. This applies at 50% identity and above; below 50% the extension is
off, because the extra true edges it finds inside dense families make the
low-identity Leiden partition coarser and taxonomically mixed while curated
families gain almost nothing. On diverse inputs candidates beyond the budget score
at chance level and are not extended, so the cost stays with the dense inputs
that need it.

K-mer prefilters lose sensitivity for short sequences at low identity, so
sequences below a mode-dependent length (150 residues below 50% identity and 80
residues between 50% and 70% in ``balanced`` mode) are compared exhaustively
against every sequence whose length ratio could satisfy the coverage rule.

|

Clustering mode
---------------

The ``--clustering-mode`` option provides threshold-aware presets that configure
how many k-mer index candidates are kept per sequence and the short-sequence
length below which sequences are compared exhaustively. In ``--alignment kmer``
mode the presets configure sketch size and LSH sensitivity instead.

- ``balanced`` -- 256 candidates per sequence, extended to 1024 for targets with
  strong k-mer evidence; exhaustive comparison below 150 residues under 50%
  identity and below 80 residues between 50% and 70% (default)
- ``accurate`` -- 512 candidates per sequence, extended to 2048; exhaustive
  comparison below 200 and 100 residues respectively. Slower.
- ``fast`` -- 128 candidates per sequence, extended to 256, and no exhaustive
  short-sequence comparison. Lower sensitivity for short sequences at low
  thresholds.

.. code-block:: shell

	clustkit -i proteins.fasta -o output/ -t 0.3 --clustering-mode accurate

Default: ``balanced``

|

Clustering method
-----------------

The ``--cluster-method`` option selects how the similarity graph is partitioned into clusters.

- ``auto`` -- Threshold-aware partitioning (default): Leiden below 50% and at 90%+ identity;
  ``refined`` connected components from 50% up to (but excluding) 90% identity.
- ``leiden`` -- Leiden community detection. Optimizes a global modularity objective.
  Produces well-connected clusters, especially at low identity thresholds.
- ``connected`` -- Connected components. Every pair of sequences above threshold in the same
  component becomes one cluster. Fast but may merge distinct families.
- ``greedy`` -- Greedy centroid-based clustering. Processes sequences by descending degree;
  each unassigned high-degree node claims its unassigned neighbors.
- ``refined`` -- Connected components, then Leiden inside components with more than
  ``--refine-min-size`` members (default 100), kept only when the parts are much
  tighter than the requested threshold (see below).

Connected components give the highest family recall between 50% and 90% identity on
curated domain families, but they link sequences transitively: a family of many close
orthologs is chained into one cluster even when its members fall into groups that are
far more similar to each other than the requested identity. The ``refined`` method
(the default in this range) partitions such a component with Leiden, weighting each
edge by its identity excess over the threshold, and keeps the partition only when
two cohesion tests pass: the mean within-part identity must exceed the threshold by
at least ``--refine-min-cohesion`` of the remaining identity range (default 0.30, so
0.65 at a 50% threshold and 0.79 at 70%), and it must exceed the mean between-part
identity by at least ``--refine-min-gap`` (default 0.08). Components whose members
are all near the threshold, as in curated seed alignments, therefore stay whole,
while chains of tight groups are split. When a component fails those tests, parts
that are individually tight are still reported: a part with at least
``--refine-peel-size`` members (default 20) whose own within-part identity exceeds
the threshold by at least ``--refine-peel-cohesion`` of the remaining range (default
0.40, so 0.70 at a 50% threshold) becomes a cluster, and the loose remainder is
partitioned with the same threshold-weighted Leiden (``--refine-remainder-mode
leiden``; ``connected`` or ``star`` are alternatives). A component that fails the
cohesion tests is split along its Leiden parts anyway when it is redundant, that is
when at least ``--refine-redundant-fraction`` of its members (default 0.25) have a
neighbour at ``--refine-redundant-identity`` or above (default 0.9): curated seed
sets have almost no such pairs, families of many strains have them throughout.
Parts larger than ``--refine-min-size`` produced by any of these steps are examined
again, up to ``--refine-max-depth`` levels (default 2; deeper recursion resolves
genera at the expense of coarser ranks). A family of many close orthologs therefore
resolves down to its tight groups while a curated family chained near the threshold
is never touched. Setting the gates, ``--refine-peel-cohesion`` and
``--refine-redundant-fraction`` to 0 refines every large component unconditionally;
``--cluster-method connected`` disables refinement.

.. code-block:: shell

	# Automatic threshold-aware partitioning (default)
	clustkit -i proteins.fasta -o output/ -t 0.5 --cluster-method auto

	# Explicit Leiden community detection
	clustkit -i proteins.fasta -o output/ -t 0.5 --cluster-method leiden

	# Connected components
	clustkit -i proteins.fasta -o output/ -t 0.7 --cluster-method connected

	# Greedy centroid-based
	clustkit -i proteins.fasta -o output/ -t 0.7 --cluster-method greedy

Default: ``auto``

|

Alignment method
----------------

The ``--alignment`` option controls how pairwise similarity is computed.

- ``align`` -- Banded Smith-Waterman alignment with BLOSUM62 scoring and affine gap penalties.
  Accurate, especially at low identity thresholds. This is the default.
- ``kmer`` -- K-mer overlap scoring. Faster but less accurate below ~50% identity.

.. code-block:: shell

	# Smith-Waterman alignment (default, accurate)
	clustkit -i proteins.fasta -o output/ -t 0.3 --alignment align

	# K-mer scoring (fast)
	clustkit -i proteins.fasta -o output/ -t 0.7 --alignment kmer

Default: ``align``

Borderline refinement
---------------------

``--borderline-refinement`` enables a two-stage similarity check across identity thresholds.
It admits local Smith-Waterman pairs down to 90% of the requested threshold, then
recomputes borderline hits with global Needleman-Wunsch identity before accepting them.
This recovers terminal-trimmed homologs while rejecting short local matches without
global support.

.. code-block:: shell

	clustkit -i proteins.fasta -o output/ -t 0.5 --borderline-refinement

Default: off.

|

Threads
-------

The ``--threads`` option controls the number of CPU threads used for alignment.

.. code-block:: shell

	clustkit -i proteins.fasta -o output/ -t 0.5 --threads 8

Default: ``1``

|

GPU acceleration
----------------

The ``--device`` option enables GPU-accelerated Smith-Waterman alignment using CuPy.
This requires the ``clustkit[gpu]`` installation.

- ``cpu`` -- CPU only (default)
- ``auto`` -- Benchmark a sample to pick the fastest device
- ``0``, ``1``, ... -- Specific GPU device ID

.. code-block:: shell

	# Use first GPU
	clustkit -i proteins.fasta -o output/ -t 0.3 --device 0

	# Auto-detect fastest device
	clustkit -i proteins.fasta -o output/ -t 0.3 --device auto

Default: ``cpu``

|

LSH sensitivity
---------------

The ``--sensitivity`` option overrides the LSH sensitivity set by ``--clustering-mode``
when ``--alignment kmer`` is used. It has no effect in the default alignment mode,
which does not use LSH. Higher sensitivity finds more candidate pairs but is slower.

- ``low`` -- Fewer candidates, faster
- ``medium`` -- Balanced
- ``high`` -- More candidates, slower

.. code-block:: shell

	clustkit -i proteins.fasta -o output/ -t 0.3 --sensitivity high

Default: set by ``--clustering-mode``

|

Sketch size
-----------

The ``--sketch-size`` option sets the number of MinHash signatures per sequence in
``--alignment kmer`` mode. Larger sketches improve candidate recall but increase
memory usage. Overrides the value set by ``--clustering-mode``.

.. code-block:: shell

	clustkit -i proteins.fasta -o output/ --sketch-size 256

Default: set by ``--clustering-mode``

|

K-mer size
----------

The ``-k`` / ``--kmer-size`` option sets the k-mer length for MinHash sketching in
``--alignment kmer`` mode.

.. code-block:: shell

	clustkit -i proteins.fasta -o output/ -k 3

Default: ``5``

|

Representative selection
------------------------

The ``--representative`` option controls how a representative sequence is chosen for each cluster.

- ``longest`` -- Longest sequence in the cluster (default)
- ``centroid`` -- Sequence with highest average similarity to other cluster members
- ``most_connected`` -- Sequence with the most edges in the similarity graph

.. code-block:: shell

	clustkit -i proteins.fasta -o output/ --representative centroid

Default: ``longest``

|

Output format
-------------

The ``--format`` option controls the output format.

- ``tsv`` -- Tab-separated file with columns: sequence_id, cluster_id, is_representative (default)
- ``cdhit`` -- CD-HIT-style ``.clstr`` format for compatibility with existing pipelines

.. code-block:: shell

	clustkit -i proteins.fasta -o output/ --format cdhit

Default: ``tsv``

|

Plot output
-----------

The ``--plot`` flag generates a two-panel cluster size distribution figure
saved as ``cluster_size_distribution.png`` in the output directory.

.. code-block:: shell

	clustkit -i proteins.fasta -o output/ -t 0.5 --threads 8 --plot

.. image:: /_static/img/cluster_size_distribution.png
   :width: 100%
   :align: center

The left panel shows a histogram of cluster sizes (log-scaled x-axis) with the
singleton count annotated. The right panel shows cumulative sequence coverage:
the fraction of sequences in clusters of at least a given size. Together, these
panels provide a quick sanity check of clustering granularity.

|

All options
-----------

.. list-table::
   :widths: 25 50 25
   :header-rows: 1

   * - Option
     - Description
     - Default
   * - ``-i``, ``--input``
     - Input FASTA/FASTQ file
     - required
   * - ``-o``, ``--output``
     - Output directory
     - required
   * - ``-t``, ``--threshold``
     - Identity threshold (0.0-1.0)
     - 0.9
   * - ``--threads``
     - Number of CPU threads
     - 1
   * - ``--device``
     - ``cpu``, ``auto``, or GPU device ID (e.g., ``0``)
     - ``cpu``
   * - ``--cluster-method``
     - ``auto``, ``leiden``, ``connected``, ``greedy``, or ``refined``
     - ``auto``
   * - ``--refine-min-size``
     - Component size above which ``refined`` applies Leiden
     - 100
   * - ``--refine-min-cohesion``
     - Minimum within-part identity excess over the threshold, as a fraction of the remaining range
     - 0.30
   * - ``--refine-min-gap``
     - Minimum within-part minus between-part identity
     - 0.08
   * - ``--refine-peel-cohesion``
     - Relative cohesion at which an individually tight part of a component that failed the gate is still reported (0 disables)
     - 0.40
   * - ``--refine-peel-size``
     - Minimum members for a peeled part
     - 20
   * - ``--refine-max-depth``
     - Levels of re-examination for parts larger than ``--refine-min-size``
     - 2
   * - ``--refine-remainder-mode``
     - ``connected``, ``leiden`` or ``star`` for the loose remainder of a peeled component
     - ``leiden``
   * - ``--refine-redundant-fraction``
     - Fraction of members with a near-identical neighbour above which a component that failed the gate is split anyway (0 disables)
     - 0.25
   * - ``--refine-redundant-identity``
     - Identity that defines a near-identical neighbour
     - 0.9
   * - ``--alignment``
     - ``align`` (SW, accurate) or ``kmer`` (fast)
     - ``align``
   * - ``--identity-mode``
     - Identity denominator: the ``shorter`` sequence or ``alignment`` columns
     - ``shorter``
   * - ``--min-coverage``
     - Minimum fraction of sequence length the alignment must span (0 disables)
     - 0.8 below 50% identity, 0.7 otherwise
   * - ``--coverage-mode``
     - ``both`` sequences or the ``shorter`` sequence only
     - ``both``
   * - ``--borderline-refinement``
     - Recover and globally confirm borderline alignment pairs
     - off
   * - ``--clustering-mode``
     - ``balanced``, ``accurate``, or ``fast``
     - ``balanced``
   * - ``--sensitivity``
     - LSH sensitivity (``--alignment kmer``): ``low``, ``medium``, ``high``
     - per mode
   * - ``--sketch-size``
     - MinHash sketch size (``--alignment kmer``)
     - 128
   * - ``-k``, ``--kmer-size``
     - K-mer size for sketching (``--alignment kmer``)
     - 5
   * - ``--representative``
     - ``longest``, ``centroid``, or ``most_connected``
     - ``longest``
   * - ``--format``
     - Output format: ``tsv`` or ``cdhit``
     - ``tsv``
   * - ``--plot``
     - Generate cluster size distribution plot
     - off

^^^^^
