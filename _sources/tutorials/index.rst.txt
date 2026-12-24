.. _tutorials:


Tutorials
=========

.. note::

   ClustKIT 0.2.0 includes the indexed CPU engine in Linux x86-64 wheels
   for CPython 3.10 through 3.14. Other platforms may require a source
   build with C++17 and OpenMP. Check ``run_info.json`` for ``indexed-affine``.

The following tutorials demonstrate common ClustKIT workflows using real protein sequence data.


Tutorial 1: Basic clustering
-----------------------------

This tutorial walks through a basic clustering run at 50% identity.

.. code-block:: shell

	# Cluster proteins at 50% identity using 8 threads
	clustkit -i proteins.fasta -o results_50/ -t 0.5 --threads 8

This produces three output files:

- ``results_50/clusters.tsv`` -- Cluster assignments
- ``results_50/representatives.fasta`` -- Representative sequences
- ``results_50/run_info.json`` -- Run statistics

Look for ``indexed-affine`` in ``parameters.protein_engine`` and
``leiden`` in ``parameters.partition`` in the JSON file. If these fields
are absent, see :ref:`advanced` for installation and configuration checks.

The ``clusters.tsv`` file is tab-separated with three columns:

.. code-block:: none

	sequence_id	cluster_id	is_representative
	seq_001	0	True
	seq_042	0	False
	seq_007	1	True
	...


Tutorial 2: Low-identity clustering
------------------------------------

For distant protein families, start with the default CPU command. The
indexed engine weighs evidence from both ends of each protein and can
recheck near misses by end-to-end alignment.

.. code-block:: shell

	# Cluster at 30% identity
	clustkit -i proteins.fasta -o results_30/ -t 0.3 --threads 8

Some members of a family can fall below 30% local identity to each other.
The ``accurate`` preset uses the configurable pipeline and a different
search budget. It can change both membership and runtime.


Tutorial 3: GPU-accelerated clustering
---------------------------------------

The configurable pipeline can use a GPU for alignment. From this source
checkout, install the optional dependencies for CUDA 12.x.

.. code-block:: shell

	# Install with GPU support
	python -m pip install -e ".[gpu]"

	# Cluster using a single GPU
	clustkit -i large_proteins.fasta -o results_gpu/ -t 0.3 \
		--device 0 --threads 8

The ``--device`` option accepts:

- ``cpu`` -- CPU only (default)
- ``auto`` -- Automatically benchmark CPU vs. GPU and pick the fastest
- ``0``, ``1``, etc. -- A specific GPU device ID

Check the log for GPU selection and alignment. An unavailable device can
lead to CPU fallback. Measure both quality and runtime on your inputs
before switching, since this pipeline differs from the indexed CPU engine.


Tutorial 4: Comparing clustering methods
-----------------------------------------

An explicit method selects the configurable pipeline. The following
examples compare three manual methods on the same input.

.. code-block:: shell

	# Leiden community detection
	clustkit -i proteins.fasta -o results_leiden/ -t 0.5 \
		--cluster-method leiden --threads 8

	# Connected components
	clustkit -i proteins.fasta -o results_cc/ -t 0.5 \
		--cluster-method connected --threads 8

	# Greedy centroid-based
	clustkit -i proteins.fasta -o results_greedy/ -t 0.5 \
		--cluster-method greedy --threads 8

**When to use each method**

- **Leiden** looks for densely connected communities.
- **Refined connected components** can separate tight groups in large components.
- **Connected components** keep every detected link inside a cluster, including
  transitive chains across families.
- **Greedy** starts with high-degree members and claims unassigned neighbors.


Tutorial 5: CD-HIT-compatible output
-------------------------------------

If your downstream pipeline expects CD-HIT-format ``.clstr`` files, use the
``--format cdhit`` option:

.. code-block:: shell

	clustkit -i proteins.fasta -o results_cdhit/ -t 0.5 \
		--format cdhit --threads 8

This produces output in the standard CD-HIT cluster format for compatibility
with existing workflows.


Tutorial 6: Choosing representative sequences
----------------------------------------------

ClustKIT offers four strategies for selecting representative sequences from
each cluster:

.. code-block:: shell

	# Median length (default): the member closest to the cluster's median length
	clustkit -i proteins.fasta -o results/ --representative median

	# Longest sequence (CD-HIT and VSEARCH convention)
	clustkit -i proteins.fasta -o results/ --representative longest

	# Centroid (highest average similarity to cluster members)
	clustkit -i proteins.fasta -o results/ --representative centroid

	# Most connected (most edges in the similarity graph)
	clustkit -i proteins.fasta -o results/ --representative most_connected

The default ``median`` strategy favors the longer length when two lengths
are equally close to the median. At 70% identity and above the indexed
CPU engine first restricts the choice to verified centers. For instance,
if A matches B and B matches C but A fails with C, only B can represent
a cluster containing all three. Other strategies use the configurable
pipeline and can also change cluster membership.
