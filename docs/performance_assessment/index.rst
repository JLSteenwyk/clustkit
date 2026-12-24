Performance assessment
======================

Protein family recovery and speedup
------------------------------------

The left panel compares cluster assignments with 56 Pfam families across
22,343 sequences. An adjusted Rand index of 1 means the assignments agree
perfectly with the family labels. The right panel shows the speedup
as the number of CPU threads increases.

.. figure:: ../_static/img/figure_hero.png
   :width: 100%
   :alt: Adjusted Rand index on Pfam families and CPU thread scaling up to 192 threads.

   Historical results for an earlier build of ClustKIT.

Indexed CPU engine
------------------

The indexed engine in ClustKIT 0.2.0 uses unbanded Smith–Waterman alignments.
Below 70% identity it combines evidence from sequence ends with weighted
Leiden clustering. At 70% and above it verifies each member against its
representative.

Check the engine in ``run_info.json`` before comparing
runs. See :doc:`../advanced/index` for the settings that select each pipeline.

Reproduce the benchmark environment
------------------------------------

The benchmark used a development snapshot labeled ``0.1.2``. Its indexed
engine first shipped in ClustKIT 0.2.0. To use the same versions of the
graph libraries on Linux x86-64 with CPython 3.10, run

.. code-block:: shell

   python -m pip install clustkit==0.2.0 leidenalg==0.11.0 igraph==1.0.0

The benchmark snapshot fingerprint was
``b70daa5d0ad8b43fe13a14b5f627311f35202a26c00aac7aa584cb503a30b723``.
It includes compiled files and predates the version update. The release
uses the same clustering source. On eight historical control runs,
Leidenalg 0.12.0 changed some cluster numbers while preserving membership
and representative sequences.
