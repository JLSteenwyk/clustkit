Performance assessment
======================

Indexed CPU engine
------------------

The indexed engine in ClustKIT 0.2.0 uses unbanded Smith–Waterman alignments.
Below 70% identity it combines evidence from sequence ends with weighted
Leiden clustering. At 70% and above it verifies each member against its
representative.

Check the engine in ``run_info.json`` before comparing
runs. See :doc:`../advanced/index` for the settings that select each pipeline.

.. _reproduce-the-benchmark-environment:
.. _benchmark-version:

Which version of ClustKIT was benchmarked?
-------------------------------------------

The benchmark used a development snapshot labeled ``0.1.2``. Its indexed
engine first shipped in the
`ClustKIT 0.2.0 release <https://github.com/JLSteenwyk/clustkit/releases/tag/v0.2.0>`__. To use the same versions of the
graph libraries on Linux x86-64 with CPython 3.10, run

.. code-block:: shell

   python -m pip install clustkit==0.2.0 leidenalg==0.11.0 igraph==1.0.0

The benchmark snapshot fingerprint was
``b70daa5d0ad8b43fe13a14b5f627311f35202a26c00aac7aa584cb503a30b723``.
It includes compiled files and predates the version update. The release
uses the same clustering source. On eight historical control runs,
Leidenalg 0.12.0 changed some cluster numbers while preserving membership
and representative sequences.

What did the validation checks show?
------------------------------------

The benchmarked build passed all 37 primary checks and 23 of 24
follow-up checks. At 30% identity, a cluster that combined distinct
TIGRFAM families lowered mean precision by 0.00873 relative to the
starting build in the follow-up evaluation. The
`release notes <https://github.com/JLSteenwyk/clustkit/releases/tag/v0.2.0>`__
describe the checks and the results of testing the packaged software.

.. _protein-family-recovery-and-speedup:

Historical protein family recovery and speedup
-----------------------------------------------

The figure below describes an earlier build of ClustKIT. It predates
the indexed CPU engine in version 0.2.0.

The left panel compares cluster assignments with 56 Pfam families across
22,343 sequences. An adjusted Rand index of 1 means the assignments agree
perfectly with the family labels. The right panel shows the speedup
as the number of CPU threads increases.

.. figure:: ../_static/img/figure_hero.png
   :width: 100%
   :alt: Adjusted Rand index on Pfam families and CPU thread scaling up to 192 threads.

   Historical results for an earlier build of ClustKIT.
