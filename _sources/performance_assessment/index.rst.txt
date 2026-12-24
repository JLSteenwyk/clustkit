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

The development version uses unbanded Smith–Waterman alignments.
Below 70% identity it combines evidence from sequence ends with weighted
Leiden clustering. At 70% and above it verifies each member against its
representative.

The indexed engine is under development. Check the engine in ``run_info.json`` before comparing
runs. See :doc:`../advanced/index` for the settings that select each pipeline.
