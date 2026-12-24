.. _faq:


Frequently asked questions
==========================

.. note::

   ClustKIT 0.2.0 includes the indexed CPU engine in Linux x86-64 wheels
   for CPython 3.10 through 3.14. Other platforms may require a source
   build with C++17 and OpenMP. Check ``run_info.json`` for ``indexed-affine``.

What types of sequences does ClustKIT support?
----------------------------------------------

ClustKIT currently supports protein sequences in FASTA or FASTQ format.


How does ClustKIT differ from CD-HIT or MMseqs2?
------------------------------------------------

CD-HIT uses a greedy representative search. MMseqs2 supports set cover. ClustKIT's indexed CPU engine builds a graph
from unbanded Smith–Waterman alignments. It weighs terminal support,
composition and partial matches when recovering families. From 70%
identity it requires a verified match to each cluster's representative.
Speed and precision depend on the workflow and dataset.


When should I use Leiden vs. connected components vs. greedy?
-------------------------------------------------------------

Start with ``--cluster-method auto``. In the indexed engine this uses
weighted Leiden below 70% identity and representative-based agreement
from 70% onward. Manual settings select the configurable pipeline. Choose
``connected`` to keep all detected links together, including chains,
``greedy`` for a degree-ordered search or ``refined`` to split large
connected groups by cohesion. Check :ref:`advanced` for the differences.


.. _pairwise-cutoff:

Does every pair in a cluster meet the cutoff?
---------------------------------------------

No. For example, A and C can each meet 90% identity to B and fall below
90% with each other. At or above 70% the indexed engine can keep all three
together with B as representative. Below 70% it can join distant members
through intermediate sequences and use end-to-end alignment to rescue local
near misses. At those cutoffs even matches to the representative can fail
the local test.


Which sequence is reported as a cluster's representative?
---------------------------------------------------------

The default, ``--representative median``, prefers the member nearest the
cluster's median length, breaking ties toward longer sequences. From 70%
identity, the indexed engine restricts that choice to verified centers.
The ID of an identical copy can depend on input order. Use ``longest`` for
the CD-HIT convention, ``centroid`` for the highest mean similarity, or
``most_connected`` for the most graph edges. These alternatives use the
configurable pipeline and can change cluster membership.


Do I need a GPU?
----------------

No. The indexed engine uses the CPU and accepts ``--threads``. GPU requests
select a different search and alignment pipeline. GPU results can differ.


How much memory does ClustKIT require?
--------------------------------------

Memory usage depends on the total residues, candidate density, threshold
and accepted graph. Estimate peak memory with a representative subset that
includes long proteins and densely connected families.


I am having trouble installing ClustKIT, what should I do?
----------------------------------------------------------

Please install ClustKIT using a virtual environment as described in the :doc:`installation guide <../getting_started/index>`.
If you are still running into issues after installing in a virtual environment, please open an
issue on `GitHub <https://github.com/JLSteenwyk/ClustKIT/issues>`_ or contact the developer
via `email <https://jlsteenwyk.com/contact.html>`_.
