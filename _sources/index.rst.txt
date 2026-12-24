.. _clustkit:

.. rst-class:: docs-home

Cluster protein sequences
=========================

.. container:: docs-intro

   ClustKIT is an open-source command-line tool for protein sequence
   clustering. It reads FASTA or FASTQ files and writes cluster assignments
   and one representative protein per cluster.

   .. container:: docs-home-actions

      :doc:`Browse clustering options <advanced/index>`

.. _quick-start:

Quick Start
-----------

Use Python 3.10 or newer. Download the :download:`example proteins <getting_started/example.fasta>`
and run these commands in the directory containing the file.

.. container:: docs-first-command

   .. code-block:: shell

      python -m pip install clustkit
      clustkit -i example.fasta -o results/ -t 0.9 --threads 2

At 90% identity, the six proteins form three clusters. Open
``results/clusters.tsv`` to see ``seq1`` through ``seq3`` together,
``seq4`` and ``seq5`` together, and ``seq6`` on its own.

See the :doc:`installation guide <getting_started/index>` for virtual
environments, GPU support, and the indexed CPU engine in ClustKIT |release|.

Which sequence identity threshold should I use?
-----------------------------------------------

To group similar proteins, start with the default 90% identity threshold
(``-t 0.9``). At 70% and above, the indexed CPU engine checks each protein
against its representative. Two members of the same cluster can still
:ref:`fall below the cutoff with each other <pairwise-cutoff>`.

To explore more distant protein families, try 30% or 50% identity
(``-t 0.3`` or ``-t 0.5``). Below 70%, the indexed engine uses weighted
Leiden clustering. Indirect links can connect proteins that fall below the
cutoff. See the :doc:`low-identity tutorial <tutorials/index>` for examples.

Explore the docs
----------------

.. container:: docs-paths

   :doc:`Automate with scripts or agents <agents/index>`
      Run a known example and verify cluster assignments with Python.

   :doc:`Follow a tutorial <tutorials/index>`
      Cluster your own proteins and inspect the results.

   :doc:`Choose clustering options <advanced/index>`
      Set identity and coverage thresholds and choose representatives.

   :doc:`Review performance <performance_assessment/index>`
      See how clustering quality and thread scaling were measured.

   :doc:`Find answers <frequently_asked_questions/index>`
      Learn how to interpret cluster membership and plan memory use.

Citation
--------

Cite the version used in your analysis. Run ``clustkit --version`` to
check the installed version.

   Steenwyk, Jacob L. *ClustKIT* (version |release|). Computer software.
   `GitHub <https://github.com/JLSteenwyk/clustkit>`__.

Find the `ClustKIT package on PyPI <https://pypi.org/project/clustkit/>`__
or check the :ref:`benchmark version and dependencies <benchmark-version>`
when reproducing an analysis.

.. toctree::
   :caption: Get started
   :hidden:

   getting_started/index
   tutorials/index
   Automation and AI agents <agents/index>

.. toctree::
   :caption: Use ClustKIT
   :hidden:

   advanced/index
   performance_assessment/index
   frequently_asked_questions/index

.. toctree::
   :caption: Project
   :hidden:

   about/index
   Release notes <change_log/index>
   other_software/index
