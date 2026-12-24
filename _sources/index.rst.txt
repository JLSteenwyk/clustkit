.. _clustkit:

.. rst-class:: docs-home

Cluster protein sequences
=========================

.. container:: docs-intro

   ClustKIT groups protein sequences from FASTA or FASTQ files and
   selects a representative sequence for each cluster.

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
environments, GPU support, and the indexed CPU engine in the development version.

Explore the docs
----------------

.. container:: docs-paths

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

If you use ClustKIT, cite Jacob L. Steenwyk,
`ClustKIT <https://github.com/JLSteenwyk/ClustKIT>`__,
and include the software version or commit used for your analysis.

.. toctree::
   :caption: Get started
   :hidden:

   getting_started/index
   tutorials/index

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
