Installation and first run
==========================

.. note::

   The indexed CPU engine is under development. The public main branch
   and PyPI release 0.1.2 use the configurable pipeline. Instructions
   specific to the indexed engine require a development build.

Install from PyPI
-----------------

Use Python 3.10 or newer. On macOS or Linux, create a virtual environment
and activate it before installing ClustKIT.

.. code-block:: shell

   python -m venv .venv
   source .venv/bin/activate
   python -m pip install clustkit

Run the activation command again in each new terminal. Use ``deactivate``
when you finish.

For GPU alignment with CUDA 12.x, install the GPU dependencies with
``python -m pip install "clustkit[gpu]"``.

Run an example
--------------

Download :download:`example.fasta <example.fasta>` and run the following
command from the directory where you saved it.

.. code-block:: shell

   clustkit -i example.fasta -o results/ -t 0.9 --threads 2

This example produces three clusters. The ``results/`` directory contains
three files.

``clusters.tsv``
   Each row gives the sequence ID, cluster ID, and representative flag.
   Cluster numbers can vary between versions.

``representatives.fasta``
   One protein sequence per cluster.

``run_info.json``
   Parameters and statistics for the run.

For your own data, replace ``example.fasta`` with your FASTA or FASTQ file
and choose a new output directory. See :doc:`../tutorials/index` for examples.

Install from source
-------------------

.. code-block:: shell

   git clone https://github.com/JLSteenwyk/ClustKIT.git
   cd ClustKIT
   python -m pip install -e ".[dev]"

The indexed CPU engine described in :doc:`../advanced/index` requires a
checkout containing the optional extension and a C++17 compiler with OpenMP
support. Published versions may differ. Installation can succeed even if
the extension is skipped. After running the example, check that
``parameters.protein_engine`` in ``results/run_info.json`` is ``indexed-affine``
to confirm that the indexed engine ran.
