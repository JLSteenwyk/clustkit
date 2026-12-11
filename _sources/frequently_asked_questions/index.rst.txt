.. _faq:


FAQ
===

**What types of sequences does ClustKIT support?**

ClustKIT currently supports protein sequences in FASTA or FASTQ format.

|

**How does ClustKIT differ from CD-HIT or MMseqs2?**

CD-HIT and MMseqs2 use greedy, centroid-based clustering: a sequence either joins an
existing cluster or becomes a new centroid. This works well at high identity thresholds
but loses sensitivity at low thresholds (30-50%) because results depend on sequence
processing order. ClustKIT builds a sparse similarity graph from Smith-Waterman alignments
and partitions it with Leiden community detection, which optimizes a global modularity
objective. This produces well-connected clusters regardless of input order.

|

**When should I use Leiden vs. connected components vs. greedy?**

Automatic partitioning (default) uses Leiden below 50% identity and at 90% and above, and
refined connected components in the 50% to below-90% range, where empirical family benchmarks
show better recall without losing precision. Refinement splits a component of more than 100
members only when it is made of groups much tighter than the requested threshold (for example
one family of close orthologs across many genera), peels individually tight groups out of
loose components, splits components that are redundant (many near-identical members) along
their groups, and re-examines large parts, which keeps curated families whole while giving
taxonomy-consistent clusters for redundant data. Leiden remains available for low-to-medium identity thresholds where it
outperforms greedy methods. Connected components may merge distinct families through
transitive connections, especially below 50% identity. Greedy is familiar if you are
transitioning from CD-HIT.

|

**Do I need a GPU?**

No. GPU acceleration is optional and provides the greatest benefit for large datasets at
low identity thresholds, where the alignment phase dominates runtime. For most use cases,
multi-threaded CPU execution is sufficient.

|

**How much memory does ClustKIT require?**

Memory usage depends primarily on the number of candidate pairs produced by the k-mer
index (and the exhaustive short-sequence comparison at low thresholds), not the raw
number of sequences. For a dataset of 500,000 sequences at t = 0.7, peak memory
is typically under 8 GB with default settings.

|

**I am having trouble installing ClustKIT, what should I do?**

Please install ClustKIT using a virtual environment as directed in the installation instructions.
If you are still running into issues after installing in a virtual environment, please open an
issue on `GitHub <https://github.com/JLSteenwyk/ClustKIT/issues>`_ or contact the developer
via `email <https://jlsteenwyk.com/contact.html>`_.

^^^^^
