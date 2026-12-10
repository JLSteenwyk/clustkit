.. _change_log:


Change log
==========

^^^^^

**0.1.0**

- Initial release
- Six-phase pipeline: MinHash sketching, LSH, banded Smith-Waterman alignment, graph construction, Leiden community detection, representative selection
- Optional local-to-global borderline refinement across identity thresholds
- Threshold-aware clustering k-mers and high-identity candidate generation with 2-mers and single-position LSH tables
- Threshold-aware automatic clustering with Leiden, connected components, or greedy available explicitly
- Clustering mode presets: balanced, accurate, fast
- GPU-accelerated Smith-Waterman alignment via CuPy (optional)
- C/OpenMP alignment kernel with multi-threaded execution
- Output formats: TSV and CD-HIT-compatible
- Representative selection: longest, centroid, most_connected

^^^^^
