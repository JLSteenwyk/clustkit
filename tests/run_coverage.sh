#!/usr/bin/env bash
# Run from a checkout with the development dependencies installed.
set -euo pipefail
cd "$(dirname "$0")/.."

# Always start with the full suite using the same compiled kernels as users.
unset NUMBA_DISABLE_JIT
python -m pytest -q --cov=clustkit --cov-report=term

# Coverage.py cannot trace machine code. Exercise the same Python kernel
# bodies on small inputs and combine those lines with the compiled run.
# The sketch and LSH hashes deliberately wrap unsigned 64-bit arithmetic.
NUMBA_DISABLE_JIT=1 python -m pytest -q \
    -W 'ignore:overflow encountered in scalar multiply:RuntimeWarning:clustkit.sketch' \
    -W 'ignore:overflow encountered in scalar multiply:RuntimeWarning:clustkit.lsh' \
    -W 'ignore:overflow encountered in scalar add:RuntimeWarning:clustkit.lsh' \
    --cov=clustkit --cov-append --cov-report=xml:coverage.xml \
    tests/test_alignment_contracts.py tests/test_hybrid_candidates.py \
    tests/test_indexed_search.py tests/test_kmer_scoring.py tests/test_lsh.py \
    tests/test_search.py tests/test_sketch.py

python -m coverage report --show-missing --precision=2 --fail-under=90.01
