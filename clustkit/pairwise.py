"""Phase 3: Pairwise Similarity — Compute identity for candidate pairs.

Two modes:
  - "kmer": fast k-mer Jaccard from MinHash sketches (good for >=60% identity)
  - "align": Banded alignment identity (NW global or SW local)

Alignment uses Numba JIT with adaptive banded NW/SW, forward match counting
(no traceback needed), and early termination. The band width adapts per pair
based on sequence length difference: narrow bands for similar-length
sequences (typical case), wider bands when needed.

When available, the C/OpenMP Smith-Waterman extension (csrc/sw_align.so) is
used for 8-10x speedup over Numba.

GPU uses CuPy raw kernels for k-mer Jaccard mode.
"""

import ctypes
import logging
import os
import numpy as np
from clustkit.substitution import BLOSUM62
from numba import njit, prange, uint64, int32, int64, int8, float32
from pathlib import Path as _Path

try:
    import cupy as cp

    _CUPY_AVAILABLE = True
except ImportError:
    _CUPY_AVAILABLE = False

_logger = logging.getLogger("clustkit")

# ──────────────────────────────────────────────────────────────────────
# C/OpenMP Smith-Waterman extension (lazy-loaded)
# ──────────────────────────────────────────────────────────────────────

_c_sw_lib = None  # cached ctypes library handle
_c_sw_available = None  # None = not yet checked


def _load_c_sw():
    """Load the C/OpenMP SW shared library. Returns (lib, available)."""
    global _c_sw_lib, _c_sw_available
    if _c_sw_available is not None:
        return _c_sw_lib, _c_sw_available
    try:
        so_path = _Path(__file__).resolve().parent / "csrc" / "sw_align.so"
        lib = ctypes.cdll.LoadLibrary(str(so_path))
        lib.batch_sw_align_c.restype = None
        lib.batch_sw_align_c.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32,
            ctypes.c_void_p, ctypes.c_float, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ]
        lib.sw_set_num_threads.restype = None
        lib.sw_set_num_threads.argtypes = [ctypes.c_int32]
        # Extended kernel (identity + alignment spans) is required so that
        # coverage-aware acceptance matches the Numba and GPU paths.
        lib.batch_sw_align_ext_c.restype = None
        lib.batch_sw_align_ext_c.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int32, ctypes.c_int32, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p,
        ]
        _c_sw_lib = lib
        _c_sw_available = True
        _logger.info("  C/OpenMP SW extension loaded")
    except (OSError, AttributeError):
        _c_sw_lib = None
        _c_sw_available = False
        _logger.warning("  C/OpenMP SW extension not available, using Numba fallback")
    return _c_sw_lib, _c_sw_available


def _batch_sw_c(pairs, flat_sequences, offsets, lengths, threshold,
                band_width, sub_matrix, n_threads=4):
    """C/OpenMP banded Smith-Waterman alignment for clustering.

    Returns (sims, mask) matching compute_pairwise_alignment's contract.
    """
    lib, available = _load_c_sw()
    if not available:
        raise RuntimeError("C SW extension not available")

    # Set OpenMP thread count via omp_set_num_threads (env var doesn't work after init)
    lib.sw_set_num_threads(n_threads)

    M = len(pairs)
    # IMPORTANT: store all arrays in local variables to prevent GC
    # before C function reads them (dangling pointer bug)
    _sw_pf = np.ascontiguousarray(pairs.flatten().astype(np.int32))
    _sw_flat = np.ascontiguousarray(flat_sequences)
    _sw_off = offsets.astype(np.int64)
    _sw_lens = lengths.astype(np.int32)
    _sw_sm = sub_matrix.astype(np.int8)
    c_sims = np.empty(M, dtype=np.float32)
    c_scores = np.empty(M, dtype=np.int32)
    c_mask = np.empty(M, dtype=np.uint8)

    # No diagonal hints for clustering (pass NULL)
    lib.batch_sw_align_c(
        _sw_pf.ctypes.data,
        _sw_flat.ctypes.data,
        _sw_off.ctypes.data,
        _sw_lens.ctypes.data,
        M, band_width, _sw_sm.ctypes.data,
        np.float32(threshold),
        None,  # no diagonal hints
        c_sims.ctypes.data, c_scores.ctypes.data, c_mask.ctypes.data,
    )

    # Apply identity threshold for clustering (C only checks score > 0)
    mask = c_sims >= threshold
    return c_sims, mask


def _batch_sw_c_ext(pairs, flat_sequences, offsets, lengths, band_width,
                    sub_matrix, n_threads=4, diag_hints=None):
    """C/OpenMP banded Smith-Waterman returning identity and aligned spans.

    Returns ``(sims, scores, span_short, span_long)`` where ``sims`` is
    matches / shorter length and the spans are the number of residues of the
    shorter and longer sequence covered by the best local alignment.
    """
    lib, available = _load_c_sw()
    if not available:
        raise RuntimeError("C SW extension not available")

    lib.sw_set_num_threads(n_threads)

    M = len(pairs)
    # Keep every array referenced locally until the C call returns.
    _sw_pf = np.ascontiguousarray(pairs.flatten().astype(np.int32))
    _sw_flat = np.ascontiguousarray(flat_sequences)
    _sw_off = np.ascontiguousarray(offsets.astype(np.int64))
    _sw_lens = np.ascontiguousarray(lengths.astype(np.int32))
    _sw_sm = np.ascontiguousarray(sub_matrix.astype(np.int8))
    _sw_hints = (
        None if diag_hints is None
        else np.ascontiguousarray(diag_hints.astype(np.int32))
    )
    c_sims = np.empty(M, dtype=np.float32)
    c_scores = np.empty(M, dtype=np.int32)
    c_matches = np.empty(M, dtype=np.int32)
    c_columns = np.empty(M, dtype=np.int32)
    c_span_short = np.empty(M, dtype=np.int32)
    c_span_long = np.empty(M, dtype=np.int32)

    lib.batch_sw_align_ext_c(
        _sw_pf.ctypes.data,
        _sw_flat.ctypes.data,
        _sw_off.ctypes.data,
        _sw_lens.ctypes.data,
        M, band_width, _sw_sm.ctypes.data,
        None if _sw_hints is None else _sw_hints.ctypes.data,
        c_sims.ctypes.data, c_scores.ctypes.data, c_matches.ctypes.data,
        c_columns.ctypes.data, c_span_short.ctypes.data, c_span_long.ctypes.data,
    )
    return c_sims, c_scores, c_span_short, c_span_long, c_matches, c_columns


# Karlin-Altschul parameters for gapped BLOSUM62 with open 11 / extend 1.
_KA_LAMBDA = 0.267
_KA_K = 0.041


def _bit_scores(raw_scores):
    """Convert raw BLOSUM62 (11/1) local alignment scores to bit scores."""
    return (_KA_LAMBDA * raw_scores.astype(np.float64) - np.log(_KA_K)) / np.log(2.0)


def _alignment_identity(matches, columns, len_short, identity_mode):
    """Identity under the requested denominator.

    ``"alignment"``: identical residues / alignment columns including gap
    columns (BLAST and MMseqs2 convention).  ``"shorter"``: identical
    residues / length of the shorter sequence (CD-HIT convention).
    """
    matches = matches.astype(np.float64)
    if identity_mode == "alignment":
        return (matches / np.maximum(columns.astype(np.float64), 1.0)).astype(np.float32)
    if identity_mode == "shorter":
        return (matches / np.maximum(len_short.astype(np.float64), 1.0)).astype(np.float32)
    raise ValueError(
        f"Unknown identity mode: {identity_mode!r} (expected 'alignment' or 'shorter')"
    )


def _coverage_mask(span_short, span_long, len_short, len_long,
                   min_coverage, coverage_mode="both"):
    """Boolean mask of pairs whose local alignment satisfies the coverage rule.

    ``coverage_mode="both"`` requires the alignment to span at least
    ``min_coverage`` of both sequences (MMseqs2 ``--cov-mode 0`` semantics);
    ``"shorter"`` requires it only for the shorter sequence, which keeps
    fragments together with their full-length parents.
    """
    if min_coverage <= 0:
        return np.ones(len(span_short), dtype=np.bool_)
    len_short = np.maximum(len_short.astype(np.float64), 1.0)
    len_long = np.maximum(len_long.astype(np.float64), 1.0)
    cov_short = span_short.astype(np.float64) / len_short
    mask = cov_short >= min_coverage
    if coverage_mode == "both":
        cov_long = span_long.astype(np.float64) / len_long
        mask &= cov_long >= min_coverage
    elif coverage_mode != "shorter":
        raise ValueError(
            f"Unknown coverage mode: {coverage_mode!r} (expected 'both' or 'shorter')"
        )
    return mask


# ──────────────────────────────────────────────────────────────────────
# BLOSUM62-derived scoring for protein alignment (Numba-compatible)
# Simplified: match = +2, mismatch = -1, gap_open = -10, gap_extend = -1
# We compute identity from the alignment, not the score, so simple scoring
# is fine — it just needs to produce a reasonable alignment path.
# ──────────────────────────────────────────────────────────────────────

GAP_OPEN = int32(-10)
GAP_EXTEND = int32(-1)
MATCH_SCORE = int32(2)
MISMATCH_SCORE = int32(-1)

BLOSUM62_GAP_OPEN = int32(-11)
BLOSUM62_GAP_EXTEND = int32(-1)


# ──────────────────────────────────────────────────────────────────────
# Ungapped extension pre-filter (Stage 1.5 for search)
# ──────────────────────────────────────────────────────────────────────

@njit(cache=True)
def _ungapped_diag_score(seq_a, len_a, seq_b, len_b, diag_offset, sub_matrix):
    """Max-segment score along one diagonal using Kadane's algorithm.

    diag_offset: column in seq_b where row 0 of seq_a aligns.
    Positive = seq_b shifted right, negative = seq_a shifted right.

    Returns the maximum contiguous segment score (>= 0).
    """
    if diag_offset >= 0:
        a_start = int32(0)
        b_start = int32(diag_offset)
    else:
        a_start = int32(-diag_offset)
        b_start = int32(0)

    a_remain = len_a - a_start
    b_remain = len_b - b_start
    diag_len = min(a_remain, b_remain)
    if diag_len <= 0:
        return int32(0)

    max_score = int32(0)
    curr_score = int32(0)
    for k in range(diag_len):
        a_res = seq_a[a_start + k]
        b_res = seq_b[b_start + k]
        if a_res < 20 and b_res < 20:
            s = int32(sub_matrix[a_res, b_res])
        else:
            s = int32(-4)
        curr_score += s
        if curr_score > max_score:
            max_score = curr_score
        if curr_score < 0:
            curr_score = int32(0)
    return max_score


@njit(parallel=True, cache=True)
def _batch_ungapped_prefilter(pairs, flat_sequences, offsets, lengths,
                              sub_matrix, min_score):
    """Pre-filter pairs using ungapped extension on 3 diagonals.

    For each pair, computes the Kadane max-segment score at start-aligned,
    center-aligned, and end-aligned diagonals using the substitution matrix.
    If the best score across all 3 diagonals is below min_score, the pair
    is filtered out.

    This is O(L) per pair per diagonal — roughly 3-5x cheaper than banded NW.
    """
    m = pairs.shape[0]
    mask = np.empty(m, dtype=np.bool_)

    for idx in prange(m):
        i = pairs[idx, 0]
        j = pairs[idx, 1]

        len_i = lengths[i]
        len_j = lengths[j]

        seq_i = flat_sequences[offsets[i]:offsets[i] + len_i]
        seq_j = flat_sequences[offsets[j]:offsets[j] + len_j]

        # Ensure shorter is seq_a for consistent diagonal calculation
        if len_i <= len_j:
            len_a = len_i
            len_b = len_j
            seq_a = seq_i
            seq_b = seq_j
        else:
            len_a = len_j
            len_b = len_i
            seq_a = seq_j
            seq_b = seq_i

        diff = int32(len_b - len_a)

        # Diagonal 1: start-aligned (a[0] <-> b[0])
        s0 = _ungapped_diag_score(seq_a, len_a, seq_b, len_b, int32(0), sub_matrix)

        # Diagonal 2: center-aligned (a[0] <-> b[diff/2])
        s1 = _ungapped_diag_score(seq_a, len_a, seq_b, len_b, int32(diff // 2), sub_matrix)

        # Diagonal 3: end-aligned (a[-1] <-> b[-1])
        s2 = _ungapped_diag_score(seq_a, len_a, seq_b, len_b, diff, sub_matrix)

        best = s0
        if s1 > best:
            best = s1
        if s2 > best:
            best = s2

        mask[idx] = best >= min_score

    return mask


@njit(cache=True)
def _nw_identity(seq_a, len_a, seq_b, len_b, band_width, threshold):
    """Banded Needleman-Wunsch global alignment, returns sequence identity.

    Uses affine gap penalties with forward match counting (no traceback needed).
    Supports early termination when the threshold becomes unreachable.

    Identity = number of identical aligned residues / length of shorter sequence.

    Caller should ensure len_a <= len_b for efficiency (fewer DP rows).

    Uses 2D arrays with row toggling to avoid O(cols) per-row copy. Only
    border cells (O(1) per row) need cleaning instead of full-row reset.

    Args:
        seq_a, seq_b: uint8 encoded sequences (padded arrays).
        len_a, len_b: actual lengths.
        band_width: half-width of the DP band (0 = full matrix).
        threshold: identity threshold for early termination (0 = disabled).

    Returns:
        Sequence identity as float32 in [0, 1].
    """
    if len_a == 0 or len_b == 0:
        return float32(0.0)

    # Full DP if band_width is 0 or sequences are short
    if band_width <= 0 or max(len_a, len_b) <= 50:
        band_width = max(len_a, len_b)

    cols = len_b + 1
    shorter = min(len_a, len_b)
    NEG_INF = int32(-1000000)

    # 2D rolling arrays with row toggling — eliminates O(cols) copy per row
    H = np.full((2, cols), NEG_INF, dtype=np.int32)
    E = np.full((2, cols), NEG_INF, dtype=np.int32)
    Hm = np.zeros((2, cols), dtype=np.int32)
    Em = np.zeros((2, cols), dtype=np.int32)

    pr = int32(0)  # previous row index
    cr = int32(1)  # current row index

    # Initialize first row (only within band of row 1)
    H[pr, 0] = int32(0)
    j_end_init = min(cols, band_width + 2)
    for j in range(1, j_end_init):
        H[pr, j] = GAP_OPEN + GAP_EXTEND * int32(j - 1)

    # Fill DP
    for i in range(1, len_a + 1):
        j_start = max(1, i - band_width)
        j_end = min(cols, i + band_width + 1)

        # Clean left border of current row (O(1))
        if j_start == 1:
            H[cr, 0] = GAP_OPEN + GAP_EXTEND * int32(i - 1)
            Hm[cr, 0] = int32(0)
        else:
            H[cr, j_start - 1] = NEG_INF
            Hm[cr, j_start - 1] = int32(0)

        # Clean right border of prev row — the new column entering the band
        # from the right may have a stale value from 2 rows ago
        prev_j_end = min(cols, i + band_width)  # row i-1's j_end
        if j_end > prev_j_end and prev_j_end < cols:
            H[pr, prev_j_end] = NEG_INF
            E[pr, prev_j_end] = NEG_INF
            Hm[pr, prev_j_end] = int32(0)
            Em[pr, prev_j_end] = int32(0)

        curr_F = int32(NEG_INF)
        curr_Fm = int32(0)
        max_Hm = int32(0)

        for j in range(j_start, j_end):
            is_match = int32(seq_a[i - 1] == seq_b[j - 1])
            s = MATCH_SCORE if is_match else MISMATCH_SCORE

            diag = H[pr, j - 1] + s
            diag_m = Hm[pr, j - 1] + is_match

            # E: gap in seq_b (vertical)
            e_extend = E[pr, j] + GAP_EXTEND
            e_open = H[pr, j] + GAP_OPEN
            if e_extend >= e_open:
                E[cr, j] = e_extend
                Em[cr, j] = Em[pr, j]
            else:
                E[cr, j] = e_open
                Em[cr, j] = Hm[pr, j]

            # F: gap in seq_a (horizontal)
            f_extend = curr_F + GAP_EXTEND if j > j_start else NEG_INF
            f_extend_m = curr_Fm
            f_open = H[cr, j - 1] + GAP_OPEN
            f_open_m = Hm[cr, j - 1]
            if f_extend >= f_open:
                curr_F = f_extend
                curr_Fm = f_extend_m
            else:
                curr_F = f_open
                curr_Fm = f_open_m

            best = diag
            best_m = diag_m
            if E[cr, j] > best:
                best = E[cr, j]
                best_m = Em[cr, j]
            if curr_F > best:
                best = curr_F
                best_m = curr_Fm

            H[cr, j] = best
            Hm[cr, j] = best_m

            if best_m > max_Hm:
                max_Hm = best_m

        # Toggle rows (O(1) instead of O(cols) copy)
        cr, pr = pr, cr

        # Early termination
        remaining = len_a - i
        max_possible = float32((max_Hm + remaining) / shorter)
        if max_possible < threshold:
            return float32(0.0)

    # After loop, pr points to the last computed row
    return float32(Hm[pr, len_b] / shorter)


@njit(cache=True)
def _nw_identity_and_score(seq_a, len_a, seq_b, len_b, band_width, threshold, sub_matrix):
    """Banded NW with substitution matrix, returns (identity, raw_score).

    Uses the provided substitution matrix for scoring (e.g., BLOSUM62).
    Identity is still computed as exact matches / shorter length.
    The raw alignment score uses the substitution matrix values.

    Gap penalties: open=-11, extend=-1 (standard BLOSUM62 pairing).
    """
    if len_a == 0 or len_b == 0:
        return float32(0.0), int32(0)

    gap_open = int32(-11)
    gap_extend = int32(-1)

    if band_width <= 0 or max(len_a, len_b) <= 50:
        band_width = max(len_a, len_b)

    cols = len_b + 1
    shorter = min(len_a, len_b)
    NEG_INF = int32(-1000000)

    H = np.full((2, cols), NEG_INF, dtype=np.int32)
    E = np.full((2, cols), NEG_INF, dtype=np.int32)
    Hm = np.zeros((2, cols), dtype=np.int32)
    Em = np.zeros((2, cols), dtype=np.int32)

    pr = int32(0)
    cr = int32(1)

    H[pr, 0] = int32(0)
    j_end_init = min(cols, band_width + 2)
    for j in range(1, j_end_init):
        H[pr, j] = gap_open + gap_extend * int32(j - 1)

    for i in range(1, len_a + 1):
        j_start = max(1, i - band_width)
        j_end = min(cols, i + band_width + 1)

        if j_start == 1:
            H[cr, 0] = gap_open + gap_extend * int32(i - 1)
            Hm[cr, 0] = int32(0)
        else:
            H[cr, j_start - 1] = NEG_INF
            Hm[cr, j_start - 1] = int32(0)

        prev_j_end = min(cols, i + band_width)
        if j_end > prev_j_end and prev_j_end < cols:
            H[pr, prev_j_end] = NEG_INF
            E[pr, prev_j_end] = NEG_INF
            Hm[pr, prev_j_end] = int32(0)
            Em[pr, prev_j_end] = int32(0)

        curr_F = int32(NEG_INF)
        curr_Fm = int32(0)
        max_Hm = int32(0)

        for j in range(j_start, j_end):
            a_res = seq_a[i - 1]
            b_res = seq_b[j - 1]
            is_match = int32(a_res == b_res)

            # Use substitution matrix for scoring
            if a_res < 20 and b_res < 20:
                s = int32(sub_matrix[a_res, b_res])
            else:
                s = int32(-4)

            diag = H[pr, j - 1] + s
            diag_m = Hm[pr, j - 1] + is_match

            e_extend = E[pr, j] + gap_extend
            e_open = H[pr, j] + gap_open
            if e_extend >= e_open:
                E[cr, j] = e_extend
                Em[cr, j] = Em[pr, j]
            else:
                E[cr, j] = e_open
                Em[cr, j] = Hm[pr, j]

            f_extend = curr_F + gap_extend if j > j_start else NEG_INF
            f_extend_m = curr_Fm
            f_open = H[cr, j - 1] + gap_open
            f_open_m = Hm[cr, j - 1]
            if f_extend >= f_open:
                curr_F = f_extend
                curr_Fm = f_extend_m
            else:
                curr_F = f_open
                curr_Fm = f_open_m

            best = diag
            best_m = diag_m
            if E[cr, j] > best:
                best = E[cr, j]
                best_m = Em[cr, j]
            if curr_F > best:
                best = curr_F
                best_m = curr_Fm

            H[cr, j] = best
            Hm[cr, j] = best_m

            if best_m > max_Hm:
                max_Hm = best_m

        cr, pr = pr, cr

        remaining = len_a - i
        max_possible = float32((max_Hm + remaining) / shorter)
        if max_possible < threshold:
            return float32(0.0), int32(NEG_INF)

    return float32(Hm[pr, len_b] / shorter), H[pr, len_b]


@njit(cache=True)
def _sw_identity_and_score(seq_a, len_a, seq_b, len_b, band_width, threshold, sub_matrix):
    """Smith-Waterman local alignment returning (identity, raw_score).

    Computes a banded Smith-Waterman local alignment using the given
    substitution matrix.  Returns the best local alignment score and an
    approximate identity (matches in aligned region / shorter length).

    Unlike NW, local alignment does not penalise terminal gaps, making it
    far more suitable for homology search where sequences may differ in
    length or share only a sub-domain.

    Gap penalties: open=-11, extend=-1 (standard BLOSUM62 pairing).
    """
    if len_a == 0 or len_b == 0:
        return float32(0.0), int32(0)

    gap_open = int32(-11)
    gap_extend = int32(-1)

    if band_width <= 0 or max(len_a, len_b) <= 50:
        band_width = max(len_a, len_b)

    cols = len_b + 1
    shorter = min(len_a, len_b)
    NEG_INF = int32(-1000000)

    # H: SW score matrix (non-negative), Hm: match counts along path
    H = np.zeros((2, cols), dtype=np.int32)
    E = np.full((2, cols), NEG_INF, dtype=np.int32)
    Hm = np.zeros((2, cols), dtype=np.int32)
    Em = np.zeros((2, cols), dtype=np.int32)

    pr = int32(0)
    cr = int32(1)

    max_score = int32(0)
    max_matches = int32(0)

    # First row: all zeros (local alignment — no gap init)

    for i in range(1, len_a + 1):
        j_start = max(1, i - band_width)
        j_end = min(cols, i + band_width + 1)

        # Boundary: left of band → H = 0 for SW
        if j_start == 1:
            H[cr, 0] = int32(0)
            Hm[cr, 0] = int32(0)
        else:
            H[cr, j_start - 1] = int32(0)
            Hm[cr, j_start - 1] = int32(0)

        # Boundary: right of band from previous row
        prev_j_end = min(cols, i + band_width)
        if j_end > prev_j_end and prev_j_end < cols:
            H[pr, prev_j_end] = int32(0)
            E[pr, prev_j_end] = NEG_INF
            Hm[pr, prev_j_end] = int32(0)
            Em[pr, prev_j_end] = int32(0)

        curr_F = NEG_INF
        curr_Fm = int32(0)

        for j in range(j_start, j_end):
            a_res = seq_a[i - 1]
            b_res = seq_b[j - 1]
            is_match = int32(a_res == b_res)

            if a_res < 20 and b_res < 20:
                s = int32(sub_matrix[a_res, b_res])
            else:
                s = int32(-4)

            diag = H[pr, j - 1] + s
            diag_m = Hm[pr, j - 1] + is_match

            # E: gap in seq_b (vertical)
            e_extend = E[pr, j] + gap_extend
            e_open = H[pr, j] + gap_open
            if e_extend >= e_open:
                E[cr, j] = e_extend
                Em[cr, j] = Em[pr, j]
            else:
                E[cr, j] = e_open
                Em[cr, j] = Hm[pr, j]

            # F: gap in seq_a (horizontal)
            f_extend = curr_F + gap_extend if j > j_start else NEG_INF
            f_extend_m = curr_Fm
            f_open = H[cr, j - 1] + gap_open
            f_open_m = Hm[cr, j - 1]
            if f_extend >= f_open:
                curr_F = f_extend
                curr_Fm = f_extend_m
            else:
                curr_F = f_open
                curr_Fm = f_open_m

            # SW recurrence: max(0, diag, E, F)
            best = int32(0)
            best_m = int32(0)
            if diag > best:
                best = diag
                best_m = diag_m
            if E[cr, j] > best:
                best = E[cr, j]
                best_m = Em[cr, j]
            if curr_F > best:
                best = curr_F
                best_m = curr_Fm

            H[cr, j] = best
            Hm[cr, j] = best_m

            if best > max_score:
                max_score = best
                max_matches = best_m

        cr, pr = pr, cr

    if max_score <= 0:
        return float32(0.0), int32(0)

    identity = float32(max_matches) / float32(shorter)
    return identity, max_score


@njit(parallel=True, cache=True)
def _batch_sw_compact_scored(pairs, flat_sequences, offsets, lengths,
                             threshold, band_width, sub_matrix):
    """Banded Smith-Waterman local alignment, returns (identities, scores, mask).

    Uses the full band_width (no adaptive reduction) since local alignment
    doesn't need to span both full sequences.  No length-ratio pre-filter
    because SW naturally handles different-length sequences.
    """
    m = pairs.shape[0]
    sims = np.empty(m, dtype=np.float32)
    scores = np.empty(m, dtype=np.int32)
    mask = np.empty(m, dtype=np.bool_)

    for idx in prange(m):
        i = pairs[idx, 0]
        j = pairs[idx, 1]

        len_i = lengths[i]
        len_j = lengths[j]

        if len_i == 0 or len_j == 0:
            sims[idx] = float32(0.0)
            scores[idx] = int32(0)
            mask[idx] = False
            continue

        seq_i = flat_sequences[offsets[i]:offsets[i] + len_i]
        seq_j = flat_sequences[offsets[j]:offsets[j] + len_j]

        if len_i <= len_j:
            identity, score = _sw_identity_and_score(
                seq_i, len_i, seq_j, len_j, band_width, threshold, sub_matrix,
            )
        else:
            identity, score = _sw_identity_and_score(
                seq_j, len_j, seq_i, len_i, band_width, threshold, sub_matrix,
            )
        sims[idx] = identity
        scores[idx] = score
        # For SW, use score-based filtering: any positive local alignment
        # passes.  Identity-based filtering is too conservative because
        # matches/shorter_length underestimates local identity.
        mask[idx] = score > int32(0)

    return sims, scores, mask


@njit(cache=True)
def _sw_identity_score_spans(seq_a, len_a, seq_b, len_b, band_width, sub_matrix):
    """Banded Smith-Waterman returning (identity, score, span_a, span_b).

    Same recurrence and scoring as ``_sw_identity_and_score`` (and the C
    kernel), but every DP state also carries the packed (row, col) start of
    its local alignment so the aligned span on each sequence is known at the
    maximum-scoring cell.  ``span_a``/``span_b`` are the number of residues of
    ``seq_a``/``seq_b`` inside the best local alignment.
    """
    if len_a == 0 or len_b == 0:
        return float32(0.0), int32(0), int32(0), int32(0), int32(0), int32(0)

    gap_open = int32(-11)
    gap_extend = int32(-1)

    if band_width <= 0 or max(len_a, len_b) <= 50:
        band_width = max(len_a, len_b)

    cols = len_b + 1
    shorter = min(len_a, len_b)
    NEG_INF = int32(-1000000)

    H = np.zeros((2, cols), dtype=np.int32)
    E = np.full((2, cols), NEG_INF, dtype=np.int32)
    Hm = np.zeros((2, cols), dtype=np.int32)
    Em = np.zeros((2, cols), dtype=np.int32)
    Hs = np.zeros((2, cols), dtype=np.int64)
    Es = np.zeros((2, cols), dtype=np.int64)
    Hd = np.zeros((2, cols), dtype=np.int32)
    Ed = np.zeros((2, cols), dtype=np.int32)

    pr = int32(0)
    cr = int32(1)

    max_score = int32(0)
    max_matches = int32(0)
    max_pairs = int32(0)
    max_start = np.int64(0)
    max_i = int32(0)
    max_j = int32(0)

    for i in range(1, len_a + 1):
        j_start = max(1, i - band_width)
        j_end = min(cols, i + band_width + 1)

        if j_start == 1:
            H[cr, 0] = int32(0)
            Hm[cr, 0] = int32(0)
            Hs[cr, 0] = np.int64(0)
            Hd[cr, 0] = int32(0)
        else:
            H[cr, j_start - 1] = int32(0)
            Hm[cr, j_start - 1] = int32(0)
            Hs[cr, j_start - 1] = np.int64(0)
            Hd[cr, j_start - 1] = int32(0)

        prev_j_end = min(cols, i + band_width)
        if j_end > prev_j_end and prev_j_end < cols:
            H[pr, prev_j_end] = int32(0)
            E[pr, prev_j_end] = NEG_INF
            Hm[pr, prev_j_end] = int32(0)
            Em[pr, prev_j_end] = int32(0)
            Hs[pr, prev_j_end] = np.int64(0)
            Es[pr, prev_j_end] = np.int64(0)
            Hd[pr, prev_j_end] = int32(0)
            Ed[pr, prev_j_end] = int32(0)

        curr_F = NEG_INF
        curr_Fm = int32(0)
        curr_Fs = np.int64(0)
        curr_Fd = int32(0)

        for j in range(j_start, j_end):
            a_res = seq_a[i - 1]
            b_res = seq_b[j - 1]
            is_match = int32(a_res == b_res)

            if a_res < 20 and b_res < 20:
                s = int32(sub_matrix[a_res, b_res])
            else:
                s = int32(-4)

            hprev = H[pr, j - 1]
            diag = hprev + s
            diag_m = Hm[pr, j - 1] + is_match
            diag_d = Hd[pr, j - 1] + int32(1)
            if hprev > 0:
                diag_s = Hs[pr, j - 1]
            else:
                diag_s = (np.int64(i) << np.int64(32)) | np.int64(j)

            # E: gap in seq_b (vertical)
            e_extend = E[pr, j] + gap_extend
            e_open = H[pr, j] + gap_open
            if e_extend >= e_open:
                E[cr, j] = e_extend
                Em[cr, j] = Em[pr, j]
                Es[cr, j] = Es[pr, j]
                Ed[cr, j] = Ed[pr, j]
            else:
                E[cr, j] = e_open
                Em[cr, j] = Hm[pr, j]
                Es[cr, j] = Hs[pr, j]
                Ed[cr, j] = Hd[pr, j]

            # F: gap in seq_a (horizontal)
            f_extend = curr_F + gap_extend if j > j_start else NEG_INF
            f_open = H[cr, j - 1] + gap_open
            if f_extend >= f_open:
                curr_F = f_extend
            else:
                curr_F = f_open
                curr_Fm = Hm[cr, j - 1]
                curr_Fs = Hs[cr, j - 1]
                curr_Fd = Hd[cr, j - 1]

            best = int32(0)
            best_m = int32(0)
            best_d = int32(0)
            best_s = np.int64(0)
            if diag > best:
                best = diag
                best_m = diag_m
                best_d = diag_d
                best_s = diag_s
            if E[cr, j] > best:
                best = E[cr, j]
                best_m = Em[cr, j]
                best_d = Ed[cr, j]
                best_s = Es[cr, j]
            if curr_F > best:
                best = curr_F
                best_m = curr_Fm
                best_d = curr_Fd
                best_s = curr_Fs

            H[cr, j] = best
            Hm[cr, j] = best_m
            Hs[cr, j] = best_s
            Hd[cr, j] = best_d

            if best > max_score:
                max_score = best
                max_matches = best_m
                max_pairs = best_d
                max_start = best_s
                max_i = int32(i)
                max_j = int32(j)

        cr, pr = pr, cr

    if max_score <= 0:
        return float32(0.0), int32(0), int32(0), int32(0), int32(0), int32(0)

    start_a = int32(max_start >> np.int64(32))
    start_b = int32(max_start & np.int64(0xFFFFFFFF))
    span_a = max_i - start_a + int32(1)
    span_b = max_j - start_b + int32(1)
    identity = float32(max_matches) / float32(shorter)
    return identity, max_score, span_a, span_b, max_matches, max_pairs


# The diagonal kernel works in blocks of 32 cells, so that every inner loop has
# a length that compiles to whole SIMD vectors.
_SW_BLOCK = 32
_SW_TRACE_LIMIT = 1 << 26  # traceback bytes per pair (64 MiB)


@njit(cache=True)
def _sw_diagonal_spans(seq_a, len_a, seq_b, len_b, band_width, sub_matrix, empty):
    """Same result as ``_sw_identity_score_spans``, computed along anti-diagonals.

    The cells of one anti-diagonal (``i + j == d``) do not depend on each
    other, so the inner loops compile to SIMD instructions. One byte per cell
    records the winning transition, and a traceback from the best cell then
    counts identities and aligned pairs and finds the start of the alignment.
    Ties are broken as in the row-by-row kernel.

    ``empty`` is an empty int16 or int32 array that sets the score type.
    Scores must fit in that type.
    """
    typed = empty.dtype.type
    band_width, len_a, len_b = int64(band_width), int64(len_a), int64(len_b)
    if band_width <= 0 or max(len_a, len_b) <= 50:
        band_width = max(len_a, len_b)
    band_width = min(band_width, len_b)
    block = _SW_BLOCK
    last = len_a + len_b

    # Substitution scores by residue pair. Codes from 20 are unknown residues.
    table = np.full(21 * 21, -4, dtype=np.int32)
    for x in range(20):
        for y in range(20):
            table[x * 21 + y] = sub_matrix[x, y]
    row_code = np.empty(len_a + 1, dtype=np.int32)
    for k in range(len_a):
        row_code[k + 1] = min(int64(seq_a[k]), 20) * 21
    col_code = np.empty(len_b, dtype=np.int32)  # reversed
    for k in range(len_b):
        col_code[k] = min(int64(seq_b[len_b - 1 - k]), 20)

    # A cell is stored at its row i plus an offset that depends on d. The
    # offsets make each array update in place: H(i, j) replaces H(i-1, j-1),
    # E(i, j) replaces E(i-1, j) and F(i, j) replaces F(i, j-1). H has one
    # array for even and one for odd diagonals. Cells outside the band hold
    # H = 0 and E = F = floor.
    floor = -30000
    size = len_a + 2 + 2 * block
    H = np.zeros((2, size + last // 2 + 1), dtype=empty.dtype)
    E = np.full(size + last, floor, dtype=empty.dtype)
    F = np.full(size, floor, dtype=empty.dtype)
    substitution = np.empty(size, dtype=empty.dtype)
    width = (min(len_a, band_width + 1) + block - 1) // block * block
    trace = np.empty((last + 1, width), dtype=np.uint8)
    zero, extend, gap_open = typed(0), typed(1), typed(11)
    best = best_i = best_j = 0

    for d in range(2, last + 1):
        lo = max(1, d - len_b, (d - band_width + 1) // 2)
        hi = min(len_a, d - 1, (d + band_width) // 2)
        n = hi - lo + 1
        if n <= 0:
            continue
        # Round up to whole blocks. The cells past hi are cleared below.
        padded = (n + block - 1) // block * block
        at_h = lo + (last - d) // 2
        at_prev = lo + (last - d + 1) // 2
        at_e = lo + last - d
        current, previous = H[d & 1], H[1 - (d & 1)]
        h = current[at_h:at_h + padded]
        above = previous[at_prev - 1:at_prev - 1 + padded]
        beside = previous[at_prev:at_prev + padded]
        e = E[at_e:at_e + padded]
        f = F[lo:lo + padded]
        sub = substitution[:padded]
        cells = trace[d, :padded]
        rows = row_code[lo:lo + n]
        cols = col_code[lo - d + len_b:lo - d + len_b + n]

        for k in range(n):
            sub[k] = table[rows[k] + cols[k]]
        for k in range(n, padded):
            sub[k] = -100
        # Bits 4 and 8 record that a vertical or horizontal gap was extended.
        for k in range(padded):
            e_extend, e_open = typed(e[k] - extend), typed(above[k] - gap_open)
            f_extend, f_open = typed(f[k] - extend), typed(beside[k] - gap_open)
            cells[k] = (np.uint8(4) if e_extend >= e_open else np.uint8(0)) | (
                np.uint8(8) if f_extend >= f_open else np.uint8(0)
            )
            e[k] = max(e_extend, e_open)
            f[k] = max(f_extend, f_open)
        # Bits 1 and 2 hold the transition: 0 none, 1 diagonal, 2 E, 3 F.
        peak = zero
        for k in range(padded):
            diagonal = typed(h[k] + sub[k])
            value = max(max(zero, diagonal), max(e[k], f[k]))
            step = np.uint8(2) if value == e[k] else np.uint8(3)
            step = np.uint8(1) if value == diagonal else step
            step = np.uint8(0) if value == zero else step
            cells[k] |= step
            h[k] = value
            peak = max(peak, value)
        # A padding cell only continues a gap, so it scores less than an
        # earlier cell. Keep the first best cell in row, then column order.
        if peak > 0 and peak >= best:
            k = 0
            while h[k] != peak:
                k += 1
            if peak > best or lo + k < best_i:
                best, best_i, best_j = int64(peak), lo + k, d - lo - k

        current[at_h - 1] = 0
        E[at_e - 1] = floor
        F[lo - 1] = floor
        current[at_h + n:at_h + n + block] = 0
        E[at_e + n:at_e + n + block] = floor
        F[hi + 1:hi + 1 + block] = floor

    if best == 0:
        return float32(0.0), int32(0), int32(0), int32(0), int32(0), int32(0)

    i, j = best_i, best_j
    start_i = start_j = matches = n_pairs = state = 0
    while i > 0 and j > 0 and abs(j - i) <= band_width:
        d = i + j
        cell = int64(trace[d, i - max(1, d - len_b, (d - band_width + 1) // 2)])
        if state == 0:
            state = cell & 3
            if state == 0:
                break
        if state == 1:
            start_i, start_j = i, j
            n_pairs += 1
            matches += int64(seq_a[i - 1] == seq_b[j - 1])
            i -= 1
            j -= 1
            state = 0
        elif state == 2:
            i -= 1
            state = 2 if cell & 4 else 0
        else:
            j -= 1
            state = 3 if cell & 8 else 0

    identity = float32(matches) / float32(min(len_a, len_b))
    return (
        identity, int32(best), int32(best_i - start_i + 1), int32(best_j - start_j + 1),
        int32(matches), int32(n_pairs),
    )


@njit(cache=True)
def _sw_spans(seq_a, len_a, seq_b, len_b, band_width, sub_matrix, top_score):
    """Choose the fastest kernel whose score type and traceback fit this pair."""
    len_a, len_b, band = int64(len_a), int64(len_b), int64(band_width)
    if band <= 0 or max(len_a, len_b) <= 50:
        band = max(len_a, len_b)
    if (len_a + len_b + 1) * (min(len_a, band + 1) + _SW_BLOCK) > _SW_TRACE_LIMIT:
        return _sw_identity_score_spans(seq_a, len_a, seq_b, len_b, band_width, sub_matrix)
    if min(len_a, len_b) * top_score < 32000:
        return _sw_diagonal_spans(
            seq_a, len_a, seq_b, len_b, band_width, sub_matrix, np.empty(0, dtype=np.int16)
        )
    return _sw_diagonal_spans(
        seq_a, len_a, seq_b, len_b, band_width, sub_matrix, np.empty(0, dtype=np.int32)
    )


@njit(parallel=True, cache=True)
def _batch_sw_compact_spans(pairs, flat_sequences, offsets, lengths,
                            band_width, sub_matrix):
    """Banded SW for all pairs returning identities, scores, spans, matches and columns.

    Returns ``(sims, scores, span_short, span_long, matches, columns)`` where
    ``columns`` counts alignment columns including internal gap columns; the
    shorter sequence of each pair is always aligned as ``seq_a`` so the
    outputs match the C kernel.
    """
    m = pairs.shape[0]
    top_score = int64(sub_matrix.max())
    sims = np.empty(m, dtype=np.float32)
    scores = np.empty(m, dtype=np.int32)
    span_short = np.empty(m, dtype=np.int32)
    span_long = np.empty(m, dtype=np.int32)
    matches = np.empty(m, dtype=np.int32)
    columns = np.empty(m, dtype=np.int32)

    for idx in prange(m):
        i = pairs[idx, 0]
        j = pairs[idx, 1]

        len_i = lengths[i]
        len_j = lengths[j]

        if len_i == 0 or len_j == 0:
            sims[idx] = float32(0.0)
            scores[idx] = int32(0)
            span_short[idx] = int32(0)
            span_long[idx] = int32(0)
            matches[idx] = int32(0)
            columns[idx] = int32(0)
            continue

        seq_i = flat_sequences[offsets[i]:offsets[i] + len_i]
        seq_j = flat_sequences[offsets[j]:offsets[j] + len_j]

        if len_i <= len_j:
            identity, score, span_a, span_b, n_match, n_pairs = _sw_spans(
                seq_i, len_i, seq_j, len_j, band_width, sub_matrix, top_score,
            )
        else:
            identity, score, span_a, span_b, n_match, n_pairs = _sw_spans(
                seq_j, len_j, seq_i, len_i, band_width, sub_matrix, top_score,
            )
        sims[idx] = identity
        scores[idx] = score
        span_short[idx] = span_a
        span_long[idx] = span_b
        matches[idx] = n_match
        columns[idx] = span_a + span_b - n_pairs if score > int32(0) else int32(0)

    return sims, scores, span_short, span_long, matches, columns


@njit(parallel=True, cache=True)
def _batch_align_compact_scored(pairs, flat_sequences, offsets, lengths,
                                threshold, band_width, sub_matrix):
    """Banded NW with substitution matrix, returns (identities, scores, mask).

    Same as _batch_align_compact but uses a substitution matrix for scoring
    and returns raw alignment scores alongside identity values.
    """
    m = pairs.shape[0]
    sims = np.empty(m, dtype=np.float32)
    scores = np.empty(m, dtype=np.int32)
    mask = np.empty(m, dtype=np.bool_)

    NEG_INF = int32(-1000000)

    for idx in prange(m):
        i = pairs[idx, 0]
        j = pairs[idx, 1]

        len_i = lengths[i]
        len_j = lengths[j]

        shorter = min(len_i, len_j)
        longer = max(len_i, len_j)
        if longer > 0 and float32(shorter) / float32(longer) < threshold:
            sims[idx] = float32(0.0)
            scores[idx] = NEG_INF
            mask[idx] = False
            continue

        len_diff = abs(int32(len_i) - int32(len_j))
        if len_diff > band_width:
            sims[idx] = float32(0.0)
            scores[idx] = NEG_INF
            mask[idx] = False
            continue

        adaptive_band = min(band_width, max(int32(10), len_diff + int32(10)))

        seq_i = flat_sequences[offsets[i]:offsets[i] + len_i]
        seq_j = flat_sequences[offsets[j]:offsets[j] + len_j]

        if len_i <= len_j:
            identity, score = _nw_identity_and_score(
                seq_i, len_i, seq_j, len_j, adaptive_band, threshold, sub_matrix,
            )
        else:
            identity, score = _nw_identity_and_score(
                seq_j, len_j, seq_i, len_i, adaptive_band, threshold, sub_matrix,
            )
        sims[idx] = identity
        scores[idx] = score
        mask[idx] = identity >= threshold

    return sims, scores, mask


@njit(parallel=True, cache=True)
def _batch_align(pairs, sequences, lengths, threshold, band_width):
    """Compute alignment identity for all candidate pairs in parallel.

    Optimizations (all zero accuracy loss):
    - Length-ratio pre-filter: if min(len)/max(len) < threshold, identity
      cannot reach threshold (mathematical bound: identity <= shorter/longer)
    - Length-diff pre-filter: skips pairs where len_diff > band_width (the
      banded DP can never reach the final cell, so identity is always 0.0)
    - Sequence swap: ensures shorter sequence is seq_a (fewer DP rows)
    - Adaptive band width: narrows the band for similar-length sequences
    """
    m = pairs.shape[0]
    sims = np.empty(m, dtype=np.float32)
    mask = np.empty(m, dtype=np.bool_)

    for idx in prange(m):
        i = pairs[idx, 0]
        j = pairs[idx, 1]

        len_i = lengths[i]
        len_j = lengths[j]

        # B1: Length-ratio pre-filter (mathematically exact, zero accuracy loss).
        # Identity = matches/shorter. Since matches <= shorter <= longer,
        # identity <= shorter/longer. If shorter/longer < threshold, skip.
        shorter = min(len_i, len_j)
        longer = max(len_i, len_j)
        if longer > 0 and float32(shorter) / float32(longer) < threshold:
            sims[idx] = float32(0.0)
            mask[idx] = False
            continue

        len_diff = abs(int32(len_i) - int32(len_j))

        # Pre-filter: if length difference exceeds band_width, the banded DP
        # cannot reach cell (len_a, len_b) and will always return identity 0.
        if len_diff > band_width:
            sims[idx] = float32(0.0)
            mask[idx] = False
            continue

        # Adaptive band: narrow for similar lengths, wider for different lengths
        adaptive_band = min(band_width, max(int32(10), len_diff + int32(10)))

        # Swap so shorter sequence is seq_a (fewer DP rows, same result)
        if len_i <= len_j:
            identity = _nw_identity(
                sequences[i], len_i,
                sequences[j], len_j,
                adaptive_band, threshold,
            )
        else:
            identity = _nw_identity(
                sequences[j], len_j,
                sequences[i], len_i,
                adaptive_band, threshold,
            )
        sims[idx] = identity
        mask[idx] = identity >= threshold

    return sims, mask


@njit(parallel=True, cache=True)
def _batch_align_compact(pairs, flat_sequences, offsets, lengths, threshold, band_width):
    """Compute alignment identity for all candidate pairs in parallel (compact storage).

    Same logic as _batch_align but reads sequences from a flat 1D array + offsets
    instead of a padded 2D matrix.  Better cache behaviour and ~25x less memory
    when outlier sequences inflate max_len.
    """
    m = pairs.shape[0]
    sims = np.empty(m, dtype=np.float32)
    mask = np.empty(m, dtype=np.bool_)

    for idx in prange(m):
        i = pairs[idx, 0]
        j = pairs[idx, 1]

        len_i = lengths[i]
        len_j = lengths[j]

        shorter = min(len_i, len_j)
        longer = max(len_i, len_j)
        if longer > 0 and float32(shorter) / float32(longer) < threshold:
            sims[idx] = float32(0.0)
            mask[idx] = False
            continue

        len_diff = abs(int32(len_i) - int32(len_j))

        if len_diff > band_width:
            sims[idx] = float32(0.0)
            mask[idx] = False
            continue

        adaptive_band = min(band_width, max(int32(10), len_diff + int32(10)))

        seq_i = flat_sequences[offsets[i]:offsets[i] + len_i]
        seq_j = flat_sequences[offsets[j]:offsets[j] + len_j]

        if len_i <= len_j:
            identity = _nw_identity(seq_i, len_i, seq_j, len_j, adaptive_band, threshold)
        else:
            identity = _nw_identity(seq_j, len_j, seq_i, len_i, adaptive_band, threshold)
        sims[idx] = identity
        mask[idx] = identity >= threshold

    return sims, mask


def _calibrate_device(
    candidate_pairs: np.ndarray,
    flat_sequences: np.ndarray,
    offsets: np.ndarray,
    lengths: np.ndarray,
    threshold: float,
    band_width: int,
    gpu_device: int = 0,
    sample_size: int = 2000,
) -> str:
    """Pick fastest device by timing a small sample on CPU and GPU.

    Returns "cpu" or a GPU device ID string (e.g. "0").
    """
    import time

    m = len(candidate_pairs)
    n_sample = min(sample_size, m)

    # Use a random but deterministic subset
    rng = np.random.RandomState(0)
    idx = rng.choice(m, size=n_sample, replace=False)
    sample_pairs = candidate_pairs[idx]

    # Time CPU using C SW path
    _, c_available = _load_c_sw()
    if c_available:
        # Warm up
        if n_sample > 10:
            _batch_sw_c(
                sample_pairs[:10], flat_sequences, offsets, lengths,
                threshold, band_width, BLOSUM62, n_threads=1,
            )
        t0 = time.perf_counter()
        _batch_sw_c(
            sample_pairs, flat_sequences, offsets, lengths,
            threshold, band_width, BLOSUM62, n_threads=1,
        )
        cpu_time = time.perf_counter() - t0
    else:
        # Fallback: use padded Numba path for timing
        n_seqs = len(lengths)
        max_len = int(np.max(lengths))
        enc = np.zeros((n_seqs, max_len), dtype=np.uint8)
        for k in range(n_seqs):
            ln = int(lengths[k])
            enc[k, :ln] = flat_sequences[int(offsets[k]):int(offsets[k]) + ln]
        if n_sample > 10:
            _batch_align(
                sample_pairs[:10], enc, lengths,
                np.float32(threshold), int32(band_width),
            )
        t0 = time.perf_counter()
        _batch_align(
            sample_pairs, enc, lengths,
            np.float32(threshold), int32(band_width),
        )
        cpu_time = time.perf_counter() - t0
    cpu_rate = n_sample / cpu_time  # pairs/sec

    # Time GPU (includes first-call kernel compilation)
    try:
        # Warm up kernel compilation with tiny batch
        _compute_pairwise_alignment_gpu(
            sample_pairs[:10], flat_sequences, offsets, lengths,
            threshold, band_width, gpu_device,
        )
        t0 = time.perf_counter()
        _compute_pairwise_alignment_gpu(
            sample_pairs, flat_sequences, offsets, lengths,
            threshold, band_width, gpu_device,
        )
        gpu_time = time.perf_counter() - t0
        gpu_rate = n_sample / gpu_time
    except Exception:
        _logger.debug("  GPU calibration failed, using CPU")
        return "cpu"

    # Extrapolate — add a 10% margin for GPU to account for batch overhead
    cpu_est = m / cpu_rate
    gpu_est = m / gpu_rate * 1.1

    _logger.info(
        f"  Device calibration ({n_sample} pairs): "
        f"CPU {cpu_rate:.0f} pairs/s ({cpu_est:.1f}s est), "
        f"GPU {gpu_rate:.0f} pairs/s ({gpu_est:.1f}s est)"
    )

    if gpu_est < cpu_est:
        _logger.info(f"  Auto-selected: GPU (device {gpu_device})")
        return str(gpu_device)
    else:
        _logger.info(f"  Auto-selected: CPU")
        return "cpu"


def _jaccard_prefilter(
    candidate_pairs: np.ndarray,
    sketches: np.ndarray,
    threshold: float,
    min_filter_rate: float = 0.05,
) -> np.ndarray | None:
    """Pre-filter candidate pairs using Jaccard similarity from sketches.

    Uses a conservative floor well below the expected Jaccard for true pairs.
    At identity t with k-mer size k, expected Jaccard ~ t^k.  We use a floor
    of 0.5 * t^k_lsh (where k_lsh is the sketch k-mer size, inferred from
    the relationship between threshold and expected Jaccard).

    Before running on all pairs, samples 2000 pairs to estimate the filtering
    rate. If fewer than ``min_filter_rate`` (default 5%) of pairs would be
    removed, returns None to skip the pre-filter entirely — the overhead of
    computing Jaccard for all pairs exceeds the savings from removing so few.

    Returns:
        Boolean mask of pairs that pass the Jaccard pre-filter, or None if
        the pre-filter would not be cost-effective.
    """
    m = len(candidate_pairs)
    if m == 0:
        return np.ones(0, dtype=np.bool_)

    # Conservative Jaccard floor: well below minimum expected for true pairs
    # For protein k=3: t=0.4 → J~0.064, floor=0.003; t=0.7 → J~0.34, floor=0.05
    jaccard_floor = max(0.001, 0.3 * threshold ** 5)

    # Cost-benefit check: sample a small subset to estimate filtering rate.
    # At low thresholds with small k, the Jaccard floor is too low to
    # discriminate and the pre-filter overhead exceeds alignment savings.
    sample_size = min(2000, m)
    if sample_size < m:
        rng = np.random.RandomState(0)
        sample_idx = rng.choice(m, size=sample_size, replace=False)
        sample_sims, _ = _batch_jaccard(
            candidate_pairs[sample_idx], sketches, np.float32(jaccard_floor),
        )
        est_filter_rate = float(np.mean(sample_sims < jaccard_floor))
        if est_filter_rate < min_filter_rate:
            _logger.info(
                f"  Jaccard pre-filter skipped: estimated {est_filter_rate:.1%} "
                f"removal rate below {min_filter_rate:.0%} threshold"
            )
            return None

    sims, _ = _batch_jaccard(
        candidate_pairs, sketches, np.float32(jaccard_floor),
    )

    return sims >= jaccard_floor


def _accept_sw_pairs(pairs, scores, span_short, span_long, matches, columns,
                     len_short, len_long, threshold, *, identity_mode, min_coverage,
                     coverage_mode, short_min_bits, short_bits_length):
    """Apply the identity, coverage and short-sequence bit-score rules.

    Returns ``(kept_pairs, kept_identities)``.
    """
    sims = _alignment_identity(matches, columns, len_short, identity_mode)
    mask = (scores > 0) & (sims >= threshold)
    n_identity = int(np.sum(mask))
    if min_coverage > 0:
        mask &= _coverage_mask(
            span_short, span_long, len_short, len_long, min_coverage, coverage_mode,
        )
        _logger.info(
            f"  Coverage filter (>= {min_coverage:.2f}, {coverage_mode}): "
            f"{n_identity} -> {int(np.sum(mask))} pairs"
        )
    if short_min_bits > 0 and short_bits_length > 0:
        n_before = int(np.sum(mask))
        bits = _bit_scores(scores)
        mask &= (len_short >= short_bits_length) | (bits >= short_min_bits)
        if n_before != int(np.sum(mask)):
            _logger.info(
                f"  Short-sequence bit-score floor (>= {short_min_bits:.0f} bits below "
                f"{short_bits_length} residues): {n_before} -> {int(np.sum(mask))} pairs"
            )
    return pairs[mask], sims[mask]


def _refine_borderline_sw_hits(
    kept_pairs: np.ndarray,
    kept_sims: np.ndarray,
    *,
    threshold: float,
    refine_global_margin: float,
    flat_sequences: np.ndarray,
    offsets: np.ndarray,
    lengths: np.ndarray,
    band_width: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Recompute borderline SW hits with global NW identity.

    Clustering is ultimately sensitive to edge semantics rather than local
    alignment score alone. For pairs that are only slightly above the SW
    threshold, re-check with global identity before keeping the edge.
    """
    if refine_global_margin <= 0 or len(kept_pairs) == 0:
        return kept_pairs, kept_sims

    refine_mask = kept_sims < (threshold + refine_global_margin)
    if not np.any(refine_mask):
        return kept_pairs, kept_sims

    _logger.info(
        f"  Refining {int(np.sum(refine_mask))} borderline SW hits with global NW"
    )
    nw_sims, nw_keep = _batch_align_compact(
        kept_pairs[refine_mask],
        flat_sequences,
        offsets,
        lengths,
        np.float32(threshold),
        int32(band_width),
    )

    kept_sims = kept_sims.copy()
    kept_sims[refine_mask] = nw_sims
    final_mask = np.ones(len(kept_pairs), dtype=np.bool_)
    final_mask[refine_mask] = nw_keep
    return kept_pairs[final_mask], kept_sims[final_mask]


def compute_pairwise_alignment(
    candidate_pairs: np.ndarray,
    encoded_sequences: np.ndarray,
    lengths: np.ndarray,
    threshold: float,
    band_width: int = 50,
    device: str = "cpu",
    mode: str = "protein",
    sketches: np.ndarray | None = None,
    flat_sequences: np.ndarray | None = None,
    offsets: np.ndarray | None = None,
    use_sw: bool = False,
    use_c_sw: bool = False,
    n_threads: int = 4,
    refine_global_margin: float = 0.0,
    min_coverage: float = 0.0,
    coverage_mode: str = "both",
    diag_hints: np.ndarray | None = None,
    identity_mode: str = "shorter",
    short_min_bits: float = 0.0,
    short_bits_length: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute pairwise identity via alignment for candidate pairs.

    Args:
        candidate_pairs: (M, 2) int32 array of candidate pairs (i, j).
        encoded_sequences: (N, max_len) uint8 matrix.  May be None when
            flat_sequences and offsets are provided (compact format).
        lengths: (N,) int32 array of sequence lengths.
        threshold: Minimum sequence identity to keep a pair.
        band_width: Max half-width of the alignment band (adaptive per pair).
        device: "cpu", "auto", or GPU device ID (e.g. "0").
        mode: "protein" or "nucleotide".
        sketches: (N, sketch_size) uint64 array of MinHash sketches for
            Jaccard pre-filtering. If None, Jaccard pre-filter is skipped.
        flat_sequences: 1D uint8 array of concatenated sequences (compact format).
        offsets: (N,) int64 array of start positions in flat_sequences.
        use_sw: Use Smith-Waterman local alignment instead of NW global.
        use_c_sw: Use C/OpenMP SW extension (requires use_sw=True).
        n_threads: Number of threads for C/OpenMP extension.
        refine_global_margin: If > 0 in SW mode, recompute global NW identity
            for SW hits within ``threshold + margin`` before final acceptance.
        min_coverage: In SW mode, minimum fraction of a sequence that the
            best local alignment must span for the pair to be accepted
            (0 disables the check).
        coverage_mode: ``"both"`` applies ``min_coverage`` to both sequences;
            ``"shorter"`` applies it to the shorter sequence only.
        diag_hints: Optional (M,) int32 diagonal offsets (target position
            minus query position) that centre the SW band per pair.  Only
            used by the C SW path; ``None`` centres on the main diagonal.
        identity_mode: In SW mode, ``"alignment"`` divides identical residues
            by alignment columns (gap columns included); ``"shorter"`` divides
            by the shorter sequence length.
        short_min_bits: In SW mode, pairs whose shorter sequence is below
            ``short_bits_length`` residues must also reach this bit score
            (0 disables the check).

    Returns:
        Tuple of:
        - filtered_pairs: (K, 2) int32 array of pairs above threshold.
        - identities: (K,) float32 array of sequence identities.
    """
    if len(candidate_pairs) == 0:
        return np.empty((0, 2), dtype=np.int32), np.empty(0, dtype=np.float32)

    # B2: Jaccard pre-filter — discard pairs with near-zero sketch overlap
    jaccard_mask = None
    if sketches is not None:
        m_before = len(candidate_pairs)
        jaccard_mask = _jaccard_prefilter(candidate_pairs, sketches, threshold)
        if jaccard_mask is not None:
            candidate_pairs = candidate_pairs[jaccard_mask]
            m_after = len(candidate_pairs)
            if m_before > m_after:
                _logger.info(
                    f"  Jaccard pre-filter: {m_before} → {m_after} pairs "
                    f"({m_before - m_after} removed, {100*(m_before-m_after)/m_before:.1f}%)"
                )
            if len(candidate_pairs) == 0:
                return np.empty((0, 2), dtype=np.int32), np.empty(0, dtype=np.float32)

    # B3: Cache-friendly pair sorting — sort by min(i,j) so adjacent threads
    # access nearby rows in the encoded_sequences matrix
    sort_key = np.minimum(candidate_pairs[:, 0], candidate_pairs[:, 1])
    sort_order = np.argsort(sort_key, kind="mergesort")
    candidate_pairs = candidate_pairs[sort_order]
    if diag_hints is not None:
        if sketches is not None and jaccard_mask is not None:
            diag_hints = diag_hints[jaccard_mask]
        diag_hints = np.ascontiguousarray(diag_hints[sort_order].astype(np.int32))

    # GPU paths require flat_sequences + offsets; build from padded matrix
    # if not provided.  Do this before calibration so the calibration also
    # uses the optimised flat layout.
    if device != "cpu" and _CUPY_AVAILABLE:
        if flat_sequences is None or offsets is None:
            n_seqs = len(lengths)
            _offsets = np.zeros(n_seqs, dtype=np.int64)
            total = int(np.sum(lengths))
            _flat = np.empty(total, dtype=np.uint8)
            pos = 0
            for k in range(n_seqs):
                ln = int(lengths[k])
                _offsets[k] = pos
                _flat[pos:pos + ln] = encoded_sequences[k, :ln]
                pos += ln
            flat_sequences = _flat
            offsets = _offsets

    if device == "auto" and _CUPY_AVAILABLE:
        device = _calibrate_device(
            candidate_pairs, flat_sequences, offsets, lengths,
            threshold, band_width,
        )

    # Multi-GPU: device="0,1" splits pairs across devices
    if "," in device and _CUPY_AVAILABLE:
        return _compute_pairwise_alignment_multi_gpu(
            candidate_pairs, flat_sequences, offsets, lengths,
            threshold, band_width, device,
            min_coverage=min_coverage, coverage_mode=coverage_mode,
            identity_mode=identity_mode, short_min_bits=short_min_bits,
            short_bits_length=short_bits_length,
        )

    if device != "cpu" and _CUPY_AVAILABLE:
        return _compute_pairwise_alignment_gpu(
            candidate_pairs, flat_sequences, offsets, lengths,
            threshold, band_width, int(device),
            min_coverage=min_coverage, coverage_mode=coverage_mode,
            identity_mode=identity_mode, short_min_bits=short_min_bits,
            short_bits_length=short_bits_length,
        )

    # SW local alignment path (C/OpenMP or Numba fallback)
    if use_sw and flat_sequences is not None and offsets is not None:
        len_short = np.minimum(lengths[candidate_pairs[:, 0]], lengths[candidate_pairs[:, 1]])
        len_long = np.maximum(lengths[candidate_pairs[:, 0]], lengths[candidate_pairs[:, 1]])
        result = None
        if use_c_sw:
            _, c_available = _load_c_sw()
            if c_available:
                _logger.info(f"  Using C/OpenMP SW alignment ({n_threads} threads)")
                result = _batch_sw_c_ext(
                    candidate_pairs, flat_sequences, offsets, lengths,
                    band_width, BLOSUM62, n_threads=n_threads,
                    diag_hints=diag_hints,
                )
            else:
                _logger.warning("  C SW not available, falling back to Numba SW")

        if result is None:
            # Numba SW fallback (identical recurrence and acceptance rule)
            _logger.info("  Using Numba SW local alignment")
            result = _batch_sw_compact_spans(
                candidate_pairs, flat_sequences, offsets, lengths,
                int32(band_width), BLOSUM62,
            )
        _sims_shorter, scores, span_short, span_long, matches, columns = result

        kept_pairs, kept_sims = _accept_sw_pairs(
            candidate_pairs, scores, span_short, span_long, matches, columns,
            len_short, len_long, threshold,
            identity_mode=identity_mode, min_coverage=min_coverage,
            coverage_mode=coverage_mode, short_min_bits=short_min_bits,
            short_bits_length=short_bits_length,
        )
        return _refine_borderline_sw_hits(
            kept_pairs,
            kept_sims,
            threshold=threshold,
            refine_global_margin=refine_global_margin,
            flat_sequences=flat_sequences,
            offsets=offsets,
            lengths=lengths,
            band_width=band_width,
        )

    # NW global alignment path (original)
    if flat_sequences is not None and offsets is not None:
        sims, mask = _batch_align_compact(
            candidate_pairs, flat_sequences, offsets, lengths,
            np.float32(threshold), int32(band_width),
        )
    else:
        sims, mask = _batch_align(
            candidate_pairs, encoded_sequences, lengths,
            np.float32(threshold), int32(band_width),
        )

    return candidate_pairs[mask], sims[mask]


# ──────────────────────────────────────────────────────────────────────
# GPU path for banded SW alignment (CuPy)
# ──────────────────────────────────────────────────────────────────────

_SW_ALIGN_KERNEL_CODE = r"""
extern "C" __global__
void sw_align_kernel(
    const int*           pairs,
    const unsigned char* flat_sequences,  /* concatenated, no padding */
    const long long*     offsets,         /* per-sequence start offsets */
    const int*           lengths,
    const signed char*   sub_matrix,   /* 20x20 BLOSUM62, row-major */
    float*               sims,
    int*                 mask_out,
    int*                 span_short_out,
    int*                 span_long_out,
    int*                 scores_out,
    int*                 matches_out,
    int*                 columns_out,
    int M,
    int max_band_cols,
    int band_width,
    float threshold
) {
    /* Each thread's workspace lives in dynamic shared memory.
       Layout per thread: 12 int arrays (H, E, match counts, aligned-pair
       counts) followed by 4 long long arrays (packed alignment starts), each
       max_band_cols long.  Host allocates blockDim.x * 20 * max_band_cols * 4 bytes. */
    extern __shared__ long long smem64[];
    int* smem = (int*)smem64;

    int idx = blockDim.x * blockIdx.x + threadIdx.x;
    if (idx >= M) return;

    int si = pairs[idx * 2];
    int sj = pairs[idx * 2 + 1];
    int len_i = lengths[si];
    int len_j = lengths[sj];

    int shorter = (len_i < len_j) ? len_i : len_j;

    const unsigned char* seq_a;
    const unsigned char* seq_b;
    int len_a, len_b;
    if (len_i <= len_j) {
        seq_a = flat_sequences + offsets[si];
        seq_b = flat_sequences + offsets[sj];
        len_a = len_i; len_b = len_j;
    } else {
        seq_a = flat_sequences + offsets[sj];
        seq_b = flat_sequences + offsets[si];
        len_a = len_j; len_b = len_i;
    }

    if (len_a == 0 || len_b == 0) {
        sims[idx] = 0.0f;
        mask_out[idx] = 0;
        span_short_out[idx] = 0;
        span_long_out[idx] = 0;
        scores_out[idx] = 0;
        matches_out[idx] = 0;
        columns_out[idx] = 0;
        return;
    }

    int max_ab = len_a > len_b ? len_a : len_b;
    int bw = band_width;
    if (bw <= 0 || max_ab <= 50) bw = max_ab;

    int cols = len_b + 1;
    shorter = len_a;

    const int NEG_INF    = -1000000;
    const int GAP_OPEN   = -11;
    const int GAP_EXTEND = -1;

    /* Band-relative indexing (same as before):
       For row i, column j: bc = j - (i - bw) + 1
       max_band_cols = 2*bw + 3 covers all indices. */

    int mbc = 2 * bw + 3;

    /* Workspace pointers into shared memory — per-thread, contiguous */
    int base = threadIdx.x * 20 * max_band_cols;
    int* Hp  = smem + base;
    int* Hc  = smem + base + max_band_cols;
    int* Ep  = smem + base + 2 * max_band_cols;
    int* Ec  = smem + base + 3 * max_band_cols;
    int* Hmp = smem + base + 4 * max_band_cols;
    int* Hmc = smem + base + 5 * max_band_cols;
    int* Emp = smem + base + 6 * max_band_cols;
    int* Emc = smem + base + 7 * max_band_cols;
    int* Hdp = smem + base + 8 * max_band_cols;
    int* Hdc = smem + base + 9 * max_band_cols;
    int* Edp = smem + base + 10 * max_band_cols;
    int* Edc = smem + base + 11 * max_band_cols;
    long long* starts = (long long*)(smem + base + 12 * max_band_cols);
    long long* Hsp = starts;
    long long* Hsc = starts + max_band_cols;
    long long* Esp = starts + 2 * max_band_cols;
    long long* Esc = starts + 3 * max_band_cols;

    /* SW init: all zeros (local alignment — no gap penalties on borders) */
    for (int k = 0; k < mbc; k++) {
        Hp[k] = 0; Ep[k] = NEG_INF; Hmp[k] = 0; Emp[k] = 0;
        Hc[k] = 0; Ec[k] = NEG_INF; Hmc[k] = 0; Emc[k] = 0;
        Hdp[k] = 0; Hdc[k] = 0; Edp[k] = 0; Edc[k] = 0;
        Hsp[k] = 0; Hsc[k] = 0; Esp[k] = 0; Esc[k] = 0;
    }

    int global_max_score = 0;
    int global_max_matches = 0;
    int global_max_pairs = 0;
    long long global_max_start = 0;
    int global_max_i = 0;
    int global_max_j = 0;

    for (int i = 1; i <= len_a; i++) {
        int j_start = 1;
        if (i - bw > j_start) j_start = i - bw;
        int j_end = cols;
        if (i + bw + 1 < j_end) j_end = i + bw + 1;

        /* Skip row if band is outside matrix */
        if (j_start >= cols || j_end <= 1) continue;

        /* Left border: SW uses 0, not gap penalty */
        int bc_left = j_start - i + bw;
        Hc[bc_left] = 0;
        Hmc[bc_left] = 0;
        Hdc[bc_left] = 0;
        Hsc[bc_left] = 0;

        /* Right border of prev row */
        int prev_j_end = cols;
        if (i + bw < prev_j_end) prev_j_end = i + bw;
        if (j_end > prev_j_end && prev_j_end > 0 && prev_j_end < cols) {
            int bc_rp = prev_j_end - i + bw + 2;
            Hp[bc_rp] = 0; Ep[bc_rp] = NEG_INF;
            Hmp[bc_rp] = 0; Emp[bc_rp] = 0;
            Hdp[bc_rp] = 0; Edp[bc_rp] = 0;
            Hsp[bc_rp] = 0; Esp[bc_rp] = 0;
        }

        int curr_F = NEG_INF;
        int curr_Fm = 0;
        int curr_Fd = 0;
        long long curr_Fs = 0;

        unsigned char a_res = seq_a[i - 1];

        for (int j = j_start; j < j_end; j++) {
            int bc = j - i + bw + 1;

            unsigned char b_res = seq_b[j - 1];
            int is_match = (a_res == b_res) ? 1 : 0;

            /* Substitution score from BLOSUM62 */
            int s;
            if (a_res < 20 && b_res < 20)
                s = (int)sub_matrix[a_res * 20 + b_res];
            else
                s = -4;

            /* Diagonal: H(i-1, j-1) -> Hp[bc]; a new alignment starts here
               when the predecessor carried no positive score. */
            int hprev  = Hp[bc];
            int diag   = hprev + s;
            int diag_m = Hmp[bc] + is_match;
            int diag_d = Hdp[bc] + 1;
            long long diag_s = (hprev > 0)
                ? Hsp[bc]
                : ((((long long)i) << 32) | (long long)(unsigned int)j);

            /* E: vertical gap — H(i-1,j)->Hp[bc+1], E(i-1,j)->Ep[bc+1] */
            int e_ext = Ep[bc+1] + GAP_EXTEND;
            int e_opn = Hp[bc+1] + GAP_OPEN;
            int e_val, e_m, e_d; long long e_s;
            if (e_ext >= e_opn) { e_val = e_ext; e_m = Emp[bc+1]; e_d = Edp[bc+1]; e_s = Esp[bc+1]; }
            else                { e_val = e_opn; e_m = Hmp[bc+1]; e_d = Hdp[bc+1]; e_s = Hsp[bc+1]; }
            Ec[bc] = e_val; Emc[bc] = e_m; Edc[bc] = e_d; Esc[bc] = e_s;

            /* F: horizontal gap — H(i,j-1)->Hc[bc-1] */
            int f_ext = (j > j_start) ? (curr_F + GAP_EXTEND) : NEG_INF;
            int f_opn = Hc[bc-1] + GAP_OPEN;
            if (f_ext >= f_opn) { curr_F = f_ext; }
            else                { curr_F = f_opn; curr_Fm = Hmc[bc-1]; curr_Fd = Hdc[bc-1]; curr_Fs = Hsc[bc-1]; }

            /* SW recurrence: max(0, diag, E, F) */
            int best = 0; int best_m = 0; int best_d = 0; long long best_s = 0;
            if (diag > best)   { best = diag;   best_m = diag_m;  best_d = diag_d;  best_s = diag_s; }
            if (e_val > best)  { best = e_val;  best_m = e_m;     best_d = e_d;     best_s = e_s; }
            if (curr_F > best) { best = curr_F; best_m = curr_Fm; best_d = curr_Fd; best_s = curr_Fs; }

            Hc[bc] = best; Hmc[bc] = best_m; Hdc[bc] = best_d; Hsc[bc] = best_s;

            if (best > global_max_score) {
                global_max_score = best;
                global_max_matches = best_m;
                global_max_pairs = best_d;
                global_max_start = best_s;
                global_max_i = i;
                global_max_j = j;
            }
        }

        int* tmp;
        tmp = Hp; Hp = Hc; Hc = tmp;
        tmp = Ep; Ep = Ec; Ec = tmp;
        tmp = Hmp; Hmp = Hmc; Hmc = tmp;
        tmp = Emp; Emp = Emc; Emc = tmp;
        tmp = Hdp; Hdp = Hdc; Hdc = tmp;
        tmp = Edp; Edp = Edc; Edc = tmp;
        long long* tmp64;
        tmp64 = Hsp; Hsp = Hsc; Hsc = tmp64;
        tmp64 = Esp; Esp = Esc; Esc = tmp64;
    }

    /* SW result: identity from global max, not final cell */
    if (global_max_score <= 0) {
        sims[idx] = 0.0f;
        mask_out[idx] = 0;
        span_short_out[idx] = 0;
        span_long_out[idx] = 0;
        scores_out[idx] = 0;
        matches_out[idx] = 0;
        columns_out[idx] = 0;
    } else {
        float identity = (float)global_max_matches / (float)shorter;
        int start_a = (int)(global_max_start >> 32);
        int start_b = (int)(global_max_start & 0xFFFFFFFFLL);
        int span_a = global_max_i - start_a + 1;
        int span_b = global_max_j - start_b + 1;
        sims[idx] = identity;
        mask_out[idx] = (identity >= threshold) ? 1 : 0;
        span_short_out[idx] = span_a;
        span_long_out[idx] = span_b;
        scores_out[idx] = global_max_score;
        matches_out[idx] = global_max_matches;
        columns_out[idx] = span_a + span_b - global_max_pairs;
    }
}
"""


def _compute_pairwise_alignment_multi_gpu(
    candidate_pairs: np.ndarray,
    flat_sequences: np.ndarray,
    offsets: np.ndarray,
    lengths: np.ndarray,
    threshold: float,
    band_width: int,
    device_str: str,
    min_coverage: float = 0.0,
    coverage_mode: str = "both",
    identity_mode: str = "shorter",
    short_min_bits: float = 0.0,
    short_bits_length: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Split pairs across multiple GPUs and run in parallel.

    Args:
        device_str: Comma-separated device IDs, e.g. "0,1".
    """
    from concurrent.futures import ThreadPoolExecutor

    device_ids = [int(d.strip()) for d in device_str.split(",")]
    n_devices = len(device_ids)
    m = len(candidate_pairs)
    chunk_size = (m + n_devices - 1) // n_devices

    _logger.info(
        f"  Multi-GPU alignment: {m} pairs across {n_devices} devices "
        f"({', '.join(str(d) for d in device_ids)})"
    )

    def _run_on_device(device_id, pairs_chunk):
        return _compute_pairwise_alignment_gpu(
            pairs_chunk, flat_sequences, offsets, lengths,
            threshold, band_width, device_id,
            min_coverage=min_coverage, coverage_mode=coverage_mode,
            identity_mode=identity_mode, short_min_bits=short_min_bits,
            short_bits_length=short_bits_length,
        )

    chunks = []
    for i, dev_id in enumerate(device_ids):
        start = i * chunk_size
        end = min(start + chunk_size, m)
        if start < end:
            chunks.append((dev_id, candidate_pairs[start:end]))

    with ThreadPoolExecutor(max_workers=n_devices) as executor:
        futures = [
            executor.submit(_run_on_device, dev_id, chunk)
            for dev_id, chunk in chunks
        ]
        results = [f.result() for f in futures]

    # A device can legitimately reject every pair in its chunk.
    if not any(len(pairs) for pairs, _ in results):
        return np.empty((0, 2), dtype=np.int32), np.empty(0, dtype=np.float32)
    return (
        np.concatenate([pairs for pairs, _ in results]),
        np.concatenate([sims for _, sims in results]),
    )


def _compute_pairwise_alignment_gpu(
    candidate_pairs: np.ndarray,
    flat_sequences: np.ndarray,
    offsets: np.ndarray,
    lengths: np.ndarray,
    threshold: float,
    band_width: int,
    device_id: int,
    min_coverage: float = 0.0,
    coverage_mode: str = "both",
    identity_mode: str = "shorter",
    short_min_bits: float = 0.0,
    short_bits_length: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """GPU-accelerated banded SW local alignment using a CuPy raw kernel.

    Uses BLOSUM62 scoring and band-relative indexing so workspace per thread
    is O(band_width), not O(sequence_length).

    Optimizations vs naive GPU approach:
    - Flat sequence storage (offsets, no padding) — reduces GPU memory ~7x
    - Pairs sorted by max(len_i, len_j) — minimizes warp divergence
    - Double-buffered CUDA streams — overlaps batch N+1 alloc with batch N compute
    """
    with cp.cuda.Device(device_id):
        m = len(candidate_pairs)

        # Sort pairs by max sequence length to minimize warp divergence:
        # threads in the same warp will process similar-length sequences.
        len_i = lengths[candidate_pairs[:, 0]]
        len_j = lengths[candidate_pairs[:, 1]]
        max_lens = np.maximum(len_i, len_j)
        sort_order = np.argsort(max_lens, kind="mergesort")
        sorted_pairs = candidate_pairs[sort_order]
        sorted_max_lens = max_lens[sort_order]

        # Effective band width per pair (for workspace sizing)
        effective_bw = np.full(m, band_width, dtype=np.int32)
        short_mask = sorted_max_lens <= 50
        effective_bw[short_mask] = sorted_max_lens[short_mask].astype(np.int32)
        sorted_bw = effective_bw

        # Upload flat sequences + offsets (compact — no padding waste)
        d_flat_seqs = cp.asarray(flat_sequences)
        d_offsets = cp.asarray(offsets.astype(np.int64))
        d_lens = cp.asarray(lengths)
        d_pairs = cp.asarray(sorted_pairs)
        d_sub_matrix = cp.asarray(BLOSUM62.ravel())
        d_sims = cp.empty(m, dtype=cp.float32)
        d_mask = cp.empty(m, dtype=cp.int32)
        d_span_short = cp.empty(m, dtype=cp.int32)
        d_span_long = cp.empty(m, dtype=cp.int32)
        d_scores = cp.empty(m, dtype=cp.int32)
        d_matches = cp.empty(m, dtype=cp.int32)
        d_columns = cp.empty(m, dtype=cp.int32)

        kernel = cp.RawKernel(_SW_ALIGN_KERNEL_CODE, "sw_align_kernel")

        # Query device shared memory limit (typically 48 KB default,
        # can be up to 96-164 KB with opt-in).
        dev_props = cp.cuda.runtime.getDeviceProperties(device_id)
        smem_per_block = dev_props["sharedMemPerBlock"]

        # Pre-compute batch boundaries.  Pairs are sorted by ascending
        # max sequence length so effective_bw increases monotonically.
        # Each batch has a uniform max_band_cols and we size the thread
        # block to fit workspace in shared memory.
        batches = []
        start = 0
        while start < m:
            end = min(start + 500_000, m)
            batch_max_bw = int(sorted_bw[end - 1])
            max_band_cols = 2 * batch_max_bw + 3
            ws_per_pair = 20 * max_band_cols * 4  # bytes (12 int + 4 int64 arrays)

            # Threads per block: fill shared memory to capacity
            threads = max(1, smem_per_block // ws_per_pair)
            # Round down to warp-aligned for efficiency (min 1)
            threads = max(1, (threads // 32) * 32 or threads)

            batches.append((start, end, max_band_cols, threads))
            start = end

        for bi, (bstart, bend, max_band_cols, threads) in enumerate(batches):
            batch_m = bend - bstart
            blocks = (batch_m + threads - 1) // threads
            smem_bytes = threads * 20 * max_band_cols * 4

            kernel(
                (blocks,), (threads,),
                (d_pairs[bstart:bend], d_flat_seqs, d_offsets,
                 d_lens, d_sub_matrix,
                 d_sims[bstart:bend], d_mask[bstart:bend],
                 d_span_short[bstart:bend], d_span_long[bstart:bend],
                 d_scores[bstart:bend], d_matches[bstart:bend], d_columns[bstart:bend],
                 np.int32(batch_m),
                 np.int32(max_band_cols),
                 np.int32(band_width), np.float32(threshold)),
                shared_mem=smem_bytes,
            )

        cp.cuda.Stream.null.synchronize()

        _logger.info(
            f"  GPU alignment: {m} pairs in {len(batches)} batches, device={device_id}"
        )

        len_short = np.minimum(lengths[sorted_pairs[:, 0]], lengths[sorted_pairs[:, 1]])
        len_long = np.maximum(lengths[sorted_pairs[:, 0]], lengths[sorted_pairs[:, 1]])
        return _accept_sw_pairs(
            sorted_pairs, cp.asnumpy(d_scores), cp.asnumpy(d_span_short),
            cp.asnumpy(d_span_long), cp.asnumpy(d_matches), cp.asnumpy(d_columns),
            len_short, len_long, threshold,
            identity_mode=identity_mode, min_coverage=min_coverage,
            coverage_mode=coverage_mode, short_min_bits=short_min_bits,
            short_bits_length=short_bits_length,
        )


# ──────────────────────────────────────────────────────────────────────
# K-mer Jaccard (kept for backwards compatibility / fast mode)
# ──────────────────────────────────────────────────────────────────────

@njit(float32(uint64[:], uint64[:]), cache=True)
def _jaccard_sorted(sketch_a, sketch_b):
    """Jaccard similarity from two sorted MinHash sketches (merge-based)."""
    s = len(sketch_a)
    max_val = uint64(0xFFFFFFFFFFFFFFFF)

    shared = 0
    i = 0
    j = 0
    union_count = 0

    while union_count < s and i < s and j < s:
        a_val = sketch_a[i]
        b_val = sketch_b[j]

        if a_val == max_val and b_val == max_val:
            break

        if a_val == b_val:
            shared += 1
            i += 1
            j += 1
        elif a_val < b_val:
            i += 1
        else:
            j += 1
        union_count += 1

    if union_count == 0:
        return float32(0.0)

    return float32(shared / union_count)


@njit(parallel=True, cache=True)
def _batch_jaccard(pairs, sketches, threshold):
    """Compute Jaccard for all candidate pairs in parallel."""
    m = pairs.shape[0]
    sims = np.empty(m, dtype=np.float32)
    mask = np.empty(m, dtype=np.bool_)

    for idx in prange(m):
        i = pairs[idx, 0]
        j = pairs[idx, 1]
        sim = _jaccard_sorted(sketches[i], sketches[j])
        sims[idx] = sim
        mask[idx] = sim >= threshold

    return sims, mask


def jaccard_from_sketches(
    sketch_a: np.ndarray,
    sketch_b: np.ndarray,
) -> float:
    """Estimate Jaccard similarity from two sorted MinHash sketches."""
    return float(_jaccard_sorted(sketch_a, sketch_b))


def compute_pairwise_jaccard(
    candidate_pairs: np.ndarray,
    sketches: np.ndarray,
    threshold: float,
    device: str = "cpu",
) -> tuple[np.ndarray, np.ndarray]:
    """Compute Jaccard similarity for all candidate pairs and filter by threshold.

    Args:
        candidate_pairs: (M, 2) int32 array of candidate pairs (i, j).
        sketches: (N, sketch_size) uint64 array of MinHash sketches.
        threshold: Minimum Jaccard similarity to keep a pair.
        device: "cpu" or "auto" for CPU, or an explicit GPU ID (e.g., "0").

    Returns:
        Tuple of:
        - filtered_pairs: (K, 2) int32 array of pairs above threshold.
        - similarities: (K,) float32 array of Jaccard similarities.
    """
    if len(candidate_pairs) == 0:
        return np.empty((0, 2), dtype=np.int32), np.empty(0, dtype=np.float32)

    if device not in ("cpu", "auto") and _CUPY_AVAILABLE:
        # Use first device if multi-GPU string (e.g. "0,1")
        dev_id = int(device.split(",")[0]) if "," in device else int(device)
        return _compute_pairwise_jaccard_gpu(
            candidate_pairs, sketches, threshold, dev_id,
        )

    sims, mask = _batch_jaccard(candidate_pairs, sketches, np.float32(threshold))

    return candidate_pairs[mask], sims[mask]


# ──────────────────────────────────────────────────────────────────────
# GPU path for k-mer Jaccard (CuPy)
# ──────────────────────────────────────────────────────────────────────

# Raw CUDA kernel: one thread per candidate pair.
# Each thread walks the two sorted sketch arrays (merge-join) and
# computes the Jaccard similarity.
_JACCARD_KERNEL_CODE = r"""
extern "C" __global__
void jaccard_kernel(
    const int*                pairs,      // (M, 2) row-major — int32
    const unsigned long long* sketches,   // (N, sketch_size) row-major
    float*                    sims,       // (M,) output similarities
    int*                      mask_out,   // (M,) output: 1 if >= threshold
    int M,
    int sketch_size,
    float threshold
) {
    int idx = blockDim.x * blockIdx.x + threadIdx.x;
    if (idx >= M) return;

    int si = pairs[idx * 2];
    int sj = pairs[idx * 2 + 1];

    const unsigned long long* sk_a = sketches + (long long)si * sketch_size;
    const unsigned long long* sk_b = sketches + (long long)sj * sketch_size;

    unsigned long long MAX_VAL = 0xFFFFFFFFFFFFFFFFULL;

    int shared = 0;
    int i = 0, j = 0;
    int union_count = 0;

    while (union_count < sketch_size && i < sketch_size && j < sketch_size) {
        unsigned long long a_val = sk_a[i];
        unsigned long long b_val = sk_b[j];

        if (a_val == MAX_VAL && b_val == MAX_VAL) break;

        if (a_val == b_val) {
            shared++;
            i++;
            j++;
        } else if (a_val < b_val) {
            i++;
        } else {
            j++;
        }
        union_count++;
    }

    float sim = (union_count > 0) ? ((float)shared / (float)union_count) : 0.0f;
    sims[idx] = sim;
    mask_out[idx] = (sim >= threshold) ? 1 : 0;
}
"""


def _compute_pairwise_jaccard_gpu(
    candidate_pairs: np.ndarray,
    sketches: np.ndarray,
    threshold: float,
    device_id: int,
) -> tuple[np.ndarray, np.ndarray]:
    """GPU-accelerated pairwise Jaccard using a CuPy raw kernel."""
    with cp.cuda.Device(device_id):
        m = len(candidate_pairs)
        sketch_size = sketches.shape[1]

        d_pairs = cp.asarray(candidate_pairs)       # (M, 2) int32
        d_sketches = cp.asarray(sketches)            # (N, sketch_size) uint64
        d_sims = cp.empty(m, dtype=cp.float32)
        d_mask = cp.empty(m, dtype=cp.int32)

        kernel = cp.RawKernel(_JACCARD_KERNEL_CODE, "jaccard_kernel")
        threads_per_block = 256
        blocks = (m + threads_per_block - 1) // threads_per_block

        kernel(
            (blocks,), (threads_per_block,),
            (d_pairs, d_sketches, d_sims, d_mask,
             np.int32(m), np.int32(sketch_size), np.float32(threshold)),
        )

        # Filter on GPU
        d_bool_mask = d_mask.astype(cp.bool_)
        filtered_pairs = cp.asnumpy(d_pairs[d_bool_mask])
        filtered_sims = cp.asnumpy(d_sims[d_bool_mask])

        return filtered_pairs, filtered_sims
