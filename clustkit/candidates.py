"""Candidate generation helpers for clustering."""

import numpy as np

from clustkit.kmer_index import (
    DAYHOFF6_ALPHA,
    DAYHOFF6_ALPHA_SIZE,
    REDUCED_ALPHA,
    REDUCED_ALPHA_SIZE,
    _batch_score_queries,
    _remap_flat,
    _score_query_two_stage_spaced,
    build_kmer_index,
    build_kmer_index_spaced,
    compute_freq_threshold,
    _batch_score_queries_with_scores,
)
from clustkit.utils import auto_clustering_lsh_params, logger, timer


# ──────────────────────────────────────────────────────────────────────
# Threshold-aware defaults for the k-mer index candidate generator
# ──────────────────────────────────────────────────────────────────────

# Alphabet / k-mer size per identity regime, chosen on development data by
# measuring recall of exhaustively verified edges:
#   * >= 0.7 identity: exact 5-mers on the full alphabet recover every edge
#     with the fewest candidates;
#   * 0.5-0.7: 5-mers on a 9-letter reduced alphabet tolerate conservative
#     substitutions;
#   * < 0.5: 4-mers on the reduced alphabet are needed for 30% identity.
KMER_CANDIDATE_PROFILES = (
    # (min_threshold, alphabet, k, min_total_hits, min_diag_hits, extension_min_hits)
    # extension_min_hits: diagonal k-mer score a candidate ranked beyond the
    # base budget needs to be kept; None disables the extension for the
    # profile. The 5-mer profiles use 8 (Swiss-Prot candidates beyond the
    # budget score 3-4 by chance at 0.5). Below 50% identity the extension is
    # off: with the reduced 4-mer index it adds many true edges inside dense
    # families, and Leiden on the denser graph forms fewer, taxonomically
    # mixed communities (TIGRFAM class macro F1 -0.016 on held-out data), while
    # curated families gain under 0.001.
    (0.7, "full", 5, 2, 2, 8),
    (0.5, "reduced9", 5, 2, 2, 8),
    (0.0, "reduced9", 4, 2, 2, None),
)

# Below this many residues, k-mer prefilters lose sensitivity at low
# identity, so short sequences are compared exhaustively against every
# length-compatible sequence instead.  Indexed by clustering mode and
# identity regime; the cost grows with the number of short sequences.
SHORT_SEQUENCE_FLOOR = {
    # mode: ((min_threshold, short_length), ...)
    "fast": ((0.0, 0),),
    "balanced": ((0.7, 0), (0.5, 80), (0.0, 150)),
    "accurate": ((0.7, 0), (0.5, 100), (0.0, 200)),
}

# Candidates retained per query for each clustering mode (the base budget).
KMER_MAX_CANDIDATES = {"fast": 128, "balanced": 256, "accurate": 512}

# Candidates ranked beyond the base budget are still kept, up to this ceiling,
# when their diagonal-consistent k-mer score reaches KMER_EXTENSION_MIN_HITS.
# A sequence in a dense family can have several hundred true neighbours at 50%
# identity, each with tens of diagonal hits, while on diverse data candidates
# beyond the budget score at chance level and are not extended. The score
# floor is per profile (see KMER_CANDIDATE_PROFILES); KMER_EXTENSION_MIN_HITS
# is the fallback when no profile applies.
KMER_EXTENDED_CANDIDATES = {"fast": 256, "balanced": 1024, "accurate": 2048}
KMER_EXTENSION_MIN_HITS = 8

# K-mers more frequent than this percentile of the index are skipped when
# scoring (stop-word analogue). 99.9 keeps the conserved k-mers of a redundant
# single-family input, which a 99th-percentile cut discarded.
KMER_FREQ_PERCENTILE = 99.9


def kmer_candidate_profile(threshold: float):
    """Return ``(alphabet, k, min_total_hits, min_diag_hits, extension_min_hits)`` for a threshold."""
    for min_threshold, alphabet, k, min_total, min_diag, min_ext in KMER_CANDIDATE_PROFILES:
        if threshold >= min_threshold:
            return alphabet, k, min_total, min_diag, min_ext
    return KMER_CANDIDATE_PROFILES[-1][1:]


def short_sequence_floor(threshold: float, clustering_mode: str = "balanced") -> int:
    """Return the exhaustive-comparison length cutoff for a threshold and mode."""
    table = SHORT_SEQUENCE_FLOOR.get(clustering_mode.lower(), SHORT_SEQUENCE_FLOOR["balanced"])
    for min_threshold, short_length in table:
        if threshold >= min_threshold:
            return short_length
    return table[-1][1]


def _pack_upper_triangle(pairs: np.ndarray, num_sequences: int) -> np.ndarray:
    """Pack undirected pairs as min(i,j) * N + max(i,j), excluding self-pairs."""
    if len(pairs) == 0:
        return np.empty(0, dtype=np.int64)

    a = np.minimum(pairs[:, 0], pairs[:, 1]).astype(np.int64)
    b = np.maximum(pairs[:, 0], pairs[:, 1]).astype(np.int64)
    mask = a != b
    if not np.any(mask):
        return np.empty(0, dtype=np.int64)
    return a[mask] * int(num_sequences) + b[mask]


def _unpack_upper_triangle(packed: np.ndarray, num_sequences: int) -> np.ndarray:
    """Inverse of _pack_upper_triangle()."""
    if len(packed) == 0:
        return np.empty((0, 2), dtype=np.int32)
    pairs = np.empty((len(packed), 2), dtype=np.int32)
    pairs[:, 0] = (packed // int(num_sequences)).astype(np.int32)
    pairs[:, 1] = (packed % int(num_sequences)).astype(np.int32)
    return pairs


def _remap_alphabet(flat_sequences: np.ndarray, alphabet: str):
    """Return ``(remapped_flat, alpha_size)`` for a named alphabet."""
    if alphabet == "full":
        return flat_sequences, 20
    if alphabet == "reduced9":
        return _remap_flat(flat_sequences, REDUCED_ALPHA, len(flat_sequences)), REDUCED_ALPHA_SIZE
    if alphabet == "dayhoff6":
        return _remap_flat(flat_sequences, DAYHOFF6_ALPHA, len(flat_sequences)), DAYHOFF6_ALPHA_SIZE
    raise ValueError(f"Unknown candidate alphabet: {alphabet!r}")


def _score_self_index_subset(
    dataset,
    query_ids: np.ndarray,
    kmer_offsets: np.ndarray,
    kmer_entries: np.ndarray,
    kmer_freqs: np.ndarray,
    *,
    k: int,
    alpha_size: int,
    max_cands_per_query: int,
    phase_a_topk: int,
    freq_percentile: float,
    min_total_hits: int,
    min_diag_hits: int,
    diag_bin_width: int,
    query_flat: np.ndarray | None = None,
    extended_cands_per_query: int | None = None,
    extension_min_hits: int = KMER_EXTENSION_MIN_HITS,
    query_chunk: int = 4096,
) -> np.ndarray:
    """Score a subset of sequences against a self index and return packed pairs.

    Each query keeps its ``max_cands_per_query`` best-scoring targets. When
    ``extended_cands_per_query`` exceeds that budget, targets ranked beyond it
    are also kept, up to the extended ceiling, if their diagonal-consistent
    k-mer score reaches ``extension_min_hits``; this recovers true neighbours
    in dense families without inflating candidates on diverse data.

    ``query_flat`` must be encoded in the same alphabet as the index; it
    defaults to the dataset's full-alphabet encoding, which is only correct
    for a full-alphabet index.
    """
    if len(query_ids) == 0:
        return np.empty(0, dtype=np.int64)

    flat = dataset.flat_sequences if query_flat is None else query_flat
    freq_thresh = compute_freq_threshold(
        kmer_freqs, dataset.num_sequences, percentile=freq_percentile
    )
    ceiling = max_cands_per_query
    if extended_cands_per_query is not None and extended_cands_per_query > max_cands_per_query:
        ceiling = int(extended_cands_per_query)

    packed_chunks = []
    for start in range(0, len(query_ids), query_chunk):
        qids = query_ids[start:start + query_chunk]
        q_offsets = dataset.offsets[qids].astype(np.int64)
        q_lengths = dataset.lengths[qids].astype(np.int32)
        out_targets = np.empty((len(qids), ceiling), dtype=np.int32)
        out_counts = np.zeros(len(qids), dtype=np.int32)
        if ceiling > max_cands_per_query:
            out_scores = np.zeros((len(qids), ceiling), dtype=np.int32)
            _batch_score_queries_with_scores(
                flat, q_offsets, q_lengths, np.int32(k), np.int32(alpha_size),
                kmer_offsets, kmer_entries, kmer_freqs, freq_thresh,
                np.int32(dataset.num_sequences), np.int32(min_total_hits),
                np.int32(min_diag_hits), np.int32(diag_bin_width),
                np.int32(ceiling), np.int32(phase_a_topk),
                out_targets, out_counts, out_scores,
            )
            rows_list, cols_list = [], []
            for qi, nc in enumerate(out_counts):
                nc = int(nc)
                if nc == 0:
                    continue
                if nc > max_cands_per_query:
                    scores = out_scores[qi, :nc]
                    order = np.argsort(-scores, kind="stable")
                    keep = order[:max_cands_per_query]
                    extra = order[max_cands_per_query:]
                    extra = extra[scores[extra] >= extension_min_hits]
                    targets = out_targets[qi, np.concatenate([keep, extra])]
                else:
                    targets = out_targets[qi, :nc]
                rows_list.append(np.full(len(targets), qids[qi], dtype=np.int32))
                cols_list.append(targets.astype(np.int32))
            if not rows_list:
                continue
            pairs = np.stack([np.concatenate(rows_list), np.concatenate(cols_list)], axis=1)
        else:
            _batch_score_queries(
                flat, q_offsets, q_lengths, np.int32(k), np.int32(alpha_size),
                kmer_offsets, kmer_entries, kmer_freqs, freq_thresh,
                np.int32(dataset.num_sequences), np.int32(min_total_hits),
                np.int32(min_diag_hits), np.int32(diag_bin_width),
                np.int32(max_cands_per_query), np.int32(phase_a_topk),
                out_targets, out_counts,
            )
            total = int(out_counts.sum())
            if total == 0:
                continue
            rows = np.repeat(qids.astype(np.int32), out_counts)
            cols = np.concatenate([
                out_targets[qi, :int(nc)] for qi, nc in enumerate(out_counts) if nc > 0
            ])
            pairs = np.stack([rows, cols], axis=1)
        packed_chunks.append(_pack_upper_triangle(pairs, dataset.num_sequences))

    if not packed_chunks:
        return np.empty(0, dtype=np.int64)
    return np.concatenate(packed_chunks)


def _score_self_spaced_subset(
    dataset,
    query_ids: np.ndarray,
    red_flat: np.ndarray,
    seed_pattern: str,
    *,
    max_cands_per_query: int,
    phase_a_topk: int,
    freq_percentile: float,
    min_total_hits: int,
    min_diag_hits: int,
    diag_bin_width: int,
    chunk_size: int = 8,
    max_query_length: int = 2048,
) -> np.ndarray:
    """Score a subset of sequences against a spaced-seed self index."""
    if len(query_ids) == 0:
        return np.empty(0, dtype=np.int64)

    (sp_offsets, sp_entries, sp_freqs,
     seed_offsets, weight, span) = build_kmer_index_spaced(
        red_flat,
        dataset.offsets,
        dataset.lengths,
        seed_pattern,
        "protein",
        alpha_size=REDUCED_ALPHA_SIZE,
    )

    freq_thresh = compute_freq_threshold(
        sp_freqs, dataset.num_sequences, percentile=freq_percentile
    )
    packed_chunks = []
    for start in range(0, len(query_ids), chunk_size):
        qids = query_ids[start:start + chunk_size]
        chunk_pairs = []
        for seq_id in qids:
            q_start = int(dataset.offsets[seq_id])
            q_len = int(dataset.lengths[seq_id])
            if q_len > max_query_length:
                continue
            q_seq = red_flat[q_start:q_start + q_len]

            cand_ids, cand_scores = _score_query_two_stage_spaced(
                q_seq,
                np.int32(q_len),
                seed_offsets,
                np.int32(weight),
                np.int32(span),
                np.int32(REDUCED_ALPHA_SIZE),
                sp_offsets,
                sp_entries,
                sp_freqs,
                freq_thresh,
                np.int32(dataset.num_sequences),
                np.int32(min_total_hits),
                np.int32(min_diag_hits),
                np.int32(diag_bin_width),
                np.int32(phase_a_topk),
            )

            nc = len(cand_ids)
            if nc == 0:
                continue
            if nc > max_cands_per_query:
                order = np.argsort(-cand_scores)[:max_cands_per_query]
                cand_ids = cand_ids[order]
                nc = len(cand_ids)

            pairs = np.empty((nc, 2), dtype=np.int32)
            pairs[:, 0] = np.int32(seq_id)
            pairs[:, 1] = cand_ids[:nc]
            chunk_pairs.append(pairs)

        if chunk_pairs:
            packed = _pack_upper_triangle(
                np.concatenate(chunk_pairs, axis=0),
                dataset.num_sequences,
            )
            if len(packed) > 0:
                packed_chunks.append(packed)

    if len(packed_chunks) == 0:
        return np.empty(0, dtype=np.int64)
    return np.concatenate(packed_chunks)


def _length_compatible_short_pairs(
    lengths: np.ndarray,
    short_length: int,
    min_length_ratio: float,
) -> np.ndarray:
    """Exhaustively pair every sequence shorter than ``short_length`` with all
    sequences whose length ratio could satisfy the coverage rule.

    Returns packed upper-triangle pairs.
    """
    n = len(lengths)
    if short_length <= 0 or n < 2:
        return np.empty(0, dtype=np.int64)
    lengths = lengths.astype(np.int64)
    short_ids = np.where((lengths > 0) & (lengths < short_length))[0]
    if len(short_ids) == 0:
        return np.empty(0, dtype=np.int64)

    order = np.argsort(lengths, kind="mergesort")
    sorted_lengths = lengths[order]
    chunks = []
    for seq_id in short_ids:
        length = lengths[seq_id]
        if min_length_ratio > 0:
            lo = int(np.ceil(length * min_length_ratio))
            hi = int(np.floor(length / min_length_ratio))
            start = np.searchsorted(sorted_lengths, lo, side="left")
            stop = np.searchsorted(sorted_lengths, hi, side="right")
            partners = order[start:stop]
        else:
            partners = order[np.searchsorted(sorted_lengths, 1, side="left"):]
        partners = partners[partners != seq_id]
        if len(partners) == 0:
            continue
        pairs = np.empty((len(partners), 2), dtype=np.int64)
        pairs[:, 0] = seq_id
        pairs[:, 1] = partners
        chunks.append(_pack_upper_triangle(pairs, n))
    if not chunks:
        return np.empty(0, dtype=np.int64)
    return np.concatenate(chunks)


def kmer_index_candidates(
    dataset,
    *,
    threshold: float,
    alphabet: str | None = None,
    k: int | None = None,
    max_cands_per_query: int = 256,
    phase_a_topk: int = 4000,
    freq_percentile: float = KMER_FREQ_PERCENTILE,
    min_total_hits: int | None = None,
    min_diag_hits: int | None = None,
    diag_bin_width: int = 10,
    short_length: int | None = None,
    min_length_ratio: float = 0.0,
    clustering_mode: str = "balanced",
    extended_cands_per_query: int | None = None,
    extension_min_hits: int | None = None,
) -> np.ndarray:
    """Generate clustering candidates from a diagonal-aware k-mer index.

    Every sequence is scored against a self index built on ``alphabet`` with
    k-mer size ``k``; the ``max_cands_per_query`` targets with the most
    diagonal-consistent shared k-mers become candidates, plus any further
    targets up to ``extended_cands_per_query`` (default: the clustering
    mode's ceiling) whose score reaches ``extension_min_hits``.  Sequences shorter
    than ``short_length`` are additionally paired exhaustively with every
    length-compatible sequence because k-mer prefilters are insensitive for
    short sequences at low identity.  ``min_length_ratio`` drops pairs whose
    shorter/longer length ratio makes the coverage rule unsatisfiable.

    Returns an (M, 2) int32 array of unique pairs with i < j.
    """
    n = dataset.num_sequences
    if n < 2:
        return np.empty((0, 2), dtype=np.int32)

    profile_alphabet, profile_k, profile_total, profile_diag, profile_ext = kmer_candidate_profile(threshold)
    alphabet = alphabet or profile_alphabet
    k = k or profile_k
    min_total_hits = profile_total if min_total_hits is None else min_total_hits
    min_diag_hits = profile_diag if min_diag_hits is None else min_diag_hits
    extension_min_hits = profile_ext if extension_min_hits is None else extension_min_hits
    if short_length is None:
        short_length = short_sequence_floor(threshold, clustering_mode)
    if extended_cands_per_query is None:
        # profile says no extension (None floor) -> ceiling equals the budget
        extended_cands_per_query = (
            KMER_EXTENDED_CANDIDATES.get(clustering_mode, max_cands_per_query)
            if extension_min_hits is not None else max_cands_per_query
        )
    if extension_min_hits is None:
        extension_min_hits = KMER_EXTENSION_MIN_HITS

    logger.info(
        f"  K-mer candidates: alphabet={alphabet} k={k} "
        f"max_cands={max_cands_per_query} (extended to {extended_cands_per_query} "
        f"at >= {extension_min_hits} hits) freq_percentile={freq_percentile} "
        f"short_floor<{short_length} min_length_ratio={min_length_ratio:.2f}"
    )

    flat, alpha_size = _remap_alphabet(dataset.flat_sequences, alphabet)
    with timer("Phase 2: K-mer index candidate generation"):
        kmer_offsets, kmer_entries, kmer_freqs = build_kmer_index(
            flat, dataset.offsets, dataset.lengths, k, "protein", alpha_size=alpha_size,
        )
        packed = [
            _score_self_index_subset(
                dataset,
                np.arange(n, dtype=np.int64),
                kmer_offsets,
                kmer_entries,
                kmer_freqs,
                k=k,
                alpha_size=alpha_size,
                max_cands_per_query=max_cands_per_query,
                phase_a_topk=phase_a_topk,
                freq_percentile=freq_percentile,
                min_total_hits=min_total_hits,
                min_diag_hits=min_diag_hits,
                diag_bin_width=diag_bin_width,
                query_flat=flat,
                extended_cands_per_query=extended_cands_per_query,
                extension_min_hits=extension_min_hits,
            )
        ]
        n_index = len(packed[0])
        if short_length > 0:
            floor_pairs = np.unique(
                _length_compatible_short_pairs(dataset.lengths, short_length, min_length_ratio)
            )
            if len(floor_pairs):
                packed.append(floor_pairs)
                logger.info(
                    f"  Short-sequence floor: {len(floor_pairs)} exhaustive pairs "
                    f"for sequences < {short_length} residues"
                )

    packed = [arr for arr in packed if len(arr)]
    if not packed:
        return np.empty((0, 2), dtype=np.int32)
    union = np.unique(np.concatenate(packed))
    pairs = _unpack_upper_triangle(union, n)

    if min_length_ratio > 0 and len(pairs):
        len_a = dataset.lengths[pairs[:, 0]].astype(np.float64)
        len_b = dataset.lengths[pairs[:, 1]].astype(np.float64)
        ratio = np.minimum(len_a, len_b) / np.maximum(np.maximum(len_a, len_b), 1.0)
        keep = ratio >= min_length_ratio
        if not np.all(keep):
            logger.info(
                f"  Length-ratio prefilter (>= {min_length_ratio:.2f}): "
                f"{len(pairs)} -> {int(keep.sum())} pairs"
            )
            pairs = pairs[keep]

    logger.info(f"  K-mer index candidates: {n_index} indexed, {len(pairs)} total pairs")
    return pairs


def clustering_candidates(
    dataset,
    sketches: np.ndarray | None,
    *,
    threshold: float,
    sensitivity: str,
    mode: str,
    k_lsh: int,
    device: str = "cpu",
    strategy: str = "lsh",
    augment_min_candidates: int = 64,
    augment_max_sequences: int = 4096,
    augment_max_cands_per_query: int = 256,
    augment_phase_a_topk: int = 4000,
    augment_freq_percentile: float = 99.0,
    augment_min_total_hits: int = 2,
    augment_min_diag_hits: int = 2,
    augment_diag_bin_width: int = 10,
    reduced_k: int = 5,
    spaced_seed: str = "110011",
    spaced_max_query_length: int = 2048,
    kmer_alphabet: str | None = None,
    kmer_k: int | None = None,
    kmer_max_cands: int = 256,
    kmer_ext_cands: int | None = None,
    kmer_ext_min_hits: int | None = None,
    kmer_freq_percentile: float = KMER_FREQ_PERCENTILE,
    kmer_short_length: int | None = None,
    kmer_min_length_ratio: float = 0.0,
    clustering_mode: str = "balanced",
) -> np.ndarray:
    """Generate clustering candidates.

    ``strategy`` selects the generator:

    * ``"kmer"`` – diagonal-aware k-mer index over all sequences plus an
      exhaustive floor for short sequences (default for alignment mode).
    * ``"lsh"`` – MinHash LSH buckets only.
    * ``"hybrid"`` – LSH plus reduced-alphabet augmentation for sequences
      with few LSH candidates.
    """
    if strategy == "kmer" and mode == "protein":
        return kmer_index_candidates(
            dataset,
            threshold=threshold,
            alphabet=kmer_alphabet,
            k=kmer_k,
            max_cands_per_query=kmer_max_cands,
            extended_cands_per_query=kmer_ext_cands,
            extension_min_hits=kmer_ext_min_hits,
            phase_a_topk=augment_phase_a_topk,
            freq_percentile=kmer_freq_percentile,
            diag_bin_width=augment_diag_bin_width,
            short_length=kmer_short_length,
            min_length_ratio=kmer_min_length_ratio,
            clustering_mode=clustering_mode,
        )

    if sketches is None:
        raise ValueError("LSH candidate strategies require sketches")

    from clustkit.lsh import lsh_candidates

    lsh_params = auto_clustering_lsh_params(threshold, sensitivity, k=k_lsh)
    logger.info(
        f"  LSH params: {lsh_params['num_tables']} tables, "
        f"{lsh_params['num_bands']} bands/table"
    )

    with timer("Phase 2: LSH candidate generation"):
        base_pairs = lsh_candidates(
            sketches,
            num_tables=lsh_params["num_tables"],
            num_bands=lsh_params["num_bands"],
            device=device,
        )

    if strategy != "hybrid" or mode != "protein":
        return base_pairs

    if len(base_pairs) == 0:
        candidate_counts = np.zeros(dataset.num_sequences, dtype=np.int32)
    else:
        candidate_counts = np.bincount(
            np.concatenate([base_pairs[:, 0], base_pairs[:, 1]]),
            minlength=dataset.num_sequences,
        ).astype(np.int32)

    augment_ids = np.where(candidate_counts < augment_min_candidates)[0]
    if len(augment_ids) == 0:
        logger.info("  Hybrid candidate augmentation skipped: no low-support sequences")
        return base_pairs

    if len(augment_ids) > augment_max_sequences:
        order = np.argsort(candidate_counts[augment_ids], kind="mergesort")
        augment_ids = augment_ids[order[:augment_max_sequences]]

    logger.info(
        f"  Hybrid augmentation: {len(augment_ids)} low-support sequences "
        f"(< {augment_min_candidates} base candidates)"
    )

    packed_arrays = [_pack_upper_triangle(base_pairs, dataset.num_sequences)]
    red_flat = _remap_flat(dataset.flat_sequences, REDUCED_ALPHA, len(dataset.flat_sequences))

    with timer("Phase 2.1: Reduced-alphabet candidate augmentation"):
        red_offsets, red_entries, red_freqs = build_kmer_index(
            red_flat,
            dataset.offsets,
            dataset.lengths,
            reduced_k,
            mode,
            alpha_size=REDUCED_ALPHA_SIZE,
        )
        packed_arrays.append(
            _score_self_index_subset(
                dataset,
                augment_ids,
                red_offsets,
                red_entries,
                red_freqs,
                k=reduced_k,
                alpha_size=REDUCED_ALPHA_SIZE,
                max_cands_per_query=augment_max_cands_per_query,
                phase_a_topk=augment_phase_a_topk,
                freq_percentile=augment_freq_percentile,
                min_total_hits=augment_min_total_hits,
                min_diag_hits=augment_min_diag_hits,
                diag_bin_width=augment_diag_bin_width,
                query_flat=red_flat,
            )
        )

    if spaced_seed:
        with timer("Phase 2.2: Spaced-seed candidate augmentation"):
            packed_arrays.append(
                _score_self_spaced_subset(
                    dataset,
                    augment_ids,
                    red_flat,
                    spaced_seed,
                    max_cands_per_query=augment_max_cands_per_query,
                    phase_a_topk=augment_phase_a_topk,
                    freq_percentile=augment_freq_percentile,
                    min_total_hits=augment_min_total_hits,
                    min_diag_hits=augment_min_diag_hits,
                    diag_bin_width=augment_diag_bin_width,
                    max_query_length=spaced_max_query_length,
                )
            )

    # Always include the base array, even when no strategy found a pair.
    union_packed = np.unique(np.concatenate(packed_arrays))
    augmented_pairs = _unpack_upper_triangle(union_packed, dataset.num_sequences)
    logger.info(
        f"  Hybrid candidate union: {len(base_pairs)} -> {len(augmented_pairs)} pairs"
    )
    return augmented_pairs
