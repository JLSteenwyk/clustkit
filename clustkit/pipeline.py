"""Pipeline orchestrator: wires all six phases together."""

import json
import os
import time
from pathlib import Path

import numpy as np

from clustkit.io import (
    read_sequences,
    write_clusters_cdhit,
    write_clusters_tsv,
    write_representatives_fasta,
)
from clustkit.graph import build_similarity_graph, prune_bridge_edges
from clustkit.cluster import cluster_sequences, resolve_cluster_method
from clustkit.clustering_mode import (
    DEFAULT_COVERAGE_MODE,
    DEFAULT_IDENTITY_MODE,
    SHORT_SEQUENCE_BITS_LENGTH,
    SHORT_SEQUENCE_MIN_BITS,
    resolve_min_coverage,
    REFINE_MIN_COHESION,
    REFINE_MIN_COMPONENT_SIZE,
    REFINE_MIN_GAP,
    REFINE_MAX_DEPTH,
    REFINE_PEEL_MIN_COHESION,
    REFINE_PEEL_MIN_SIZE,
    REFINE_REDUNDANT_FRACTION,
    REFINE_REDUNDANT_IDENTITY,
    REFINE_REMAINDER_MODE,
)
from clustkit.representatives import select_representatives
from clustkit.utils import auto_kmer_for_clustering, gpu_available, logger, timer


DEFAULT_CASCADE_THRESHOLDS = [0.9, 0.7, 0.5, 0.3]


def _compute_cascade_schedule(target_threshold, config):
    """Determine cascade threshold schedule."""
    custom = config.get("cascade_thresholds")
    if custom:
        schedule = sorted(custom, reverse=True)
        if schedule[-1] != target_threshold:
            schedule.append(target_threshold)
        return schedule

    schedule = [t for t in DEFAULT_CASCADE_THRESHOLDS if t > target_threshold]
    schedule.append(target_threshold)
    return schedule


def _should_cascade(config, threshold, n_sequences):
    """Decide whether to use cascaded clustering."""
    cascade = config.get("cascade", "auto")
    if cascade is True or cascade == "true":
        return True
    if cascade is False or cascade == "false" or cascade == "off":
        return False
    # Auto: cascade when dataset is large enough and threshold is low enough
    return threshold <= 0.5 and n_sequences >= 50000


def clustering_candidates(*args, **kwargs):
    """Keep the pipeline entry point while deferring the JIT index import."""
    from clustkit.candidates import clustering_candidates as generate

    return generate(*args, **kwargs)


def _candidate_settings(config, threshold, alignment_mode):
    """Resolve candidate-generation strategy and k-mer index parameters."""
    from clustkit.candidates import KMER_FREQ_PERCENTILE, KMER_MAX_CANDIDATES

    strategy = config.get("candidate_strategy")
    if strategy is None:
        strategy = "kmer" if alignment_mode == "align" and config.get("mode", "protein") == "protein" else "lsh"
    min_coverage = resolve_min_coverage(threshold, config.get("min_coverage"))
    coverage_mode = config.get("coverage_mode", DEFAULT_COVERAGE_MODE)
    # Bidirectional coverage makes pairs with a small length ratio
    # unsatisfiable; keep a 20% margin for gap columns.
    if coverage_mode == "both" and min_coverage > 0:
        min_length_ratio = 0.8 * min_coverage
    else:
        min_length_ratio = 0.0
    clustering_mode = str(config.get("clustering_mode", "balanced")).lower()
    return {
        "strategy": strategy,
        "kmer_alphabet": config.get("kmer_alphabet"),
        "kmer_k": config.get("kmer_index_k"),
        "kmer_max_cands": int(config.get(
            "kmer_max_cands", KMER_MAX_CANDIDATES.get(clustering_mode, 256)
        )),
        # None lets kmer_index_candidates resolve the ceiling from the threshold
        # profile (no extension below 50% identity) and the clustering mode.
        "kmer_ext_cands": config.get("kmer_ext_cands"),
        "kmer_ext_min_hits": config.get("kmer_ext_min_hits"),
        "kmer_freq_percentile": float(config.get("kmer_freq_percentile", KMER_FREQ_PERCENTILE)),
        "kmer_short_length": config.get("kmer_short_length"),
        "kmer_min_length_ratio": float(config.get("kmer_min_length_ratio", min_length_ratio)),
        "clustering_mode": clustering_mode,
    }


def _run_single_round(dataset, config, threshold, cluster_method, round_label=""):
    """Run one clustering round (phases 1-6) on a dataset.

    Returns (labels, rep_indices) where rep_indices are local to this dataset.
    """
    from clustkit.sketch import compute_sketches
    from clustkit.pairwise import compute_pairwise_alignment, compute_pairwise_jaccard

    n = dataset.num_sequences
    mode = config["mode"]
    k = config["kmer_size"]
    sketch_size = config["sketch_size"]
    sensitivity = config.get("sensitivity", "medium")
    alignment_mode = config.get("alignment", "align")
    device = config.get("device", "cpu")
    n_threads = config["threads"]

    if round_label:
        logger.info(f"  --- {round_label} ({n} sequences) ---")

    # Phase 1: Sketch (only needed for LSH candidates / k-mer Jaccard mode)
    if alignment_mode == "align":
        k_lsh = auto_kmer_for_clustering(threshold, mode, k)
    else:
        k_lsh = k

    cand = _candidate_settings(config, threshold, alignment_mode)
    sketches = None
    if alignment_mode != "align" or cand["strategy"] != "kmer":
        sketches = compute_sketches(
            dataset.encoded_sequences, dataset.lengths,
            k_lsh, sketch_size, mode, device=device,
            flat_sequences=dataset.flat_sequences, offsets=dataset.offsets,
        )

    # Phase 2: Candidates
    candidate_pairs = clustering_candidates(
        dataset,
        sketches,
        threshold=threshold,
        sensitivity=sensitivity,
        mode=mode,
        k_lsh=k_lsh,
        device=device,
        strategy=cand["strategy"] if alignment_mode == "align" else "lsh",
        kmer_alphabet=cand["kmer_alphabet"],
        kmer_k=cand["kmer_k"],
        kmer_max_cands=cand["kmer_max_cands"],
        kmer_ext_cands=cand["kmer_ext_cands"],
        kmer_ext_min_hits=cand["kmer_ext_min_hits"],
        kmer_freq_percentile=cand["kmer_freq_percentile"],
        kmer_short_length=cand["kmer_short_length"],
        kmer_min_length_ratio=cand["kmer_min_length_ratio"],
        clustering_mode=cand["clustering_mode"],
    )
    logger.info(f"    {len(candidate_pairs)} candidate pairs")

    if len(candidate_pairs) == 0:
        labels = np.arange(n, dtype=np.int32)
        reps = np.arange(n, dtype=np.int32)
        return labels, reps

    # Phase 3: Pairwise alignment
    if alignment_mode == "kmer":
        kmer_threshold = threshold ** k
        filtered_pairs, similarities = compute_pairwise_jaccard(
            candidate_pairs, sketches, kmer_threshold, device=device,
        )
    else:
        band_width = config.get("band_width", 100)
        use_c_ext = config.get("use_c_ext", True)
        filtered_pairs, similarities = compute_pairwise_alignment(
            candidate_pairs, dataset.encoded_sequences, dataset.lengths,
            threshold * config.get("alignment_threshold_scale", 1.0),
            band_width=band_width, device=device, mode=mode,
            sketches=sketches if config.get("use_jaccard_prefilter", True) else None,
            flat_sequences=dataset.flat_sequences,
            offsets=dataset.offsets, use_sw=True, use_c_sw=use_c_ext,
            n_threads=n_threads,
            refine_global_margin=config.get("refine_global_margin", 0.0),
            min_coverage=resolve_min_coverage(threshold, config.get("min_coverage")),
            coverage_mode=config.get("coverage_mode", DEFAULT_COVERAGE_MODE),
            identity_mode=config.get("identity_mode", DEFAULT_IDENTITY_MODE),
            short_min_bits=config.get("short_min_bits", SHORT_SEQUENCE_MIN_BITS),
            short_bits_length=config.get("short_bits_length", SHORT_SEQUENCE_BITS_LENGTH),
        )

    logger.info(f"    {len(filtered_pairs)} pairs above threshold {threshold}")

    # Phase 4: Graph
    graph = build_similarity_graph(n, filtered_pairs, similarities)

    # Phase 5: Cluster
    labels = cluster_sequences(
        graph,
        method=cluster_method,
        lengths=dataset.lengths,
        resolution=config.get("leiden_resolution", 1.0),
        threshold=threshold,
        refine_min_size=config.get("refine_min_size", REFINE_MIN_COMPONENT_SIZE),
        refine_min_cohesion=config.get("refine_min_cohesion", REFINE_MIN_COHESION),
        refine_min_gap=config.get("refine_min_gap", REFINE_MIN_GAP),
        refine_peel_cohesion=config.get("refine_peel_cohesion", REFINE_PEEL_MIN_COHESION),
        refine_peel_size=config.get("refine_peel_size", REFINE_PEEL_MIN_SIZE),
        refine_max_depth=config.get("refine_max_depth", REFINE_MAX_DEPTH),
        refine_remainder_mode=config.get("refine_remainder_mode", REFINE_REMAINDER_MODE),
        refine_redundant_fraction=config.get("refine_redundant_fraction", REFINE_REDUNDANT_FRACTION),
        refine_redundant_identity=config.get("refine_redundant_identity", REFINE_REDUNDANT_IDENTITY),
    )
    num_clusters = len(np.unique(labels))
    logger.info(f"    {num_clusters} clusters")

    # Phase 6: Representatives
    reps = select_representatives(labels, dataset.lengths, method="longest")

    return labels, reps


def _propagate_labels(chain, n_original):
    """Propagate cluster labels from the final round back to all original sequences.

    chain: list of (labels, reps, original_indices) tuples per round.
    """
    # Start from the final round's labels
    # Build mapping: original_index -> final_cluster_label
    label_of = np.full(n_original, -1, dtype=np.int32)

    # Final round: assign labels directly
    final_labels, final_reps, final_orig_idx = chain[-1]
    for i in range(len(final_orig_idx)):
        label_of[final_orig_idx[i]] = final_labels[i]

    # Walk backwards through earlier rounds
    for round_idx in range(len(chain) - 2, -1, -1):
        labels_r, reps_r, orig_idx_r = chain[round_idx]

        # For each cluster in this round, find its rep's final label
        unique_labels = np.unique(labels_r)
        cluster_final_label = np.full(int(unique_labels.max()) + 1, -1, dtype=np.int32)
        for cl in unique_labels:
            rep_local = reps_r[cl]
            rep_orig = orig_idx_r[rep_local]
            cluster_final_label[cl] = label_of[rep_orig]

        # Assign every sequence in this round the label of its cluster's rep
        for i in range(len(orig_idx_r)):
            label_of[orig_idx_r[i]] = cluster_final_label[labels_r[i]]

    # Relabel to contiguous 0-based
    _, label_of = np.unique(label_of, return_inverse=True)
    return label_of.astype(np.int32)


def run_cascaded_pipeline(config: dict):
    """Execute cascaded multi-round clustering pipeline.

    Clusters in multiple rounds at decreasing thresholds, reducing N
    at each step. Only the final round uses the user's chosen cluster method.
    """
    start_time = time.perf_counter()

    import numba

    n_threads = config["threads"]
    numba.set_num_threads(n_threads)
    os.environ["OMP_NUM_THREADS"] = str(n_threads)

    input_path = Path(config["input"])
    output_dir = Path(config["output"])
    output_dir.mkdir(parents=True, exist_ok=True)

    threshold = config["threshold"]
    cluster_method = resolve_cluster_method(config["cluster_method"], threshold)
    rep_method = config["representative"]
    output_format = config["format"]
    mode = config["mode"]

    # Read sequences
    with timer("Phase 0: Reading sequences"):
        dataset = read_sequences(input_path, mode)

    n = dataset.num_sequences
    logger.info(f"  Loaded {n} sequences (max length {dataset.max_length})")

    if n <= 1:
        labels = np.zeros(n, dtype=np.int32)
        reps = np.zeros(n, dtype=np.int32)
        _write_outputs(output_dir, dataset, labels, reps, output_format, config, start_time)
        return

    # Determine cascade schedule
    schedule = _compute_cascade_schedule(threshold, config)
    logger.info(f"  Cascade schedule: {schedule} ({len(schedule)} rounds)")

    # Run rounds
    chain = []  # list of (labels, reps, original_indices)
    current_dataset = dataset
    current_orig_idx = np.arange(n, dtype=np.int64)

    for round_idx, round_threshold in enumerate(schedule):
        is_final = (round_idx == len(schedule) - 1)
        method = cluster_method if is_final else "greedy"

        with timer(f"Cascade round {round_idx + 1}/{len(schedule)} (t={round_threshold})"):
            labels_r, reps_r = _run_single_round(
                current_dataset, config, round_threshold, method,
                round_label=f"Round {round_idx + 1}/{len(schedule)} t={round_threshold}",
            )

        chain.append((labels_r, reps_r, current_orig_idx.copy()))

        num_clusters = len(np.unique(labels_r))
        reduction = 1.0 - num_clusters / len(labels_r)
        logger.info(f"  Round {round_idx + 1}: {len(labels_r)} → {num_clusters} "
                     f"representatives ({reduction:.1%} reduction)")

        if not is_final:
            # Check for insufficient reduction (skip to final if <5% reduction)
            if reduction < 0.05:
                logger.info(f"  Insufficient reduction ({reduction:.1%}), "
                            f"skipping to final round at t={threshold}")
                # Run final round on current dataset
                with timer(f"Cascade final round (t={threshold})"):
                    labels_f, reps_f = _run_single_round(
                        current_dataset, config, threshold, cluster_method,
                        round_label=f"Final round t={threshold}",
                    )
                chain.append((labels_f, reps_f, current_orig_idx.copy()))
                break

            # Extract representative sequences for next round
            rep_orig_idx = current_orig_idx[reps_r]
            current_dataset = dataset.subset(rep_orig_idx)
            current_orig_idx = rep_orig_idx

            # Free memory
            del labels_r, reps_r
            import gc; gc.collect()

    # Propagate labels back to all original sequences
    with timer("Label propagation"):
        final_labels = _propagate_labels(chain, n)

    num_clusters = len(np.unique(final_labels))
    logger.info(f"  Final: {num_clusters} clusters from {n} sequences")

    # Select final representatives
    with timer("Selecting representatives"):
        final_reps = select_representatives(
            final_labels, dataset.lengths, method=rep_method,
        )

    # Write outputs
    _write_outputs(output_dir, dataset, final_labels, final_reps, output_format, config, start_time)

    total_time = time.perf_counter() - start_time
    logger.info(f"Done (cascaded). {num_clusters} clusters from {n} sequences in {total_time:.2f}s")


def _should_block(config, threshold, n_sequences):
    """Decide whether to use block-based clustering."""
    block = config.get("block", "auto")
    if block is True or block == "true":
        return True
    if block is False or block == "false" or block == "off":
        return False
    return threshold <= 0.5 and n_sequences >= 100_000


def _compute_block_size(config, threshold):
    """Determine sequences per block."""
    explicit = config.get("block_size")
    if explicit is not None:
        return int(explicit)
    if threshold <= 0.3:
        return 50_000
    elif threshold <= 0.5:
        return 100_000
    else:
        return 200_000


def _partition_into_blocks(n_sequences, block_size, seed=42):
    """Partition indices into shuffled blocks."""
    indices = np.arange(n_sequences, dtype=np.int64)
    rng = np.random.RandomState(seed)
    rng.shuffle(indices)
    blocks = []
    for start in range(0, n_sequences, block_size):
        blocks.append(indices[start:min(start + block_size, n_sequences)])
    return blocks


def _cluster_single_block(dataset, block_indices, config, threshold, block_id, num_blocks):
    """Cluster a single block, return (block_labels, rep_original_indices)."""
    import gc
    block_ds = dataset.subset(block_indices)
    n_block = len(block_indices)

    schedule = _compute_cascade_schedule(threshold, config)
    chain = []
    current_ds = block_ds
    current_orig_idx = np.arange(n_block, dtype=np.int64)

    for r_idx, r_thresh in enumerate(schedule):
        is_final = (r_idx == len(schedule) - 1)
        method = (
            resolve_cluster_method(config.get("cluster_method", "leiden"), r_thresh)
            if is_final else "greedy"
        )

        labels_r, reps_r = _run_single_round(
            current_ds, config, r_thresh, method,
            round_label=f"Block {block_id+1}/{num_blocks} R{r_idx+1} t={r_thresh}",
        )
        chain.append((labels_r, reps_r, current_orig_idx.copy()))

        num_cl = len(np.unique(labels_r))
        reduction = 1.0 - num_cl / len(labels_r)

        if not is_final:
            if reduction < 0.05:
                labels_f, reps_f = _run_single_round(
                    current_ds, config, threshold,
                    resolve_cluster_method(
                        config.get("cluster_method", "leiden"), threshold
                    ),
                    round_label=f"Block {block_id+1}/{num_blocks} final t={threshold}",
                )
                chain.append((labels_f, reps_f, current_orig_idx.copy()))
                break
            rep_local_idx = reps_r
            rep_block_idx = current_orig_idx[rep_local_idx]
            current_ds = block_ds.subset(rep_block_idx)
            current_orig_idx = rep_block_idx

    # Propagate labels within block
    block_labels = _propagate_labels(chain, n_block)

    # Select block representatives (local to block)
    block_reps_local = select_representatives(block_labels, block_ds.lengths, method="longest")

    # Map back to original dataset indices
    block_rep_orig = block_indices[block_reps_local]

    del block_ds, current_ds
    gc.collect()

    return block_labels, block_rep_orig


def _propagate_block_labels(n_original, block_results, all_rep_orig, merge_labels):
    """Map every original sequence to its final cluster label.

    block_results: list of (block_indices, block_labels, block_rep_orig)
    all_rep_orig: combined representative original indices (same order as merge_labels)
    merge_labels: cluster labels from the merge step
    """
    # Build rep_orig -> merge_label lookup
    rep_to_merge = {}
    for i, orig_idx in enumerate(all_rep_orig):
        rep_to_merge[int(orig_idx)] = int(merge_labels[i])

    final_labels = np.full(n_original, -1, dtype=np.int32)

    for block_indices, block_labels, block_rep_orig in block_results:
        # block_rep_orig[cluster_id] = original index of that cluster's representative
        for j, orig_idx in enumerate(block_indices):
            cluster_id = block_labels[j]
            rep_orig = int(block_rep_orig[cluster_id])
            final_labels[orig_idx] = rep_to_merge[rep_orig]

    # Relabel to contiguous 0-based
    _, final_labels = np.unique(final_labels, return_inverse=True)
    return final_labels.astype(np.int32)


def run_block_cascaded_pipeline(config: dict):
    """Execute block-based cascaded clustering for very large datasets.

    Splits dataset into blocks, clusters each independently, then merges
    block representatives in a final clustering pass.
    """
    import gc
    start_time = time.perf_counter()

    import numba

    n_threads = config["threads"]
    numba.set_num_threads(n_threads)
    os.environ["OMP_NUM_THREADS"] = str(n_threads)

    input_path = Path(config["input"])
    output_dir = Path(config["output"])
    output_dir.mkdir(parents=True, exist_ok=True)

    threshold = config["threshold"]
    cluster_method = resolve_cluster_method(config["cluster_method"], threshold)
    rep_method = config["representative"]
    output_format = config["format"]
    mode = config["mode"]

    with timer("Phase 0: Reading sequences"):
        dataset = read_sequences(input_path, mode)

    n = dataset.num_sequences
    logger.info(f"  Loaded {n} sequences (max length {dataset.max_length})")

    block_size = _compute_block_size(config, threshold)
    blocks = _partition_into_blocks(n, block_size)
    num_blocks = len(blocks)
    logger.info(f"  Block-based clustering: {num_blocks} blocks of ~{block_size}")

    # Process blocks sequentially
    block_results = []
    total_reps = 0
    for block_id, block_indices in enumerate(blocks):
        with timer(f"Block {block_id + 1}/{num_blocks} ({len(block_indices)} seqs)"):
            block_labels, block_rep_orig = _cluster_single_block(
                dataset, block_indices, config, threshold, block_id, num_blocks,
            )
        n_reps = len(block_rep_orig)
        total_reps += n_reps
        logger.info(f"  Block {block_id + 1}: {len(block_indices)} → {n_reps} reps")
        block_results.append((block_indices, block_labels, block_rep_orig))
        gc.collect()

    # Collect all block representatives
    all_rep_orig = np.concatenate([r[2] for r in block_results])
    all_rep_orig = np.unique(all_rep_orig)
    logger.info(f"  Total representatives: {len(all_rep_orig)} from {n} sequences")

    # Merge step: cluster combined representatives
    with timer("Merge clustering"):
        merge_ds = dataset.subset(all_rep_orig)
        n_merge = len(all_rep_orig)
        logger.info(f"  Merge dataset: {n_merge} representatives")

        if n_merge > 200_000:
            # Recursive: block the merge set too
            logger.info(f"  Merge set too large ({n_merge}), applying block-based merge")
            merge_config = {**config, "input": "__internal__", "output": str(output_dir / "merge_tmp")}
            # For now, just run cascaded on the merge set
            schedule = _compute_cascade_schedule(threshold, merge_config)
        else:
            schedule = _compute_cascade_schedule(threshold, config)

        # Run cascaded clustering on merge set
        chain = []
        current_ds = merge_ds
        current_orig_idx = np.arange(n_merge, dtype=np.int64)

        for r_idx, r_thresh in enumerate(schedule):
            is_final = (r_idx == len(schedule) - 1)
            method = cluster_method if is_final else "greedy"

            labels_r, reps_r = _run_single_round(
                current_ds, config, r_thresh, method,
                round_label=f"Merge R{r_idx+1}/{len(schedule)} t={r_thresh}",
            )
            chain.append((labels_r, reps_r, current_orig_idx.copy()))
            num_cl = len(np.unique(labels_r))
            reduction = 1.0 - num_cl / len(labels_r) if len(labels_r) > 0 else 0

            if not is_final:
                if reduction < 0.05:
                    labels_f, reps_f = _run_single_round(
                        current_ds, config, threshold, cluster_method,
                        round_label=f"Merge final t={threshold}",
                    )
                    chain.append((labels_f, reps_f, current_orig_idx.copy()))
                    break
                rep_idx = current_orig_idx[reps_r]
                current_ds = merge_ds.subset(rep_idx)
                current_orig_idx = rep_idx

        merge_labels = _propagate_labels(chain, n_merge)

    # Propagate labels to all original sequences
    with timer("Block label propagation"):
        final_labels = _propagate_block_labels(n, block_results, all_rep_orig, merge_labels)

    num_clusters = len(np.unique(final_labels))
    logger.info(f"  Final: {num_clusters} clusters from {n} sequences")

    with timer("Selecting representatives"):
        final_reps = select_representatives(
            final_labels, dataset.lengths, method=rep_method,
        )

    _write_outputs(output_dir, dataset, final_labels, final_reps, output_format, config, start_time)

    total_time = time.perf_counter() - start_time
    logger.info(f"Done (block-cascaded). {num_clusters} clusters from {n} sequences in {total_time:.2f}s")


def run_pipeline(config: dict):
    """Execute the full ClustKIT clustering pipeline.

    Use the native index for supported CPU defaults. The standard search
    can switch to cascades or blocks for large inputs.

    Args:
        config: Dictionary of configuration parameters from the CLI.
    """
    start_time = time.perf_counter()

    n_threads = config["threads"]
    os.environ["OMP_NUM_THREADS"] = str(n_threads)
    from clustkit.adaptive import run_balanced

    if run_balanced(config, start_time, _write_outputs):
        return

    import numba
    from clustkit.sketch import compute_sketches
    from clustkit.pairwise import compute_pairwise_alignment, compute_pairwise_jaccard

    numba.set_num_threads(n_threads)
    logger.info(f"Numba threads: {numba.get_num_threads()}")

    # Quick count sequences to decide on strategy
    input_path = Path(config["input"])
    n_seqs = sum(1 for line in open(input_path) if line.startswith(">"))

    # Block-based for very large datasets
    if _should_block(config, config["threshold"], n_seqs):
        logger.info(f"  Using block-based cascaded clustering ({n_seqs} seqs, t={config['threshold']})")
        return run_block_cascaded_pipeline(config)

    # Cascaded for medium datasets at low thresholds
    if _should_cascade(config, config["threshold"], n_seqs):
        logger.info(f"  Using cascaded clustering ({n_seqs} seqs, t={config['threshold']})")
        return run_cascaded_pipeline(config)

    input_path = Path(config["input"])
    output_dir = Path(config["output"])
    output_dir.mkdir(parents=True, exist_ok=True)

    threshold = config["threshold"]
    mode = config["mode"]
    k = config["kmer_size"]
    sketch_size = config["sketch_size"]
    sensitivity = config["sensitivity"]
    cluster_method = resolve_cluster_method(config["cluster_method"], threshold)
    rep_method = config["representative"]
    output_format = config["format"]
    alignment_mode = config.get("alignment", "align")
    device = config.get("device", "cpu")
    cand = _candidate_settings(config, threshold, alignment_mode)
    candidate_strategy = cand["strategy"] if alignment_mode == "align" else "lsh"
    augment_min_candidates = config.get("augment_min_candidates", 64)
    augment_max_sequences = config.get("augment_max_sequences", 4096)
    augment_max_cands_per_query = config.get("augment_max_cands_per_query", 256)
    augment_phase_a_topk = config.get("augment_phase_a_topk", 4000)
    augment_freq_percentile = config.get("augment_freq_percentile", 99.0)
    augment_min_total_hits = config.get("augment_min_total_hits", 2)
    augment_min_diag_hits = config.get("augment_min_diag_hits", 2)
    augment_diag_bin_width = config.get("augment_diag_bin_width", 10)
    candidate_reduced_k = config.get("candidate_reduced_k", 5)
    candidate_spaced_seed = config.get("candidate_spaced_seed", "110011")
    candidate_spaced_max_query_length = config.get("candidate_spaced_max_query_length", 2048)
    graph_prune_similarity = config.get("graph_prune_similarity", 0.0)
    graph_prune_shared_neighbors = config.get("graph_prune_shared_neighbors", 0)
    graph_prune_min_degree = config.get("graph_prune_min_degree", 0)
    refine_global_margin = config.get("refine_global_margin", 0.0)
    min_coverage = resolve_min_coverage(threshold, config.get("min_coverage"))
    coverage_mode = config.get("coverage_mode", DEFAULT_COVERAGE_MODE)
    identity_mode = config.get("identity_mode", DEFAULT_IDENTITY_MODE)
    short_min_bits = config.get("short_min_bits", SHORT_SEQUENCE_MIN_BITS)
    short_bits_length = config.get("short_bits_length", SHORT_SEQUENCE_BITS_LENGTH)

    # --- Device selection ---
    if device not in ("cpu", "auto"):
        if gpu_available():
            logger.info(f"GPU mode enabled (device {device})")
        else:
            logger.warning(
                f"GPU device '{device}' requested but CuPy/CUDA not available. "
                "Falling back to CPU."
            )
            device = "cpu"
    elif device == "auto":
        if gpu_available():
            logger.info("Auto device selection enabled (will calibrate at alignment phase)")
        else:
            device = "cpu"

    # --- Phase 0: Read sequences ---
    with timer("Phase 0: Reading sequences"):
        dataset = read_sequences(input_path, mode)

    n = dataset.num_sequences
    logger.info(f"  Loaded {n} sequences (max length {dataset.max_length})")

    if n == 0:
        logger.warning("No sequences found. Nothing to cluster.")
        return

    # Handle trivial case: 1 sequence
    if n == 1:
        labels = np.array([0], dtype=np.int32)
        reps = np.array([0], dtype=np.int32)
        _write_outputs(output_dir, dataset, labels, reps, output_format, config, start_time)
        return

    # --- Phase 1: Sketch ---
    # In alignment mode, use adaptive k for better LSH recall at low identity.
    # Smaller k gives higher k-mer Jaccard, making LSH more sensitive.
    # In kmer mode, k must match between sketch and pairwise stages.
    if alignment_mode == "align":
        k_lsh = auto_kmer_for_clustering(threshold, mode, k)
    else:
        k_lsh = k

    if k_lsh != k:
        logger.info(f"  Adaptive k: using k={k_lsh} for LSH (threshold={threshold})")

    sketches = None
    if candidate_strategy != "kmer" or alignment_mode != "align":
        with timer("Phase 1: Computing sketches"):
            sketches = compute_sketches(
                dataset.encoded_sequences,
                dataset.lengths,
                k_lsh,
                sketch_size,
                mode,
                device=device,
                flat_sequences=dataset.flat_sequences,
                offsets=dataset.offsets,
            )
    else:
        logger.info("  Phase 1: Sketching skipped (k-mer index candidates)")

    # --- Phase 2: Candidate generation ---
    candidate_pairs = clustering_candidates(
        dataset,
        sketches,
        threshold=threshold,
        sensitivity=sensitivity,
        mode=mode,
        k_lsh=k_lsh,
        device=device,
        strategy=candidate_strategy,
        augment_min_candidates=augment_min_candidates,
        augment_max_sequences=augment_max_sequences,
        augment_max_cands_per_query=augment_max_cands_per_query,
        augment_phase_a_topk=augment_phase_a_topk,
        augment_freq_percentile=augment_freq_percentile,
        augment_min_total_hits=augment_min_total_hits,
        augment_min_diag_hits=augment_min_diag_hits,
        augment_diag_bin_width=augment_diag_bin_width,
        reduced_k=candidate_reduced_k,
        spaced_seed=candidate_spaced_seed,
        spaced_max_query_length=candidate_spaced_max_query_length,
        kmer_alphabet=cand["kmer_alphabet"],
        kmer_k=cand["kmer_k"],
        kmer_max_cands=cand["kmer_max_cands"],
        kmer_ext_cands=cand["kmer_ext_cands"],
        kmer_ext_min_hits=cand["kmer_ext_min_hits"],
        kmer_freq_percentile=cand["kmer_freq_percentile"],
        kmer_short_length=cand["kmer_short_length"],
        kmer_min_length_ratio=cand["kmer_min_length_ratio"],
        clustering_mode=cand["clustering_mode"],
    )

    logger.info(f"  Found {len(candidate_pairs)} candidate pairs")

    # --- Phase 3: Pairwise similarity ---
    if alignment_mode == "kmer":
        # K-mer Jaccard mode: convert identity threshold to k-mer space
        kmer_threshold = threshold ** k
        logger.info(
            f"  Mode: k-mer Jaccard | identity {threshold} → "
            f"k-mer threshold {kmer_threshold:.4f} (k={k})"
        )
        with timer("Phase 3: Pairwise similarity (k-mer Jaccard)"):
            filtered_pairs, similarities = compute_pairwise_jaccard(
                candidate_pairs, sketches, kmer_threshold,
                device=device,
            )
    else:
        # Alignment mode (default): SW local alignment with C extension
        # SW local alignment only needs to cover the local alignment region,
        # not the full sequence length difference. bw=100 is the sweet spot:
        # ARI=0.487 (1.8x MMseqs2) at 2.9x speedup vs bw=458.
        band_width = config.get("band_width", 100)

        # Auto-detect C SW extension
        use_c_ext = config.get("use_c_ext", True)
        aln_label = "SW local alignment"
        if use_c_ext:
            aln_label += " (C/OpenMP)"
        logger.info(
            f"  Mode: {aln_label} | threshold {threshold} | "
            f"band_width {band_width} | identity {identity_mode} | "
            f"min_coverage {min_coverage} ({coverage_mode})"
        )

        with timer(f"Phase 3: Pairwise similarity ({aln_label})"):
            filtered_pairs, similarities = compute_pairwise_alignment(
                candidate_pairs,
                dataset.encoded_sequences,
                dataset.lengths,
                threshold * config.get("alignment_threshold_scale", 1.0),
                band_width=band_width,
                device=device,
                mode=mode,
                sketches=sketches if config.get("use_jaccard_prefilter", True) else None,
                flat_sequences=dataset.flat_sequences,
                offsets=dataset.offsets,
                use_sw=True,
                use_c_sw=use_c_ext,
                n_threads=n_threads,
                refine_global_margin=refine_global_margin,
                min_coverage=min_coverage,
                coverage_mode=coverage_mode,
                identity_mode=identity_mode,
                short_min_bits=short_min_bits,
                short_bits_length=short_bits_length,
            )

    logger.info(f"  {len(filtered_pairs)} pairs above threshold {threshold}")

    # --- Phase 4: Graph construction ---
    with timer("Phase 4: Building similarity graph"):
        graph = build_similarity_graph(n, filtered_pairs, similarities)
        if graph_prune_shared_neighbors > 0 and graph_prune_similarity > 0:
            graph = prune_bridge_edges(
                graph,
                weak_similarity_threshold=graph_prune_similarity,
                min_shared_neighbors=graph_prune_shared_neighbors,
                min_endpoint_degree=graph_prune_min_degree,
            )

    logger.info(f"  Graph: {n} nodes, {graph.nnz // 2} edges")

    # --- Phase 5: Clustering ---
    with timer("Phase 5: Clustering"):
        labels = cluster_sequences(
            graph,
            method=cluster_method,
            lengths=dataset.lengths,
            resolution=config.get("leiden_resolution", 1.0),
            threshold=threshold,
            refine_min_size=config.get("refine_min_size", REFINE_MIN_COMPONENT_SIZE),
            refine_min_cohesion=config.get("refine_min_cohesion", REFINE_MIN_COHESION),
            refine_min_gap=config.get("refine_min_gap", REFINE_MIN_GAP),
            refine_peel_cohesion=config.get("refine_peel_cohesion", REFINE_PEEL_MIN_COHESION),
            refine_peel_size=config.get("refine_peel_size", REFINE_PEEL_MIN_SIZE),
            refine_max_depth=config.get("refine_max_depth", REFINE_MAX_DEPTH),
            refine_remainder_mode=config.get("refine_remainder_mode", REFINE_REMAINDER_MODE),
            refine_redundant_fraction=config.get("refine_redundant_fraction", REFINE_REDUNDANT_FRACTION),
            refine_redundant_identity=config.get("refine_redundant_identity", REFINE_REDUNDANT_IDENTITY),
        )

    num_clusters = len(np.unique(labels))
    logger.info(f"  {num_clusters} clusters")

    # --- Phase 6: Representative selection ---
    with timer("Phase 6: Selecting representatives"):
        reps = select_representatives(
            labels,
            dataset.lengths,
            method=rep_method,
            graph=graph if rep_method in ("centroid", "most_connected") else None,
        )

    # --- Write outputs ---
    _write_outputs(output_dir, dataset, labels, reps, output_format, config, start_time)

    total_time = time.perf_counter() - start_time
    logger.info(f"Done. {num_clusters} clusters from {n} sequences in {total_time:.2f}s")


def _write_outputs(
    output_dir: Path,
    dataset,
    labels: np.ndarray,
    reps: np.ndarray,
    output_format: str,
    config: dict,
    start_time: float,
):
    """Write all output files."""
    with timer("Writing output files"):
        write_representatives_fasta(
            output_dir / "representatives.fasta", dataset, reps
        )

        if output_format == "cdhit":
            write_clusters_cdhit(
                output_dir / "clusters.clstr", dataset, labels, reps
            )
        else:
            write_clusters_tsv(
                output_dir / "clusters.tsv", dataset, labels, reps
            )

        # Write run info
        from clustkit import __version__

        parameters = {k: str(v) for k, v in config.items()}
        if config.get("alignment", "align") == "align":
            parameters["min_coverage"] = str(
                resolve_min_coverage(config["threshold"], config.get("min_coverage"))
            )
            parameters.setdefault("identity_mode", DEFAULT_IDENTITY_MODE)
            parameters.setdefault("short_min_bits", str(SHORT_SEQUENCE_MIN_BITS))
            parameters.setdefault("short_bits_length", str(SHORT_SEQUENCE_BITS_LENGTH))
        resolved_method = resolve_cluster_method(config["cluster_method"], config["threshold"])
        if (
            "protein_engine" not in config
            and config.get("alignment", "align") == "align"
            and config.get("mode", "protein") == "protein"
        ):
            from clustkit.candidates import (
                KMER_EXTENDED_CANDIDATES,
                KMER_EXTENSION_MIN_HITS,
                KMER_FREQ_PERCENTILE,
                KMER_MAX_CANDIDATES,
                kmer_candidate_profile,
            )

            cm = config.get("clustering_mode", "balanced")
            parameters.setdefault("kmer_max_cands", str(KMER_MAX_CANDIDATES.get(cm, 256)))
            profile_ext = kmer_candidate_profile(config["threshold"])[4]
            effective_hits = config.get("kmer_ext_min_hits")
            if effective_hits is None:
                effective_hits = profile_ext if profile_ext is not None else KMER_EXTENSION_MIN_HITS
            parameters["kmer_ext_min_hits"] = str(effective_hits)
            if "kmer_ext_cands" not in config:
                parameters["kmer_ext_cands"] = (
                    parameters["kmer_max_cands"] if profile_ext is None
                    else str(KMER_EXTENDED_CANDIDATES.get(cm, 256))
                )
            parameters.setdefault("kmer_freq_percentile", str(KMER_FREQ_PERCENTILE))
        if "protein_engine" in config:
            # The agreement partition refines threshold-connected components.
            # Preserve the broad method name and expose the algorithm separately.
            resolved_method = "refined" if config["partition"] == "agreement" else "leiden"
        parameters["cluster_method_resolved"] = resolved_method
        if resolved_method == "refined":
            parameters.setdefault("refine_min_size", str(REFINE_MIN_COMPONENT_SIZE))
            parameters.setdefault("refine_min_cohesion", str(REFINE_MIN_COHESION))
            parameters.setdefault("refine_min_gap", str(REFINE_MIN_GAP))
            parameters.setdefault("refine_peel_cohesion", str(REFINE_PEEL_MIN_COHESION))
            parameters.setdefault("refine_peel_size", str(REFINE_PEEL_MIN_SIZE))
            parameters.setdefault("refine_max_depth", str(REFINE_MAX_DEPTH))
            parameters.setdefault("refine_remainder_mode", REFINE_REMAINDER_MODE)
            parameters.setdefault("refine_redundant_fraction", str(REFINE_REDUNDANT_FRACTION))
            parameters.setdefault("refine_redundant_identity", str(REFINE_REDUNDANT_IDENTITY))
        run_info = {
            "version": __version__,
            "parameters": parameters,
            "num_sequences": dataset.num_sequences,
            "num_clusters": int(len(np.unique(labels))),
            "runtime_seconds": round(time.perf_counter() - start_time, 2),
        }
        with open(output_dir / "run_info.json", "w") as f:
            json.dump(run_info, f, indent=2)
