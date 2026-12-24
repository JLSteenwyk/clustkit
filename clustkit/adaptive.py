"""Sequence-only balanced clustering using indexed candidates and full alignments."""

from pathlib import Path
import time

import numpy as np

from clustkit.agreement import agreement_partition
from clustkit.cluster import cluster_sequences
from clustkit.clustering_mode import resolve_min_coverage
from clustkit.graph import build_similarity_graph
from clustkit.io import read_sequences
from clustkit.links import (
    GLOBAL_OPEN_FIVE,
    GLOBAL_OPEN_TWO,
    MAX_RESIDUES,
    MAX_SEQUENCE_LENGTH,
    ProteinLinks,
    canonical_order,
    exact_copies,
    library_path,
)
from clustkit.utils import logger


def applicable(config):
    """Respect manual search, refinement, linkage, coverage and device settings."""
    t = config["threshold"]
    if not 0.3 <= t <= 1.0 or config.get("mode") != "protein":
        return False
    defaults = dict(
        clustering_mode="balanced",
        alignment="align",
        alignment_threshold_scale=1.0,
        refine_global_margin=0.0,
        coverage_mode="both",
        identity_mode="shorter",
        sensitivity="medium",
        cluster_method="auto",
        representative="median",
        device="cpu",
        cascade="auto",
        block="auto",
        use_c_ext=True,
        short_min_bits=20.0,
        short_bits_length=60,
        refine_min_size=100,
        refine_min_cohesion=0.3,
        refine_min_gap=0.08,
        refine_peel_cohesion=0.4,
        refine_peel_size=20,
        refine_max_depth=2,
        refine_remainder_mode="leiden",
        refine_redundant_fraction=0.25,
        refine_redundant_identity=0.9,
    )
    if any(config.get(k, v) != v for k, v in defaults.items()):
        return False
    if resolve_min_coverage(t, config.get("min_coverage")) != resolve_min_coverage(t):
        return False
    overrides = (
        "candidate_strategy",
        "band_width",
        "kmer_alphabet",
        "kmer_index_k",
        "kmer_max_cands",
        "kmer_ext_cands",
        "kmer_ext_min_hits",
        "kmer_short_length",
        "kmer_freq_percentile",
        "kmer_min_length_ratio",
        "leiden_resolution",
        "block_size",
        "cascade_thresholds",
        "use_jaccard_prefilter",
    )
    return not any(
        k in overrides or k.startswith(("augment_", "candidate_", "graph_prune_")) for k in config
    )


def median_representatives(labels, lengths):
    """The upper median is always a nearest observed length, including ties."""
    order = np.lexsort((lengths, labels))
    starts = np.r_[0, np.flatnonzero(np.diff(labels[order])) + 1]
    sizes = np.diff(np.r_[starts, len(labels)])
    mid = order[starts + sizes // 2]
    out = np.full(len(mid), len(labels), np.int32)
    good = np.flatnonzero(lengths == lengths[mid][labels])
    np.minimum.at(out, labels[good], good)
    return out


def significance_cutoff(small, large):
    """Minimum local BLOSUM62 bit score for a low-identity edge."""
    return np.maximum(20, np.log2(small.astype(float) * large) + 8)


def screen(links, pairs):
    """Skip traceback only when the exact local score precludes a significant edge."""
    scores = links.local_scores(pairs)
    bits = (0.267 * scores - np.log(0.041)) / np.log(2.0)
    small, large = links.lengths[pairs].T
    return pairs[(scores >= 251) | (bits >= significance_cutoff(small, large))]


def overhang_support(raw, small, large, tail, weakest, least, information, relative):
    """Measure agreement in the amount of unaligned sequence at each end.

    A one-domain match can leave a much longer tail on one of the two
    proteins. A comparable amount missing at the same end is weaker evidence
    against a full-length match. Only an existing local identity and span
    pass can receive additional support.
    """
    difference = np.abs(raw[:, 5] - raw[:, 6]) + np.abs(raw[:, 7] - raw[:, 8])
    distance = np.maximum(difference, large - small)
    fraction = distance / small
    balanced = (
        (information >= 20) & (weakest > 0) & (least > 0.02) & (tail < 0.20) & (fraction < 0.12)
    )
    # The penalty fades when little of either terminus is missing. Use a
    # six-residue scale floor to allow for boundary shifts in short proteins.
    displacement = np.maximum(0.0, distance - 0.02 * small) / np.maximum(6.0, 0.08 * small)
    # Strong substitution support in all four terminal regions can
    # outweigh an insertion. Use a heavy-tailed penalty for displacement
    # to avoid discarding distant homologs with unusually large gaps.
    displacement *= np.clip(1.0 - relative, 0.0, 1.0)
    cost = np.log(2.0) * displacement**2 * np.minimum(tail / 0.1, 1.0)
    attenuation = 1.0 / (1.0 + cost)
    floor = 0.1 * np.exp2(-((fraction / 0.08) ** 2))
    return balanced, floor, attenuation


class PartialEvidence:
    """Compare each full-length link with strong local matches to one end.

    If A resembles B, A's full-length neighbors should usually agree about B.
    A common domain can violate this expectation in both directions. Keep
    the evidence separate from the graph so it can never create new links.
    """

    def __init__(self):
        self.partial = []
        self.exposure = []
        self.tail_factor = []

    def collect(self, pairs, raw, lengths, bits, span, passing, exposure):
        info = bits - np.log2(lengths[:, 0].astype(float) * lengths[:, 1])
        idx = np.flatnonzero(
            (~passing) & (info >= 40) & (span >= 0.20) & (raw[:, 1] >= 0.25 * raw[:, 4])
        )
        if idx.size:
            left = raw[idx, 5:7] / lengths[idx]
            right = raw[idx, 7:9] / lengths[idx]
            # Both proteins have a substantial unaligned region at the same end.
            truncated = ((left.min(axis=1) >= 0.20) & (right.max(axis=1) < 0.20)) | (
                (right.min(axis=1) >= 0.20) & (left.max(axis=1) < 0.20)
            )
            if truncated.any():
                self.partial.append(pairs[idx[truncated]])
        self.exposure.append(np.clip(exposure[passing], 0.0, 1.0))
        # A long unaligned end makes a contradictory match to one end
        # more informative. Cap the effect of small boundary shifts on
        # short sequences using a 12-residue scale. This adjustment only
        # applies to exposed links with contradictions in both directions.
        missing = np.maximum(raw[passing, 5:7], raw[passing, 7:9])
        extent = np.max(missing / lengths[passing], axis=1)
        size = np.minimum(missing.max(axis=1) / 12.0, extent / 0.08)
        self.tail_factor.append(1.0 + size**2)

    def reweight(self, graph, edges, similarities, keep):
        if not self.partial or not graph.nnz:
            return graph
        n = graph.shape[0]
        partial = np.concatenate(self.partial)
        other = build_similarity_graph(n, partial, np.ones(len(partial), np.float32))
        degree = np.diff(other.indptr)
        strength = np.concatenate(self.exposure)
        tail_factor = np.concatenate(self.tail_factor)
        # A one-sided contradiction may come from a fragment or sparse
        # sampling. Require evidence in both directions. Intersect rows in
        # bounded batches instead of multiplying the entire sparse matrices.
        rows = np.flatnonzero(
            keep & (strength > 0) & (degree[edges[:, 0]] > 0) & (degree[edges[:, 1]] > 0)
        )
        max_degree = max(degree.max(), np.diff(graph.indptr).max())
        batch = max(1, min(4096, 2000000 // max_degree))
        changed = 0
        for i in range(0, len(rows), batch):
            indices = rows[i : i + batch]
            a, b = edges[indices].T
            pa, pb = graph[a], graph[b]
            conflicts = np.minimum(
                pa.multiply(other[b]).getnnz(axis=1), pb.multiply(other[a]).getnnz(axis=1)
            )
            if not conflicts.any():
                continue
            common = pa.multiply(pb).getnnz(axis=1)
            ratio = 2.0 * conflicts / (common + 1.0)
            factor = np.power(1.0 + ratio * tail_factor[indices], -2.0 * strength[indices])
            similarities[indices] *= np.maximum(1e-6, factor)
            changed += np.count_nonzero(conflicts)
        if not changed:
            return graph
        logger.info("Reduced weights on %d links contradicted by partial matches", changed)
        return build_similarity_graph(n, edges[keep], similarities[keep])


def local_matches(raw, small, large, t):
    """Filter by the shorter protein's identity, both spans and short-sequence significance."""
    coverage = resolve_min_coverage(t)
    identity = raw[:, 1] / small
    span = np.minimum(raw[:, 2] / small, raw[:, 3] / large)
    bits = (0.267 * raw[:, 0] - np.log(0.041)) / np.log(2.0)
    good = (raw[:, 0] > 0) & ((small >= 60) | (bits >= 20))
    passing = good & (identity >= t) & (span >= coverage)
    return passing, identity, span, bits


def composition_support(background, pairs, raw, bits, search_space):
    """Challenge local evidence that could arise from shared composition alone.

    A match is more likely by chance if the same letters are common in
    both proteins. Subtract the expected log score under their independent
    residue frequencies. When this no longer clears the ordinary eight-bit
    margin, or the chance of identity is at least twice the uniform 1/20,
    require independent evidence in the observed fraction of identities.

    These are screening heuristics. Gapped alignment, residue dependence
    and estimating both compositions preclude a calibrated p-value.
    """
    frequency, expected = background
    a, b = pairs.T
    left, right = frequency[a], frequency[b]
    chance = np.einsum("ij,ij->i", left[:, :20], right[:, :20])
    factor = np.einsum("ij,ij->i", expected[a], right)
    adjusted = bits - raw[:, 4] * np.log2(factor)
    keep = (chance < 0.10) & (adjusted >= search_space + 8)
    if keep.all():
        return keep

    from scipy.special import gammaln, rel_entr

    def log_choose(n, k):
        return gammaln(n + 1) - gammaln(k + 1) - gammaln(n - k + 1)

    idx = np.flatnonzero(~keep)
    aligned = raw[idx, 4].astype(float)
    observed = raw[idx, 1] / aligned
    p = np.clip(chance[idx], 1e-15, 1.0 - 1e-15)
    # Log likelihood gain for the aligned identities over the composition
    # model. Penalize the number of ways to choose a local start, place
    # each gap run, assign its side, and distribute residues over runs.
    evidence = aligned * (rel_entr(observed, p) + rel_entr(1 - observed, 1 - p))
    runs = raw[idx, 10]
    gaps = raw[idx, 2] + raw[idx, 3] - 2 * aligned
    paths = log_choose(aligned + 1, runs) + log_choose(
        np.maximum(0, gaps - 1), np.maximum(0, runs - 1)
    )
    keep[idx] = (observed > p) & (evidence >= paths + np.log(2.0) * (runs + search_space[idx]))
    return keep


def accepted_pairs(links, pairs, t, evidence=None):
    """Return graph edges together with similarity and uncertainty estimates."""
    raw = links.align(pairs)
    small, large = links.lengths[pairs].T
    passing, identity, span, bits = local_matches(raw, small, large, t)
    weight = identity.copy()
    if t < 0.7:
        # A high local score from a single domain is insufficient evidence
        # for a full-length pair. Test both ends of each sequence separately.
        windows = ((links.lengths[pairs] + 3) // 4)[:, None, :, None]
        ends = raw[:, 12:28].reshape((-1, 2, 2, 4)) / windows
        weakest = ends[:, :, :, 0].min(axis=(1, 2))
        least = ends[:, :, :, 1].min(axis=(1, 2))
        tails = np.maximum(raw[:, 5:7], raw[:, 7:9])
        tail = (tails / links.lengths[pairs]).max(axis=1)
        significant = bits >= significance_cutoff(small, large)
        support = (tail < 0.20) & (
            (weakest > (0.45 if t < 0.5 else 0.2)) | (least > 0.3 * identity) | (tail < 0.10)
        )
        relative = (
            weakest / np.maximum(raw[:, 0] / small, 1e-6)
            if t < 0.5
            else least / np.maximum(identity, 1e-6)
        )
        weight *= np.clip(relative, 0.05 if t < 0.5 else 0.03, 1.0) ** 2
        if t < 0.5:
            information = bits - np.log2(small.astype(float) * large)
            balanced, floor, attenuation = overhang_support(
                raw, small, large, tail, weakest, least, information, relative
            )
            balanced &= passing
            weight *= np.exp2(np.clip((information - 20.0) * 0.5, -9.0, 0.0))
            weight = np.maximum(weight, np.where(balanced, identity * floor, 0.0)) * attenuation
            support |= balanced
        primary = passing & significant & support
        if t < 0.5:
            # A single short terminal window may have very few identities.
            # Offer a global check when the local match is strong enough,
            # without allowing the partial local alignment itself to pass.
            support |= (~passing) & (large <= 128) & (tail < 0.30) & (information >= 16)
        passing = primary
        # Give a second, end-to-end affine alignment to significant local
        # matches with distributed evidence. Count identities with the same
        # denominator, and also require real residue pairs over 70% of the
        # longer protein. Use the independent local identity as graph weight.
        retest = (
            (~passing)
            & significant
            & support
            & (raw[:, 0] >= 0.38 * small)
            & (span >= 0.6)
            & (identity >= t - 0.14)
        )
        # Allow less displacement between identity estimates as the number
        # of observed residues grows. The scale is a heuristic, not a p-value.
        margin = (2.5 if t < 0.5 else 4.0) * np.sqrt(t * (1 - t) / small)
        retest &= (identity >= t - margin) & (
            bits >= np.maximum(23, np.log2(small.astype(float) * large) + 11)
        )
        if t < 0.5:
            # Do not let a weak local match pass solely because a long,
            # gap-rich alignment can gather enough additional identities.
            retest &= raw[:, 0] >= 0.5 * small - 10.0
        if retest.any():
            mode = GLOBAL_OPEN_FIVE if t < 0.5 else GLOBAL_OPEN_TWO
            alt = links.align(pairs[retest], mode)
            passing[retest] = (alt[:, 1] / small[retest] >= t) & (alt[:, 4] / large[retest] >= 0.70)
        # Preserve near-identical direct matches even when their sequences
        # contain too little diversity for the composition model.
        check = np.flatnonzero(passing & (identity < 0.90))
        if check.size:
            passing[check] = composition_support(
                links.background,
                pairs[check],
                raw[check],
                bits[check],
                np.log2(small[check].astype(float) * large[check]),
            )
        if evidence is not None:
            # Protect strong primary matches at low identity and matches
            # with balanced terminal identities at intermediate cutoffs.
            exposure = (0.50 - identity) / 0.20 if t < 0.5 else 1.0 - relative
            evidence.collect(pairs, raw, links.lengths[pairs], bits, span, passing, exposure)
    uncertain = bits < np.log2(small.astype(float) * large) + 14
    if t < 0.5:
        # A long alignment rich in gaps can clear the identity cutoff
        # even with little substitution evidence per residue. Apply the
        # local score floor used for secondary alignments, but retain
        # direct links below it when a common neighbor corroborates them.
        uncertain |= raw[:, 0] < 0.38 * small
    return pairs[passing], weight[passing].astype(np.float32), uncertain[passing]


def capacity(n):
    """Bound the directed proposal table while keeping additional dense-family evidence."""
    return max(64, min(384, (1 << 21) // n))


def supplemental_queries(lengths, degree):
    """Skip a second index pass where the first search was exhaustive.

    The triplet search needs a length ratio of at least 0.70. For short
    queries the primary search already enumerates every pair in a wider
    window if that window contains at most 3072 targets. Check a conservative
    range that covers both choices of the primary ratio (0.50 or 0.55).
    """
    queries = np.flatnonzero((degree < 4) & (lengths <= 128))
    if not queries.size or (len(lengths) <= 1600 and lengths.sum() <= 48000):
        return queries[:0]
    size = lengths[queries]
    left = np.searchsorted(lengths, (size + 1) // 2)
    right = np.searchsorted(lengths, size * 2, side="right")
    needed = (size > 96) | (right - left > 3072)
    if not needed.any():
        return queries[:0]
    # The longest query sets the target index size and frequent-word
    # cutoff. Keep it even when exhaustive to preserve the other queries.
    needed[-1] = True
    return queries[needed]


def build_graph(links, threshold):
    tick = time.perf_counter()
    proposals = links.candidates(threshold, cap=capacity(links.n))
    logger.info("Indexed %d candidate pairs in %.3fs", len(proposals), time.perf_counter() - tick)
    tick = time.perf_counter()
    edges, similarities, weak = [], [], []
    evidence = PartialEvidence() if threshold < 0.7 else None
    aligned = 0
    dense = False
    for i in range(0, len(proposals), 32768):
        batch = proposals[i : i + 32768]
        original_size = len(batch)
        # A large fraction of accepted links in the preceding batch means
        # screening would repeat most of the work. Either path is exact.
        if threshold < 0.45 and not dense:
            batch = screen(links, batch)
        aligned += len(batch)
        pairs, sim, uncertain = accepted_pairs(links, batch, threshold, evidence)
        dense = len(pairs) * 4 > original_size
        edges.append(pairs)
        similarities.append(sim)
        weak.append(uncertain)
    if aligned < len(proposals):
        logger.info("Skipped traceback for %d insignificant local scores", len(proposals) - aligned)
    if threshold < 0.7 and links.n > 1:
        degree = (
            np.bincount(np.concatenate(edges).ravel(), minlength=links.n)
            if edges
            else np.zeros(links.n, dtype=np.int64)
        )
        queries = supplemental_queries(links.lengths, degree)
        if queries.size:
            extra = links.supplement(threshold, queries, cap=min(192, capacity(links.n)))

            def key(p):
                return p[:, 0].astype(np.int64) * links.n + p[:, 1]

            if len(proposals):
                keys = key(proposals)
                other = key(extra)
                pos = np.searchsorted(keys, other)
                extra = extra[keys[np.minimum(pos, len(keys) - 1)] != other]
            aligned += len(extra)
            logger.info(
                "Second search for %d short sequences, %d new candidates", len(queries), len(extra)
            )
            for i in range(0, len(extra), 32768):
                pairs, sim, uncertain = accepted_pairs(
                    links, extra[i : i + 32768], threshold, evidence
                )
                edges.append(pairs)
                similarities.append(sim)
                weak.append(uncertain)
    if not edges:
        return build_similarity_graph(links.n, np.empty((0, 2), np.int32), np.empty(0, np.float32))
    edges = np.concatenate(edges)
    similarities = np.concatenate(similarities)
    logger.info(
        "Aligned %d pairs in %.3fs, kept %d", aligned, time.perf_counter() - tick, len(edges)
    )
    graph = build_similarity_graph(links.n, edges, similarities)
    if evidence is None:
        return graph
    keep = np.ones(len(edges), bool)
    if threshold < 0.5:
        doubtful = np.flatnonzero(np.concatenate(weak))
        for i in range(0, len(doubtful), 2048):
            rows = doubtful[i : i + 2048]
            a, b = edges[rows].T
            # A weak hit is retained when another candidate connects both
            # endpoints. Never form a dense square of the adjacency matrix.
            keep[rows] = graph[a].multiply(graph[b]).getnnz(axis=1) > 0
        if not keep.all():
            logger.info("Removed %d unsupported weak links", int((~keep).sum()))
            del graph
            graph = build_similarity_graph(links.n, edges[keep], similarities[keep])
    return evidence.reweight(graph, edges, similarities, keep)


def verify_links(links, graph, t, anchors, members):
    """Look up verified edges and check missing ones in bounded alignment batches.

    Only used for high-identity decisions. Missing pairs in a large component
    may have been omitted by the seed index or the candidate budget.
    """
    known = graph[anchors][:, members].toarray() > 0
    known |= anchors[:, None] == members
    batch = max(1, 32768 // len(anchors))
    for pos in range(0, len(members), batch):
        check = known[:, pos : pos + batch]
        rows, cols = np.nonzero(~check)
        if not len(rows):
            continue
        left, right = anchors[rows], members[pos + cols]
        pairs = np.column_stack((np.minimum(left, right), np.maximum(left, right)))
        order = np.lexsort((pairs[:, 1], pairs[:, 0]))
        pairs = pairs[order]
        small, large = links.lengths[pairs].T
        check[rows[order], cols[order]] = local_matches(links.align(pairs), small, large, t)[0]
    return known


def run_balanced(config, start_time, writer):
    if not applicable(config):
        return False
    if library_path() is None:
        logger.info("Native protein index unavailable, using the standard alignment pipeline")
        return False
    dataset = read_sequences(Path(config["input"]), "protein")
    if (
        dataset.num_sequences < 2
        or dataset.lengths.min() == 0
        or dataset.max_length > MAX_SEQUENCE_LENGTH
        or len(dataset.flat_sequences) > MAX_RESIDUES
    ):
        return False
    order = canonical_order(dataset)
    unique, inverse = exact_copies(dataset, order)
    ordered = dataset.subset(unique)
    copies = np.bincount(inverse) if len(unique) < len(order) else None
    try:
        engine = ProteinLinks(ordered, config["threads"])
    except OSError as error:
        logger.warning("Cannot load protein index (%s), using the standard pipeline", error)
        return False
    t = config["threshold"]
    graph = build_graph(engine, t)
    method = "agreement" if t >= 0.7 else "leiden"
    if not graph.nnz:
        labels = np.arange(engine.n, dtype=np.int32)
        reps = labels
    elif t >= 0.7:

        def confirm(anchors, members):
            return verify_links(engine, graph, t, anchors, members)

        labels, reps = agreement_partition(
            graph, ordered.lengths, copies, confirm=confirm, budget=capacity(engine.n)
        )
    else:
        labels = cluster_sequences(graph, method=method, lengths=ordered.lengths, threshold=t)
        reps = inverse[median_representatives(labels[inverse], dataset.lengths[order])]
    original = np.empty(len(order), np.int32)
    original[order] = labels[inverse]
    output = Path(config["output"])
    output.mkdir(parents=True, exist_ok=True)
    params = dict(
        config,
        protein_engine="indexed-affine",
        partition=method,
        local_alignment="unbanded BLOSUM62, gap 11/1",
        secondary_alignment=(
            "match 5, mismatch -1, gap 5/1"
            if t < 0.5
            else "match 5, mismatch -1, gap 2/1"
            if t < 0.7
            else "off"
        ),
        search_capacity=capacity(engine.n),
        indexed_sequences=engine.n,
        effective_representative="median of covering members" if t >= 0.7 else "median",
    )
    writer(output, dataset, original, unique[reps], config["format"], params, start_time)
    logger.info(
        "Done. %d clusters from %d sequences in %.2fs",
        len(reps),
        len(order),
        time.perf_counter() - start_time,
    )
    return True
