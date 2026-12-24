"""Partition threshold graphs by pair agreement subject to a valid representative.

A supported pair contributes +11 and an unsupported pair costs 9. This is
equivalent to maximizing 2*TP - .9*(TP+FP) up to a positive constant.
A merge of two sets is useful only if >45% of their cross pairs are edges.
Every returned part has a vertex adjacent to every other member.
"""

from functools import lru_cache

import numpy as np
from scipy.sparse.csgraph import connected_components


def _bits(mask):
    while mask:
        bit = mask & -mask
        yield bit.bit_length() - 1
        mask ^= bit


def _population(copies):
    """Count original members represented by a mask of distinct proteins.

    A bit plane selects every protein whose multiplicity has that bit set.
    Intersect each plane once per query, even if a group has many copies.
    """
    if copies is None:
        return int.bit_count
    planes = [
        sum(1 << i for i, size in enumerate(copies) if (size >> bit) & 1)
        for bit in range(max(copies).bit_length())
    ]

    def count(mask):
        return sum((mask & plane).bit_count() << k for k, plane in enumerate(planes))

    return count


def _part_value(group, neighbors, copies, count):
    """Score all cross-protein pairs. Within-protein pairs contribute a constant."""
    size = count(group)
    if copies is None:
        hits = sum((neighbors[i] & group).bit_count() for i in _bits(group)) // 2
        return 20 * hits - 9 * size * (size - 1) // 2
    return (
        sum(
            copies[i] * (20 * count(neighbors[i] & group) - 9 * (size - copies[i]))
            for i in _bits(group)
        )
        // 2
    )


def _small_parts(neighbors, copies=None):
    """Exact set partition for small components using a fixed pivot per state."""
    full = (1 << len(neighbors)) - 1
    count = _population(copies)

    @lru_cache(None)
    def value(group):
        if not any(group & ~(neighbors[i] | (1 << i)) == 0 for i in _bits(group)):
            return -1
        return _part_value(group, neighbors, copies, count)

    @lru_cache(None)
    def solve(mask):
        if not mask:
            return 0, ()
        anchor = mask & -mask
        rest = mask ^ anchor
        best = -1
        subset = rest
        while True:
            group = subset | anchor
            gain = value(group)
            if gain >= 0:
                other, parts = solve(rest ^ subset)
                if other + gain > best:
                    best = other + gain
                    answer = (group,) + parts
            if not subset:
                return best, answer
            subset = (subset - 1) & rest

    parts = solve(full)[1]
    value.cache_clear()
    solve.cache_clear()
    return [list(_bits(p)) for p in parts]


def _merge_parts(neighbors, compare_profiles=False, copies=None):
    """Merge by positive agreement gain, then improve by moving members.

    Gains add when two parts merge. Intersecting their closed neighborhoods
    gives all vertices that cover the merged part, including vertices which
    could become its representative after a later merge.
    """
    import heapq

    n = len(neighbors)
    groups = {i: 1 << i for i in range(n)}
    cover = [neighbors[i] | groups[i] for i in range(n)]
    count = _population(copies)
    gains = (
        [[-9] * n for _ in range(n)]
        if copies is None
        else [[-9 * x * y for y in copies] for x in copies]
    )
    queue = []
    for i, adjacent in enumerate(neighbors):
        for j in _bits(adjacent >> (i + 1)):
            j += i + 1
            gain = 11 if copies is None else 11 * copies[i] * copies[j]
            gains[i][j] = gains[j][i] = gain
            # Among tied pairs, prefer members whose sets of neighbors
            # disagree least. An alternate start uses the canonical order.
            cost = count(cover[i] ^ cover[j]) if compare_profiles else 0
            queue.append((-gain, cost, i, j, groups[i], groups[j]))
    heapq.heapify(queue)
    while queue:
        _, _, a, b, x, y = heapq.heappop(queue)
        if groups.get(a) != x or groups.get(b) != y:
            continue
        merged = x | y
        groups[a] = merged
        del groups[b]
        cover[a] &= cover[b]
        for c, z in groups.items():
            if c == a:
                continue
            delta = gains[a][c] + gains[b][c]
            gains[a][c] = gains[c][a] = delta
            if delta <= 0 or not (cover[a] & cover[c] & (merged | z)):
                continue
            if a < c:
                heapq.heappush(queue, (-delta, 0, a, c, merged, z))
            else:
                heapq.heappush(queue, (-delta, 0, c, a, z, merged))

    return _move_members(groups, neighbors, count)


def _move_members(groups, neighbors, count):
    """Move individual proteins only when both groups keep a covering center.

    The score increase must be strictly positive. The destination must
    contain at least one neighbor, even if the moving protein will become
    the new center. Four passes bound work on slowly changing chains.
    """

    def center(group):
        return any((group & ~(neighbors[i] | (1 << i))) == 0 for i in _bits(group))

    for _ in range(4):
        changed = False
        for a, before in list(groups.items()):
            for i in _bits(before):
                bit = 1 << i
                if a not in groups or not (bit & groups[a]):
                    continue
                rest = groups[a] ^ bit
                if rest and not center(rest):
                    continue
                # The multiplicity of the moved protein is the same for
                # every destination, so compare gains per copy.
                best = 20 * count(neighbors[i] & rest) - 9 * count(rest)
                target = a
                for b, other in groups.items():
                    if b == a or not neighbors[i] & other:
                        continue
                    delta = 20 * count(neighbors[i] & other) - 9 * count(other)
                    if delta > best and center(other | bit):
                        best, target = delta, b
                if target != a:
                    groups[target] |= bit
                    if rest:
                        groups[a] = rest
                    else:
                        del groups[a]
                    changed = True
        if not changed:
            break
    return [list(_bits(p)) for p in groups.values()]


def _objective(groups, neighbors, copies=None):
    result = 0
    count = _population(copies)
    for part in groups:
        mask = sum(1 << i for i in part)
        result += _part_value(mask, neighbors, copies, count)
    return result


def _multi_start(neighbors, copies=None):
    """Try deterministic orders based on hubs, neighbors and sequence content."""
    best = _merge_parts(neighbors, copies=copies)
    score = _objective(best, neighbors, copies)
    count = _population(copies)
    ids = list(range(len(neighbors)))
    for order in (ids, ids[::-1]):
        # Sorting is stable. Reverse order supplies a different tiebreak.
        order = sorted(order, key=lambda i: -count(neighbors[i]))
        if order == ids:
            continue
        inverse = {i: k for k, i in enumerate(order)}
        permuted = [sum(1 << inverse[j] for j in _bits(neighbors[i])) for i in order]
        sizes = None if copies is None else [copies[i] for i in order]
        groups = _merge_parts(permuted, copies=sizes)
        value = _objective(groups, permuted, sizes)
        if value > score:
            score = value
            best = [sorted(order[k] for k in group) for group in groups]
    comparison = _merge_parts(neighbors, compare_profiles=True, copies=copies)
    value = _objective(comparison, neighbors, copies)
    if value > score:
        score, best = value, comparison
    if copies is not None:
        # The unweighted solution is a useful independent starting point
        # when one protein occurs far more often than the others.
        previous = _multi_start(neighbors)
        if _objective(previous, neighbors, copies) > score:
            return previous
    return best


def _large_parts(graph, members, degrees):
    """Grow stars around high-degree vertices with a majority agreement check."""
    unseen = set(map(int, members))
    for center in sorted(unseen, key=lambda i: (-degrees[i], i)):
        if center not in unseen:
            continue
        unseen.remove(center)
        part = {center}
        js = graph.indices[graph.indptr[center] : graph.indptr[center + 1]]
        for i in sorted(unseen.intersection(js), key=lambda j: (-degrees[j], j)):
            adj = graph.indices[graph.indptr[i] : graph.indptr[i + 1]]
            if 20 * len(part.intersection(adj)) > 9 * len(part):
                part.add(i)
                unseen.remove(i)
        # The star hub always covers the part. Other vertices may be
        # equally well connected and closer to the desired median length.
        candidates = []
        for i in sorted(part):
            if degrees[i] + 1 < len(part):
                continue
            js = graph.indices[graph.indptr[i] : graph.indptr[i + 1]]
            if i == center or len(part.intersection(js)) == len(part) - 1:
                candidates.append(i)
        yield sorted(part), candidates


def _verified_parts(graph, nodes, degree, confirm, budget):
    """Check dense stars that exceed the per-protein search budget.

    In a large near-duplicate family, the search can omit most of a member's
    true neighbors. Verify every center-to-member pair, then sample the
    center's close neighbors to check the internal agreement. Limit attempts
    per component so additional alignments are linear in its size.
    """
    for _ in range(8):
        if len(nodes) <= budget or degree[nodes].max() < budget:
            break
        center = nodes[np.argmax(degree[nodes])]
        connected = confirm(np.array([center]), nodes)[0]
        star = nodes[connected]
        if len(star) < budget // 2:
            break
        neighbors = star[star != center]
        observed = graph[center, neighbors].toarray().ravel()
        # Keep ties reproducible. Spread checks across the stronger half.
        close = neighbors[np.argsort(-observed, kind="stable")[: len(neighbors) // 2]]
        anchors = close[np.linspace(0, len(close) - 1, min(16, len(close)), dtype=int)]
        hits = confirm(anchors, star)
        take = 4 * hits.sum(axis=0) >= 3 * len(anchors)
        if take.sum() < budget // 2:
            break
        members = star[take]
        # Center and all additional candidates here have verified coverage
        # of the whole returned part, including pairs absent from the index.
        others = anchors[hits[:, take].all(axis=1) & np.isin(anchors, members)]
        yield members, [center, *others]
        nodes = np.setdiff1d(nodes, members, assume_unique=True)
    yield from _large_parts(graph, nodes, degree)


def agreement_partition(graph, lengths, copies=None, *, confirm=None, budget=None):
    """Return compact labels and the most central valid median-length representatives."""
    n = graph.shape[0]
    count, comp = connected_components(graph, directed=False)
    degree = np.diff(graph.indptr)
    order = np.argsort(comp, kind="stable")
    sizes = np.bincount(comp, minlength=count)
    limits = np.r_[0, np.cumsum(sizes)]
    labels = np.empty(n, dtype=np.int32)
    reps = []

    def record(nodes, centers):
        labels[nodes] = len(reps)
        if len(centers) == 1:
            reps.append(centers[0])
        else:
            sizes = lengths[nodes]
            if copies is not None:
                sizes = np.repeat(sizes, copies[nodes])
            med = np.median(sizes)
            reps.append(min(centers, key=lambda j: (abs(lengths[j] - med), -int(lengths[j]), j)))

    for a, b in zip(limits, limits[1:]):
        nodes = order[a:b]
        size = len(nodes)
        if size <= 2:
            labels[nodes] = len(reps)
            if size == 2 and copies is not None and copies[nodes[0]] > copies[nodes[1]]:
                reps.append(nodes[0])
            else:
                reps.append(
                    nodes[0] if size == 1 or lengths[nodes[0]] >= lengths[nodes[-1]] else nodes[-1]
                )
            continue
        if degree[nodes].min() == size - 1:
            record(nodes, nodes)
            continue
        # Bound the quadratic gain table and heap. Retain the direct
        # alignment checks if a large component can saturate the index.
        saturated = (
            size > 96
            and confirm is not None
            and budget is not None
            and size > budget
            and degree[nodes].max() >= budget
        )
        if size > 1024 or saturated:
            if saturated:
                groups = _verified_parts(graph, nodes, degree, confirm, budget)
            else:
                groups = _large_parts(graph, nodes, degree)
            for part, centers in groups:
                record(part, centers)
            continue
        local = {int(i): j for j, i in enumerate(nodes)}
        neighbors = [
            sum(1 << local[j] for j in graph.indices[graph.indptr[i] : graph.indptr[i + 1]])
            for i in nodes
        ]
        counts = None
        if copies is not None and np.ptp(copies[nodes]) > 0:
            counts = list(map(int, copies[nodes]))
        if size <= 10:
            parts = _small_parts(neighbors, counts)
        elif size <= 192:
            parts = _multi_start(neighbors, counts)
        else:
            # Above the gain-table limit, start with majority stars. A
            # sparse chain can leave a member closer to a different group.
            # Use bit masks for each group and neighborhood, with no heap
            # or pairwise gain table. Cap the quadratic scan at 1024.
            stars = {
                k: sum(1 << local[i] for i in part)
                for k, (part, _) in enumerate(_large_parts(graph, nodes, degree))
            }
            parts = _move_members(stars, neighbors, _population(counts))
        for part in parts:
            mask = sum(1 << i for i in part)
            centers = [nodes[i] for i in part if (neighbors[i] & mask).bit_count() == len(part) - 1]
            record(nodes[part], centers)
    return labels, np.array(reps, dtype=np.int32)
