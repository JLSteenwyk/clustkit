// Indexed protein comparisons for ClustKIT. The Python caller supplies sequences
// in ascending length, then lexicographic residue order. No headers enter here.
#ifdef CK_PYEXT
#include <Python.h>
#endif
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <new>
#include <numeric>
#include <stdexcept>
#include <utility>
#include <vector>
#include <omp.h>
#if defined(__x86_64__) && defined(__GNUC__) && !defined(CK_NO_SIMD)
#include <immintrin.h>
#define CK_AVX 1
#endif

namespace {
using byte = uint8_t;
struct Pair {
    int first, second;
};
struct Hit {
    int id, pos;
};

struct Vote {
    // Sequences are bounded at 32768 residues. Each distinct word position
    // contributes at most one vote, and every seed has length at least three.
    int16_t last = -1;
    int16_t diagonal = 0;
    int16_t best = 0;
    int16_t top = 0;
    int total = 0;
    int16_t concordant = 0;
    int16_t position = 0;
};

struct Rank {
    int id, score;
    int16_t diagonal, consistent;
    int position = 0;
    bool operator<(const Rank &other) const {
        return score != other.score ? score > other.score : id < other.id;
    }
};

struct Database {
    const byte *seq;
    const int64_t *offset;
    const int *len;
    int n;
    int8_t lookup[22][32];
    Database(const byte *data, const int64_t *starts, const int *lengths, const int8_t *matrix,
             int size)
        : seq(data), offset(starts), len(lengths), n(size) {
        for (int a = 0; a < 22; ++a)
            for (int b = 0; b < 32; ++b) lookup[a][b] = a < 20 && b < 20 ? matrix[a * 20 + b] : -1;
    }
    const byte *operator[](int i) const { return seq + offset[i]; }
    int score(byte a, byte b) const { return lookup[a][b]; }
};

// A spatially consistent seed vote is more informative than several matches
// in a repetitive word. Use the highest-scoring diagonal as an inexpensive
// additional check, never as a constraint on the subsequent alignment.
int segment(const Database &db, int i, int j, int delta, int enough = INT32_MAX) {
    auto a = db[i], b = db[j];
    int left = std::max(0, -delta), right = std::min(db.len[i], db.len[j] - delta);
    int best = 0, run = 0;
    for (int k = left; k < right; ++k) {
        run = std::max(0, run + db.score(a[k], b[k + delta]));
        if (run >= enough) return run;
        best = std::max(best, run);
    }
    return best;
}

// Score a seed's flanks in both directions. Stop each extension after
// losing twelve substitution points from its best prefix score.
int extend_seed(const Database &db, int i, const Rank &hit) {
    int j = hit.id, delta = hit.diagonal;
    int left = std::max(0, -delta), right = std::min(db.len[i], db.len[j] - delta);
    const byte *a = db[i], *b = db[j];
    int total = 0;
    for (int side : {-1, 1}) {
        int current = 0, best = 0;
        for (int x = hit.position + 3 - (side < 0); x >= left && x < right; x += side) {
            current += db.score(a[x], b[x + delta]);
            best = std::max(best, current);
            if (current < best - 12) break;
        }
        total += best;
    }
    return total;
}

struct PostingList {
    const byte *map;
    int alphabet, weight, span;
    std::vector<int> offset;
    int position_bits = 0;
    uint32_t position_mask;
    std::vector<uint32_t> packed;
    std::vector<Hit> wide;
    Hit get(int row) const {
        if (!wide.empty()) return wide[row];
        uint32_t value = packed[row];
        return {int(value >> position_bits), int(value & position_mask)};
    }
    PostingList(const Database &db, int k, const byte *reduced, int longest, bool extra = false)
        : map(reduced), alphabet(reduced ? 9 : 20), weight(k), span(k) {
        int size = 1;
        for (int i = 0; i < k; ++i) size *= alphabet;
        offset.assign(size + 1, 0);
        int n = std::upper_bound(db.len, db.len + db.n, longest) - db.len;
        for (int i = 0; i < n; ++i) {
            words(db[i], db.len[i], [&](int key, int) { ++offset[key + 1]; });
        }
        // Frequent exact words can be the only evidence for a large,
        // nearly identical group. Retain a bounded, evenly spaced sample
        // in this case. Vary the phase by word so that neighboring seeds
        // cover different proteins without using random state.
        constexpr uint32_t samples = 96;
        struct Sampler {
            uint32_t count, phase;
            bool retain() {
                phase += samples;
                if (phase < count) return false;
                phase -= count;
                return true;
            }
        };
        int total = std::accumulate(offset.begin(), offset.end(), 0);
        int stop = extra ? std::max(512, total / 200) : std::max(384, total / 10000);
        std::vector<int> policy(size, 0);
        std::vector<Sampler> frequent;
        for (int key = 0; key < size; ++key) {
            if (offset[key + 1] > stop) {
                if (map) {
                    // Reduced-alphabet seeds are less specific.
                    policy[key] = -1;
                    offset[key + 1] = 0;
                } else {
                    uint32_t count = uint32_t(offset[key + 1]);
                    uint32_t phase = (uint32_t(key) * 2654435761u) % count;
                    frequent.push_back({count, phase});
                    policy[key] = int(frequent.size());
                    offset[key + 1] = samples;
                }
            }
        }
        std::partial_sum(offset.begin(), offset.end(), offset.begin());
        // Retain one 32-bit word per position when the two coordinates
        // fit. Always use the full coordinates for larger databases.
        while (n && (1 << position_bits) < db.len[n - 1]) ++position_bits;
        position_mask = (uint32_t(1) << position_bits) - 1;
        if ((uint64_t(n) << position_bits) <= (uint64_t(1) << 32))
            packed.resize(offset.back());
        else
            wide.resize(offset.back());
        // Fill backwards for ascending protein IDs and descending positions per protein.
        for (int i = n - 1; i >= 0; --i) {
            words(db[i], db.len[i], [&](int key, int p) {
                int which = policy[key];
                if (which < 0 || (which && !frequent[which - 1].retain())) return;
                int row = --offset[key + 1];
                if (wide.empty())
                    packed[row] = (uint32_t(i) << position_bits) | uint32_t(p);
                else
                    wide[row] = {i, p};
            });
        }
        for (int i = 0; i < size; ++i) offset[i] = offset[i + 1];
        offset.back() = packed.size() + wide.size();
    }
    template <class Fn> void words(const byte *seq, int len, Fn func) const {
        if (weight == 5 && !map) {
            // A pair can have 75% identity with no exact contiguous 5-mer.
            // A 2+3 seed spans seven residues at unchanged index size.
            for (int pos = 0; pos + 7 <= len; ++pos) {
                int a = seq[pos], b = seq[pos + 1], c = seq[pos + 4], d = seq[pos + 5],
                    e = seq[pos + 6];
                if (a < 20 && b < 20 && c < 20 && d < 20 && e < 20)
                    func((((a * 20 + b) * 20 + c) * 20 + d) * 20 + e, pos);
            }
            return;
        }
        int scale = 1;
        for (int x = 1; x < weight; ++x) scale *= alphabet;
        int key = 0, valid = 0;
        for (int i = 0; i < len; ++i) {
            int r = seq[i];
            if (r >= 20) {
                key = valid = 0;
                continue;
            }
            if (map) r = map[r];
            key = (key % scale) * alphabet + r;
            if (++valid >= span) func(key, i - span + 1);
        }
    }
};

void seed_group(const Database &db, const PostingList &index, int first, int end, double threshold,
                int cap, int threads, std::vector<std::vector<int>> &rows) {
    // Limit random writes to 128 KiB of vote records per worker. Each
    // word has its own cursor, advanced through sorted target IDs once.
    constexpr int block_size = 8192;
    struct Cursor {
        int head, end, position, value;
    };
    bool high = threshold >= .7;
    bool remote = threshold < .5;
    const int min_score = remote ? 28 : (high ? 32 : 31);
    std::atomic<bool> failed(false);
#pragma omp parallel num_threads(threads)
    {
        std::vector<Vote> votes;
        std::vector<Cursor> cursors;
        std::vector<Rank> ranking;
        std::vector<std::pair<int, int>> additional;
        try {
            votes.resize(std::min(db.n, block_size));
        } catch (...) {
            failed = true;
        }
#pragma omp for schedule(dynamic, 8)
        for (int i = first; i < end; ++i) {
            if (failed) continue;
            try {
                int len = db.len[i];
                double ratio = remote ? .55 : .5;
                int low = std::lower_bound(db.len, db.len + db.n, len * ratio) - db.len;
                int high_id = std::upper_bound(db.len, db.len + db.n, len / ratio) - db.len;
                auto &row = rows[i];
                // Very short sequences often have no informative shared word.
                if (len <= (high ? 56 : 96) && high_id - low <= 3072) {
                    for (int j = low; j < high_id; ++j)
                        if (j != i) row.push_back(j);
                    continue;
                }
                size_t depth = size_t(cap) * 4;
                if (remote && len > 128) depth = std::max(depth, size_t(std::min(1024, db.n / 48)));
                int floor = 0;
                cursors.clear();
                ranking.clear();
                int begin = high_id;
                index.words(db[i], len, [&](int key, int pos) {
                    int l = index.offset[key], r = index.offset[key + 1];
                    // The weight depends on the complete posting list, even
                    // when length filtering discards most of its occurrences.
                    int value = r - l < 12 ? 4 : (r - l < 64 ? 3 : 2);
                    if (low && r - l > 64) {
                        int last = r;
                        while (l < last) {
                            int mid = l + (last - l) / 2;
                            if (index.get(mid).id < low)
                                l = mid + 1;
                            else
                                last = mid;
                        }
                    }
                    while (l < r && index.get(l).id < low) ++l;
                    if (l == r) return;
                    int start = index.get(l).id;
                    if (start >= high_id) return;
                    begin = std::min(begin, start);
                    cursors.push_back({l, r, pos, value});
                });
                // All hits for one target land in the same block and are
                // visited in query order. Keep one global ranking per query.
                while (begin < high_id) {
                    int stop = begin + std::min(block_size, high_id - begin);
                    int next = high_id;
                    for (auto &word : cursors) {
                        int pos = word.position;
                        for (; word.head < word.end; ++word.head) {
                            Hit hit = index.get(word.head);
                            if (hit.id >= stop) {
                                next = std::min(next, hit.id);
                                break;
                            }
                            if (hit.id == i) continue;
                            Vote &v = votes[hit.id - begin];
                            if (v.last == pos) continue;
                            int diag = hit.pos - pos;
                            bool same = (v.last >= 0) & (std::abs(v.diagonal - diag) <= 5);
                            v.concordant += int(same);
                            int w = word.value + 8 * int(same);
                            v.total += w;
                            bool improve = w > v.top;
                            v.top = improve ? w : v.top;
                            v.best = improve ? diag : v.best;
                            v.position = improve ? pos : v.position;
                            v.diagonal = diag;
                            v.last = pos;
                        }
                    }
                    for (int j = begin; j < stop; ++j) {
                        Vote &v = votes[j - begin];
                        if (v.last < 0) continue;
                        int small = std::min(len, db.len[j]);
                        int required = high ? std::max(4, small / 12) : (remote ? 2 : 4);
                        int score = v.total + v.concordant * 4;
                        if (v.total >= required && score > floor)
                            ranking.push_back({j, score, v.best, v.concordant, v.position});
                        v = Vote();
                    }
                    // All votes for a target are final at this point.
                    // Later targets have larger IDs and lose score ties.
                    // Trim only when the list has doubled to amortize selection.
                    if (next < high_id && ranking.size() > 2 * depth) {
                        auto last = ranking.begin() + (depth - 1);
                        std::nth_element(ranking.begin(), last, ranking.end());
                        floor = last->score;
                        ranking.resize(depth);
                    }
                    // No word has a hit between stop and next.
                    begin = next;
                }
                // In larger collections a large number of chance word
                // hits can push true neighbors below the alignment budget.
                // Keep the first half by vote alone. Rerank the remaining
                // candidates using actual substitutions around the seed.
                size_t check = std::min(ranking.size(), depth);
                bool extend = check > size_t(cap) * 4;
                if (ranking.size() > check)
                    std::nth_element(ranking.begin(), ranking.begin() + check, ranking.end());
                ranking.resize(check);
                std::sort(ranking.begin(), ranking.end());
                additional.clear();
                for (int r = 0; r < int(check); ++r) {
                    auto hit = ranking[r];
                    int small = std::min(len, db.len[hit.id]);
                    // Raw word counts alone grow with the length product.
                    // Require an ungapped anchor for diagonally sparse hits.
                    bool sparse = small > 160 && hit.consistent < std::max(2, small / 100);
                    int cutoff = min_score + std::min(16, small / 25);
                    bool needs_anchor = (hit.score < 28 || sparse) && small > 70;
                    if (extend && r >= cap / 2) {
                        int local = extend_seed(db, i, hit);
                        if (!needs_anchor || local >= cutoff)
                            additional.emplace_back(-(hit.score + local), r);
                        continue;
                    }
                    if (needs_anchor && segment(db, i, hit.id, hit.diagonal, cutoff) < cutoff)
                        continue;
                    row.push_back(hit.id);
                    if (int(row.size()) >= cap) break;
                }
                if (!additional.empty()) {
                    size_t left = size_t(cap) - row.size();
                    if (left < additional.size()) {
                        std::nth_element(additional.begin(), additional.begin() + left,
                                         additional.end());
                        additional.resize(left);
                    }
                    for (auto candidate : additional) row.push_back(ranking[candidate.second].id);
                }
                // Repetitive runs, low complexity and unknown letters may have
                // no indexable words. Exact duplicate proteins are adjacent.
                if (i && db.len[i - 1] == len && std::memcmp(db[i], db[i - 1], len) == 0)
                    row.push_back(i - 1);
            } catch (...) {
                failed = true;
            }
        }
    }
    if (failed) throw std::bad_alloc();
}

// Every alignment's identical residue pairs form a common subsequence.
// A bit-parallel longest-common-subsequence bound therefore safely rejects
// pairs with too few possible matches, even in alternative gapped alignments.
struct CommonSubsequence {
    std::vector<uint64_t> positions, row;
    int previous = -1, words = 0;

    // Store the complement of the horizontal differences of the LCS row.
    // Each zero marks a position where the prefix length increases by one.
    // Adding active matches moves those increases left to the first match
    // in each run of ones. Carry propagates across words. The high padding
    // stays one because no residue mask selects a position beyond the end.
    template <int W> int count(const Database &db, int j) {
        std::array<uint64_t, W> small;
        uint64_t *state;
        if constexpr (W) {
            small.fill(UINT64_MAX);
            state = small.data();
        } else {
            row.assign(words, UINT64_MAX);
            state = row.data();
        }
        const int width = W ? W : words;
        for (int k = 0; k < db.len[j]; ++k) {
            // The mask for unknown residues (20) is always empty.
            const auto *mask = positions.data() + width * db[j][k];
            uint64_t carry = 0;
            for (int w = 0; w < width; ++w) {
                uint64_t x = state[w], active = x & mask[w];
                uint64_t partial = x + active;
                uint64_t next = partial + carry;
                carry = (partial < x) | (next < partial);
                state[w] = next | (x ^ active);
            }
        }
        int result = 0;
        for (int w = 0; w < width; ++w) result += __builtin_popcountll(~state[w]);
        return result;
    }

    int length(const Database &db, int i, int j) {
        if (previous != i) {
            previous = i;
            words = (db.len[i] + 63) / 64;
            positions.assign(21 * words, 0);
            for (int k = 0; k < db.len[i]; ++k) {
                unsigned aa = db[i][k];
                if (aa < 20) positions[aa * words + k / 64] |= uint64_t(1) << (k % 64);
            }
        }
        // Keep common row widths in registers. Longer queries use the same
        // recurrence with dynamically sized storage.
        switch (words) {
        case 1:
            return count<1>(db, j);
        case 2:
            return count<2>(db, j);
        case 3:
            return count<3>(db, j);
        case 4:
            return count<4>(db, j);
        case 5:
            return count<5>(db, j);
        case 6:
            return count<6>(db, j);
        case 7:
            return count<7>(db, j);
        case 8:
            return count<8>(db, j);
        default:
            return count<0>(db, j);
        }
    }
};

void filter_bound(const Database &db, std::vector<Pair> &pairs, double t, int threads) {
    std::vector<byte> keep(pairs.size());
    std::atomic<bool> failed(false);
#pragma omp parallel num_threads(threads)
    {
        CommonSubsequence bound;
#pragma omp for schedule(dynamic, 128)
        for (int64_t k = 0; k < int64_t(pairs.size()); ++k) {
            if (failed) continue;
            try {
                auto [i, j] = pairs[k];
                keep[k] = double(bound.length(db, i, j)) / db.len[i] >= t;
            } catch (...) {
                failed = true;
            }
        }
    }
    if (failed) throw std::bad_alloc();
    size_t count = 0;
    for (size_t k = 0; k < pairs.size(); ++k)
        if (keep[k]) pairs[count++] = pairs[k];
    pairs.resize(count);
}

std::vector<Pair> propose(const Database &db, const byte *reduced, double threshold, int cap,
                          int threads) {
    int64_t residues = std::accumulate(db.len, db.len + db.n, int64_t(0));
    if (residues > std::numeric_limits<int>::max() - 1) throw std::length_error("index");
    std::vector<Pair> out;
    if (residues <= 48000 && db.n <= 1600) {
        for (int i = 0; i < db.n; ++i)
            for (int j = i + 1; j < db.n; ++j)
                if (db.len[i] >= db.len[j] * .45) out.push_back({i, j});
        return out;
    }
    bool high = threshold >= .7;
    std::vector<std::vector<int>> rows(db.n);
    const int cutoff = high ? 88 : 128;
    int mid = std::upper_bound(db.len, db.len + db.n, cutoff) - db.len;
    if (mid) {
        PostingList small(db, high ? 3 : 4, high ? nullptr : reduced, cutoff * 2);
        seed_group(db, small, 0, mid, threshold, cap, threads, rows);
    }
    if (mid < db.n) {
        const int k = high ? 5 : (threshold < .5 && residues < 2000000 ? 5 : 6);
        PostingList major(db, k, high ? nullptr : reduced, db.len[db.n - 1]);
        seed_group(db, major, mid, db.n, threshold, cap, threads, rows);
    }
    // Move every pair to its smaller endpoint. Rows receiving a
    // reversed pair are already processed and never point back.
    for (int i = 0; i < db.n; ++i) {
        auto &row = rows[i];
        size_t keep = 0;
        for (int j : row) {
            if (j < i) rows[j].push_back(i);
            if (j > i) row[keep++] = j;
        }
        row.resize(keep);
    }
    size_t total = 0;
    for (auto &row : rows) {
        std::sort(row.begin(), row.end());
        row.erase(std::unique(row.begin(), row.end()), row.end());
        total += row.size();
    }
    out.reserve(total);
    for (int i = 0; i < db.n; ++i)
        for (int j : rows[i]) out.push_back({i, j});
    return out;
}

// For short, poorly connected sequences, rank neighbors by their best
// ungapped local score on a reduced triplet seed. Only a small number
// of them proceed to the full affine aligner.
std::vector<Pair> short_search(const Database &db, const byte *reduced, const int *queries,
                               int count, double threshold, int cap, int threads) {
    int limit = db.len[queries[count - 1]];
    PostingList index(db, 3, reduced, limit * 2, true);
    std::vector<std::vector<int>> rows(count);
    struct Diagonal {
        int last = INT32_MIN;
        int score = 0;
    };
    int targets = std::upper_bound(db.len, db.len + db.n, limit * 2) - db.len;
    std::atomic<bool> failed(false);
#pragma omp parallel num_threads(threads)
    {
        std::vector<Diagonal> best;
        std::vector<int> touched;
        std::vector<Rank> ranking;
        try {
            best.resize(targets);
        } catch (...) {
            failed = true;
        }
#pragma omp for schedule(dynamic, 8)
        for (int q = 0; q < count; ++q) {
            if (failed) continue;
            try {
                int i = queries[q], len = db.len[i];
                auto &row = rows[q];
                int left = std::lower_bound(db.len, db.len + db.n, len * .7) - db.len;
                int right = std::upper_bound(db.len, db.len + db.n, len / .7) - db.len;
                touched.clear();
                ranking.clear();
                index.words(db[i], len, [&](int key, int pos) {
                    int begin = index.offset[key], end = index.offset[key + 1];
                    for (int x = begin; x < end; ++x) {
                        auto [j, target] = index.get(x);
                        if (j >= right) break;
                        if (i == j || j < left) continue;
                        int delta = target - pos;
                        if (std::abs(delta) > std::max(len, db.len[j]) * .36) continue;
                        // Overlapping triplets often select the same diagonal.
                        // The first hit already scored its entire length.
                        auto &hit = best[j];
                        if (hit.last == delta) continue;
                        if (hit.last == INT32_MIN) touched.push_back(j);
                        hit.last = delta;
                        hit.score = std::max(hit.score, segment(db, i, j, delta));
                    }
                });
                for (int j : touched) {
                    if (best[j].score >= 16) ranking.push_back({j, best[j].score, 0, 0});
                    best[j] = Diagonal();
                }
                if (int(ranking.size()) > cap) {
                    std::nth_element(ranking.begin(), ranking.begin() + cap, ranking.end());
                    ranking.resize(cap);
                }
                for (auto hit : ranking) row.push_back(hit.id);
            } catch (...) {
                failed = true;
            }
        }
    }
    if (failed) throw std::bad_alloc();
    std::vector<Pair> result;
    for (int q = 0; q < count; ++q)
        for (int j : rows[q]) {
            int i = queries[q];
            result.push_back({std::min(i, j), std::max(i, j)});
        }
    std::sort(result.begin(), result.end(), [](Pair a, Pair b) {
        return a.first == b.first ? a.second < b.second : a.first < b.first;
    });
    result.erase(
        std::unique(result.begin(), result.end(),
                    [](Pair a, Pair b) { return a.first == b.first && a.second == b.second; }),
        result.end());
    if (threshold >= .45) filter_bound(db, result, threshold, threads);
    return result;
}

} // namespace

extern "C" int64_t ck_propose(const byte *seq, const int64_t *offset, const int *len, int n,
                              const int8_t *matrix, const byte *reduced, double t, int cap,
                              int threads, Pair **ptr) {
    static_assert(sizeof(Pair) == 8 && sizeof(int) == 4);
    *ptr = nullptr;
    try {
        Database db{seq, offset, len, matrix, n};
        auto result = propose(db, reduced, t, cap, threads);
        if (t >= .45) filter_bound(db, result, t, threads);
        if (result.empty()) return 0;
        *ptr = new Pair[result.size()];
        std::copy(result.begin(), result.end(), *ptr);
        return int64_t(result.size());
    } catch (const std::length_error &) {
        return -2;
    } catch (...) {
        return -1;
    }
}

extern "C" int64_t ck_supplement(const byte *seq, const int64_t *offset, const int *len, int n,
                                 const int8_t *matrix, const byte *reduced, double t, int cap,
                                 int threads, const int *queries, int count, Pair **ptr) {
    *ptr = nullptr;
    if (!count) return 0;
    try {
        Database db{seq, offset, len, matrix, n};
        auto result = short_search(db, reduced, queries, count, t, cap, threads);
        if (result.empty()) return 0;
        *ptr = new Pair[result.size()];
        std::copy(result.begin(), result.end(), *ptr);
        return int64_t(result.size());
    } catch (...) {
        return -1;
    }
}

extern "C" void ck_release(Pair *pairs) { delete[] pairs; }

namespace {
// Each pair returns score, identities, two spans, aligned residues, four
// terminal offsets, positive substitutions, gap count, longest gap, then
// four terminal windows (N-query, N-target, C-query, C-target). Each window
// stores substitution sum, identities, positives, and aligned residues.
constexpr int METRICS = 28;
constexpr int OPEN_LOCAL = 11;
constexpr int OPEN_GLOBAL_LOW = 5;
constexpr int OPEN_GLOBAL_MEDIUM = 2;
int gap_open(int mode) {
    return mode == 0 ? OPEN_LOCAL : (mode == 2 ? OPEN_GLOBAL_LOW : OPEN_GLOBAL_MEDIUM);
}
constexpr int NEG = -1000000000;
struct Workspace {
    std::vector<int> H, E;
    std::vector<byte> trace;

    // The traceback byte stores the winning Smith-Waterman transition and
    // both affine gap extension flags. Keeping just two score rows saves space.
    void align(const Database &db, Pair pair, int *stats, int mode) {
        int n = db.len[pair.first], m = db.len[pair.second];
        auto a = db[pair.first], b = db[pair.second];
        std::fill(stats, stats + METRICS, 0);
        if (!n || !m) return;
        size_t pitch = m + 1;
        H.resize(pitch);
        E.assign(pitch, NEG);
        trace.resize((n + 1) * pitch);
        const bool global = mode >= 2;
        const int open = gap_open(mode);
        constexpr int extend = 1;
        int best = 0, x = 0, y = 0;
        for (int j = 0; j <= m; ++j) H[j] = global && j ? -open - (j - 1) * extend : 0;
        for (int i = 1; i <= n; ++i) {
            byte *row = trace.data() + i * pitch;
            int prev = H[0], left = global ? -open - (i - 1) * extend : 0, F = NEG;
            H[0] = left;
            int ai = a[i - 1];
            for (int j = 1; j <= m; ++j) {
                int bj = b[j - 1];
                bool match = ai == bj && ai < 20;
                int sub = db.score(ai, bj);
                int score = prev + (global ? (match ? 5 : -1) : sub);
                prev = H[j];
                int ev = E[j] - extend, eo = prev - open, fv = F - extend, fo = left - open;
                E[j] = std::max(ev, eo);
                F = std::max(fv, fo);
                int dir = 1;
                if (E[j] > score) {
                    score = E[j];
                    dir = 2;
                }
                if (F > score) {
                    score = F;
                    dir = 3;
                }
                if (!global && score <= 0) {
                    score = 0;
                    dir = 0;
                }
                row[j] = byte(dir | ((ev > eo) << 2) | ((fv > fo) << 3));
                H[j] = left = score;
                if (score > best) {
                    best = score;
                    x = i;
                    y = j;
                }
            }
        }
        if (global) {
            best = H[m];
            x = n;
            y = m;
        }
        if (!global && !best) return;
        traceback(db, pair, stats, global, best, x, y, pitch, 1, 0);
    }

#if defined(CK_AVX)
    std::vector<int16_t> scores;
    std::vector<byte> targets, queries;
    // Compute local scores without allocating or storing a traceback. Saturation
    // can start only after a cell reaches 251 raw score units. This is well
    // above every screening cutoff. A padded target has no positive scores.
    __attribute__((target("avx2"))) void screen(const Database &db, const Pair *pairs, int count,
                                                byte *out) {
        const int n = db.len[pairs[0].first], m = db.len[pairs[count - 1].second];
        const byte *a = db[pairs[0].first];
        const int pitch = m + 1;
        scores.assign(2 * pitch * 16, 0);
        targets.assign(pitch * 32, 21);
        for (int lane = 0; lane < count; ++lane) {
            int k = pairs[lane].second;
            const byte *b = db[k];
            for (int j = 0; j < db.len[k]; ++j) targets[32 * (j + 1) + lane] = b[j];
        }
        // Offset the BLOSUM62 substitution table by its minimum so unsigned
        // saturated arithmetic clamps negative local scores to zero.
        byte lookup[21][32] = {};
        for (int i = 0; i <= 20; ++i)
            for (int j = 0; j <= 20; ++j) lookup[i][j] = 4 + db.score(i, j);
        auto *h = reinterpret_cast<__m256i *>(scores.data()), *e = h + pitch;
        const auto zero = _mm256_setzero_si256(), one = _mm256_set1_epi8(1);
        const auto cost = _mm256_set1_epi8(OPEN_LOCAL), offset = _mm256_set1_epi8(4);
        const auto split = _mm256_set1_epi8(15);
        auto peak = zero;
        for (int i = 0; i < n; ++i) {
            const auto *table = reinterpret_cast<const __m128i *>(lookup[a[i]]);
            auto low = _mm256_broadcastsi128_si256(_mm_loadu_si128(table));
            auto high = _mm256_broadcastsi128_si256(_mm_loadu_si128(table + 1));
            auto prev = zero, left = zero, f = zero;
            for (int j = 1; j <= m; ++j) {
                auto q =
                    _mm256_loadu_si256(reinterpret_cast<const __m256i *>(targets.data() + 32 * j));
                auto sub =
                    _mm256_blendv_epi8(_mm256_shuffle_epi8(low, q), _mm256_shuffle_epi8(high, q),
                                       _mm256_cmpgt_epi8(q, split));
                auto diag = _mm256_subs_epu8(_mm256_adds_epu8(prev, sub), offset);
                prev = _mm256_loadu_si256(h + j);
                auto above = _mm256_max_epu8(_mm256_subs_epu8(_mm256_loadu_si256(e + j), one),
                                             _mm256_subs_epu8(prev, cost));
                _mm256_storeu_si256(e + j, above);
                f = _mm256_max_epu8(_mm256_subs_epu8(f, one), _mm256_subs_epu8(left, cost));
                left = _mm256_max_epu8(diag, _mm256_max_epu8(above, f));
                _mm256_storeu_si256(h + j, left);
                peak = _mm256_max_epu8(peak, left);
            }
        }
        byte result[32];
        _mm256_storeu_si256(reinterpret_cast<__m256i *>(result), peak);
        std::copy_n(result, count, out);
    }

    // Run the full affine DP independently in each of 16 lanes. A common
    // query permits register lookups. In a sparse graph we can fill a vector
    // from several queries by looking up each lane's own substitution cost.
    template <bool mixed>
    __attribute__((target("avx2"))) void batch(const Database &db, const Pair *pairs, int count,
                                               int *out, int mode) {
        int n = db.len[pairs[0].first], m = db.len[pairs[count - 1].second];
        if constexpr (mixed) {
            for (int k = 0; k < count; ++k) {
                n = std::max(n, db.len[pairs[k].first]);
                m = std::max(m, db.len[pairs[k].second]);
            }
            queries.assign((n + 1) * 16, 21);
        }
        const byte *a = db[pairs[0].first];
        const bool global = mode >= 2;
        const int open = gap_open(mode);
        int pitch = m + 1;
        trace.resize(size_t(n + 1) * pitch * 8);
        scores.resize(2 * pitch * 16);
        targets.assign(pitch * 16, 21);
        int16_t sizes[16] = {}, lengths[16] = {};
        for (int k = 0; k < count; ++k) {
            int j = pairs[k].second;
            lengths[k] = db.len[pairs[k].first];
            if constexpr (mixed) {
                const byte *query = db[pairs[k].first];
                for (int z = 0; z < lengths[k]; ++z) queries[(z + 1) * 16 + k] = query[z];
            }
            sizes[k] = db.len[j];
            auto b = db[j];
            for (int z = 0; z < sizes[k]; ++z) targets[(z + 1) * 16 + k] = b[z];
        }
        int8_t table[21][32];
        int wide[22 * 32];
        for (int i = 0; i < (mixed ? 22 : 21); ++i) {
            for (int j = 0; j < 32; ++j) {
                bool match = i == j && i < 20;
                int s = db.score(i, j);
                int v = global ? (match ? 5 : -1) : s;
                if constexpr (mixed)
                    wide[32 * i + j] = i > 20 || j > 20 ? -64 : v;
                else
                    table[i][j] = j > 20 ? -64 : v;
            }
        }
        auto *h = reinterpret_cast<__m256i *>(scores.data()), *e = h + pitch;
        const __m256i zero = _mm256_setzero_si256(), one = _mm256_set1_epi16(1);
        const __m256i cost = _mm256_set1_epi16(open), floor = _mm256_set1_epi16(-30000);
        const __m256i lens = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(sizes));
        const auto query_lens = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(lengths));
        __m256i xmax = zero, ymax = zero, best = zero;
        for (int j = 0; j <= m; ++j) {
            _mm256_storeu_si256(h + j, _mm256_set1_epi16(global && j ? -open - j + 1 : 0));
            _mm256_storeu_si256(e + j, floor);
        }
        for (int i = 1; i <= n; ++i) {
            auto ix = _mm256_set1_epi16(i);
            __m128i low, high;
            __m256i offsets;
            if constexpr (mixed) {
                auto letters =
                    _mm_loadu_si128(reinterpret_cast<const __m128i *>(queries.data() + i * 16));
                offsets = _mm256_slli_epi16(_mm256_cvtepu8_epi16(letters), 5);
            } else {
                low = _mm_loadu_si128(reinterpret_cast<const __m128i *>(table[a[i - 1]]));
                high = _mm_loadu_si128(reinterpret_cast<const __m128i *>(table[a[i - 1]] + 16));
            }
            auto prev = _mm256_loadu_si256(h);
            auto left = _mm256_set1_epi16(global ? -open - i + 1 : 0);
            _mm256_storeu_si256(h, left);
            auto f = floor;
            for (int j = 1; j <= m; ++j) {
                auto iy = _mm256_set1_epi16(j);
                auto q =
                    _mm_loadu_si128(reinterpret_cast<const __m128i *>(targets.data() + j * 16));
                __m256i sub;
                if constexpr (mixed) {
                    auto offsets16 = _mm256_add_epi16(offsets, _mm256_cvtepu8_epi16(q));
                    auto first = _mm256_cvtepu16_epi32(_mm256_castsi256_si128(offsets16));
                    auto second = _mm256_cvtepu16_epi32(_mm256_extracti128_si256(offsets16, 1));
                    auto lo = _mm256_i32gather_epi32(wide, first, 4);
                    auto hi = _mm256_i32gather_epi32(wide, second, 4);
                    sub = _mm256_permute4x64_epi64(_mm256_packs_epi32(lo, hi),
                                                   _MM_SHUFFLE(3, 1, 2, 0));
                } else {
                    auto value =
                        _mm_blendv_epi8(_mm_shuffle_epi8(low, q), _mm_shuffle_epi8(high, q),
                                        _mm_cmpgt_epi8(q, _mm_set1_epi8(15)));
                    sub = _mm256_cvtepi8_epi16(value);
                }
                auto diag = _mm256_add_epi16(prev, sub);
                prev = _mm256_loadu_si256(h + j);
                auto ev = _mm256_sub_epi16(_mm256_loadu_si256(e + j), one);
                auto eo = _mm256_sub_epi16(prev, cost);
                auto fv = _mm256_sub_epi16(f, one), fo = _mm256_sub_epi16(left, cost);
                auto next = _mm256_max_epi16(ev, eo);
                _mm256_storeu_si256(e + j, next);
                f = _mm256_max_epi16(fv, fo);
                auto value = _mm256_max_epi16(diag, _mm256_max_epi16(next, f));
                if (!global) value = _mm256_max_epi16(value, zero);
                _mm256_storeu_si256(h + j, value);
                left = value;
                // Prefer diagonal, then vertical, then horizontal on tied scores.
                auto direction = _mm256_blendv_epi8(_mm256_set1_epi16(3), _mm256_set1_epi16(2),
                                                    _mm256_cmpeq_epi16(value, next));
                direction = _mm256_blendv_epi8(direction, one, _mm256_cmpeq_epi16(value, diag));
                if (!global)
                    direction = _mm256_and_si256(direction, _mm256_cmpgt_epi16(value, zero));
                auto vbit = _mm256_and_si256(_mm256_cmpgt_epi16(ev, eo), _mm256_set1_epi16(4));
                auto hbit = _mm256_and_si256(_mm256_cmpgt_epi16(fv, fo), _mm256_set1_epi16(8));
                auto flags = _mm256_or_si256(direction, _mm256_or_si256(vbit, hbit));
                // One nibble per lane records direction plus both gap-extension flags.
                // This halves the per-thread traceback footprint.
                auto bytes = _mm_packus_epi16(_mm256_castsi256_si128(flags),
                                              _mm256_extracti128_si256(flags, 1));
                auto packed = _mm_maddubs_epi16(bytes, _mm_set1_epi16(0x1001));
                _mm_storel_epi64(reinterpret_cast<__m128i *>(trace.data() + (i * pitch + j) * 8),
                                 _mm_packus_epi16(packed, packed));
                if (!global) {
                    auto better = _mm256_cmpgt_epi16(value, best);
                    xmax = _mm256_blendv_epi8(xmax, ix, better);
                    ymax = _mm256_blendv_epi8(ymax, iy, better);
                    best = _mm256_max_epi16(best, value);
                } else if (mixed || i == n) {
                    auto last = _mm256_cmpeq_epi16(iy, lens);
                    if constexpr (mixed)
                        last = _mm256_and_si256(last, _mm256_cmpeq_epi16(ix, query_lens));
                    best = _mm256_blendv_epi8(best, value, last);
                }
            }
        }
        int16_t x[16], y[16], peak[16];
        _mm256_storeu_si256(reinterpret_cast<__m256i *>(x), xmax);
        _mm256_storeu_si256(reinterpret_cast<__m256i *>(y), ymax);
        _mm256_storeu_si256(reinterpret_cast<__m256i *>(peak), best);
        std::fill(out, out + METRICS * count, 0);
        for (int k = 0; k < count; ++k) {
            if (global || peak[k])
                traceback(db, pairs[k], out + k * METRICS, global, peak[k],
                          global ? lengths[k] : x[k], global ? sizes[k] : y[k], pitch, 8, k);
        }
    }
#endif

    void traceback(const Database &db, Pair pair, int *stats, bool global, int best, int x, int y,
                   size_t pitch, int stride, int lane) {
        int n = db.len[pair.first], m = db.len[pair.second];
        auto a = db[pair.first], b = db[pair.second];
        int i = x, j = y;
        int ident = 0, paired = 0, npos = 0, gaps = 0, maxgap = 0, gap = 0, state = 0;
        // Collect support independently for each terminus of each protein.
        // End features cannot be supplied by a high score in the other end.
        int tt[4][4] = {};
        int t1 = (n + 3) / 4, t2 = (m + 3) / 4;
        while (i > 0 && j > 0) {
            byte cell = trace[(i * pitch + j) * stride + lane / 2];
            if (lane & 1) cell >>= 4;
            if (!state) state = cell & 3;
            if (!state) break;
            if (state == 1) {
                --i;
                --j;
                ++paired;
                int s = db.score(a[i], b[j]);
                int match = a[i] == b[j] && a[i] < 20;
                ident += match;
                npos += s > 0;
                auto add = [&](int r) {
                    tt[r][0] += s;
                    tt[r][1] += match;
                    tt[r][2] += s > 0;
                    ++tt[r][3];
                };
                if (i < t1) add(0);
                if (j < t2) add(1);
                if (i >= n - t1) add(2);
                if (j >= m - t2) add(3);
                gap = state = 0;
            } else {
                if (!gap) ++gaps;
                maxgap = std::max(maxgap, ++gap);
                if (state == 2) {
                    --i;
                    state = cell & 4 ? 2 : 0;
                } else {
                    --j;
                    state = cell & 8 ? 3 : 0;
                }
            }
        }
        if (global) {
            maxgap = std::max(maxgap, std::max(i, j));
            i = j = 0;
        }
        stats[0] = best;
        stats[1] = ident;
        stats[2] = x - i;
        stats[3] = y - j;
        stats[4] = paired;
        stats[5] = i;
        stats[6] = j;
        stats[7] = n - x;
        stats[8] = m - y;
        stats[9] = npos;
        stats[10] = gaps;
        stats[11] = maxgap;
        for (int r = 0; r < 4; ++r)
            for (int k = 0; k < 4; ++k) stats[12 + 4 * r + k] = tt[r][k];
    }
};
} // namespace

extern "C" int ck_fields() { return METRICS; }

// An uncomputed pair gets 255, so it goes to full precision unconditionally.
extern "C" int ck_local_scores(const byte *seq, const int64_t *offset, const int *len, int n,
                               const int8_t *matrix, const Pair *pairs, int count, int threads,
                               byte *out) {
    std::fill_n(out, count, byte(255));
#if defined(CK_AVX)
    if (!__builtin_cpu_supports("avx2")) return 0;
    Database db{seq, offset, len, matrix, n};
    std::atomic<bool> failed(false);
    struct Job {
        int start, count;
    };
    std::vector<Job> jobs;
    try {
        for (int k = 0; k < count;) {
            int i = pairs[k].first, m0 = len[pairs[k].second], width = 1;
            while (width < 32 && k + width < count && pairs[k + width].first == i) {
                int m = len[pairs[k + width].second];
                if (m < len[pairs[k + width - 1].second] || m > m0 * 1.4) break;
                ++width;
            }
            if (width >= 10) jobs.push_back({k, width});
            k += width;
        }
    } catch (...) {
        return -1;
    }
#pragma omp parallel num_threads(threads)
    {
        Workspace work;
#pragma omp for schedule(dynamic, 4)
        for (int j = 0; j < int(jobs.size()); ++j) {
            if (failed) continue;
            auto [start, width] = jobs[j];
            try {
                work.screen(db, pairs + start, width, out + start);
            } catch (...) {
                failed = true;
            }
        }
    }
    if (failed) return -1;
#endif
    return 0;
}

extern "C" int ck_align(const byte *seq, const int64_t *offset, const int *len, int n,
                        const int8_t *matrix, const Pair *pairs, int count, int threads, int mode,
                        int *out) {
    Database db{seq, offset, len, matrix, n};
    std::atomic<bool> failed(false);
    struct Job {
        int start, count;
        bool mixed;
    };
    std::vector<Job> jobs;
    bool use_avx = false;
#if defined(CK_AVX)
    use_avx = __builtin_cpu_supports("avx2");
#endif
    try {
        for (int k = 0; k < count;) {
            int width = 1;
            bool mixed = false;
            if (use_avx) {
                int i = pairs[k].first, m0 = len[pairs[k].second];
                while (width < 16 && k + width < count && pairs[k + width].first == i) {
                    int m = len[pairs[k + width].second];
                    if (m < m0 || m < len[pairs[k + width - 1].second] || m > m0 * 1.35 ||
                        len[i] > 2600 || m > 3500 || int64_t(m) * len[i] > 4000000)
                        break;
                    ++width;
                }
                // Sparse proposals often yield just one to four alignments
                // per query. Combine consecutive pairs of similar dimensions.
                if (width < 8 && len[i] <= 2600 && m0 <= 3500 && int64_t(len[i]) * m0 <= 4000000) {
                    int nmin = len[i], nmax = nmin, mmin = m0, mmax = mmin;
                    int lanes = 1;
                    while (lanes < 16 && k + lanes < count) {
                        int q = len[pairs[k + lanes].first], b = len[pairs[k + lanes].second];
                        nmin = std::min(q, nmin);
                        nmax = std::max(q, nmax);
                        mmin = std::min(b, mmin);
                        mmax = std::max(b, mmax);
                        if (nmax > 2600 || mmax > 3500 || int64_t(nmax) * mmax > 4000000 ||
                            nmax > nmin * 1.25 || mmax > mmin * 1.35)
                            break;
                        ++lanes;
                    }
                    if (lanes >= 8 && lanes > width + 2) {
                        mixed = true;
                        width = lanes;
                    }
                }
                if (width < 5) width = 1;
            }
            jobs.push_back({k, width, mixed});
            k += width;
        }
    } catch (...) {
        return -1;
    }
#pragma omp parallel num_threads(threads)
    {
        Workspace work;
#pragma omp for schedule(dynamic, 4)
        for (int64_t k = 0; k < int64_t(jobs.size()); ++k) {
            if (failed) continue;
            try {
                int idx = jobs[k].start;
#if defined(CK_AVX)
                if (jobs[k].mixed)
                    work.batch<true>(db, pairs + idx, jobs[k].count, out + int64_t(idx) * METRICS,
                                     mode);
                else if (jobs[k].count > 1)
                    work.batch<false>(db, pairs + idx, jobs[k].count, out + int64_t(idx) * METRICS,
                                      mode);
                else
#endif
                    work.align(db, pairs[idx], out + int64_t(idx) * METRICS, mode);
            } catch (...) {
                failed = true;
            }
        }
    }
    return failed ? -1 : 0;
}

#ifdef CK_PYEXT
// Installation through setuptools builds a standard optional extension.
// The bulk operations above use the same C ABI in wheels and local builds.
static PyModuleDef links_module = {PyModuleDef_HEAD_INIT,
                                   "_links",
                                   "Native ClustKIT protein search.",
                                   -1,
                                   nullptr,
                                   nullptr,
                                   nullptr,
                                   nullptr,
                                   nullptr};
PyMODINIT_FUNC PyInit__links() { return PyModule_Create(&links_module); }
#endif
