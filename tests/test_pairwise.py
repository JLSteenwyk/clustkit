"""Tests for Phase 3: Pairwise similarity computation."""

import numpy as np
import pytest

from clustkit.io import encode_sequence, read_sequences
from clustkit.pairwise import (
    compute_pairwise_alignment,
    compute_pairwise_jaccard,
    jaccard_from_sketches,
)


class TestJaccardFromSketches:
    def test_identical_sketches(self):
        sketch = np.array([1, 2, 3, 4, 5], dtype=np.uint64)
        assert jaccard_from_sketches(sketch, sketch) == 1.0

    def test_disjoint_sketches(self):
        a = np.array([1, 2, 3, 4, 5], dtype=np.uint64)
        b = np.array([6, 7, 8, 9, 10], dtype=np.uint64)
        assert jaccard_from_sketches(a, b) == 0.0

    def test_partial_overlap(self):
        a = np.array([1, 2, 3, 4, 5], dtype=np.uint64)
        b = np.array([1, 2, 6, 7, 8], dtype=np.uint64)
        sim = jaccard_from_sketches(a, b)
        assert 0.0 < sim < 1.0

    def test_padded_sketches(self):
        max_val = np.iinfo(np.uint64).max
        a = np.array([1, 2, 3, max_val, max_val], dtype=np.uint64)
        b = np.array([1, 2, 4, max_val, max_val], dtype=np.uint64)
        sim = jaccard_from_sketches(a, b)
        assert 0.0 < sim < 1.0


class TestComputePairwiseJaccard:
    def test_filters_below_threshold(self):
        sketches = np.array(
            [
                [1, 2, 3, 4, 5],
                [1, 2, 3, 4, 5],  # identical to 0
                [6, 7, 8, 9, 10],  # completely different
            ],
            dtype=np.uint64,
        )
        pairs = np.array([[0, 1], [0, 2]], dtype=np.int32)
        filtered, sims = compute_pairwise_jaccard(pairs, sketches, threshold=0.5)
        assert len(filtered) == 1  # only (0,1) passes
        assert filtered[0, 0] == 0 and filtered[0, 1] == 1
        assert sims[0] == 1.0

    def test_empty_pairs(self):
        sketches = np.array([[1, 2, 3]], dtype=np.uint64)
        pairs = np.empty((0, 2), dtype=np.int32)
        filtered, sims = compute_pairwise_jaccard(pairs, sketches, threshold=0.5)
        assert len(filtered) == 0
        assert len(sims) == 0

    def test_all_pairs_below_threshold(self):
        sketches = np.array(
            [[1, 2, 3, 4, 5], [6, 7, 8, 9, 10]],
            dtype=np.uint64,
        )
        pairs = np.array([[0, 1]], dtype=np.int32)
        filtered, sims = compute_pairwise_jaccard(pairs, sketches, threshold=0.5)
        assert len(filtered) == 0


class TestNucleotideAlignment:
    """Verify NW alignment works correctly for nucleotide-encoded sequences."""

    def test_identical_nucleotide_sequences(self):
        seq = "ATGCTAGCTAGCATGCTAGCTAGCATGCTAGCTAGCATGCTAGCTAGC"
        enc = encode_sequence(seq, "nucleotide")
        # Pad into a 2-sequence matrix
        n = len(enc)
        seqs = np.zeros((2, n), dtype=np.uint8)
        seqs[0] = enc
        seqs[1] = enc
        lengths = np.array([n, n], dtype=np.int32)
        pairs = np.array([[0, 1]], dtype=np.int32)

        filtered, identities = compute_pairwise_alignment(
            pairs, seqs, lengths, threshold=0.5, band_width=0
        )
        assert len(filtered) == 1
        assert identities[0] == pytest.approx(1.0)

    def test_similar_nucleotide_sequences(self):
        seq_a = "ATGCTAGCTAGCATGCTAGCTAGCATGCTAGCTAGCATGCTAGCTAGC"
        # ~10% mutations (5 out of 47)
        seq_b = "ATGCTCGCTAGCATGCTTGCTAGCATGCTAGCTAGCATGCTAGCTTGC"
        enc_a = encode_sequence(seq_a, "nucleotide")
        enc_b = encode_sequence(seq_b, "nucleotide")

        n = max(len(enc_a), len(enc_b))
        seqs = np.full((2, n), 4, dtype=np.uint8)  # pad with unknown=4
        seqs[0, :len(enc_a)] = enc_a
        seqs[1, :len(enc_b)] = enc_b
        lengths = np.array([len(enc_a), len(enc_b)], dtype=np.int32)
        pairs = np.array([[0, 1]], dtype=np.int32)

        filtered, identities = compute_pairwise_alignment(
            pairs, seqs, lengths, threshold=0.5, band_width=0
        )
        assert len(filtered) == 1
        # Identity should be high but not 1.0
        assert 0.8 < identities[0] < 1.0

    def test_dissimilar_nucleotide_sequences(self):
        seq_a = "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
        seq_b = "CCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCC"
        enc_a = encode_sequence(seq_a, "nucleotide")
        enc_b = encode_sequence(seq_b, "nucleotide")

        n = max(len(enc_a), len(enc_b))
        seqs = np.full((2, n), 4, dtype=np.uint8)
        seqs[0, :len(enc_a)] = enc_a
        seqs[1, :len(enc_b)] = enc_b
        lengths = np.array([len(enc_a), len(enc_b)], dtype=np.int32)
        pairs = np.array([[0, 1]], dtype=np.int32)

        filtered, identities = compute_pairwise_alignment(
            pairs, seqs, lengths, threshold=0.5, band_width=0
        )
        # All mismatches, should be filtered out at threshold 0.5
        assert len(filtered) == 0

    def test_nucleotide_alignment_from_dataset(self, synthetic_nt_fasta_path):
        dataset = read_sequences(synthetic_nt_fasta_path, "nucleotide")
        # Compare nseq1 (idx 0) with nseq2 (idx 1) - same cluster, ~90% identity
        pairs = np.array([[0, 1]], dtype=np.int32)
        filtered, identities = compute_pairwise_alignment(
            pairs,
            dataset.encoded_sequences,
            dataset.lengths,
            threshold=0.5,
            band_width=0,
        )
        assert len(filtered) == 1
        assert identities[0] >= 0.85  # ~90% identity expected


class TestCoverageAwareAcceptance:
    """Coverage-aware acceptance across the SW backends."""

    ALPHABET = "ACDEFGHIKLMNPQRSTVWY"

    def _dataset(self, tmp_path, records):
        path = tmp_path / "cov.fasta"
        path.write_text("".join(f">{name}\n{seq}\n" for name, seq in records))
        return read_sequences(path, "protein")

    def _random_protein(self, rng, length):
        return "".join(self.ALPHABET[i] for i in rng.integers(0, 20, size=length))

    def test_coverage_mask_modes(self):
        from clustkit.pairwise import _coverage_mask

        span_short = np.array([100, 100, 50], dtype=np.int32)
        span_long = np.array([100, 150, 50], dtype=np.int32)
        len_short = np.array([100, 100, 100], dtype=np.int32)
        len_long = np.array([110, 300, 100], dtype=np.int32)
        both = _coverage_mask(span_short, span_long, len_short, len_long, 0.8, "both")
        shorter = _coverage_mask(span_short, span_long, len_short, len_long, 0.8, "shorter")
        np.testing.assert_array_equal(both, [True, False, False])
        np.testing.assert_array_equal(shorter, [True, True, False])
        assert _coverage_mask(span_short, span_long, len_short, len_long, 0.0, "both").all()
        with pytest.raises(ValueError):
            _coverage_mask(span_short, span_long, len_short, len_long, 0.8, "longest")

    def test_numba_and_c_backends_agree_on_spans(self, tmp_path):
        from clustkit import pairwise as pw

        rng = np.random.default_rng(5)
        base = self._random_protein(rng, 160)
        mutated = list(base)
        for pos in rng.choice(160, size=30, replace=False):
            mutated[pos] = self.ALPHABET[(self.ALPHABET.index(mutated[pos]) + 1) % 20]
        records = [
            ("base", base),
            ("mut", "".join(mutated)),
            ("frag", base[20:90]),
            ("fusion", base + self._random_protein(rng, 150)),
            ("random", self._random_protein(rng, 160)),
        ]
        dataset = self._dataset(tmp_path, records)
        pairs = np.array([[0, 1], [0, 2], [0, 3], [0, 4], [1, 3]], dtype=np.int32)
        nb = pw._batch_sw_compact_spans(
            pairs, dataset.flat_sequences, dataset.offsets, dataset.lengths,
            np.int32(100), pw.BLOSUM62,
        )
        # Fragment is fully covered; its parent is not.
        assert nb[2][1] == 70 and nb[3][1] == 70
        assert nb[0][0] == pytest.approx(130 / 160, abs=0.02)
        # An ungapped identical fragment: matches == columns == span.
        assert nb[4][1] == 70 and nb[5][1] == 70
        # Column identity of the mutated full-length pair stays close to 130/160.
        assert nb[4][0] / nb[5][0] == pytest.approx(130 / 160, abs=0.03)
        _, available = pw._load_c_sw()
        if not available:
            pytest.skip("C SW extension not built")
        c = pw._batch_sw_c_ext(
            pairs, dataset.flat_sequences, dataset.offsets, dataset.lengths,
            100, pw.BLOSUM62, n_threads=1,
        )
        for nb_arr, c_arr in zip(nb, c):
            np.testing.assert_allclose(nb_arr, c_arr)

    @pytest.mark.parametrize("use_c", [False, True])
    def test_coverage_modes_change_acceptance(self, tmp_path, use_c):
        from clustkit import pairwise as pw

        if use_c and not pw._load_c_sw()[1]:
            pytest.skip("C SW extension not built")
        rng = np.random.default_rng(9)
        base = self._random_protein(rng, 200)
        records = [
            ("base", base),
            ("frag", base[:120]),                      # fragment, identical
            ("fusion", base + self._random_protein(rng, 180)),  # shared domain
            ("random", self._random_protein(rng, 200)),
        ]
        dataset = self._dataset(tmp_path, records)
        pairs = np.array([[0, 1], [0, 2], [0, 3], [1, 2]], dtype=np.int32)

        def run(min_coverage, coverage_mode, identity_mode="shorter"):
            kept, sims = compute_pairwise_alignment(
                pairs, None, dataset.lengths, 0.9, band_width=100, device="cpu",
                mode="protein", flat_sequences=dataset.flat_sequences,
                offsets=dataset.offsets, use_sw=True, use_c_sw=use_c, n_threads=1,
                min_coverage=min_coverage, coverage_mode=coverage_mode,
                identity_mode=identity_mode,
            )
            return {tuple(p) for p in kept.tolist()}

        assert run(0.0, "both") == {(0, 1), (0, 2), (1, 2)}
        assert run(0.8, "shorter") == {(0, 1), (0, 2), (1, 2)}
        assert run(0.8, "both") == set()
        assert run(0.0, "both", "alignment") == {(0, 1), (0, 2), (1, 2)}
        assert run(0.8, "both", "alignment") == set()
        # A near-identical full-length pair still passes bidirectional coverage.
        copy = list(base)
        for pos in rng.choice(200, size=10, replace=False):
            copy[pos] = self.ALPHABET[(self.ALPHABET.index(copy[pos]) + 3) % 20]
        dataset2 = self._dataset(tmp_path, [("base", base), ("copy", "".join(copy))])
        kept, sims = compute_pairwise_alignment(
            np.array([[0, 1]], dtype=np.int32), None, dataset2.lengths, 0.9,
            band_width=100, device="cpu", mode="protein",
            flat_sequences=dataset2.flat_sequences, offsets=dataset2.offsets,
            use_sw=True, use_c_sw=use_c, n_threads=1, min_coverage=0.8, coverage_mode="both",
        )
        assert len(kept) == 1 and sims[0] >= 0.9


class TestIdentityModesAndBitFloor:
    ALPHABET = "ACDEFGHIKLMNPQRSTVWY"

    def test_alignment_identity_definitions(self):
        from clustkit.pairwise import _alignment_identity, _bit_scores

        matches = np.array([90, 90], dtype=np.int32)
        columns = np.array([100, 120], dtype=np.int32)
        len_short = np.array([100, 100], dtype=np.int32)
        np.testing.assert_allclose(
            _alignment_identity(matches, columns, len_short, "alignment"), [0.9, 0.75]
        )
        np.testing.assert_allclose(
            _alignment_identity(matches, columns, len_short, "shorter"), [0.9, 0.9]
        )
        with pytest.raises(ValueError):
            _alignment_identity(matches, columns, len_short, "longer")
        bits = _bit_scores(np.array([0, 50], dtype=np.int32))
        assert bits[1] > bits[0] and bits[1] == pytest.approx((0.267 * 50 + 3.194) / 0.6931, abs=0.05)

    def test_gapped_pair_differs_between_modes(self, tmp_path):
        rng = np.random.default_rng(21)
        base = "".join(self.ALPHABET[i] for i in rng.integers(0, 20, size=200))
        # Insert a 40-residue segment in the middle: identical residues but
        # 40 gap columns, so column identity drops below 0.9 while
        # shorter-length identity stays 1.0.
        insert = "".join(self.ALPHABET[i] for i in rng.integers(0, 20, size=40))
        gapped = base[:100] + insert + base[100:]
        path = tmp_path / "gap.fasta"
        path.write_text(f">base\n{base}\n>gapped\n{gapped}\n")
        dataset = read_sequences(path, "protein")
        pairs = np.array([[0, 1]], dtype=np.int32)

        def run(identity_mode):
            kept, sims = compute_pairwise_alignment(
                pairs, None, dataset.lengths, 0.9, band_width=100, device="cpu",
                mode="protein", flat_sequences=dataset.flat_sequences,
                offsets=dataset.offsets, use_sw=True, use_c_sw=False, n_threads=1,
                min_coverage=0.8, coverage_mode="both", identity_mode=identity_mode,
            )
            return len(kept), (float(sims[0]) if len(sims) else None)

        n_short, sim_short = run("shorter")
        n_align, sim_align = run("alignment")
        assert n_short == 1 and sim_short == pytest.approx(1.0)
        assert n_align == 0  # 200 matches over 240 columns = 0.83 < 0.9

    def test_short_sequence_bit_floor(self, tmp_path):
        rng = np.random.default_rng(4)
        a = "".join(self.ALPHABET[i] for i in rng.integers(0, 20, size=30))
        # A weakly similar short pair: 10 of 30 residues identical (33%).
        b = list("".join(self.ALPHABET[i] for i in rng.integers(0, 20, size=30)))
        for pos in range(0, 30, 3):
            b[pos] = a[pos]
        path = tmp_path / "short.fasta"
        path.write_text(f">a\n{a}\n>b\n{''.join(b)}\n")
        dataset = read_sequences(path, "protein")
        pairs = np.array([[0, 1]], dtype=np.int32)
        common = dict(
            band_width=0, device="cpu", mode="protein", flat_sequences=dataset.flat_sequences,
            offsets=dataset.offsets, use_sw=True, use_c_sw=False, n_threads=1,
            min_coverage=0.0, coverage_mode="both", identity_mode="shorter",
        )
        kept_no_floor, _ = compute_pairwise_alignment(pairs, None, dataset.lengths, 0.2, **common)
        kept_floor, _ = compute_pairwise_alignment(
            pairs, None, dataset.lengths, 0.2, short_min_bits=20.0, short_bits_length=60, **common
        )
        kept_long_only, _ = compute_pairwise_alignment(
            pairs, None, dataset.lengths, 0.2, short_min_bits=20.0, short_bits_length=20, **common
        )
        assert len(kept_no_floor) == 1
        assert len(kept_floor) == 0
        assert len(kept_long_only) == 1  # floor applies only below 20 residues here
