"""Tests for k-mer index candidate generation and the short-sequence floor."""

import numpy as np
import pytest

from clustkit.candidates import (
    KMER_MAX_CANDIDATES,
    _length_compatible_short_pairs,
    _pack_upper_triangle,
    clustering_candidates,
    kmer_candidate_profile,
    kmer_index_candidates,
    short_sequence_floor,
)
from clustkit.io import read_sequences


ALPHABET = "ACDEFGHIKLMNPQRSTVWY"


def _mutate(seq, rng, fraction):
    residues = list(seq)
    positions = rng.choice(len(seq), size=max(1, int(round(fraction * len(seq)))), replace=False)
    for pos in positions:
        choices = ALPHABET.replace(residues[pos], "")
        residues[pos] = choices[rng.integers(len(choices))]
    return "".join(residues)


@pytest.fixture
def family_fasta(tmp_path):
    """Six families of 4 sequences at ~85% identity plus unrelated singletons."""
    rng = np.random.default_rng(12)
    records = []
    truth = {}
    for family in range(6):
        base = "".join(ALPHABET[i] for i in rng.integers(0, 20, size=180))
        for member in range(4):
            name = f"fam{family}_m{member}"
            records.append((name, _mutate(base, rng, 0.15)))
            truth[name] = family
    for single in range(5):
        name = f"single{single}"
        records.append((name, "".join(ALPHABET[i] for i in rng.integers(0, 20, size=150))))
        truth[name] = 100 + single
    path = tmp_path / "families.fasta"
    with path.open("w") as handle:
        for name, seq in records:
            handle.write(f">{name}\n{seq}\n")
    return path, truth


def _packed_truth_pairs(dataset, truth):
    ids = list(dataset.ids)
    pairs = []
    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            if truth[ids[i]] == truth[ids[j]]:
                pairs.append((i, j))
    return _pack_upper_triangle(np.array(pairs, dtype=np.int64), dataset.num_sequences)


class TestProfiles:
    def test_profile_is_threshold_aware(self):
        assert kmer_candidate_profile(0.9)[:2] == ("full", 5)
        assert kmer_candidate_profile(0.7)[:2] == ("full", 5)
        assert kmer_candidate_profile(0.5)[:2] == ("reduced9", 5)
        assert kmer_candidate_profile(0.3)[:2] == ("reduced9", 4)

    def test_short_floor_depends_on_mode_and_threshold(self):
        assert short_sequence_floor(0.3, "balanced") > short_sequence_floor(0.5, "balanced")
        assert short_sequence_floor(0.9, "balanced") == 0
        assert short_sequence_floor(0.3, "accurate") >= short_sequence_floor(0.3, "balanced")
        assert short_sequence_floor(0.3, "fast") == 0
        assert KMER_MAX_CANDIDATES["accurate"] > KMER_MAX_CANDIDATES["balanced"] > KMER_MAX_CANDIDATES["fast"]


class TestShortFloor:
    def test_pairs_only_for_short_and_length_compatible(self):
        lengths = np.array([30, 35, 60, 200, 500], dtype=np.int32)
        packed = _length_compatible_short_pairs(lengths, short_length=40, min_length_ratio=0.64)
        pairs = {(int(p // 5), int(p % 5)) for p in np.unique(packed)}
        # 30 pairs with 35 (ratio 0.86); 30 vs 60 has ratio 0.5 -> excluded
        assert (0, 1) in pairs
        assert (0, 2) not in pairs
        assert all(a in (0, 1) or b in (0, 1) for a, b in pairs)

    def test_no_ratio_limit_pairs_short_with_everything(self):
        lengths = np.array([30, 300, 3000], dtype=np.int32)
        packed = np.unique(_length_compatible_short_pairs(lengths, 40, 0.0))
        assert len(packed) == 2

    def test_disabled_floor(self):
        lengths = np.array([30, 35], dtype=np.int32)
        assert len(_length_compatible_short_pairs(lengths, 0, 0.64)) == 0


class TestKmerIndexCandidates:
    @pytest.mark.parametrize("threshold", [0.3, 0.5, 0.7, 0.9])
    def test_recovers_family_pairs(self, family_fasta, threshold):
        path, truth = family_fasta
        dataset = read_sequences(path, "protein")
        pairs = kmer_index_candidates(dataset, threshold=threshold, min_length_ratio=0.64)
        assert pairs.dtype == np.int32
        assert np.all(pairs[:, 0] < pairs[:, 1])
        packed = _pack_upper_triangle(pairs.astype(np.int64), dataset.num_sequences)
        assert len(np.unique(packed)) == len(packed)
        truth_pairs = _packed_truth_pairs(dataset, truth)
        assert np.isin(truth_pairs, packed).all()

    def test_length_ratio_prefilter_removes_incompatible_pairs(self, tmp_path):
        rng = np.random.default_rng(3)
        base = "".join(ALPHABET[i] for i in rng.integers(0, 20, size=400))
        fragment = base[:120]
        path = tmp_path / "frag.fasta"
        path.write_text(f">full\n{base}\n>frag\n{fragment}\n>copy\n{_mutate(base, rng, 0.05)}\n")
        dataset = read_sequences(path, "protein")
        with_ratio = kmer_index_candidates(dataset, threshold=0.9, min_length_ratio=0.64, short_length=0)
        without_ratio = kmer_index_candidates(dataset, threshold=0.9, min_length_ratio=0.0, short_length=0)
        assert [0, 2] in with_ratio.tolist()
        assert [0, 1] not in with_ratio.tolist()
        assert [0, 1] in without_ratio.tolist()

    def test_dispatch_through_clustering_candidates(self, family_fasta):
        path, truth = family_fasta
        dataset = read_sequences(path, "protein")
        pairs = clustering_candidates(
            dataset, None, threshold=0.5, sensitivity="medium", mode="protein",
            k_lsh=3, strategy="kmer",
        )
        assert len(pairs) > 0
        with pytest.raises(ValueError):
            clustering_candidates(
                dataset, None, threshold=0.5, sensitivity="medium", mode="protein",
                k_lsh=3, strategy="lsh",
            )

    def test_single_sequence(self, tmp_path):
        path = tmp_path / "one.fasta"
        path.write_text(">a\nMKTAYIAKQRQISFVKSHFSRQ\n")
        dataset = read_sequences(path, "protein")
        assert kmer_index_candidates(dataset, threshold=0.5).shape == (0, 2)


class TestCandidateExtension:
    """Candidates beyond the base budget are kept only with strong diagonal k-mer evidence."""

    @staticmethod
    def _dataset(sequences):
        import tempfile, os
        from clustkit.io import read_sequences
        fd, path = tempfile.mkstemp(suffix=".fasta"); os.close(fd)
        with open(path, "w") as fh:
            for i, s in enumerate(sequences):
                fh.write(f">s{i}\n{s}\n")
        ds = read_sequences(path, "protein"); os.unlink(path); return ds

    def test_dense_family_exceeds_base_budget_with_extension(self):
        import numpy as np
        from clustkit.candidates import kmer_index_candidates
        rng = np.random.default_rng(7); alphabet = np.array(list("ACDEFGHIKLMNPQRSTVWY"))
        base = rng.choice(alphabet, 300)
        seqs = []
        for _ in range(400):  # 400 variants at ~90% identity: every query has ~399 true neighbours
            s = base.copy(); pos = rng.choice(300, 30, replace=False); s[pos] = rng.choice(alphabet, 30); seqs.append("".join(s))
        ds = self._dataset(seqs)
        capped = kmer_index_candidates(ds, threshold=0.5, max_cands_per_query=64, extended_cands_per_query=64)
        extended = kmer_index_candidates(ds, threshold=0.5, max_cands_per_query=64, extended_cands_per_query=1024, extension_min_hits=8)
        # a pair is kept when either side proposes it, so the capped set holds at most 400 * 64 pairs
        assert len(capped) <= 400 * 64
        # with the extension nearly all 400 * 399 / 2 = 79,800 true pairs are proposed
        assert len(extended) > 60000
        assert set(map(tuple, capped.tolist())) <= set(map(tuple, extended.tolist()))

    def test_extension_keeps_only_candidates_with_enough_hits(self, monkeypatch):
        """Logic test with a stand-in kernel: ranks beyond the base budget survive only at >= the floor."""
        import numpy as np
        import clustkit.candidates as cand
        from clustkit.candidates import _score_self_index_subset

        class DS:
            num_sequences = 4
            offsets = np.array([0, 10, 20, 30], dtype=np.int64)
            lengths = np.array([10, 10, 10, 10], dtype=np.int32)
            flat_sequences = np.zeros(40, dtype=np.uint8)

        def fake_kernel(flat, q_offsets, q_lengths, k, alpha_size, ko, ke, kf, ft, n, mt, md, dbw, max_cands, topk, out_t, out_c, out_s):
            # query 0 proposes targets 1, 2, 3 with scores 50, 9, 3; the others propose nothing
            out_c[:] = 0
            out_t[0, :3] = [1, 2, 3]; out_s[0, :3] = [50, 9, 3]; out_c[0] = 3

        monkeypatch.setattr(cand, "_batch_score_queries_with_scores", fake_kernel)
        dummy = np.zeros(1, dtype=np.int64)
        packed = _score_self_index_subset(
            DS(), np.arange(4, dtype=np.int64), dummy, dummy, np.ones(1, dtype=np.int32), k=5, alpha_size=9,
            max_cands_per_query=1, phase_a_topk=10, freq_percentile=99.9, min_total_hits=1, min_diag_hits=1,
            diag_bin_width=10, query_flat=DS.flat_sequences, extended_cands_per_query=8, extension_min_hits=8,
        )
        pairs = set(map(tuple, cand._unpack_upper_triangle(np.unique(packed), 4).tolist()))
        assert pairs == {(0, 1), (0, 2)}  # rank 1 kept by budget, rank 2 kept by the floor, rank 3 (3 hits) dropped

    def test_defaults_are_recorded_and_exposed(self):
        from clustkit.candidates import KMER_EXTENDED_CANDIDATES, KMER_FREQ_PERCENTILE, KMER_MAX_CANDIDATES, kmer_candidate_profile
        assert KMER_EXTENDED_CANDIDATES["balanced"] > KMER_MAX_CANDIDATES["balanced"]
        assert KMER_FREQ_PERCENTILE == 99.9
        assert kmer_candidate_profile(0.7)[4] == 8 and kmer_candidate_profile(0.5)[4] == 8 and kmer_candidate_profile(0.3)[4] is None

    def test_no_extension_below_half_identity_by_default(self):
        import numpy as np
        from clustkit.candidates import kmer_index_candidates
        rng = np.random.default_rng(7); alphabet = np.array(list("ACDEFGHIKLMNPQRSTVWY"))
        base = rng.choice(alphabet, 300); seqs = []
        for _ in range(400):
            s = base.copy(); pos = rng.choice(300, 30, replace=False); s[pos] = rng.choice(alphabet, 30); seqs.append("".join(s))
        ds = self._dataset(seqs)
        default = kmer_index_candidates(ds, threshold=0.3, max_cands_per_query=64, short_length=0)
        forced = kmer_index_candidates(ds, threshold=0.3, max_cands_per_query=64, short_length=0, extended_cands_per_query=1024, extension_min_hits=16)
        assert len(default) <= 400 * 64 < len(forced)

    def test_pipeline_passes_profile_resolution_through(self, monkeypatch, tmp_path):
        """Regression: the pipeline must not hand a concrete ceiling to the candidate function, or the
        per-threshold profile (no extension below 50%) is bypassed."""
        import json
        import numpy as np
        import clustkit.pipeline as pl
        from clustkit.pipeline import _candidate_settings
        for t in (0.3, 0.5, 0.7):
            cand = _candidate_settings({"clustering_mode": "balanced", "mode": "protein", "threshold": t}, t, "align")
            assert cand["kmer_ext_cands"] is None and cand["kmer_ext_min_hits"] is None
        captured = {}
        real = pl.clustering_candidates
        def spy(dataset, sketches, **kw):
            captured.update(kw); return real(dataset, sketches, **kw)
        monkeypatch.setattr(pl, "clustering_candidates", spy)
        rng = np.random.default_rng(3); alphabet = np.array(list("ACDEFGHIKLMNPQRSTVWY"))
        fasta = tmp_path / "in.fasta"
        fasta.write_text("".join(f">s{i}\n{''.join(rng.choice(alphabet, 120))}\n" for i in range(40)))
        for t, expect_ext in ((0.3, "256"), (0.5, "1024")):
            out = tmp_path / f"o{t}"
            pl.run_pipeline({"input": fasta, "output": out, "threshold": t, "clustering_mode": "balanced", "mode": "protein", "alignment": "align", "sketch_size": 128, "kmer_size": 5, "sensitivity": "medium", "cluster_method": "auto", "representative": "longest", "device": "cpu", "threads": 1, "format": "tsv"})
            assert captured["kmer_ext_cands"] is None
            params = json.loads((out / "run_info.json").read_text())["parameters"]
            assert params["kmer_ext_cands"] == expect_ext, (t, params["kmer_ext_cands"])
