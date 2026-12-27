"""Numerical reference checks for local and global alignment and filtering."""

import numpy as np
import pytest
from Bio import Align
from Bio.Align import substitution_matrices

from clustkit import pairwise as pw
from clustkit.io import encode_sequence, read_sequences
from clustkit.substitution import BLOSUM62


def dataset(tmp_path, *sequences):
    path = tmp_path / "align.fa"
    path.write_text("".join(f">p{i}\n{seq}\n" for i, seq in enumerate(sequences)))
    return read_sequences(path, "protein")


@pytest.mark.parametrize("left,right,band", [
    ("ACDEFGHIKL", "TTACDEFGHIKLTT", 0),
    ("ACDEFGHIKL", "ACDEFPPGHIKL", 0),
    ("ACDEFGHIKL", "ACDKFGHIKL", 0),
    ("ACDEFGHIKLMNPQRSTVWY" * 3, "ACDEFGHIKLMNPQRSTVWY" * 3, 4),
    ("AAAA", "WWWW", 0),
])
def test_affine_scores_against_biopython(left, right, band):
    x, y = (encode_sequence(seq, "protein") for seq in (left, right))
    args = (x, len(x), y, len(y), band)
    ref = Align.PairwiseAligner()
    ref.substitution_matrix = substitution_matrices.load("BLOSUM62")
    ref.open_gap_score = -11
    ref.extend_gap_score = -1
    for mode, align in (("global", pw._nw_identity_and_score), ("local", pw._sw_identity_and_score)):
        ref.mode = mode
        identity, score = align(*args, 0.0, BLOSUM62)
        assert score == ref.score(left, right)
        if mode == "local" and score == 0:
            assert identity == 0
            assert pw._sw_identity_score_spans(*args, BLOSUM62) == (0,) * 6
            continue
        alignment = ref.align(left, right)[0]
        matches = alignment.counts().identities
        assert identity == pytest.approx(matches / min(len(left), len(right)))
        if mode == "local":
            spans = alignment.coordinates[:, -1] - alignment.coordinates[:, 0]
            result = pw._sw_identity_score_spans(*args, BLOSUM62)
            assert result[:2] == (identity, score)
            assert result[2:5] == (*spans, matches)
            assert result[5] == spans.sum() - alignment.shape[1]
    if left == right:
        assert pw._nw_identity(*args, 1.0) == 1.0


def test_empty_sequence_never_produces_a_hit(tmp_path):
    ds = dataset(tmp_path, "", "ACDE")
    x, y = (rec.encoded for rec in ds.records)
    args = (x, 0, y, len(y), 10)
    assert pw._nw_identity(*args, 0.5) == 0.0
    assert pw._nw_identity_and_score(*args, 0.5, BLOSUM62) == (0, 0)
    assert pw._sw_identity_and_score(*args, 0.5, BLOSUM62) == (0, 0)
    assert pw._sw_identity_score_spans(*args, BLOSUM62) == (0,) * 6
    pairs = np.array([[0, 1], [1, 0]], dtype=np.int32)
    args = (pairs, ds.flat_sequences, ds.offsets, ds.lengths)
    for outputs in (
        pw._batch_sw_compact_scored(*args, 0.5, 10, BLOSUM62),
        pw._batch_sw_compact_spans(*args, 10, BLOSUM62),
    ):
        for values in outputs:
            np.testing.assert_array_equal(values, [0, 0])


def test_global_paths_agree_on_band_limits_length_and_pair_order(tmp_path):
    ds = dataset(tmp_path, "ACDEFG", "ACDEFGH", "ACDEFGHHH", "A", "WWWWWW")
    pairs = np.array([[0, 1], [1, 0], [0, 2], [0, 3], [0, 4]], dtype=np.int32)
    compact = (pairs, ds.flat_sequences, ds.offsets, ds.lengths, 0.6, 2)
    plain = pw._batch_align(pairs, ds.encoded_sequences, ds.lengths, 0.6, 2)
    scored = pw._batch_align_compact_scored(*compact, BLOSUM62)
    # Reject a gap wider than the band, an extreme length ratio and a mismatch.
    for result in (plain, pw._batch_align_compact(*compact), scored):
        np.testing.assert_array_equal(result[0], [1, 1, 0, 0, 0])
        np.testing.assert_array_equal(result[-1], [True, True, False, False, False])
    assert scored[1][0] == scored[1][1] > 0


def test_ungapped_prefilter_checks_both_ends_and_center(tmp_path):
    ds = dataset(tmp_path, "WWW", "AAWWWAA", "AAAAWWW", "AAAAAAA")
    pairs = np.array([[1, 0], [0, 2], [0, 3]], dtype=np.int32)
    keep = pw._batch_ungapped_prefilter(
        pairs, ds.flat_sequences, ds.offsets, ds.lengths, BLOSUM62, 33
    )
    np.testing.assert_array_equal(keep, [True, True, False])
    a, b = encode_sequence("AAWXW", "protein"), encode_sequence("WWW", "protein")
    assert pw._ungapped_diag_score(a, len(a), b, len(b), -2, BLOSUM62) == 11 - 4 + 11
    assert pw._ungapped_diag_score(a, len(a), b, len(b), 3, BLOSUM62) == 0


def test_sketch_prefilter_keeps_hints_aligned_after_sorting(tmp_path, monkeypatch):
    if not pw._load_c_sw()[1]:
        pytest.skip("Checking diagonal hints requires the C alignment extension")
    align = pw._batch_sw_c_ext
    observed = []

    def check_hints(*args, **kwargs):
        observed.append(kwargs["diag_hints"].tolist())
        return align(*args, **kwargs)

    monkeypatch.setattr(pw, "_batch_sw_c_ext", check_hints)
    ds = dataset(tmp_path, "ACDEFG", "ACDEFG", "WWWWWW", "ACDEFG")
    pairs = np.array([[1, 3], [0, 2], [0, 1]], dtype=np.int32)
    sketches = np.array([[1, 2], [1, 2], [3, 4], [1, 2]], dtype=np.uint64)
    for batch in (pairs, pairs[1:2]):
        kept, sims = pw.compute_pairwise_alignment(
            batch, ds.encoded_sequences, ds.lengths, 0.8, sketches=sketches,
            flat_sequences=ds.flat_sequences, offsets=ds.offsets,
            use_sw=True, use_c_sw=True, n_threads=1,
            diag_hints=np.array([-1, 4, 1] if len(batch) == 3 else [4]),
        )
        expected = [[0, 1], [1, 3]] if len(batch) == 3 else []
        assert kept.tolist() == expected
        np.testing.assert_array_equal(sims, np.ones(len(expected)))
    assert observed == [[1, -1]]


def test_jaccard_sampling_keeps_expensive_filter_only_when_useful():
    sketches = np.array([[1, 2], [1, 2], [5, 6]], dtype=np.uint64)
    hits = np.tile(np.array([[0, 1]], dtype=np.int32), (2001, 1))
    assert pw._jaccard_prefilter(hits, sketches, 0.9) is None
    hits[::2, 1] = 2
    keep = pw._jaccard_prefilter(hits, sketches, 0.9)
    np.testing.assert_array_equal(keep, hits[:, 1] == 1)
    assert pw._jaccard_prefilter(hits[:0], sketches, 0.9).size == 0
    sentinel = np.full(3, np.iinfo(np.uint64).max, dtype=np.uint64)
    assert pw.jaccard_from_sketches(sentinel, sentinel) == 0


def test_global_refinement_rechecks_only_borderline_hits(tmp_path):
    ds = dataset(tmp_path, "ACDEFGHI", "ACDEFGHI", "WWWWWWWW", "ACDEFGHK")
    pairs = np.array([[0, 1], [0, 2], [0, 3]], dtype=np.int32)
    local = np.array([0.99, 0.81, 0.82], dtype=np.float32)
    kwargs = dict(
        threshold=0.8, refine_global_margin=0.1, flat_sequences=ds.flat_sequences,
        offsets=ds.offsets, lengths=ds.lengths, band_width=10,
    )
    kept, values = pw._refine_borderline_sw_hits(pairs, local, **kwargs)
    assert kept.tolist() == [[0, 1], [0, 3]]
    np.testing.assert_allclose(values, [0.99, 7 / 8])
    np.testing.assert_allclose(local, [0.99, 0.81, 0.82])
    _, high = pw._refine_borderline_sw_hits(pairs[:1], local[:1], **kwargs)
    np.testing.assert_allclose(high, [0.99])


def test_unknown_residue_penalty_and_sw_spans_in_either_order(tmp_path):
    ds = dataset(tmp_path, "WXW", "WAW", "PWAWP")
    left, right = [record.encoded for record in ds.records[:2]]
    # Two W matches at 11 each and one unknown residue at -4.
    for align in (pw._nw_identity_and_score, pw._sw_identity_and_score):
        identity, score = align(left, 3, right, 3, 10, 0.0, BLOSUM62)
        assert score == 18
        assert identity == pytest.approx(2 / 3)
    pairs = np.array([[0, 2], [2, 0]], dtype=np.int32)
    sims, scores, short, long, matches, columns = pw._batch_sw_compact_spans(
        pairs, ds.flat_sequences, ds.offsets, ds.lengths, 10, BLOSUM62,
    )
    np.testing.assert_allclose(sims, [2 / 3, 2 / 3])
    np.testing.assert_array_equal(scores, [18, 18])
    np.testing.assert_array_equal(matches, [2, 2])
    for spans in (short, long, columns):
        np.testing.assert_array_equal(spans, [3, 3])
