"""Optional parity tests on physical CUDA devices. CPU CI keeps these paths in scope."""

from itertools import combinations

import numpy as np
import pytest

from clustkit.io import read_sequences
from clustkit.lsh import lsh_candidates
from clustkit.pairwise import compute_pairwise_alignment, compute_pairwise_jaccard
from clustkit.sketch import compute_sketches
from clustkit.utils import gpu_available, to_cpu, to_gpu


@pytest.fixture(scope="module")
def gpu_count():
    cp = pytest.importorskip("cupy")
    try:
        count = cp.cuda.runtime.getDeviceCount()
    except cp.cuda.runtime.CUDARuntimeError as exc:
        pytest.skip(str(exc))
    if not count:
        pytest.skip("No CUDA devices available")
    assert gpu_available()
    return count


def test_gpu_sketch_bucket_and_jaccard_agreement(gpu_count, synthetic_fasta_path):
    dataset = read_sequences(synthetic_fasta_path, "protein")
    args = dataset.encoded_sequences, dataset.lengths, 3, 32, "protein"
    cpu = compute_sketches(*args, device="cpu")
    gpu = compute_sketches(*args, device="0")
    np.testing.assert_array_equal(gpu, cpu)
    np.testing.assert_array_equal(to_cpu(to_gpu(cpu)), cpu)
    np.testing.assert_array_equal(to_cpu(cpu), cpu)
    cpu_pairs = lsh_candidates(cpu, 12, 1)
    gpu_pairs = lsh_candidates(gpu, 12, 1, device="0")
    np.testing.assert_array_equal(gpu_pairs, cpu_pairs)
    assert len(gpu_pairs) > 0
    all_pairs = np.array(list(combinations(range(dataset.num_sequences), 2)), dtype=np.int32)
    expected = compute_pairwise_jaccard(all_pairs, cpu, 0.25)
    actual = compute_pairwise_jaccard(all_pairs, gpu, 0.25, device="0")
    np.testing.assert_array_equal(actual[0], expected[0])
    np.testing.assert_allclose(actual[1], expected[1])


@pytest.mark.parametrize("device", ["0", "0,1"])
@pytest.mark.parametrize("threshold", [0.8, 1.0])
def test_cuda_alignment_matches_cpu(gpu_count, synthetic_fasta_path, device, threshold):
    if gpu_count < len(device.split(",")):
        pytest.skip("Two CUDA devices required")
    dataset = read_sequences(synthetic_fasta_path, "protein")
    pairs = np.array([[0, 1], [1, 4], [3, 4], [3, 5], [1, 2]], dtype=np.int32)
    args = pairs, dataset.encoded_sequences, dataset.lengths, threshold
    expected, scores = compute_pairwise_alignment(
        *args, use_sw=True, min_coverage=0.8,
        flat_sequences=dataset.flat_sequences, offsets=dataset.offsets,
    )
    actual, actual_scores = compute_pairwise_alignment(
        *args, use_sw=True, device=device, min_coverage=0.8
    )
    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype == np.int32
    assert actual_scores.dtype == scores.dtype == np.float32
    assert actual_scores.shape == scores.shape
    # GPU batches can be reordered by sequence length.
    expected_by_pair = dict(zip(map(tuple, expected), scores))
    assert set(map(tuple, actual)) == set(expected_by_pair)
    for pair, score in zip(actual, actual_scores):
        assert score == pytest.approx(expected_by_pair[tuple(pair)])
