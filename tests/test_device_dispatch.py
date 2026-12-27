"""CPU checks of device selection, scheduling and fallback behavior."""

import time
from itertools import combinations

import numpy as np
import pytest

from clustkit import lsh, sketch
from clustkit import pairwise as pw
from clustkit.io import read_sequences


@pytest.fixture
def data(tmp_path):
    seqs = ["ACDEFG", "ACDEFG", "WWWW", "AAAA", "ACDEFA", "LLLL"]
    path = tmp_path / "batch.fa"
    path.write_text("".join(f">s{i}\n{s}\n" for i, s in enumerate(seqs)))
    ds = read_sequences(path, "protein")
    pairs = np.array(list(combinations(range(len(seqs)), 2)), dtype=np.int32)
    return ds, pairs


def test_unavailable_accelerators_preserve_cpu_results(data, monkeypatch):
    ds, pairs = data
    expected = pw.compute_pairwise_alignment(
        pairs, None, ds.lengths, 0.8, use_sw=True,
        flat_sequences=ds.flat_sequences, offsets=ds.offsets,
    )

    def no_gpu(*args):
        raise RuntimeError("unavailable device")

    def no_extension(path):
        raise OSError(path)

    monkeypatch.setattr(pw, "_CUPY_AVAILABLE", True)
    monkeypatch.setattr(pw, "_compute_pairwise_alignment_gpu", no_gpu)
    monkeypatch.setattr(pw, "_c_sw_available", None)
    monkeypatch.setattr(pw, "_c_sw_lib", None)
    monkeypatch.setattr(pw.ctypes.cdll, "LoadLibrary", no_extension)
    actual = pw.compute_pairwise_alignment(
        pairs, ds.encoded_sequences, ds.lengths, 0.8, device="auto",
        use_sw=True, use_c_sw=True,
    )
    assert pw._load_c_sw() == (None, False)
    args = (pairs, ds.flat_sequences, ds.offsets, ds.lengths)
    with pytest.raises(RuntimeError, match="C SW extension not available"):
        pw._batch_sw_c(*args, 0.8, 20, pw.BLOSUM62)
    with pytest.raises(RuntimeError, match="C SW extension not available"):
        pw._batch_sw_c_ext(*args, 20, pw.BLOSUM62)
    np.testing.assert_array_equal(actual[0], expected[0])
    np.testing.assert_allclose(actual[1], expected[1])


@pytest.mark.parametrize("gpu_time,expected", [(0.95, "cpu"), (0.85, "2")])
def test_calibration_allows_for_gpu_overhead(data, monkeypatch, gpu_time, expected):
    ds, pairs = data
    # Make timing deterministic while still running the real CPU alignment.
    cpu = pw._batch_sw_c
    if not pw._load_c_sw()[1]:
        pytest.skip("The C alignment library is optional")
    elapsed = 0.0
    samples = []

    def run_cpu(batch, *args, **kwargs):
        nonlocal elapsed
        elapsed += 1
        samples.append(batch)
        return cpu(batch, *args, **kwargs)

    def run_gpu(batch, flat, offsets, lengths, threshold, band, device):
        nonlocal elapsed
        elapsed += gpu_time
        assert device == 2
        np.testing.assert_array_equal(batch, samples.pop(0))

    monkeypatch.setattr(pw, "_batch_sw_c", run_cpu)
    monkeypatch.setattr(pw, "_compute_pairwise_alignment_gpu", run_gpu)
    monkeypatch.setattr(time, "perf_counter", lambda: elapsed)
    chosen = pw._calibrate_device(
        pairs, ds.flat_sequences, ds.offsets, ds.lengths, 0.8, 20,
        gpu_device=2, sample_size=12,
    )
    assert chosen == expected
    assert not samples


@pytest.mark.parametrize("devices", ["2", "2, 3"])
def test_partition_and_merge_preserve_hits_and_empty_results(data, monkeypatch, devices):
    ds, pairs = data
    options = dict(
        min_coverage=0.9, coverage_mode="both", identity_mode="alignment",
        short_min_bits=1.0, short_bits_length=10,
    )
    chunks = {}

    def cpu_worker(batch, flat, offsets, lengths, threshold, band, device, **kwargs):
        chunks[device] = batch
        assert kwargs == options
        np.testing.assert_array_equal(flat, ds.flat_sequences)
        np.testing.assert_array_equal(offsets, ds.offsets)
        return pw.compute_pairwise_alignment(
            batch, None, lengths, threshold, band, device="cpu", use_sw=True,
            flat_sequences=flat, offsets=offsets, **kwargs,
        )

    monkeypatch.setattr(pw, "_CUPY_AVAILABLE", True)
    monkeypatch.setattr(pw, "_compute_pairwise_alignment_gpu", cpu_worker)
    for batch in (pairs, pairs[1:]):
        chunks.clear()
        kept, sims = pw.compute_pairwise_alignment(
            batch[::-1], ds.encoded_sequences, ds.lengths, 1.0,
            device=devices, use_sw=True, **options,
        )
        assert sorted(chunks) == [int(d) for d in devices.split(",")]
        scheduled = np.concatenate(list(chunks.values()))
        assert sorted(map(tuple, scheduled)) == sorted(map(tuple, batch))
        expected = [[0, 1]] if len(batch) == len(pairs) else []
        assert kept.shape == (len(expected), 2) and kept.dtype == np.int32
        assert sims.shape == (len(expected),) and sims.dtype == np.float32
        assert kept.tolist() == expected
        np.testing.assert_array_equal(sims, np.ones(len(expected)))


def test_auto_uses_cpu_for_kmer_steps_with_cupy_installed(data, monkeypatch):
    ds, _ = data
    for module in (sketch, lsh, pw):
        monkeypatch.setattr(module, "_CUPY_AVAILABLE", True)

    def run(device):
        hashes = sketch.compute_sketches(
            ds.encoded_sequences, ds.lengths, 3, 16, "protein", device=device,
        )
        pairs = lsh.lsh_candidates(hashes, 8, 2, device=device)
        return pw.compute_pairwise_jaccard(pairs, hashes, 1.0, device=device)

    expected = run("cpu")
    assert expected[0].tolist() == [[0, 1]]
    actual = run("auto")
    np.testing.assert_array_equal(actual[0], expected[0])
    np.testing.assert_array_equal(actual[1], expected[1])
