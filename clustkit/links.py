"""Native sequence-only search and exact affine alignment for the CPU pipeline."""

import ctypes as ct
from functools import cached_property
from importlib.machinery import EXTENSION_SUFFIXES
from operator import index
from pathlib import Path

import numpy as np

from clustkit.substitution import BLOSUM62, REDUCED_ALPHA

N_FIELDS = 28
MAX_SEQUENCE_LENGTH = 32_768
MAX_RESIDUES = np.iinfo(np.int32).max - 1
INT_PTR = ct.POINTER(ct.c_int32)
LOCAL = 0
GLOBAL_OPEN_FIVE = 2
GLOBAL_OPEN_TWO = 3


def library_path():
    """Find the installed extension, or a separately compiled source-tree library."""
    root = Path(__file__).parent
    for suffix in EXTENSION_SUFFIXES:
        extension = root / ("_links" + suffix)
        if extension.is_file():
            return extension
    local = root / "csrc" / "links.so"
    return local if local.is_file() else None


def canonical_order(dataset):
    """Orient alignment ties by residues, independently of headers and file order."""
    return np.array(
        sorted(
            range(dataset.num_sequences),
            key=lambda i: (dataset.records[i].length, dataset.records[i].sequence.upper()),
        ),
        dtype=np.int32,
    )


def exact_copies(dataset, order):
    """Index unambiguous identical proteins once when their exact match is significant.

    Return the retained row indices and a map from each sorted entry to its row.
    Ambiguous residues never count as identities. Keep those proteins and weak
    short self-matches separate for ordinary alignment and threshold tests.
    """
    first = np.ones(order.size, dtype=bool)
    previous = None
    eligible = False
    for pos, i in enumerate(order):
        record = dataset.records[i]
        sequence = record.sequence.upper()
        if sequence == previous:
            first[pos] = not eligible
            continue
        previous = sequence
        eligible = 20 not in record.encoded
        if eligible and record.length < 60:
            score = BLOSUM62[record.encoded, record.encoded].sum()
            eligible = (0.267 * score - np.log(0.041)) / np.log(2.0) >= 20
    return order[first], np.cumsum(first, dtype=np.int32) - 1


class ProteinLinks:
    """Keep every array alive for the lifetime of its borrowed C++ pointer."""

    def __init__(self, dataset, threads, library=None):
        self.threads = index(threads)
        if not 0 < self.threads < 2**31:
            raise ValueError("Expected a positive thread count")
        self.flat = np.ascontiguousarray(dataset.flat_sequences, dtype=np.uint8)
        self.offsets = np.ascontiguousarray(dataset.offsets, dtype=np.int64)
        self.lengths = np.ascontiguousarray(dataset.lengths, dtype=np.int32)
        self.matrix = np.ascontiguousarray(BLOSUM62, dtype=np.int8)
        self.reduced = np.ascontiguousarray(REDUCED_ALPHA, dtype=np.uint8)
        self.n = len(self.lengths)
        if (
            not self.n
            or self.lengths.ndim != 1
            or np.any(self.lengths <= 0)
            or np.any(self.lengths > MAX_SEQUENCE_LENGTH)
            or np.any(np.diff(self.lengths) < 0)
            or self.lengths.sum(dtype=np.int64) > MAX_RESIDUES
        ):
            raise ValueError("Expected positive, ordered protein lengths in the native index range")
        if (
            self.flat.ndim != 1
            or np.any(self.flat > 20)
            or self.matrix.shape != (20, 20)
            or self.reduced.shape != (20,)
            or np.any(self.reduced >= 9)
            or self.offsets.shape != (self.n,)
            or np.any(self.offsets < 0)
            or np.any(self.offsets > len(self.flat) - self.lengths.astype(np.int64))
        ):
            raise ValueError("Invalid protein database arrays")

        path = library or library_path()
        if path is None:
            raise OSError("No native protein search library")
        lib = ct.CDLL(str(path))
        p = ct.c_void_p
        i = ct.c_int32
        header = [p, p, p, i, p]
        self.database = (
            self.flat.ctypes.data,
            self.offsets.ctypes.data,
            self.lengths.ctypes.data,
            self.n,
            self.matrix.ctypes.data,
        )
        # Check the result stride before passing a writable NumPy buffer.
        if (
            not hasattr(lib, "ck_fields")
            or lib.ck_fields() != N_FIELDS
            or not hasattr(lib, "ck_local_scores")
        ):
            raise OSError("Incompatible protein search library. Rebuild the extension.")
        lib.ck_propose.argtypes = [*header, p, ct.c_double, i, i, ct.POINTER(INT_PTR)]
        lib.ck_propose.restype = ct.c_int64
        lib.ck_supplement.argtypes = [*header, p, ct.c_double, i, i, p, i, ct.POINTER(INT_PTR)]
        lib.ck_supplement.restype = ct.c_int64
        lib.ck_release.argtypes = [INT_PTR]
        lib.ck_release.restype = None
        lib.ck_align.argtypes = [*header, p, i, i, i, p]
        lib.ck_align.restype = i
        lib.ck_local_scores.argtypes = [*header, p, i, i, p]
        lib.ck_local_scores.restype = i
        self.lib = lib

    @cached_property
    def background(self):
        """Residue frequencies and expected exponentiated substitution scores.

        Keep an extra column for ambiguous residues. They always score -1
        in the native aligner and never count as identities.
        """
        frequency = np.empty((self.n, 21), dtype=np.float64)
        for i, (offset, length) in enumerate(zip(self.offsets, self.lengths)):
            codes = self.flat[offset : offset + length]
            frequency[i] = np.bincount(codes, minlength=21)
        frequency /= self.lengths[:, None]
        substitution = np.full((21, 21), -1.0)
        substitution[:20, :20] = self.matrix
        scores = np.einsum("ij,kj->ik", frequency, np.exp(0.267 * substitution))
        return frequency, scores

    def candidates(self, threshold, cap=128):
        """Return unique pairs ordered by query and target index."""
        if not 0 < threshold <= 1 or not 0 < index(cap) <= 1_000_000:
            raise ValueError("Invalid identity or search capacity")
        ptr = INT_PTR()
        n = self.lib.ck_propose(
            *self.database, self.reduced.ctypes.data, threshold, cap, self.threads, ct.byref(ptr)
        )
        return self._unpack(ptr, n)

    def supplement(self, threshold, queries, cap=192):
        """Give poorly connected short queries a second, less selective index."""
        q = np.asarray(queries)
        if (
            q.ndim != 1
            or (
                q.size
                and (
                    q.dtype.kind not in "iu"
                    or q.min() < 0
                    or q.max() >= self.n
                    or np.any(q[1:] <= q[:-1])
                )
            )
            or not 0 < threshold <= 1
            or not 0 < index(cap) <= 1_000_000
        ):
            raise ValueError("Invalid short-sequence query")
        q = np.ascontiguousarray(q, dtype=np.int32)
        ptr = INT_PTR()
        n = self.lib.ck_supplement(
            *self.database,
            self.reduced.ctypes.data,
            threshold,
            cap,
            self.threads,
            q.ctypes.data,
            len(q),
            ct.byref(ptr),
        )
        return self._unpack(ptr, n)

    def _unpack(self, ptr, n):
        if n == -2:
            raise OverflowError("Protein index exceeds 32-bit offsets")
        if n < 0:
            raise MemoryError("Unable to construct protein candidate index")
        if n == 0:
            return np.empty((0, 2), dtype=np.int32)
        try:
            return np.ctypeslib.as_array(ptr, shape=(n, 2)).copy()
        finally:
            self.lib.ck_release(ptr)

    def _pair_array(self, pairs):
        pairs = np.asarray(pairs)
        if (
            pairs.ndim != 2
            or pairs.shape[1] != 2
            or len(pairs) >= 2**31
            or (
                pairs.size
                and (
                    pairs.dtype.kind not in "iu"
                    or pairs.min() < 0
                    or pairs.max() >= self.n
                    or np.any(pairs[:, 0] >= pairs[:, 1])
                )
            )
        ):
            raise ValueError("Invalid protein pairs")
        return np.ascontiguousarray(pairs, dtype=np.int32)

    def local_scores(self, pairs):
        """Raw local scores for fast rejection. A value >=251 requires full precision."""
        pairs = self._pair_array(pairs)
        out = np.empty(len(pairs), dtype=np.uint8)
        code = self.lib.ck_local_scores(
            *self.database, pairs.ctypes.data, len(pairs), self.threads, out.ctypes.data
        )
        if code:
            raise MemoryError("Unable to screen local alignments")
        return out

    def align(self, pairs, mode=LOCAL):
        """Compute full unbanded DP, with deterministic tie-breaking and traceback."""
        if mode not in (LOCAL, GLOBAL_OPEN_FIVE, GLOBAL_OPEN_TWO):
            raise ValueError("Unsupported protein alignment mode")
        pairs = self._pair_array(pairs)
        out = np.empty((len(pairs), N_FIELDS), dtype=np.int32)
        code = self.lib.ck_align(
            *self.database, pairs.ctypes.data, len(pairs), self.threads, mode, out.ctypes.data
        )
        if code:
            raise MemoryError("Unable to compute protein alignments")
        return out
