"""CUDA sparse example staging for Tensor autoencoders."""

import ctypes
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import os
import platform
import numpy as np
from scipy.sparse import csr_matrix

from tmu.clause_bank.tensor_data import EncodedData
from tmu.clause_bank.tensor_lifetime import async_upload


try:
    _MEMCMP = ctypes.CDLL('msvcrt.dll' if os.name == 'nt' else None).memcmp
    _MEMCMP.argtypes = (ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t)
    _MEMCMP.restype = ctypes.c_int
except (OSError, AttributeError):
    _MEMCMP = None


_PARALLEL_COMPARE_BYTES = 1024 * 1024
_DEVICE_MASK_MIN_BYTES = 32 * 1024


@lru_cache(maxsize=1)
def _comparison_executor(process_id):
    # Forked workers need a fresh executor, as with the encoder hash workers.
    return ThreadPoolExecutor(max_workers=1)


def _same_array_bytes(left, right):
    """Compare contiguous integer arrays exactly with libc when available."""
    left = np.asarray(left)
    right = np.asarray(right)
    if (left.shape == right.shape and left.dtype == right.dtype
            and left.dtype.kind in "iu" and left.flags.c_contiguous
            and right.flags.c_contiguous and _MEMCMP is not None):
        return not left.nbytes or _MEMCMP(left.ctypes.data, right.ctypes.data, left.nbytes) == 0
    return np.array_equal(left, right)


def _same_csr_values(left, right):
    """Compare all CSR bytes exactly, sharing large independent reads."""
    if not _same_array_bytes(left.indptr, right.indptr):
        return False
    if min(left.indices.nbytes, left.data.nbytes) >= _PARALLEL_COMPARE_BYTES:
        try:
            future = _comparison_executor(os.getpid()).submit(
                _same_array_bytes, left.indices, right.indices)
        except (RuntimeError, OSError):
            pass
        else:
            try:
                data_equal = _same_array_bytes(left.data, right.data)
            finally:
                # Always join: no read outlives a miss or a failed comparison.
                indices_equal = future.result()
            return data_equal and indices_equal
    return (_same_array_bytes(left.indices, right.indices)
            and _same_array_bytes(left.data, right.data))


_CPU_SAMPLER_ALGORITHMS = {'glibc': 0, 'msvcrt': 1}


def _sampler_state_algorithm(host):
    state = np.asarray(host)
    if state.dtype != np.uint32 or state.shape != (33,):
        raise ValueError('invalid native sampler checkpoint state')
    if state[32] == np.uint32(0xffffffff) and state[31] == 0:
        return 'msvcrt'
    if state[31] < 31 and state[32] < 31:
        return 'glibc'
    raise ValueError('unknown native sampler checkpoint algorithm')


def _cpu_sampler_algorithm(bank):
    """Persist stream identity, retaining untagged historical glibc snapshots."""
    algorithm = getattr(bank, '_autoencoder_cpu_rng_algorithm', None)
    host = getattr(bank, '_autoencoder_cpu_rng_state', None)
    if host is not None:
        encoded = _sampler_state_algorithm(host)
        if algorithm is not None and algorithm != encoded:
            raise ValueError('native sampler checkpoint algorithm/state mismatch')
        algorithm = encoded
    elif algorithm is None:
        if getattr(bank, '_autoencoder_cpu_rng_gpu', None) is not None:
            # An untagged live allocation predates platform-aware streams.
            algorithm = 'glibc'
        elif os.name == 'nt':
            algorithm = 'msvcrt'
        elif platform.libc_ver()[0] == 'glibc':
            algorithm = 'glibc'
        else:
            raise RuntimeError('CPU-compatible autoencoder sampling requires glibc or Microsoft CRT')
    if algorithm not in _CPU_SAMPLER_ALGORITHMS:
        raise ValueError('unknown native sampler checkpoint algorithm')
    bank._autoencoder_cpu_rng_algorithm = algorithm
    return algorithm


class TensorAutoencoderSampler:
    """Keep CSR/CSC training input resident while drawing conditioned examples."""

    def __init__(self, bank, X, active, target_masking=False):
        from tmu.clause_bank import clause_bank_tensor_core as core

        if not core._CUDA:
            raise RuntimeError("Tensor autoencoder sampling needs CUDA")
        self.bank = bank
        self.core = core
        # Keep the exact caller structure as an independent cache key. A
        # repeated fit can compare it without sorting a large sparse matrix.
        self._raw_X = csr_matrix(X, dtype=np.uint32).copy()
        if self._raw_X.shape[0] == 0:
            raise ValueError("autoencoder needs at least one example")
        if self._raw_X.has_canonical_format and np.all(self._raw_X.data != 0):
            self.X = self._raw_X
        else:
            self.X = self._raw_X.copy()
            self.X.sum_duplicates()
            self.X.sort_indices()
            self.X.eliminate_zeros()
        self.active = np.array(active, dtype=np.uint32, copy=True, order="C")
        self.target_masking = bool(target_masking)
        self._hidden_active_gpu = None
        self._hide_batch_fn = None
        self._hide_scalar_fn = None
        self.csc = self.X.tocsc()
        self.csc.sort_indices()
        core._ensure_context()
        cuda = core.cuda
        self.row_ptr = self._upload(self.X.indptr.astype(np.int32), cuda)
        self.row_index = self._upload(self.X.indices.astype(np.int32), cuda)
        self.col_ptr = self._upload(self.csc.indptr.astype(np.int32), cuda)
        self.col_index = self._upload(self.csc.indices.astype(np.int32), cuda)
        module = core._tc_module()
        self.fn = module.get_function("tc_autoencoder_sample")
        self.fn.prepare("PPPPPPPiiiiii")
        self.cpu_fn = module.get_function("tc_autoencoder_sample_cpu")
        self.cpu_fn.prepare("PPPPPPPiiiiii")
        self.cpu_batch_fn = module.get_function("tc_autoencoder_sample_cpu_batch")
        self.cpu_batch_fn.prepare("PPPPPPPPiiiii")
        self.parallel_batch_fn = module.get_function("tc_autoencoder_sample_parallel_batch")
        self.parallel_batch_fn.prepare("PPPPPPPPiiiii")
        self.gate_fn = module.get_function("tc_autoencoder_gate")
        self.gate_fn.prepare("PPPPiii")

    def _hide_scalar_target(self, encoded, target):
        if not getattr(self, "target_masking", False):
            return
        if self._hide_scalar_fn is None:
            scalar_function = self.core._tc_module().get_function("tc_autoencoder_hide_target_scalar")
            scalar_function.prepare("Piiii")
            self._hide_scalar_fn = scalar_function
        rows = len(encoded)
        self._hide_scalar_fn.prepared_call(
            ((rows + 127) // 128, 1, 1), (128, 1, 1), int(encoded), rows,
            int(self.bank.number_of_ta_chunks), int(self.X.shape[1]), int(target))

    def _stage_hidden_batch(self):
        if not getattr(self, "target_masking", False):
            return
        if self._hide_batch_fn is None:
            batch_function = self.core._tc_module().get_function("tc_autoencoder_hide_targets")
            batch_function.prepare("PPPiiii")
            self._hide_batch_fn = batch_function
        if self._hidden_active_gpu is None:
            self._hidden_active_gpu = self._upload(self.active, self.core.cuda)

    def _hide_batch_targets(self, encoded, heads):
        if not getattr(self, "target_masking", False):
            return
        # Batch staging completes before the sampler launch. This must only
        # queue the masking kernel, so an OOM cannot consume sampler RNG state.
        if self._hide_batch_fn is None or self._hidden_active_gpu is None:
            raise RuntimeError("hidden target batch was not staged")
        rows = len(encoded)
        self._hide_batch_fn.prepared_call(
            ((rows + 127) // 128, 1, 1), (128, 1, 1), int(encoded), int(heads),
            self._hidden_active_gpu, rows, int(self.bank.number_of_ta_chunks),
            int(self.X.shape[1]), len(self.active))

    def stage_literal_masks(self, literal_active, feature_negation, max_bytes=8 * 1024 * 1024):
        """Upload every target's feedback mask once; return None when staging is too large."""
        base = np.ascontiguousarray(literal_active, dtype=np.uint32)
        chunks = int(self.bank.number_of_ta_chunks)
        if base.shape != (chunks,):
            raise ValueError("literal_active must contain one word per TA chunk")
        n_features = int(self.X.shape[1])
        if np.any(self.active >= n_features):
            raise ValueError("target features must be in range")
        nbytes = len(self.active) * chunks * 4
        if nbytes > max_bytes:
            self._literal_masks_cache = None
            return None
        previous = getattr(self, "_literal_masks_cache", None)
        if (previous is not None and previous[2] == bool(feature_negation)
                and np.array_equal(previous[0], base)
                and np.array_equal(previous[1], self.active)):
            return previous[3]
        # Release the old table before allocating its replacement under VRAM
        # pressure. Views already handed to a caller retain their allocation.
        self._literal_masks_cache = None
        del previous
        cuda = self.core.cuda
        try:
            base_snapshot = base.copy()
            active_snapshot = self.active.copy()
            if nbytes >= _DEVICE_MASK_MIN_BYTES:
                function = getattr(self, "_literal_masks_fn", None)
                if function is None:
                    function = self.core._tc_module().get_function("tc_autoencoder_literal_masks")
                    function.prepare("PPPiiii")
                    self._literal_masks_fn = function
                base_gpu = self._upload(base_snapshot, cuda)
                active_gpu = self._upload(active_snapshot, cuda)
                allocation = cuda.mem_alloc(nbytes)
                sources = (self, base_gpu, active_gpu)
            else:
                # Small tables avoid two allocations and a CUDA launch.
                masks = np.broadcast_to(base, (len(self.active), chunks)).copy()
                for row, target in enumerate(self.active):
                    for literal in ((int(target), int(target) + n_features)
                                    if feature_negation else (int(target),)):
                        masks[row, literal // 32] &= np.uint32(~(1 << (literal % 32)) & 0xffffffff)
                allocation = self._upload(masks, cuda)
                sources = (self, masks)
        except (MemoryError, cuda.MemoryError):
            return None
        # All fallible staging completes before dispatch. The result and its
        # views retain both input allocations while expansion is queued.
        if nbytes >= _DEVICE_MASK_MIN_BYTES:
            words = len(self.active) * chunks
            function.prepared_call(
                ((words + 255) // 256, 1, 1), (256, 1, 1),
                base_gpu, active_gpu, allocation, len(self.active), chunks,
                n_features, int(bool(feature_negation)))
        result = EncodedData(allocation, (len(self.active), chunks), cuda.memcpy_dtoh)
        result._source = sources
        self._literal_masks_cache = (base_snapshot, active_snapshot,
                                     bool(feature_negation), result)
        return result

    def sample_cpu(self, target, labels, accumulation):
        """Native row sampling with its random stream kept on the device."""
        if accumulation < 1:
            raise ValueError("accumulation must be positive")
        if not 0 <= target < len(self.active):
            raise IndexError("target is out of range")
        labels = np.ascontiguousarray(labels, dtype=np.int32).reshape(-1)
        if not len(labels):
            raise ValueError("at least one sample is required")
        cuda = self.core.cuda
        state = self._cpu_state()
        labels_gpu = self._upload(labels, cuda)
        chunks = int(self.bank.number_of_ta_chunks)
        output = cuda.mem_alloc(max(len(labels) * chunks * 4, 4))
        self.cpu_fn.prepared_call((1, 1, 1), (128, 1, 1),
                        self.row_ptr, self.row_index, self.col_ptr, self.col_index,
                        labels_gpu, state, output, len(labels), self.X.shape[0],
                        self.X.shape[1], int(self.active[target]), int(accumulation), chunks)
        result = EncodedData(output, (len(labels), chunks), cuda.memcpy_dtoh)
        result._source = (self, labels_gpu, state)
        self._hide_scalar_target(result, int(self.active[target]))
        return result

    def _cpu_state(self):
        """Get the persistent libc sampler stream without advancing it."""
        algorithm = _cpu_sampler_algorithm(self.bank)
        cuda = self.core.cuda
        state = getattr(self.bank, "_autoencoder_cpu_rng_gpu", None)
        if state is None:
            host = getattr(self.bank, "_autoencoder_cpu_rng_state", None)
            state = cuda.mem_alloc(33 * 4)
            if host is not None:
                async_upload(self.bank, state, host, cuda=cuda)
            else:
                initialize = self.core._tc_module().get_function("tc_autoencoder_cpu_seed")
                initialize.prepare("PIi")
                seed = self.bank.seed if self.bank.seed is not None else 1
                initialize.prepared_call((1, 1, 1), (1, 1, 1), state, np.uint32(seed), _CPU_SAMPLER_ALGORITHMS[algorithm])
            self.bank._autoencoder_cpu_rng_gpu = state
        return state

    def sample_cpu_batch(self, order, labels, accumulation, max_bytes=8 * 1024 * 1024):
        """Queue ordered conditioned rows with one metadata upload and launch."""
        if accumulation < 1:
            raise ValueError("accumulation must be positive")
        order = np.ascontiguousarray(order, dtype=np.int32).reshape(-1)
        labels = np.ascontiguousarray(labels, dtype=np.int32).reshape(-1)
        samples = len(order)
        if not samples or len(labels) != samples:
            raise ValueError("order and labels must be equal nonempty vectors")
        if np.any(order < 0) or np.any(order >= len(self.active)):
            raise IndexError("target is out of range")
        chunks = int(self.bank.number_of_ta_chunks)
        metadata_bytes = samples * 3 * 4
        output_bytes = samples * chunks * 4
        if metadata_bytes + output_bytes > max_bytes:
            return None
        cuda = self.core.cuda
        try:
            self._stage_hidden_batch()
            metadata = np.empty((3, samples), dtype=np.int32)
            metadata[0] = order
            metadata[1] = self.active[order]
            metadata[2] = labels
            metadata_gpu = self._upload(metadata, cuda)
            output = cuda.mem_alloc(max(output_bytes, 4))
            state = self._cpu_state()
        except (MemoryError, cuda.MemoryError):
            return None
        feature_ptr = int(metadata_gpu) + samples * 4
        label_ptr = feature_ptr + samples * 4
        self.cpu_batch_fn.prepared_call(
            (1, 1, 1), (128, 1, 1),
            self.row_ptr, self.row_index, self.col_ptr, self.col_index,
            feature_ptr, label_ptr, state, output,
            samples, self.X.shape[0], self.X.shape[1], int(accumulation), chunks)
        metadata_rows = EncodedData(metadata_gpu, metadata.shape, cuda.memcpy_dtoh)
        metadata_rows._source = (self, metadata, state)
        result = EncodedData(output, (samples, chunks), cuda.memcpy_dtoh)
        result._source = (self, metadata_rows, state)
        self._hide_batch_targets(result, metadata_rows[0])
        return result, metadata_rows[0], metadata_rows[2]

    def sample_parallel_batch(self, order, labels, accumulation, rng,
                              max_bytes=8 * 1024 * 1024):
        """Queue independent XorShift targets with one upload and one CTA each."""
        if accumulation < 1:
            raise ValueError("accumulation must be positive")
        order = np.ascontiguousarray(order, dtype=np.int32).reshape(-1)
        labels = np.ascontiguousarray(labels, dtype=np.int32).reshape(-1)
        samples = len(order)
        if not samples or len(labels) != samples:
            raise ValueError("order and labels must be equal nonempty vectors")
        if np.any(order < 0) or np.any(order >= len(self.active)):
            raise IndexError("target is out of range")
        chunks = int(self.bank.number_of_ta_chunks)
        metadata_bytes = samples * 4 * 4
        output_bytes = samples * chunks * 4
        if metadata_bytes + output_bytes > max_bytes:
            return None
        cuda = self.core.cuda
        try:
            self._stage_hidden_batch()
            metadata = np.empty((4, samples), np.int32)
            metadata_gpu = cuda.mem_alloc(metadata_bytes)
            output = cuda.mem_alloc(max(output_bytes, 4))
        except (MemoryError, cuda.MemoryError):
            return None
        rng_before = rng.get_state()
        try:
            metadata[0] = order
            metadata[1] = self.active[order]
            metadata[2] = labels
            metadata[3] = rng.randint(1, 2**31 - 1, size=samples)
            async_upload(self.bank, metadata_gpu, metadata, cuda=cuda)
        except (MemoryError, cuda.MemoryError):
            rng.set_state(rng_before)
            return None
        feature_ptr = int(metadata_gpu) + samples * 4
        label_ptr = feature_ptr + samples * 4
        seed_ptr = label_ptr + samples * 4
        self.parallel_batch_fn.prepared_call(
            (samples, 1, 1), (128, 1, 1),
            self.row_ptr, self.row_index, self.col_ptr, self.col_index,
            feature_ptr, label_ptr, seed_ptr, output,
            samples, self.X.shape[0], self.X.shape[1], int(accumulation), chunks)
        metadata_rows = EncodedData(metadata_gpu, metadata.shape, cuda.memcpy_dtoh)
        metadata_rows._source = (self, metadata)
        result = EncodedData(output, (samples, chunks), cuda.memcpy_dtoh)
        result._source = (self, metadata_rows)
        self._hide_batch_targets(result, metadata_rows[0])
        return result, metadata_rows[0], metadata_rows[2]

    def _upload(self, data, cuda):
        gpu = cuda.mem_alloc(max(data.nbytes, 4))
        if data.nbytes:
            async_upload(self.bank, gpu, data, cuda=cuda)
        return gpu

    def matches(self, X, active):
        X = csr_matrix(X, dtype=np.uint32)
        if X.shape != self.X.shape or not _same_array_bytes(active, self.active):
            return False

        if _same_csr_values(X, self._raw_X):
            return True
        # Distinct CSR layouts can encode the same matrix. Normalize only
        # after the inexpensive exact-structure cache check misses.
        X = X.copy()
        X.sum_duplicates()
        X.sort_indices()
        X.eliminate_zeros()
        return _same_csr_values(X, self.X)

    def sample(self, target, labels, accumulation, rng):
        if accumulation < 1:
            raise ValueError("accumulation must be positive")
        labels = np.ascontiguousarray(labels, dtype=np.int32).reshape(-1)
        n = len(labels)
        if not n:
            raise ValueError("at least one sample is required")
        if target < 0 or target >= len(self.active):
            raise IndexError("target is out of range")
        cuda = self.core.cuda
        seeds = np.ascontiguousarray(rng.randint(1, 2**31 - 1, size=n), dtype=np.uint32)
        labels_gpu = self._upload(labels, cuda)
        seeds_gpu = self._upload(seeds, cuda)
        chunks = int(self.bank.number_of_ta_chunks)
        output = cuda.mem_alloc(max(n * chunks * 4, 4))
        self.fn.prepared_call(
            ((n + 127) // 128, 1, 1), (128, 1, 1),
            self.row_ptr, self.row_index, self.col_ptr, self.col_index,
            labels_gpu, seeds_gpu, output,
            n, self.X.shape[0], self.X.shape[1], int(self.active[target]),
            int(accumulation), chunks,
        )
        result = EncodedData(output, (n, chunks), cuda.memcpy_dtoh)
        result._source = (self, labels_gpu, seeds_gpu)
        self._hide_scalar_target(result, int(self.active[target]))
        return result

    def gate(self, weights_gpu, clause_active, draws, threshold):
        """Draw one device-side average-absolute-weight clause gate."""
        cuda = self.core.cuda
        clause_active = np.ascontiguousarray(clause_active, dtype=np.int32)
        draws = np.ascontiguousarray(draws, dtype=np.float32)
        n_clauses = int(self.bank.number_of_clauses)
        if clause_active.shape != (n_clauses,) or draws.shape != (n_clauses,):
            raise ValueError("gate vectors must contain one value per clause")
        active_gpu = self._upload(clause_active, cuda)
        draws_gpu = self._upload(draws, cuda)
        output = cuda.mem_alloc(n_clauses * 4)
        self.gate_fn.prepared_call(
            ((n_clauses + 127) // 128, 1, 1), (128, 1, 1),
            weights_gpu, active_gpu, draws_gpu, output,
            len(self.active), n_clauses, int(threshold),
        )
        result = EncodedData(output, (n_clauses,), cuda.memcpy_dtoh)
        result._source = (self, weights_gpu, active_gpu, draws_gpu)
        return result


def snapshot_cpu_sampler(bank):
    """Snapshot the separate sampler stream at an explicit checkpoint edge."""
    pointer = getattr(bank, "_autoencoder_cpu_rng_gpu", None)
    if pointer is not None:
        algorithm = _cpu_sampler_algorithm(bank)
        from tmu.clause_bank import clause_bank_tensor_core as core
        host = np.empty(33, np.uint32)
        core.cuda.memcpy_dtoh(host, pointer)
        if _sampler_state_algorithm(host) != algorithm:
            raise ValueError("native sampler checkpoint algorithm/state mismatch")
        bank._autoencoder_cpu_rng_state = host
