from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import os
from typing import Optional
import xxhash
import numpy as np
from scipy.sparse import issparse


# Parallel hashing also amortizes dispatch on medium prediction inputs.
# Existing large-input fingerprints and full byte coverage stay unchanged.
_PARALLEL_HASH_BYTES = 16 * 1024**2
_HASH_PARTS = 16


@lru_cache(maxsize=1)
def _hash_executor(process_id):
    # A child process gets fresh workers instead of an inherited thread pool.
    return ThreadPoolExecutor(max_workers=_HASH_PARTS)


def array_digest(array):
    """Hash all numeric array bytes in C order, without copying contiguous input."""
    array = np.ascontiguousarray(array)
    if array.nbytes < _PARALLEL_HASH_BYTES:
        return xxhash.xxh3_64_digest(array)
    # More pieces help large arrays; smaller ones avoid the scheduling cost.
    part_count = _HASH_PARTS if array.nbytes >= 256 * 1024**2 else 8
    parts = np.array_split(array.view(np.uint8).reshape(-1), part_count)
    executor = _hash_executor(os.getpid())
    # Hash one chunk here while workers process the remaining ordered parts.
    futures = [executor.submit(xxhash.xxh3_64_digest, part) for part in parts[1:]]
    digests = xxhash.xxh3_64_digest(parts[0]) + b"".join(f.result() for f in futures)
    # Use a distinct seed for the ordered chunk fingerprints.
    return xxhash.xxh3_64_digest(digests, seed=1)


class DataEncoderCache:
    def __init__(self, seed: int):
        self.seed = seed
        self.rng = np.random.RandomState(seed)
        self.array_hash: Optional[str] = None
        self.encoded_data: Optional[np.ndarray] = None

    def compute_hash_csr_matrix(self, csr_mat, *, include_layout=False):
        csr_mat = csr_mat.tocsr(copy=False)
        arrays = (csr_mat.data, csr_mat.indices, csr_mat.indptr)
        digest = xxhash.xxh3_64()
        if include_layout:
            layout = (csr_mat.shape, tuple((array.dtype.str, array.size) for array in arrays))
            digest.update(repr(layout).encode("ascii"))
        for array in arrays:
            digest.update(np.ascontiguousarray(array))
        return digest.hexdigest()

    def compute_hash(self, arr):
        """Compute a content key for a NumPy array or sparse matrix."""
        if issparse(arr):
            return self.compute_hash_csr_matrix(arr)
        # Object buffers retain their existing byte representation.
        if arr.dtype.hasobject:
            return xxhash.xxh3_64_hexdigest(arr.tobytes())
        return array_digest(arr).hex()

    def get_encoded_data(self, data: np.ndarray, encoder_func) -> np.ndarray:
        """Get encoded data for an array, using cache if available."""
        current_hash = (self.compute_hash_csr_matrix(data, include_layout=True)
                        if issparse(data) else self.compute_hash(data))
        if current_hash != self.array_hash:
            self.encoded_data = encoder_func(data)
            self.array_hash = current_hash

        return self.encoded_data

    def __getstate__(self):
        # This method controls what gets pickled.
        # Return a dictionary of the object's state without any cache-related attributes
        state = self.__dict__.copy()
        del state['encoded_data']
        del state['array_hash']
        return state

    def __setstate__(self, state):
        # This method controls how the object is unpickled.
        # Set the object's dictionary to the pickled state and initialize cache attributes to None
        self.__dict__.update(state)
        self.encoded_data = None
        self.array_hash = None
