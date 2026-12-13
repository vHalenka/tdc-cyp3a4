"""Pack sparse flat Tensor inputs without expanding them to dense feature rows."""

import numpy as np
from scipy.sparse import csr_matrix

from tmu.clause_bank.tensor_data import EncodedData
from tmu.clause_bank.tensor_lifetime import async_upload
from tmu.util.encoded_data_cache import array_digest


_SPARSE_CACHE_BYTES = 8 * 1024 * 1024


def _true_csr(X):
    """Keep positions whose dense value becomes exactly one uint32."""
    matrix = csr_matrix(X, copy=True)
    if _unsafe_float_cast(matrix.data):
        return None
    # Sparse duplicate values are added by toarray before its uint32 cast.
    matrix.sum_duplicates()
    if _unsafe_float_cast(matrix.data):
        return None
    matrix.data = (np.asarray(matrix.data, dtype=np.uint32) == 1).astype(np.uint8)
    matrix.eliminate_zeros()
    return matrix


def _unsafe_float_cast(values):
    """Array casts of out-of-range floats need the original dense semantics."""
    if values.dtype.kind == "c":
        return True
    return (values.dtype.kind == "f" and
            not np.all(np.isfinite(values) & (values >= 0) & (values < 2**32)))


def _dense_uint32(X):
    dense = np.asarray(X.toarray(), dtype=np.uint32)
    return np.ascontiguousarray(dense.reshape(dense.shape[0], -1))


def pack_csr_host(X):
    """Host fallback with the canonical positive/negated flat literal order."""
    matrix = _true_csr(X)
    if matrix is None:
        import tmu.tools
        dense = _dense_uint32(X)
        features = dense.shape[1]
        return tmu.tools.encode(dense, dense.shape[0], 1,
                                (2 * features + 31) // 32,
                                (features, 1, 1), (features, 1), 0)
    rows, features = matrix.shape
    chunks = (2 * features + 31) // 32
    negative = np.zeros(chunks, dtype=np.uint32)
    for feature in range(features):
        literal = features + feature
        negative[literal // 32] |= np.uint32(1 << (literal % 32))
    packed = np.tile(negative, (rows, 1))
    for row in range(rows):
        columns = matrix.indices[matrix.indptr[row]:matrix.indptr[row + 1]]
        if not columns.size:
            continue
        np.bitwise_or.at(packed[row], columns // 32,
                         np.left_shift(np.uint32(1), columns % 32))
        negated = columns + features
        np.bitwise_and.at(packed[row], negated // 32,
                          np.bitwise_not(np.left_shift(np.uint32(1), negated % 32)))
    return packed


def prepare_sparse_X_device(bank, X):
    """Upload only true CSR positions and produce resident packed literal rows."""
    if int(bank.number_of_patches) != 1:
        raise ValueError("sparse Tensor encoding requires flat input")
    rows, features = X.shape
    if features != int(bank.number_of_features):
        raise ValueError("sparse Tensor input has the wrong feature count")
    chunks = int(bank.number_of_ta_chunks)
    if chunks != (2 * features + 31) // 32:
        raise ValueError("sparse Tensor input has incompatible literal geometry")
    raw = csr_matrix(X, copy=False)
    device_values = raw.dtype == np.uint32 and raw.has_canonical_format
    metadata_bytes = (max((rows + 1) * 4, 4) + max(raw.nnz * 4, 4)
                      + (max(raw.nnz * 4, 4) if device_values else 0))
    cacheable = rows * chunks * 4 + metadata_bytes <= _SPARSE_CACHE_BYTES
    cacheable_metadata = not cacheable and metadata_bytes <= _SPARSE_CACHE_BYTES
    key = None
    metadata = None
    if cacheable or cacheable_metadata:
        key = (raw.shape, tuple((array.dtype.str, array_digest(array))
                                for array in (raw.indptr, raw.indices, raw.data)))
        if cacheable:
            cached = getattr(bank, "_sparse_encoded_cache", None)
            if cached is not None and cached[0] == key:
                encoded, completion = cached[1:]
                if completion is not None and completion.query():
                    # Encoding has consumed CSR uploads; only packed words are
                    # needed by subsequent prediction and transform calls.
                    encoded._source = None
                    bank._sparse_encoded_cache = (key, encoded, None)
                return encoded
        else:
            cached = getattr(bank, "_sparse_metadata_cache", None)
            if cached is not None and cached[0] == key:
                metadata = cached
    bank._sparse_encoded_cache = None
    if metadata is None:
        bank._sparse_metadata_cache = None
        # Canonical uint32 CSR already has unique coordinates. Keep all
        # values and let CUDA apply the dense encoder's exact == 1 rule.
        matrix = raw if device_values else _true_csr(raw)
        if matrix is None:
            return bank.prepare_X_device(_dense_uint32(X))
        if (rows > np.iinfo(np.int32).max or features > np.iinfo(np.int32).max // 2
                or matrix.nnz > np.iinfo(np.int32).max):
            raise ValueError("sparse Tensor input exceeds int32 kernel limits")
    else:
        matrix = None

    from tmu.clause_bank import clause_bank_tensor_core as core
    core._ensure_context()
    cuda = core.cuda
    try:
        if metadata is None:
            row_ptr = np.ascontiguousarray(matrix.indptr, dtype=np.int32)
            indices = np.ascontiguousarray(matrix.indices, dtype=np.int32)
            row_ptr_gpu = cuda.mem_alloc(max(row_ptr.nbytes, 4))
            indices_gpu = cuda.mem_alloc(max(indices.nbytes, 4))
            async_upload(bank, row_ptr_gpu, row_ptr, cuda=cuda)
            if indices.nbytes:
                async_upload(bank, indices_gpu, indices, cuda=cuda)
            values_gpu = values = None
            if device_values:
                values = np.ascontiguousarray(matrix.data, dtype=np.uint32)
                values_gpu = cuda.mem_alloc(max(values.nbytes, 4))
                if values.nbytes:
                    async_upload(bank, values_gpu, values, cuda=cuda)
            if cacheable_metadata:
                metadata = (key, row_ptr_gpu, indices_gpu, row_ptr, indices)
                if device_values:
                    metadata += (values_gpu, values)
                bank._sparse_metadata_cache = metadata
        else:
            row_ptr_gpu, indices_gpu = metadata[1:3]
            values_gpu = metadata[5] if len(metadata) > 5 else None
        output = cuda.mem_alloc(max(rows * chunks * 4, 4))
        if rows:
            name = "tc_encode_csr_values" if values_gpu is not None else "tc_encode_csr_rows"
            kernel = core._tc_module().get_function(name)
            kernel.prepare("PPPPiii" if values_gpu is not None else "PPPiii")
            inputs = (row_ptr_gpu, indices_gpu)
            if values_gpu is not None:
                inputs += (values_gpu,)
            kernel.prepared_call((rows, 1, 1), (256, 1, 1),
                                 *inputs, output, rows, features, chunks)
        result = EncodedData(output, (rows, chunks), cuda.memcpy_dtoh,
                             bank._gather_encoded)
        # The launch is asynchronous; keep metadata and host copies alive.
        result._source = (metadata if metadata is not None else
                          (matrix, row_ptr, indices, row_ptr_gpu, indices_gpu, values_gpu, values))
        if cacheable:
            completion = cuda.Event()
            completion.record()
            bank._sparse_encoded_cache = (key, result, completion)
        return result
    except cuda.MemoryError:
        # Free optional metadata before the host-packed fallback allocates its
        # own device input. Earlier results retain any in-flight pointers.
        bank._sparse_metadata_cache = None
        return pack_csr_host(X)
