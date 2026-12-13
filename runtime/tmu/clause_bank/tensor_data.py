"""Packed device rows used inside the Tensor bank.

Basic views retain their allocation. NumPy conversion is an explicit fallback
for older TMU consumers; fast paths pass the handle through unchanged.
"""

import math

import numpy as np


class EncodedData:
    dtype = np.dtype(np.uint32)

    def __init__(self, allocation, shape, download, gather=None, offset=0):
        self.shape = tuple(int(value) for value in shape)
        if any(value < 0 for value in self.shape):
            raise ValueError("Encoded dimensions must be nonnegative")
        if int(offset) < 0 or int(offset) % 4:
            raise ValueError("Encoded offsets must be aligned to a uint32 word")
        self._allocation = allocation
        self._download = download
        self._gather = gather
        self._offset = int(offset)

    @property
    def ndim(self):
        return len(self.shape)

    @property
    def size(self):
        return math.prod(self.shape)

    @property
    def nbytes(self):
        return self.size * 4

    def __len__(self):
        return self.shape[0]

    def __int__(self):
        return int(self._allocation) + self._offset

    def _view(self, shape, offset=0):
        view = EncodedData(
            self._allocation, shape, self._download, self._gather,
            self._offset + int(offset),
        )
        # A gathered allocation can still depend on an asynchronous read of
        # another allocation. Slices must retain that input dependency too.
        if hasattr(self, "_source"):
            view._source = self._source
        return view

    def reshape(self, *shape):
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            shape = shape[0]
        shape = tuple(int(value) for value in shape)
        if shape.count(-1) > 1 or any(value < -1 for value in shape):
            raise ValueError("Only one inferred encoded dimension is allowed")
        if -1 in shape:
            known = math.prod(value for value in shape if value != -1)
            if known == 0 or self.size % known:
                raise ValueError("Encoded reshape does not preserve the word count")
            shape = tuple(self.size // known if value == -1 else value for value in shape)
        if math.prod(shape) != self.size:
            raise ValueError("Encoded reshape does not preserve the word count")
        return self._view(shape)

    def __getitem__(self, rows):
        if isinstance(rows, tuple):
            if len(rows) == 2 and isinstance(rows[1], slice) and rows[1] == slice(None):
                rows = rows[0]
            else:
                return self.copy_to_host()[rows]
        stride = math.prod(self.shape[1:])
        if isinstance(rows, (int, np.integer)):
            index = int(rows)
            if index < 0:
                index += len(self)
            if index < 0 or index >= len(self):
                raise IndexError("Encoded row index is out of range")
            return self._view(self.shape[1:], index * stride * 4)
        if isinstance(rows, slice):
            start, stop, step = rows.indices(len(self))
            if step == 1:
                return self._view((max(0, stop - start), *self.shape[1:]), start * stride * 4)
            rows = np.arange(start, stop, step, dtype=np.int64)
        # An empty Python sequence is a valid integer index even though NumPy
        # otherwise infers float64. Explicit floating-point arrays stay invalid.
        if isinstance(rows, (list, tuple)) and not rows:
            indices = np.empty(0, dtype=np.int64)
        else:
            indices = np.asarray(rows)
        if indices.dtype.kind == "b":
            if indices.ndim != 1 or len(indices) not in (0, len(self)):
                raise IndexError("Encoded boolean row index has the wrong shape")
            indices = np.flatnonzero(indices)
        if indices.ndim != 1 or indices.dtype.kind not in "iu":
            raise IndexError("Encoded row indices must be a vector of integers")
        # Validate before narrowing unsigned integers: uint64 max would become
        # -1 in int64 and accidentally select the final row after normalization.
        if np.any(indices >= len(self)) or (
                indices.dtype.kind == "i" and np.any(indices < -len(self))):
            raise IndexError("Encoded row index is out of range")
        negative = indices < 0
        if np.any(negative):
            indices = indices.astype(np.int64, copy=True)
            indices[negative] += len(self)
        if self._gather is not None:
            if np.any(indices > np.iinfo(np.int32).max):
                raise IndexError("Encoded device row indices exceed the int32 gather range")
            return self._gather(self, indices.astype(np.int32, copy=False))
        if indices.size == 0:
            return np.empty((0, *self.shape[1:]), dtype=np.uint32)
        return self.copy_to_host()[indices]

    def copy_to_host(self):
        result = np.empty(self.shape, dtype=np.uint32)
        if self.size:
            self._download(result, int(self))
        return result

    def __array__(self, dtype=None, copy=None):
        if copy is False:
            raise ValueError("A host array requires a device-to-host copy")
        result = self.copy_to_host()
        return result if dtype is None else result.astype(dtype, copy=False)


def encoded_rows(value):
    """Normalize host inputs without materializing an existing device handle."""
    if isinstance(value, EncodedData):
        return value
    return np.ascontiguousarray(value, dtype=np.uint32)
