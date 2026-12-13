"""Optional lazy device weights for frozen Tensor classifiers.

Public NumPy rows are refreshed by explicit getters. Previously returned arrays
remain snapshots across training until their getter is called again.
"""
import numpy as np

from tmu.util.encoded_data_cache import array_digest
from tmu.weight_bank.weight_bank import WeightBank
from tmu.clause_bank.tensor_lifetime import async_upload


def _native_row(value):
    row = np.asarray(value, dtype=np.int32)
    if row.ndim != 1:
        raise ValueError("weights must be a one-dimensional int32 row")
    return np.require(row, dtype=np.int32, requirements=["C", "A", "W"])


class WeightBankCUDA(WeightBank):
    def __init__(self, weights, copy=True):
        self._resident_owner = None
        self._exposed = False
        self._weights = _native_row(np.array(weights, dtype=np.int32, copy=copy, order="C"))
        self.number_of_clauses = self._weights.shape[0]
        self._cffi_init()

    def _cffi_init(self):
        from tmu.tmulib import ffi
        self.cw_p = ffi.cast("int *", self._weights.ctypes.data)

    @property
    def weights(self):
        return self.get_weights()

    @weights.setter
    def weights(self, value):
        native = _native_row(value)
        if self._resident_owner is not None:
            self._resident_owner.detach()
        self._weights = native
        self.number_of_clauses = self._weights.shape[0]
        self._cffi_init()
        self._exposed = True

    def _staging_weights(self):
        return self._weights

    def get_weights(self):
        if self._resident_owner is not None:
            self._resident_owner.expose(self)
        self._exposed = True
        return self._weights

    def increment(self, *args, **kwargs):
        self.get_weights()
        super().increment(*args, **kwargs)

    def decrement(self, *args, **kwargs):
        self.get_weights()
        super().decrement(*args, **kwargs)

    def __getstate__(self):
        if self._resident_owner is not None:
            self._resident_owner.snapshot(self)
        return {"_weights": self._weights, "number_of_clauses": self.number_of_clauses,
                "_exposed": False}

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._resident_owner = None
        self._cffi_init()


class ResidentWeights:
    """Own one packed allocation in class-ID order, including sparse ID gaps."""
    def __init__(self, class_ids, rows, cuda):
        self.class_ids = tuple(int(i) for i in class_ids)
        self.rows = tuple(rows)
        self.cuda = cuda
        self.clauses = rows[0].number_of_clauses
        self.packed = np.zeros((max(self.class_ids) + 1, self.clauses), np.int32)
        for class_id, row in zip(self.class_ids, rows):
            self.packed[class_id] = row._staging_weights()
        self.device = cuda.mem_alloc(self.packed.nbytes)
        cuda.memcpy_htod(self.device, self.packed)
        self.generation = 0
        self.detached = False
        self.hashes = {}
        self.dirty = set()
        for row in rows:
            row._resident_owner = self
            if row._exposed:
                self.hashes[row] = array_digest(row._weights)

    def matches(self, class_ids, rows):
        return (not self.detached and self.class_ids == tuple(int(i) for i in class_ids)
                and self.rows == tuple(rows)
                and all(row._resident_owner is self for row in rows))

    def _address(self, row):
        return int(self.device) + self.class_ids[self.rows.index(row)] * self.clauses * 4

    def prepare(self):
        for row in self.rows:
            if row._exposed:
                digest = array_digest(row._weights)
                if digest != self.hashes.get(row):
                    async_upload(self, self._address(row), row._weights, cuda=self.cuda)
                    self.hashes[row] = digest
                    self.dirty.discard(row)
                    self.generation += 1
        return self.device

    def expose(self, row):
        if row._exposed:
            self.prepare()
        if row in self.dirty:
            self.cuda.memcpy_dtoh(row._weights, self._address(row))
            self.dirty.remove(row)
        row._exposed = True
        self.hashes[row] = array_digest(row._weights)

    def trained(self):
        self.generation += 1
        self.dirty.update(self.rows)

    def snapshot(self, only=None):
        if self.detached:
            return
        self.prepare()
        for row in (self.rows if only is None else (only,)):
            if row in self.dirty:
                self.cuda.memcpy_dtoh(row._weights, self._address(row))
                self.dirty.remove(row)
                if row._exposed:
                    self.hashes[row] = array_digest(row._weights)

    def detach(self):
        if self.detached:
            return
        self.snapshot()
        for row in self.rows:
            row._resident_owner = None
        self.detached = True
