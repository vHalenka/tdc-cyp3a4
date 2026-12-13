"""Persistent per-scale CUDA weights behind concatenated public class rows."""

import numpy as np

from tmu.weight_bank.weight_bank_cuda import ResidentWeights, WeightBankCUDA


class MultiScaleResidentWeights:
    """Own one packed allocation per patch scale without changing row aliases.

    A proxy is a contiguous view into the original class row. Each child's
    ordinary ResidentWeights tracks exposed proxy views, so public aliases on
    the original row keep the same synchronization semantics as a flat model.
    """

    def __init__(self, class_ids, rows, cuda, scales, clauses):
        self.class_ids = tuple(int(index) for index in class_ids)
        self.rows = tuple(rows)
        self.scales = int(scales)
        self.clauses = int(clauses)
        self.cuda = cuda
        if self.scales < 2 or self.clauses < 1:
            raise ValueError("multi-scale residency needs two scales and positive clauses")
        if len(self.class_ids) != len(self.rows) or not self.rows:
            raise ValueError("class IDs and weight rows must have equal nonzero length")
        if any(not isinstance(row, WeightBankCUDA) or row.number_of_clauses != self.scales * self.clauses
               for row in self.rows):
            raise ValueError("each class row must contain one clause segment per scale")
        self.scale_rows = []
        self.scale_owners = []
        for scale in range(self.scales):
            start = scale * self.clauses
            stop = start + self.clauses
            proxies = tuple(WeightBankCUDA(row._staging_weights()[start:stop], copy=False)
                            for row in self.rows)
            for real, proxy in zip(self.rows, proxies):
                proxy._exposed = real._exposed
            self.scale_rows.append(proxies)
            self.scale_owners.append(ResidentWeights(self.class_ids, proxies, cuda))
        self.scale_rows = tuple(self.scale_rows)
        self.scale_owners = tuple(self.scale_owners)
        self.detached = False
        for row in self.rows:
            row._resident_owner = self

    def matches(self, class_ids, rows, scales=None, clauses=None):
        return (not self.detached and self.class_ids == tuple(int(i) for i in class_ids)
                and self.rows == tuple(rows)
                and (scales is None or self.scales == int(scales))
                and (clauses is None or self.clauses == int(clauses))
                and all(row._resident_owner is self for row in self.rows))

    def prepare(self):
        return tuple(owner.prepare() for owner in self.scale_owners)

    def expose(self, row):
        index = self.rows.index(row)
        for owner, proxies in zip(self.scale_owners, self.scale_rows):
            owner.expose(proxies[index])

    def trained(self):
        for owner in self.scale_owners:
            owner.trained()

    def snapshot(self, only=None):
        if self.detached:
            return
        if only is None:
            for owner in self.scale_owners:
                owner.snapshot()
            return
        index = self.rows.index(only)
        for owner, proxies in zip(self.scale_owners, self.scale_rows):
            owner.snapshot(proxies[index])

    def detach(self):
        if self.detached:
            return
        self.snapshot()
        for owner in self.scale_owners:
            owner.detach()
        for row in self.rows:
            row._resident_owner = None
        self.detached = True
