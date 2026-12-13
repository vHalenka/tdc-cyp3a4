"""Tensor implementation of the shared bank contract and prepared raw matching.

Specialized executors borrow stable device planes/masks. They own scheduling
and learning rules; this module owns storage synchronization and invalidation.
No graph concepts or CUDA/C++ kernel implementations are defined here.
"""
import operator
import numpy as np

_INT32_MAX = np.iinfo(np.int32).max
from .contract import bank_regions, checked_planes, region_index

class TensorClauseBankInterface:
    backend = 'Tensor'
    def __init__(self, bank): self.bank = bank

    @property
    def regions(self): return bank_regions(self.bank)

    def read_state(self, region=0, out=None):
        from .clause_bank_tensor_core import cuda
        index = region_index(region, self.regions)
        geometry = self.regions[index]
        if out is None: out = np.empty(geometry.shape, np.uint32)
        checked_planes(out, geometry, writable=True)
        self.bank._push()
        cuda.memcpy_dtoh(out, self.bank._scale_device(index))
        return out

    def write_state(self, planes, region=0):
        from .clause_bank_tensor_core import cuda
        index = region_index(region, self.regions)
        checked_planes(planes, self.regions[index])
        # Explicit state import is a blocking boundary, unlike prepared matching.
        epoch = getattr(self.bank, '_async_epoch', None)
        if epoch is not None: epoch.invalidate()
        # Honor pending host edits to other scales before replacing this region.
        self.bank._push()
        cuda.memcpy_htod(self.bank._scale_device(index), planes)
        host = self.bank.clause_bank if index == 0 else self.bank._scale_host_extra[index - 1]
        if host is not None: np.copyto(host.reshape(planes.shape), planes)
        self.mark_device_modified()

    def mark_device_modified(self, generation_steps=1):
        self.bank._host_valid = False
        self.bank._host_newer = False
        self.bank._prediction_generation = getattr(self.bank, '_prediction_generation', 0) + generation_steps

    def discard_host_copy(self):
        self.bank.clause_bank = None
        self.bank._host_valid = False

    def prepare_matcher(self):
        """Prepare raw Boolean row matching for a single flat automaton region.

        Patch aggregation and multiscale/fuzzy execution retain their specialized
        bank paths. Reject those here instead of silently flattening semantics.
        """
        if len(self.regions) != 1 or self.regions[0].patches != 1:
            raise ValueError('Prepared raw matching requires a single flat region')
        return PreparedTensorMatcher(self)

    def match_packed(self, inputs, reject_empty=False):
        # Existing general bank API retains convolution, mask and lifetime rules.
        if len(self.regions) != 1:
            raise ValueError('Use the specialized multiscale executor for multiple regions')
        if int(inputs.shape[0]) == 0:
            from .clause_bank_tensor_core import cuda
            self.bank._push()
            _, counts_device, _ = self.bank._single_masks(cache=True)
            counts = np.empty(self.regions[0].clauses, np.int32)
            cuda.memcpy_dtoh(counts, counts_device)
            return np.empty((0, self.regions[0].clauses), bool), counts
        if self.regions[0].patches == 1:
            hits, counts = self.bank.match_batch(inputs, reject_empty=reject_empty)
            return hits.view(np.bool_), counts
        # Matching does not choose feedback patches or consume the learner RNG.
        rng = self.bank.rng.get_state()
        try:
            hits, counts = self.bank.match_batch(inputs, reject_empty=reject_empty)
            return hits.view(np.bool_), counts
        finally:
            self.bank.rng.set_state(rng)

    @property
    def replay_identity(self):
        bank = self.bank
        return int(bank._ta_gpu), id(getattr(bank, '_runtime', None)), int(bank._filter)

    @property
    def profiling_enabled(self): return getattr(self.bank, '_profile_enabled', False)

    def capture_metadata(self):
        b = self.bank
        return getattr(b, '_host_valid', False), getattr(b, '_host_newer', False), getattr(b, '_prediction_generation', 0)

    def restore_metadata(self, metadata):
        self.bank._host_valid, self.bank._host_newer, self.bank._prediction_generation = metadata

    def set_recorder(self, recorder): self.bank._graph_recorder = recorder


class PreparedTensorMatcher:
    """Reusable, capture-safe scratch. Results expire at the next match.

    State/masks/counts handles are bank-owned and stable for this prepared view.
    External kernels may update them, then must call mark_device_modified; call
    refresh only if those kernels did not also publish matching masks/counts.
    Allocation is lazy on first shape growth, never hidden host staging.
    """
    output_layout = 'clause_major'

    def __init__(self, interface):
        self.interface = interface
        self.bank = interface.bank  # compatibility for existing bank consumers
        self.geometry = interface.regions[0]
        self.state_device = self.bank._ta_gpu
        self.chunks = self.geometry.chunks
        self.literal_filter = self.geometry.literal_filter
        self.generation = None
        self.refresh()

    def refresh(self):
        from .clause_bank_tensor_core import cuda
        bank = self.bank
        if bank._host_newer: bank._push()
        if not hasattr(self, '_pointers'):
            pointers = np.asarray([int(self.state_device)], dtype=np.uint64)
            self._pointers = bank._tc_buf('prepared_ptrs', pointers.nbytes)
            cuda.memcpy_htod(self._pointers, pointers)
            self.weights = bank._tc_buf('prepared_dummy_weights', bank.number_of_clauses * 4)
            cuda.memset_d32(self.weights, 0, bank.number_of_clauses)
        ptrs = self._pointers
        self.masks = bank._tc_buf('prepared_masks', bank._mask_bytes(1))
        self.counts = bank._tc_buf('prepared_counts', bank.number_of_clauses * 4)
        included = bank._tc_buf('prepared_included', bank.number_of_clauses * 4)
        bank._extract(ptrs, ptrs, self.masks, self.counts, included, 1, 0)
        self.generation = getattr(bank, '_prediction_generation', 0)

    def ensure_current(self):
        """Synchronize public state edits before borrowing prepared masks."""
        bank = self.bank
        if bank._host_newer: bank._push()
        if self.generation != getattr(bank, '_prediction_generation', 0): self.refresh()
        return self

    def match(self, inputs, rows):
        if isinstance(rows, (bool, np.bool_)):
            raise ValueError('Row count must be an integer in the int32 range')
        rows = operator.index(rows)
        if not 0 <= rows <= _INT32_MAX:
            raise ValueError('Row count must be an integer in the int32 range')
        self.ensure_current()
        bank = self.bank
        fired = bank._tc_buf('prepared_fired', max(4, rows * bank.number_of_clauses))
        bank._imma(inputs, self.masks, self.counts, self.weights, fired,
                   None, int(rows), 1, 0, 1, reduce_scores=False)
        return fired

    def mark_device_modified(self, generation_steps=1, masks_current=False):
        self.interface.mark_device_modified(generation_steps)
        self.generation = getattr(self.bank, '_prediction_generation', 0) if masks_current else None

    def read_state(self, out=None): return self.interface.read_state(out=out)
    def discard_host_copy(self): self.interface.discard_host_copy()
    @property
    def replay_identity(self): return self.interface.replay_identity
    @property
    def profiling_enabled(self): return self.interface.profiling_enabled
    def capture_metadata(self): return self.interface.capture_metadata(), self.generation
    def restore_metadata(self, metadata):
        bank_metadata, self.generation = metadata
        self.interface.restore_metadata(bank_metadata)
    def set_recorder(self, recorder): self.interface.set_recorder(recorder)
