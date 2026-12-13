"""CUDA implementation of the native sparse-list clause bank.

The original host arrays remain canonical for inspection and checkpoints.
The list arrays remain on CUDA across calls. Inspection and checkpoints refresh
the canonical host arrays when requested.
"""

import numpy as np
from pathlib import Path

from tmu.clause_bank.clause_bank_sparse import ClauseBankSparse


class ClauseBankSparseCUDA(ClauseBankSparse):
    _device_fields = (
        "clause_bank_included", "clause_bank_included_length",
        "clause_bank_excluded", "clause_bank_excluded_length",
        "clause_bank_unallocated", "clause_bank_unallocated_length",
    )

    def __init__(self, *args, **kwargs):
        self.feedback_rng = kwargs.pop("feedback_rng", "cpu")
        if self.feedback_rng not in ("cpu", "parallel"):
            raise ValueError("feedback_rng must be 'cpu' or 'parallel'")
        super().__init__(*args, **kwargs)
        self._initialize_sparse_cuda()

    def _initialize_sparse_cuda(self):
        from tmu.clause_bank.clause_bank_tensor_core import _ensure_context
        from tmu.clause_bank.clause_bank_cuda import load_cuda_kernel
        import pycuda.driver as cuda

        _ensure_context()
        self._sparse_cuda = cuda
        rng_source = (Path(__file__).resolve().parent / "cuda/cpu_random.cuh").read_text()
        self._sparse_module = load_cuda_kernel([rng_source], "cuda/sparse_feedback.cu")
        self._sparse_match_fn = self._sparse_module.get_function("cbs_cuda_match")
        self._sparse_match_fn.prepare("PPPPPiii")
        self._sparse_feedback_fn = self._sparse_module.get_function("cbs_cuda_feedback")
        self._sparse_feedback_fn.prepare("P" * 9 + "i" * 8 + "ffIi")
        self._sparse_feedback_pcg_fn = self._sparse_module.get_function(
            "cbs_cuda_feedback_pcg")
        self._sparse_feedback_pcg_fn.prepare("P" * 11 + "i" * 8 + "fdii" + "P" * 6)
        self._sparse_buffers = {}
        for name in self._device_fields:
            host = getattr(self, name)
            pointer = self._sparse_buffer(name, host.nbytes)
            cuda.memcpy_htod(pointer, host)
        if self.feedback_rng == "cpu":
            if not hasattr(self, "_sparse_pcg_state"):
                self._sparse_pcg_state = (0xcafef00dd15ea5e5 if self.seed is None
                                          else int(self.seed) & 0xffffffffffffffff)
            self._sparse_pcg_gpu = cuda.mem_alloc(8)
            cuda.memcpy_htod(self._sparse_pcg_gpu,
                             np.array([self._sparse_pcg_state], np.uint64))
            self._sparse_pcg_host_valid = True
            self._sparse_pcg_shared = False
        self._sparse_host_valid = True
        self._sparse_host_dirty = False

    def __getstate__(self):
        self.synchronize_clause_bank()
        state = super().__getstate__()
        return {key: value for key, value in state.items()
                if key not in {"_sparse_cuda", "_sparse_module", "_sparse_match_fn",
                               "_sparse_feedback_fn", "_sparse_feedback_pcg_fn",
                               "_sparse_pcg_gpu", "_sparse_pcg_host_valid",
                               "_sparse_pcg_shared",
                               "_sparse_buffers",
                               "_resident_weight_owner"}}

    def __setstate__(self, state):
        super().__setstate__(state)
        if not hasattr(self, "feedback_rng"):
            self.feedback_rng = "parallel"
        self._initialize_sparse_cuda()

    def _sparse_buffer(self, name, size):
        item = self._sparse_buffers.get(name)
        if item is None or item[1] < size:
            item = (self._sparse_cuda.mem_alloc(max(int(size), 4)), int(size))
            self._sparse_buffers[name] = item
        return item[0]

    def _stage_sparse(self, names):
        if self._sparse_host_dirty:
            for name in self._device_fields:
                self._sparse_cuda.memcpy_htod(self._sparse_buffers[name][0], getattr(self, name))
            self._sparse_host_dirty = False
        return [self._sparse_buffers[name][0] for name in names]

    def _sparse_pcg_scratch(self):
        clauses = int(self.number_of_clauses)
        slots = clauses * int(self.number_of_literals)
        return [self._sparse_buffer(name, size * 4) for name, size in (
            ("pcg_fires", clauses), ("pcg_branches", clauses),
            ("pcg_included_delta", slots), ("pcg_excluded_delta", slots),
            ("pcg_virtual_literal", slots), ("pcg_virtual_state", slots))]

    def bind_model_pcg(self, pointer):
        """Make public bank feedback and checkpoints use the model's live stream."""
        if self.feedback_rng != "cpu":
            raise ValueError("Only CPU-compatible sparse banks use a model PCG stream")
        self._sparse_pcg_gpu = pointer
        self._sparse_pcg_shared = True
        self._sparse_pcg_host_valid = False

    def synchronize_clause_bank(self):
        """Refresh native sparse lists before public inspection or checkpointing."""
        if not self._sparse_host_valid:
            for name in self._device_fields:
                self._sparse_cuda.memcpy_dtoh(getattr(self, name), self._sparse_buffers[name][0])
            self._sparse_host_valid = True
        if self.feedback_rng == "cpu" and (
                self._sparse_pcg_shared or not self._sparse_pcg_host_valid):
            state = np.empty(1, np.uint64)
            self._sparse_cuda.memcpy_dtoh(state, self._sparse_pcg_gpu)
            self._sparse_pcg_state = int(state[0])
            self._sparse_pcg_host_valid = True
        return self

    def number_of_include_actions(self, clause):
        self.synchronize_clause_bank()
        return super().number_of_include_actions(clause)

    def number_of_exclude_actions(self, clause):
        self.synchronize_clause_bank()
        return super().number_of_exclude_actions(clause)

    def number_of_absorbed_include_actions(self, clause):
        self.synchronize_clause_bank()
        return super().number_of_absorbed_include_actions(clause)

    def number_of_unallocated_literals(self, clause):
        self.synchronize_clause_bank()
        return super().number_of_unallocated_literals(clause)

    def get_ta_action(self, clause, ta):
        self.synchronize_clause_bank()
        return super().get_ta_action(clause, ta)

    def get_ta_state(self, clause, ta):
        self.synchronize_clause_bank()
        return super().get_ta_state(clause, ta)

    def get_literals(self):
        self.synchronize_clause_bank()
        literals = np.zeros((self.number_of_clauses, self.number_of_literals), np.int8)
        for clause in range(self.number_of_clauses):
            length = int(self.clause_bank_included_length[clause])
            literals[clause, self.clause_bank_included[clause, :length, 0]] = 1
        return literals

    def set_ta_state(self, clause, ta, state):
        """Apply a public host edit to the native list representation."""
        self.synchronize_clause_bank()
        clause, ta, state = int(clause), int(ta), int(state)
        if not 0 <= clause < self.number_of_clauses or not 0 <= ta < self.number_of_literals:
            raise IndexError("Sparse TA coordinate is out of bounds")
        if not 0 <= state < self.number_of_states:
            raise ValueError("Sparse TA state is out of bounds")
        inc = self.clause_bank_included[clause]
        exc = self.clause_bank_excluded[clause]
        il = int(self.clause_bank_included_length[clause])
        el = int(self.clause_bank_excluded_length[clause])
        include = state >= self.number_of_states // 2
        positions = np.flatnonzero(inc[:il, 0] == ta)
        if len(positions):
            position = int(positions[0])
            if include:
                inc[position, 1] = state
            else:
                exc[el] = (ta, state)
                self.clause_bank_excluded_length[clause] = el + 1
                inc[position] = inc[il - 1]
                self.clause_bank_included_length[clause] = il - 1
        else:
            positions = np.flatnonzero(exc[:el, 0] == ta)
            if len(positions):
                position = int(positions[0])
                if include:
                    inc[il] = (ta, state)
                    self.clause_bank_included_length[clause] = il + 1
                    exc[position] = exc[el - 1]
                    self.clause_bank_excluded_length[clause] = el - 1
                else:
                    exc[position, 1] = state
            else:
                unused = self.clause_bank_unallocated[clause]
                ul = int(self.clause_bank_unallocated_length[clause])
                positions = np.flatnonzero(unused[:ul] == ta)
                if not len(positions):
                    raise ValueError("Sparse literal is not allocated or unallocated")
                position = int(positions[0])
                unused[position] = unused[ul - 1]
                self.clause_bank_unallocated_length[clause] = ul - 1
                if include:
                    inc[il] = (ta, state)
                    self.clause_bank_included_length[clause] = il + 1
                else:
                    exc[el] = (ta, state)
                    self.clause_bank_excluded_length[clause] = el + 1
        self._sparse_host_dirty = True

    def _encoded_row(self, encoded_X, e):
        csr = encoded_X[0] if isinstance(encoded_X, tuple) else encoded_X
        if not 0 <= int(e) < csr.shape[0]:
            raise IndexError("Sparse row index is out of bounds")
        indices = csr.indices[csr.indptr[e]:csr.indptr[e + 1]]
        features = int(self.number_of_features)
        if np.any(indices < 0) or np.any(indices >= features):
            raise ValueError("Sparse feature index is out of bounds")
        result = np.zeros(int(self.number_of_ta_chunks), dtype=np.uint32)
        for literal in range(features, int(self.number_of_literals)):
            result[literal >> 5] |= np.uint32(1 << (literal & 31))
        for feature in indices:
            feature = int(feature)
            result[feature >> 5] |= np.uint32(1 << (feature & 31))
            neg = feature + features
            result[neg >> 5] &= np.uint32(~(1 << (neg & 31)) & 0xffffffff)
        return result

    def _match(self, encoded_X, e, literal_active, reject_empty):
        literals = int(self.number_of_literals)
        clauses = int(self.number_of_clauses)
        active = np.ascontiguousarray(literal_active, dtype=np.uint32).reshape(-1)
        if active.size != self.number_of_ta_chunks:
            raise ValueError("Sparse literal mask has the wrong width")
        Xi = self._encoded_row(encoded_X, e)
        x_ptr = self._sparse_buffer("Xi", Xi.nbytes)
        a_ptr = self._sparse_buffer("active", active.nbytes)
        self._sparse_cuda.memcpy_htod(x_ptr, Xi)
        self._sparse_cuda.memcpy_htod(a_ptr, active)
        included, lengths = self._stage_sparse(
            ("clause_bank_included", "clause_bank_included_length"))
        output = self._sparse_buffer("output", clauses * 4)
        self._sparse_match_fn.prepared_call(
            ((clauses + 127) // 128, 1, 1), (128, 1, 1),
            x_ptr, a_ptr, included, lengths, output, clauses, literals,
            int(bool(reject_empty)))
        self._sparse_cuda.memcpy_dtoh(self.clause_output, output)
        return self.clause_output

    def match_resident_row(self, x_gpu, literal_gpu, output_gpu, reject_empty=False):
        """Match one staged bit row without returning clause outputs to Python."""
        included, lengths = self._stage_sparse(
            ("clause_bank_included", "clause_bank_included_length"))
        clauses = int(self.number_of_clauses)
        self._sparse_match_fn.prepared_call(
            ((clauses + 127) // 128, 1, 1), (128, 1, 1),
            x_gpu, literal_gpu, included, lengths, output_gpu, clauses,
            int(self.number_of_literals), int(bool(reject_empty)))

    def feedback_resident_row(self, x_gpu, literal_gpu, clause_active_gpu,
                              mode, seed, probability_gpu=None, polarity=0,
                              scale=1.0, pcg_gpu=None):
        """Use the shared model PCG stream or the explicit parallel hash path."""
        fields = self._stage_sparse(self._device_fields)
        clauses = int(self.number_of_clauses)
        self._sparse_host_valid = False
        if self.feedback_rng == "cpu":
            if probability_gpu is None or pcg_gpu is None:
                raise ValueError("CPU-compatible sparse feedback needs probability and PCG")
            self.bind_model_pcg(pcg_gpu)
            self._sparse_feedback_pcg_fn.prepared_call(
                (1, 1, 1), (128, 1, 1), *fields, x_gpu, literal_gpu,
                clause_active_gpu, probability_gpu, pcg_gpu, clauses,
                int(self.number_of_literals), int(self.number_of_states),
                int(self.max_included_literals), int(self.absorbing),
                int(self.feedback_rate_excluded_literals),
                int(self.literal_insertion_state),
                int(self.boost_true_positive_feedback), float(self.s),
                float(scale), int(mode), int(polarity),
                *self._sparse_pcg_scratch())
            return
        self._sparse_feedback_fn.prepared_call(
            ((clauses + 127) // 128, 1, 1), (128, 1, 1),
            *fields, x_gpu, literal_gpu, clause_active_gpu,
            clauses, int(self.number_of_literals), int(self.number_of_states),
            int(self.max_included_literals), int(self.absorbing),
            int(self.feedback_rate_excluded_literals), int(self.literal_insertion_state),
            int(self.boost_true_positive_feedback), float(self.s), 1.0,
            int(seed) & 0xffffffff, int(mode))

    def calculate_clause_outputs_predict(self, encoded_X, e):
        full = np.full(self.number_of_ta_chunks, 0xffffffff, np.uint32)
        return self._match(encoded_X, e, full, True)

    def calculate_clause_outputs_update(self, literal_active, encoded_X, e):
        return self._match(encoded_X, e, literal_active, False)

    def _feedback(self, mode, update_p, clause_active, literal_active, encoded_X, e):
        if not 0 <= float(update_p) <= 1:
            raise ValueError("update_p must be between zero and one")
        if self.feedback_rate_excluded_literals < 1 or self.number_of_states < 2:
            raise ValueError("Sparse feedback rate and state count must be positive")
        clauses = int(self.number_of_clauses)
        active = np.ascontiguousarray(clause_active, dtype=np.int32).reshape(-1)
        literal = np.ascontiguousarray(literal_active, dtype=np.uint32).reshape(-1)
        if active.size != clauses or literal.size != self.number_of_ta_chunks:
            raise ValueError("Sparse clause or literal mask width is incorrect")
        Xi = self._encoded_row(encoded_X, e)
        x_ptr = self._sparse_buffer("Xi", Xi.nbytes)
        a_ptr = self._sparse_buffer("active", literal.nbytes)
        c_ptr = self._sparse_buffer("clause_active", active.nbytes)
        self._sparse_cuda.memcpy_htod(x_ptr, Xi)
        self._sparse_cuda.memcpy_htod(a_ptr, literal)
        self._sparse_cuda.memcpy_htod(c_ptr, active)
        fields = self._stage_sparse(self._device_fields)
        if self.feedback_rng == "cpu":
            p_ptr = self._sparse_buffer("probability", 4)
            self._sparse_cuda.memcpy_htod(p_ptr, np.array([update_p], np.float32))
            self._sparse_feedback_pcg_fn.prepared_call(
                (1, 1, 1), (128, 1, 1), *fields, x_ptr, a_ptr, c_ptr,
                p_ptr, self._sparse_pcg_gpu, clauses,
                int(self.number_of_literals), int(self.number_of_states),
                int(self.max_included_literals), int(self.absorbing),
                int(self.feedback_rate_excluded_literals),
                int(self.literal_insertion_state),
                int(self.boost_true_positive_feedback), float(self.s),
                1.0, int(mode), 0, *self._sparse_pcg_scratch())
            self._sparse_host_valid = False
            self._sparse_pcg_host_valid = False
            return
        self._sparse_feedback_fn.prepared_call(
            ((clauses + 127) // 128, 1, 1), (128, 1, 1),
            *fields, x_ptr, a_ptr, c_ptr, clauses, int(self.number_of_literals),
            int(self.number_of_states), int(self.max_included_literals), int(self.absorbing),
            int(self.feedback_rate_excluded_literals), int(self.literal_insertion_state),
            int(self.boost_true_positive_feedback), float(self.s), float(update_p),
            int(self.rng.randint(1, 2**31 - 1)) & 0xffffffff, int(mode))
        self._sparse_host_valid = False

    def type_i_feedback(self, update_p, clause_active, literal_active, encoded_X, e):
        self._feedback(1, update_p, clause_active, literal_active, encoded_X, e)

    def type_ii_feedback(self, update_p, clause_active, literal_active, encoded_X, e):
        self._feedback(2, update_p, clause_active, literal_active, encoded_X, e)
