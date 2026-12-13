"""Resident CUDA concept-set clause bank."""

import numpy as np
from pathlib import Path

from tmu.clause_bank.clause_bank_sets import ClauseBankSets


class ClauseBankSetsCUDA(ClauseBankSets):
    _device_fields = ("clause_bank_included", "clause_bank_included_length",
                      "clause_bank_excluded", "clause_bank_excluded_length")

    def __init__(self, *args, **kwargs):
        self.feedback_rng = kwargs.pop("feedback_rng", "cpu")
        if self.feedback_rng not in ("cpu", "parallel"):
            raise ValueError("feedback_rng must be 'cpu' or 'parallel'")
        super().__init__(*args, **kwargs)
        self._initialize_set_cuda()

    def _initialize_set_cuda(self):
        from tmu.clause_bank.clause_bank_tensor_core import _ensure_context
        from tmu.clause_bank.clause_bank_cuda import load_cuda_kernel
        import pycuda.driver as cuda
        _ensure_context()
        self._set_cuda = cuda
        rng_source = (Path(__file__).resolve().parent / "cuda/cpu_random.cuh").read_text()
        self._set_module = load_cuda_kernel([rng_source], "cuda/set_feedback.cu")
        self._set_masked_functions = {}
        for attribute, name, abi in (
                ("_set_match_fn", "tc_set_match", "PiPiPPPiiii"),
                ("_set_feedback_fn", "tc_set_feedback", "PiPiPPPPPiiiiiffIi"),
                ("_set_mt_coop_fn", "tc_set_feedback_mt_coop",
                 "PiPi" + "P" * 5 + "i" * 5 + "ddPPi" + "P" * 5),
                ("_set_mt_coop_resident_fn", "tc_set_feedback_mt_coop_resident",
                 "PiPi" + "P" * 5 + "i" * 5 + "PddPPii" + "P" * 5)):
            function = self._set_module.get_function(name)
            function.prepare(abi)
            setattr(self, attribute, function)
            masked = self._set_module.get_function(name + "_masked")
            masked.prepare(abi + "P")
            self._set_masked_functions[attribute] = masked
        self._set_mt_fn = self._set_module.get_function("tc_set_feedback_mt")
        self._set_mt_fn.prepare("PiPi" + "P" * 5 + "i" * 5 + "ddPPi")
        self._set_mt_resident_fn = self._set_module.get_function(
            "tc_set_feedback_mt_resident")
        self._set_mt_resident_fn.prepare("PiPi" + "P" * 5 + "i" * 5 + "PddPPii")
        self._set_buffers = {}
        self._set_literal_mask_key = None
        for name in (*self._device_fields, "encoded_concept_sets"):
            host = getattr(self, name)
            pointer = self._buffer(name, host.nbytes)
            cuda.memcpy_htod(pointer, host)
        if self.feedback_rng == "cpu":
            state = self.rng.get_state()
            self._mt_keys_gpu = cuda.mem_alloc(624 * 4)
            self._mt_position_gpu = cuda.mem_alloc(4)
            cuda.memcpy_htod(self._mt_keys_gpu, np.ascontiguousarray(state[1], np.uint32))
            cuda.memcpy_htod(self._mt_position_gpu, np.array([state[2]], np.int32))
            self._mt_host_valid = True
        self._set_host_valid = True
        self._set_host_dirty = False

    def __getstate__(self):
        self.synchronize_clause_bank()
        state = super().__getstate__()
        return {key: value for key, value in state.items()
                if key not in {"_set_cuda", "_set_module", "_set_match_fn",
                               "_set_feedback_fn", "_set_mt_fn", "_set_mt_resident_fn",
                               "_set_mt_coop_fn", "_set_mt_coop_resident_fn",
                               "_set_masked_functions", "_set_literal_mask_key",
                               "_mt_keys_gpu", "_mt_position_gpu", "_mt_host_valid",
                               "_set_buffers",
                               "_resident_weight_owner"}}

    def __setstate__(self, state):
        super().__setstate__(state)
        if not hasattr(self, "feedback_rng"):
            self.feedback_rng = "parallel"
        self._initialize_set_cuda()

    def _buffer(self, name, size):
        item = self._set_buffers.get(name)
        if item is None or item[1] < size:
            item = (self._set_cuda.mem_alloc(max(int(size), 4)), int(size))
            self._set_buffers[name] = item
        return item[0]

    def _state(self):
        if self._set_host_dirty:
            for name in self._device_fields:
                self._set_cuda.memcpy_htod(self._set_buffers[name][0], getattr(self, name))
            self._set_host_dirty = False
        return [self._set_buffers[name][0] for name in self._device_fields]

    def _mt_scratch(self):
        clauses = int(self.number_of_clauses)
        slots = clauses * int(self.number_of_concept_sets)
        return [self._buffer(name, size * 4) for name, size in (
            ("mt_fires", clauses), ("mt_member_flags", slots),
            ("mt_accepted", clauses), ("mt_included_delta", slots),
            ("mt_excluded_delta", slots))]

    def synchronize_clause_bank(self):
        if not self._set_host_valid:
            for name in self._device_fields:
                self._set_cuda.memcpy_dtoh(getattr(self, name), self._set_buffers[name][0])
            self._set_host_valid = True
        if self.feedback_rng == "cpu" and not self._mt_host_valid:
            keys = np.empty(624, np.uint32)
            position = np.empty(1, np.int32)
            self._set_cuda.memcpy_dtoh(keys, self._mt_keys_gpu)
            self._set_cuda.memcpy_dtoh(position, self._mt_position_gpu)
            old = self.rng.get_state()
            self.rng.set_state((old[0], keys, int(position[0]), old[3], old[4]))
            self._mt_host_valid = True
        return self

    def prepare_X_loss_guided(self, X):
        """Upload CSR indices once for the class-private loss-guided loop."""
        from tmu.models.tensor_lists import stage_list_rows
        encoded = self.prepare_X(X)
        try:
            return stage_list_rows(self, encoded)
        except self._set_cuda.MemoryError:
            return encoded

    def _device_row(self, encoded_X, e):
        staged_row = getattr(encoded_X, "row", None)
        if callable(staged_row):
            return staged_row(e)
        row = np.ascontiguousarray(self._row(encoded_X, e), np.uint32)
        pointer = self._buffer("row", row.nbytes)
        if row.size:
            self._set_cuda.memcpy_htod(pointer, row)
        return pointer, int(row.size)

    def _device_literal_mask(self, literal_active):
        mask = self._packed_literal_mask(literal_active)
        if mask is None:
            return None
        pointer = self._buffer("concept_active", mask.nbytes)
        key = mask.tobytes()
        if key != self._set_literal_mask_key:
            self._set_cuda.memcpy_htod(pointer, mask)
            self._set_literal_mask_key = key
        return pointer

    def _call_set_kernel(self, attribute, literal_gpu, *args):
        if literal_gpu is None:
            getattr(self, attribute).prepared_call(*args)
        else:
            self._set_masked_functions[attribute].prepared_call(*args, literal_gpu)

    def _match_device(self, encoded_X, e, reject_empty, literal_active=None):
        row, count = self._device_row(encoded_X, e)
        output = self._buffer("output", self.clause_output.nbytes)
        self.match_resident_row(row, count, output, reject_empty,
                                literal_gpu=self._device_literal_mask(literal_active))
        self._set_cuda.memcpy_dtoh(self.clause_output, output)
        return self.clause_output.copy()

    def match_resident_row(self, indices_gpu, count, output_gpu, reject_empty=False,
                           literal_gpu=None):
        """Match one staged CSR row without returning clause outputs to Python."""
        inc, il, _, _ = self._state()
        clauses = int(self.number_of_clauses)
        self._call_set_kernel("_set_match_fn", literal_gpu,
            ((clauses + 127) // 128, 1, 1), (128, 1, 1), indices_gpu,
            int(count), self._set_buffers["encoded_concept_sets"][0],
            int(self.number_of_element_chunks), inc, il, output_gpu, clauses,
            int(self.number_of_concept_sets), int(bool(reject_empty)),
            int(self.match_count))

    def feedback_resident_row(self, indices_gpu, count, clause_active_gpu,
                              mode, seed, probability_gpu=None, polarity=0,
                              scale=1.0, literal_gpu=None):
        """Update from a staged row, preserving the bank's chosen RNG contract."""
        inc, il, exc, el = self._state()
        clauses = int(self.number_of_clauses)
        self._set_host_valid = False
        if self.feedback_rng == "cpu":
            if probability_gpu is None:
                raise ValueError("Resident CPU-compatible feedback needs device probability")
            self._call_set_kernel("_set_mt_coop_resident_fn", literal_gpu,
                (1, 1, 1), (128, 1, 1), indices_gpu, int(count),
                self._set_buffers["encoded_concept_sets"][0],
                int(self.number_of_element_chunks), inc, il, exc, el,
                clause_active_gpu, clauses, int(self.number_of_concept_sets),
                int(self.number_of_states), int(self.max_included_literals),
                int(self.boost_true_positive_feedback), probability_gpu,
                float(scale), 1.0 / float(self.s), self._mt_keys_gpu,
                self._mt_position_gpu, int(mode), int(polarity),
                *self._mt_scratch())
            self._mt_host_valid = False
            return
        self._call_set_kernel("_set_feedback_fn", literal_gpu,
            ((clauses + 127) // 128, 1, 1), (128, 1, 1), indices_gpu,
            int(count), self._set_buffers["encoded_concept_sets"][0],
            int(self.number_of_element_chunks), inc, il, exc, el,
            clause_active_gpu, clauses, int(self.number_of_concept_sets),
            int(self.number_of_states), int(self.max_included_literals),
            int(self.boost_true_positive_feedback), 1.0, 1.0 / float(self.s),
            int(seed) & 0xffffffff, int(mode))

    def calculate_clause_outputs_predict(self, encoded_X, e):
        return self._match_device(encoded_X, e, True)

    def calculate_clause_outputs_update(self, literal_active, encoded_X, e):
        return self._match_device(encoded_X, e, False, literal_active)

    def _feedback_device(self, mode, update_p, clause_active, literal_active, encoded_X, e):
        if not 0 <= float(update_p) <= 1:
            raise ValueError("update_p must be between zero and one")
        active = np.ascontiguousarray(clause_active, np.int32).reshape(-1)
        if active.size != self.number_of_clauses:
            raise ValueError("Clause active width is incorrect")
        literal_gpu = self._device_literal_mask(literal_active)
        row, count = self._device_row(encoded_X, e)
        active_ptr = self._buffer("active", active.nbytes)
        self._set_cuda.memcpy_htod(active_ptr, active)
        inc, il, exc, el = self._state()
        clauses = int(self.number_of_clauses)
        if self.feedback_rng == "cpu":
            self._call_set_kernel("_set_mt_coop_fn", literal_gpu,
                (1, 1, 1), (128, 1, 1), row, count,
                self._set_buffers["encoded_concept_sets"][0],
                int(self.number_of_element_chunks), inc, il, exc, el,
                active_ptr, clauses, int(self.number_of_concept_sets),
                int(self.number_of_states), int(self.max_included_literals),
                int(self.boost_true_positive_feedback), float(update_p),
                1.0 / float(self.s), self._mt_keys_gpu,
                self._mt_position_gpu, int(mode), *self._mt_scratch())
            self._set_host_valid = False
            self._mt_host_valid = False
            return
        self._call_set_kernel("_set_feedback_fn", literal_gpu,
            ((clauses + 127) // 128, 1, 1), (128, 1, 1), row, count,
            self._set_buffers["encoded_concept_sets"][0], int(self.number_of_element_chunks),
            inc, il, exc, el, active_ptr, clauses, int(self.number_of_concept_sets),
            int(self.number_of_states), int(self.max_included_literals),
            int(self.boost_true_positive_feedback), float(update_p), 1.0 / float(self.s),
            int(self.rng.randint(1, 2**31 - 1)) & 0xffffffff, int(mode))
        self._set_host_valid = False

    def type_i_feedback(self, update_p, clause_active, literal_active, encoded_X, e):
        self._feedback_device(1, update_p, clause_active, literal_active, encoded_X, e)

    def type_ii_feedback(self, update_p, clause_active, literal_active, encoded_X, e):
        self._feedback_device(2, update_p, clause_active, literal_active, encoded_X, e)

    def number_of_include_actions(self, clause):
        self.synchronize_clause_bank()
        return super().number_of_include_actions(clause)

    def number_of_exclude_actions(self, clause):
        self.synchronize_clause_bank()
        return super().number_of_exclude_actions(clause)

    def get_ta_action(self, clause, ta):
        self.synchronize_clause_bank()
        return super().get_ta_action(clause, ta)

    def get_ta_state(self, clause, ta):
        self.synchronize_clause_bank()
        return super().get_ta_state(clause, ta)

    def get_literals(self):
        self.synchronize_clause_bank()
        return super().get_literals()

    def set_ta_state(self, clause, ta, state):
        self.synchronize_clause_bank()
        super().set_ta_state(clause, ta, state)
        self._set_host_dirty = True

    def calculate_literal_clause_frequency(self, clause_active):
        self.synchronize_clause_bank()
        return super().calculate_literal_clause_frequency(clause_active)
