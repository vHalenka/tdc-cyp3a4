"""Type III feedback state and device launch for Tensor clause banks."""

import numpy as np

from tmu.clause_bank.tensor_data import encoded_rows


class TensorTypeIIIMixin:
    """Own independent automata and target masks alongside the main TA bank."""

    @staticmethod
    def _type_iii_transient_fields():
        return {"_type_iii_fn", "_scalar_feedback_fn", "_ind_gpu", "_target_gpu",
                "_ind_host_valid"}

    def _initialize_type_iii_host_state(self):
        clauses = int(self.number_of_clauses)
        chunks = int(self.number_of_ta_chunks)
        bits = int(self.number_of_state_bits_ind)
        if bits < 1 or bits > 16:
            raise ValueError("Type III independent state requires 1 to 16 bits")
        expected = clauses * chunks * bits
        current = getattr(self, "clause_bank_ind", None)
        if current is None:
            self.clause_bank_ind = np.full(expected, 0xffffffff, dtype=np.uint32)
        elif current.dtype != np.uint32 or current.size != expected:
            raise ValueError("Independent TA state has the wrong shape")
        current = getattr(self, "clause_and_target", None)
        if current is None:
            self.clause_and_target = np.zeros(clauses * chunks, dtype=np.uint32)
        elif current.dtype != np.uint32 or current.size != clauses * chunks:
            raise ValueError("Clause target mask has the wrong shape")

    def _initialize_type_iii_device_state(self):
        from tmu.clause_bank.clause_bank_tensor_core import cuda, _tc_module
        self._initialize_type_iii_host_state()
        self._ind_gpu = cuda.mem_alloc(max(self.clause_bank_ind.nbytes, 4))
        self._target_gpu = cuda.mem_alloc(max(self.clause_and_target.nbytes, 4))
        cuda.memcpy_htod(self._ind_gpu, self.clause_bank_ind)
        cuda.memcpy_htod(self._target_gpu, self.clause_and_target)
        self._ind_host_valid = True
        self._type_iii_fn = _tc_module().get_function("tc_type_iii_feedback")
        self._type_iii_fn.prepare("PPPPPPiiiiif fIIi".replace(" ", ""))

    def synchronize_type_iii_state(self):
        """Refresh independent state and clause target arrays for inspection/checkpoints."""
        from tmu.clause_bank.clause_bank_tensor_core import cuda
        if not getattr(self, "_ind_host_valid", True):
            cuda.memcpy_dtoh(self.clause_bank_ind, self._ind_gpu)
            cuda.memcpy_dtoh(self.clause_and_target, self._target_gpu)
            self._ind_host_valid = True
        return self.clause_bank_ind, self.clause_and_target

    def get_independent_ta_state(self, clause, ta):
        self.synchronize_type_iii_state()
        clause, ta = int(clause), int(ta)
        if not 0 <= clause < self.number_of_clauses or not 0 <= ta < self.number_of_literals:
            raise IndexError("Independent TA coordinate is out of bounds")
        bits, chunks = int(self.number_of_state_bits_ind), int(self.number_of_ta_chunks)
        start = (clause * chunks + ta // 32) * bits
        mask = 1 << (ta % 32)
        return sum(1 << bit for bit in range(bits)
                   if int(self.clause_bank_ind[start + bit]) & mask)

    def get_independent_ta_action(self, clause, ta):
        return bool(self.get_independent_ta_state(clause, ta) &
                    (1 << (int(self.number_of_state_bits_ind) - 1)))

    def get_independent_literals(self):
        self.synchronize_type_iii_state()
        result = np.empty((self.number_of_clauses, self.number_of_literals), np.uint32)
        bits, chunks = int(self.number_of_state_bits_ind), int(self.number_of_ta_chunks)
        planes = self.clause_bank_ind.reshape(self.number_of_clauses, chunks, bits)
        for literal in range(self.number_of_literals):
            result[:, literal] = ((planes[:, literal // 32, bits - 1] >>
                                   np.uint32(literal % 32)) & np.uint32(1))
        return result

    def calculate_independent_literal_clause_frequency(self, clause_active):
        active = np.ascontiguousarray(clause_active, dtype=np.uint32).reshape(-1)
        if active.size != self.number_of_clauses:
            raise ValueError("Clause active width is incorrect")
        literals = self.get_independent_literals()
        return (literals * active[:, None]).sum(axis=0, dtype=np.uint32)

    def _type_iii_feedback_device(self, x_gpu, clause_active_gpu,
                                  literal_active_gpu, update_p, target, seed):
        """Resident entry point: X points at the first encoded patch for one row."""
        clauses = int(self.number_of_clauses)
        plan = self._linear_launch("tc_type_iii_feedback", self._type_iii_fn, clauses, preferred=128)
        self._type_iii_fn.prepared_call(
            (plan.blocks, 1, 1), (plan.threads, 1, 1), self._ta_gpu, self._ind_gpu,
            self._target_gpu, x_gpu, clause_active_gpu, literal_active_gpu,
            clauses, int(self.number_of_ta_chunks), int(self.number_of_state_bits_ta),
            int(self.number_of_state_bits_ind), int(self.number_of_patches),
            float(update_p), float(self.d), int(self._filter) & 0xffffffff,
            int(seed) & 0xffffffff, int(bool(target)))
        self._host_valid = False
        self._ind_host_valid = False
        self._host_newer = False
        self._prediction_generation = getattr(self, "_prediction_generation", 0) + 1

    def _scalar_feedback_device(self, x_gpu, clause_active_gpu,
                                literal_active_gpu, update_p, mode, seed, specificity=None):
        """Resident Type I/II entry point for ordered scalar model training."""
        s = self.s[0] if isinstance(self.s, (tuple, list, np.ndarray)) else self.s
        if specificity is not None:
            s = specificity
        if not np.isfinite(s) or float(s) <= 0:
            raise ValueError("s must be positive and finite")
        if not hasattr(self, "_scalar_feedback_fn"):
            from tmu.clause_bank.clause_bank_tensor_core import _tc_module

            self._scalar_feedback_fn = _tc_module().get_function("tc_scalar_feedback")
            self._scalar_feedback_fn.prepare("PPPPiiiiiiffIIi")
        plan = self._linear_launch("tc_scalar_feedback", self._scalar_feedback_fn,
                                   self.number_of_clauses, preferred=128)
        self._scalar_feedback_fn.prepared_call(
            (plan.blocks, 1, 1), (plan.threads, 1, 1),
            self._ta_gpu, x_gpu, clause_active_gpu, literal_active_gpu,
            int(self.number_of_clauses), int(self.number_of_ta_chunks),
            int(self.number_of_state_bits_ta), int(self.number_of_patches),
            int(self.max_included_literals), int(self.boost_true_positive_feedback),
            float(update_p), 1.0 / float(s), int(self._filter) & 0xffffffff,
            int(seed) & 0xffffffff, int(mode))
        self._host_valid = False
        self._host_newer = False
        self._prediction_generation = getattr(self, "_prediction_generation", 0) + 1

    def _scalar_feedback(self, update_p, clause_active, literal_active, encoded_X, e, mode, specificity=None):
        from tmu.clause_bank.clause_bank_tensor_core import _ensure_context
        if not 0 <= float(update_p) <= 1:
            raise ValueError("update_p must be between zero and one")
        encoded = encoded_rows(encoded_X)
        if not 0 <= int(e) < len(encoded):
            raise IndexError("Encoded row index is out of bounds")
        clauses, chunks, patches = (int(self.number_of_clauses),
                                    int(self.number_of_ta_chunks), int(self.number_of_patches))
        active = np.ascontiguousarray(clause_active, dtype=np.int32).reshape(-1)
        literal = np.ascontiguousarray(literal_active, dtype=np.uint32).reshape(-1)
        if active.size != clauses or literal.size != chunks:
            raise ValueError("Clause or literal mask width is incorrect")
        if int(np.prod(encoded.shape[1:])) != chunks * patches:
            raise ValueError("Encoded row width must match the patch geometry")
        _ensure_context()
        self._push()
        x_gpu = self._upload_x(encoded[int(e):int(e) + 1])
        active_gpu = self._upload_array("scalar_clause_active", active, np.int32)
        literal_gpu = self._upload_array("scalar_literal_active", literal, np.uint32)
        self._scalar_feedback_device(
            x_gpu, active_gpu, literal_gpu, update_p, mode,
            int(self.rng.randint(1, 2**31 - 1)), specificity=specificity)

    def type_i_feedback(self, update_p, clause_active, literal_active, encoded_X, e):
        self._scalar_feedback(update_p, clause_active, literal_active, encoded_X, e, 1)

    def type_ii_feedback(self, update_p, clause_active, literal_active, encoded_X, e):
        self._scalar_feedback(update_p, clause_active, literal_active, encoded_X, e, 2)

    def type_iii_feedback(self, update_p, clause_active, literal_active,
                          encoded_X, e, target):
        """Apply native Type III rules to one encoded row on CUDA."""
        from tmu.clause_bank.clause_bank_tensor_core import _ensure_context
        if not 0 <= float(update_p) <= 1:
            raise ValueError("update_p must be between zero and one")
        if not np.isfinite(self.d) or self.d <= 0:
            raise ValueError("d must be positive and finite")
        encoded = encoded_rows(encoded_X)
        if not 0 <= int(e) < len(encoded):
            raise IndexError("Encoded row index is out of bounds")
        clauses, chunks, patches = (int(self.number_of_clauses),
                                    int(self.number_of_ta_chunks), int(self.number_of_patches))
        active = np.ascontiguousarray(clause_active, dtype=np.int32).reshape(-1)
        literal = np.ascontiguousarray(literal_active, dtype=np.uint32).reshape(-1)
        if active.size != clauses or literal.size != chunks:
            raise ValueError("Clause or literal mask width is incorrect")
        if int(np.prod(encoded.shape[1:])) != chunks * patches:
            raise ValueError("Encoded row width must match the patch geometry")
        _ensure_context()
        self._push()
        row = encoded[int(e):int(e) + 1]
        x_gpu = self._upload_x(row)
        active_gpu = self._upload_array("type_iii_active", active, np.int32)
        literal_gpu = self._upload_array("type_iii_literal", literal, np.uint32)
        self._type_iii_feedback_device(
            x_gpu, active_gpu, literal_gpu, update_p, target,
            int(self.rng.randint(1, 2**31 - 1)))
