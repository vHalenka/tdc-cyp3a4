"""Concept-set intersection clause bank (CPU oracle and public state layout)."""

import numpy as np
from scipy.sparse import csr_matrix

from tmu.clause_bank.base_clause_bank import BaseClauseBank


class ClauseBankSets(BaseClauseBank):
    """A clause intersects its included concepts with the input element set."""

    literals_are_concepts = True

    def __init__(self, concept_sets, seed, number_of_states, d, match_count=False,
                 batching=True, incremental=True, absorbing=-1,
                 absorbing_exclude=None, absorbing_include=None,
                 literal_sampling=1.0, feedback_rate_excluded_literals=1,
                 literal_insertion_state=-1, **kwargs):
        super().__init__(seed=seed, **kwargs)
        concepts = csr_matrix(concept_sets, dtype=np.uint32)
        if concepts.ndim != 2 or concepts.shape[0] == 0 or concepts.shape[1] != self.dim[0]:
            raise ValueError("Concept sets must have shape (concepts, input elements)")
        self.concept_sets = concepts
        self.number_of_concept_sets, self.number_of_elements = map(int, concepts.shape)
        self.number_of_states = int(number_of_states)
        if self.number_of_states < 2:
            raise ValueError("Concept states must be at least two")
        self.d = float(d)
        self.match_count = bool(match_count)
        self.batching = bool(batching)
        self.incremental = bool(incremental)
        self.absorbing = int(absorbing)
        self.absorbing_exclude = -1 if absorbing_exclude is None else int(absorbing_exclude)
        self.absorbing_include = self.number_of_states if absorbing_include is None else int(absorbing_include)
        self.literal_sampling = float(literal_sampling)
        self.feedback_rate_excluded_literals = int(feedback_rate_excluded_literals)
        self.literal_insertion_state = int(literal_insertion_state)
        self.number_of_features = self.number_of_concept_sets
        self.number_of_literals = self.number_of_concept_sets
        self.number_of_ta_chunks = (self.number_of_literals + 31) // 32
        self.number_of_element_chunks = (self.number_of_elements + 31) // 32
        self.encoded_concept_sets = np.zeros(
            (self.number_of_concept_sets, self.number_of_element_chunks), np.uint32)
        for concept, element in zip(*concepts.nonzero()):
            self.encoded_concept_sets[concept, element // 32] |= np.uint32(1 << (element % 32))
        self.clause_bank_included = np.zeros(
            (self.number_of_clauses, self.number_of_concept_sets, 2), np.uint32)
        self.clause_bank_included_length = np.zeros(self.number_of_clauses, np.uint32)
        self.clause_bank_excluded = np.zeros_like(self.clause_bank_included)
        self.clause_bank_excluded[:, :, 0] = np.arange(self.number_of_concept_sets, dtype=np.uint32)
        self.clause_bank_excluded[:, :, 1] = self.number_of_states // 2 - 1
        self.clause_bank_excluded_length = np.full(
            self.number_of_clauses, self.number_of_concept_sets, np.uint32)
        self.clause_output = np.zeros(self.number_of_clauses, np.uint32)

    def _cffi_init(self):
        return None

    def prepare_X(self, X):
        matrix = (csr_matrix(X, dtype=np.uint32) if hasattr(X, "indptr") else
                  csr_matrix(np.asarray(X).reshape(len(X), -1), dtype=np.uint32))
        if matrix.shape[1] != self.number_of_elements:
            raise ValueError("Input set width does not match concept universe")
        matrix.check_format(full_check=True)
        return matrix

    def _row(self, encoded_X, e):
        matrix = encoded_X[0] if isinstance(encoded_X, tuple) else encoded_X
        if not 0 <= int(e) < matrix.shape[0]:
            raise IndexError("Set row index is out of bounds")
        return np.asarray(matrix.indices[matrix.indptr[e]:matrix.indptr[e + 1]], np.int32)

    def _packed_literal_mask(self, literal_active):
        if literal_active is None:
            return None
        mask = np.ascontiguousarray(literal_active, dtype="<u4").reshape(-1)
        if mask.size != self.number_of_ta_chunks:
            raise ValueError("Concept literal mask width is incorrect")
        tail = (1 << (self.number_of_literals % 32 or 32)) - 1
        if (int(mask[-1]) & tail) == tail and np.all(mask[:-1] == 0xffffffff):
            return None
        return mask

    def _active_concepts(self, literal_active):
        mask = self._packed_literal_mask(literal_active)
        if mask is None:
            return None
        return np.unpackbits(mask.view(np.uint8), count=self.number_of_literals,
                             bitorder="little").view(np.bool_)

    def _intersection(self, clause, row, concepts_active=None, dense=None):
        if not row.size:
            return row
        length = int(self.clause_bank_included_length[clause])
        concepts = self.clause_bank_included[clause, :length, 0]
        if concepts_active is not None:
            concepts = concepts[concepts_active[concepts]]
        if not concepts.size:
            return row
        if dense is None:
            dense = self._concept_dense()
        return row[np.all(dense[concepts[:, None], row[None, :]], axis=0)]

    def _concept_dense(self):
        return np.asarray(self.concept_sets.toarray(), dtype=bool)

    def _match(self, encoded_X, e, empty_false, literal_active=None):
        row = self._row(encoded_X, e)
        concepts_active = self._active_concepts(literal_active)
        dense = (self._concept_dense()
                 if row.size and self.clause_bank_included_length.any() else None)
        for clause in range(self.number_of_clauses):
            if empty_false and not self.clause_bank_included_length[clause]:
                self.clause_output[clause] = 0
            else:
                count = len(self._intersection(clause, row, concepts_active, dense))
                self.clause_output[clause] = count if self.match_count else int(count > 0)
        return self.clause_output.copy()

    def calculate_clause_outputs_predict(self, encoded_X, e):
        return self._match(encoded_X, e, True)

    def calculate_clause_outputs_update(self, literal_active, encoded_X, e):
        return self._match(encoded_X, e, False, literal_active)

    def _move(self, clause, source, target, index):
        src = getattr(self, f"clause_bank_{source}")[clause]
        dst = getattr(self, f"clause_bank_{target}")[clause]
        sl = getattr(self, f"clause_bank_{source}_length")
        dl = getattr(self, f"clause_bank_{target}_length")
        dst[int(dl[clause])] = src[index]
        dl[clause] += 1
        sl[clause] -= 1
        src[index] = src[int(sl[clause])]

    def _feedback(self, mode, update_p, clause_active, literal_active, encoded_X, e):
        row = self._row(encoded_X, e)
        dense = self._concept_dense()
        concepts_active = self._active_concepts(literal_active)
        active = np.asarray(clause_active).reshape(-1)
        if active.size != self.number_of_clauses:
            raise ValueError("Clause active width is incorrect")
        for clause in range(self.number_of_clauses):
            if not active[clause] or self.rng.random_sample() > update_p:
                continue
            overlap = self._intersection(clause, row, concepts_active, dense)
            fire = len(overlap) > 0
            il = int(self.clause_bank_included_length[clause])
            inc = self.clause_bank_included[clause]
            exc = self.clause_bank_excluded[clause]
            el = int(self.clause_bank_excluded_length[clause])
            if mode == 2:
                if not fire:
                    continue
                for k in range(el - 1, -1, -1):
                    concept = int(exc[k, 0])
                    if concepts_active is not None and not concepts_active[concept]:
                        continue
                    if np.any(~dense[concept, overlap]):
                        exc[k, 1] += 1
                        if exc[k, 1] >= self.number_of_states // 2:
                            self._move(clause, "excluded", "included", k)
                continue
            if fire and il <= self.max_included_literals:
                for k in range(il):
                    if concepts_active is not None and not concepts_active[inc[k, 0]]:
                        continue
                    if inc[k, 1] < self.number_of_states - 1 and (
                            self.boost_true_positive_feedback or self.rng.random_sample() > 1 / self.s):
                        inc[k, 1] += 1
                for k in range(el):
                    concept = int(exc[k, 0])
                    if concepts_active is not None and not concepts_active[concept]:
                        continue
                    if np.any(dense[concept, overlap]):
                        if self.boost_true_positive_feedback or self.rng.random_sample() > 1 / self.s:
                            exc[k, 1] += 1
                    elif exc[k, 1] > 1 and self.rng.random_sample() <= 1 / self.s:
                        exc[k, 1] -= 1
            else:
                for k in range(il):
                    if concepts_active is not None and not concepts_active[inc[k, 0]]:
                        continue
                    if self.rng.random_sample() <= 1 / self.s:
                        inc[k, 1] -= 1
                for k in range(el):
                    if concepts_active is not None and not concepts_active[exc[k, 0]]:
                        continue
                    if exc[k, 1] > 1 and self.rng.random_sample() <= 1 / self.s:
                        exc[k, 1] -= 1
            for k in range(int(self.clause_bank_included_length[clause]) - 1, -1, -1):
                if inc[k, 1] < self.number_of_states // 2:
                    self._move(clause, "included", "excluded", k)
            for k in range(int(self.clause_bank_excluded_length[clause]) - 1, -1, -1):
                if exc[k, 1] >= self.number_of_states // 2:
                    self._move(clause, "excluded", "included", k)

    def type_i_feedback(self, update_p, clause_active, literal_active, encoded_X, e):
        self._feedback(1, update_p, clause_active, literal_active, encoded_X, e)

    def type_ii_feedback(self, update_p, clause_active, literal_active, encoded_X, e):
        self._feedback(2, update_p, clause_active, literal_active, encoded_X, e)

    def number_of_include_actions(self, clause):
        return self.clause_bank_included_length[clause]

    def number_of_exclude_actions(self, clause):
        return self.clause_bank_excluded_length[clause]

    def get_ta_action(self, clause, ta):
        return bool(np.any(self.clause_bank_included[clause,
            :self.clause_bank_included_length[clause], 0] == ta))

    def get_ta_state(self, clause, ta):
        for name, length in (("included", self.clause_bank_included_length),
                             ("excluded", self.clause_bank_excluded_length)):
            values = getattr(self, f"clause_bank_{name}")[clause, :length[clause]]
            positions = np.flatnonzero(values[:, 0] == ta)
            if len(positions):
                return int(values[positions[0], 1])
        raise IndexError("Concept is absent from clause state")

    def set_ta_state(self, clause, ta, state):
        clause, ta, state = int(clause), int(ta), int(state)
        if not 0 <= clause < self.number_of_clauses or not 0 <= ta < self.number_of_concept_sets:
            raise IndexError("Concept TA coordinate is out of bounds")
        if not 0 <= state < self.number_of_states:
            raise ValueError("Concept TA state is out of bounds")
        include = state >= self.number_of_states // 2
        for source, target in (("included", "excluded"), ("excluded", "included")):
            length = int(getattr(self, f"clause_bank_{source}_length")[clause])
            values = getattr(self, f"clause_bank_{source}")[clause]
            positions = np.flatnonzero(values[:length, 0] == ta)
            if len(positions):
                index = int(positions[0])
                values[index, 1] = state
                if (source == "included") != include:
                    self._move(clause, source, target, index)
                return
        raise IndexError("Concept is absent from clause state")

    def calculate_literal_clause_frequency(self, clause_active):
        active = np.asarray(clause_active, dtype=np.uint32).reshape(-1)
        if active.size != self.number_of_clauses:
            raise ValueError("Clause active width is incorrect")
        result = np.zeros(self.number_of_concept_sets, np.uint32)
        for clause in range(self.number_of_clauses):
            if active[clause]:
                length = int(self.clause_bank_included_length[clause])
                for concept in self.clause_bank_included[clause, :length, 0]:
                    result[concept] += 1
        return result
