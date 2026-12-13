"""Ordered, device-resident classifier schedule for CUDA sparse and set banks.

The Python loop retains the original target then sampled-negative order. Each
row is staged once, while clause matches, class decisions, weight changes and
list feedback remain on CUDA until the epoch completes.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from tmu.clause_bank.clause_bank_sets_cuda import ClauseBankSetsCUDA
from tmu.clause_bank.clause_bank_sparse_cuda import ClauseBankSparseCUDA


@dataclass
class StagedListRows:
    kind: str
    device: object
    rows: int
    stride: int
    offsets: np.ndarray | None = None

    def row(self, index):
        index = int(index)
        if not 0 <= index < self.rows:
            raise IndexError("staged list row is outside the encoded data")
        if self.kind == "sparse":
            return int(self.device) + index * self.stride * 4, None
        begin, end = int(self.offsets[index]), int(self.offsets[index + 1])
        return int(self.device) + begin * 4, end - begin


def _csr(encoded):
    return encoded[0] if isinstance(encoded, tuple) else encoded


def stage_list_rows(bank, encoded):
    """Stage CSR indices or packed sparse literal rows once per fit/predict call."""
    csr = _csr(encoded)
    if csr.ndim != 2:
        raise ValueError("CUDA list data must be a 2D CSR matrix")
    if isinstance(bank, ClauseBankSparseCUDA):
        features = int(bank.number_of_features)
        if csr.shape[1] != features:
            raise ValueError("Sparse feature width does not match the clause bank")
        chunks = int(bank.number_of_ta_chunks)
        packed = np.zeros((csr.shape[0], chunks), np.uint32)
        for literal in range(features, int(bank.number_of_literals)):
            packed[:, literal >> 5] |= np.uint32(1 << (literal & 31))
        for row in range(csr.shape[0]):
            for value in csr.indices[csr.indptr[row]:csr.indptr[row + 1]]:
                feature = int(value)
                if not 0 <= feature < features:
                    raise ValueError("Sparse feature index is outside the clause bank")
                packed[row, feature >> 5] |= np.uint32(1 << (feature & 31))
                negative = feature + features
                packed[row, negative >> 5] &= np.uint32(~(1 << (negative & 31)) & 0xffffffff)
        device = bank._sparse_cuda.mem_alloc(max(packed.nbytes, 4))
        if packed.size:
            bank._sparse_cuda.memcpy_htod(device, packed)
        return StagedListRows("sparse", device, csr.shape[0], chunks)
    if isinstance(bank, ClauseBankSetsCUDA):
        if csr.shape[1] != bank.number_of_elements:
            raise ValueError("Set input width does not match the concept universe")
        csr.check_format(full_check=True)
        indices = np.ascontiguousarray(csr.indices, dtype=np.uint32)
        device = bank._set_cuda.mem_alloc(max(indices.nbytes, 4))
        if indices.size:
            bank._set_cuda.memcpy_htod(device, indices)
        return StagedListRows("sets", device, csr.shape[0], 0,
                              np.ascontiguousarray(csr.indptr, dtype=np.int64))
    raise TypeError("CUDA list schedule requires a sparse or set CUDA clause bank")


class ListKernels:
    """Bound module functions once; no per-example compilation or host scoring."""

    def __init__(self):
        from tmu.clause_bank.clause_bank_cuda import load_cuda_kernel
        from tmu.clause_bank.clause_bank_tensor_core import _tc_module
        rng_source = (Path(__file__).resolve().parents[1] /
                      "clause_bank/cuda/cpu_random.cuh").read_text()
        local = load_cuda_kernel([rng_source], "cuda/list_batch.cu")
        shared = _tc_module()
        names = (
            ("gate", local, "tc_list_gate", "PPPiifI"),
            ("score", local, "tc_list_score", "PPPii"),
            ("store", local, "tc_list_store_probability", "PPi"),
            ("argmax", local, "tc_list_argmax", "PPiiii"),
            ("decide", shared, "tc_ordered_decide", "PPPPiiii"),
            ("weight", shared, "tc_ordered_weight", "PPPPiiI"),
            ("weight_pcg", local, "tc_list_weight_pcg", "PPPPiiPP"),
        )
        for attr, module, name, abi in names:
            fn = module.get_function(name)
            fn.prepare(abi)
            setattr(self, attr, fn)


def _owner_and_rows(model):
    from tmu.weight_bank.weight_bank_cuda import WeightBankCUDA
    class_ids = list(model.weight_banks.classes())
    banks = [model.clause_banks[class_id] for class_id in class_ids]
    rows = [model.weight_banks[class_id] for class_id in class_ids]
    if not class_ids or not all(isinstance(row, WeightBankCUDA) for row in rows):
        raise ValueError("CUDA list batching requires resident WeightBankCUDA rows")
    if not all(isinstance(bank, type(banks[0])) for bank in banks):
        raise TypeError("CUDA list batching requires one bank family per classifier")
    owner = model._tensor_weight_owner(class_ids, rows, banks)
    return class_ids, banks, owner


def _match(bank, staged, row, literal_gpu, output_gpu, reject_empty):
    pointer, count = staged.row(row)
    if staged.kind == "sparse":
        bank.match_resident_row(pointer, literal_gpu, output_gpu, reject_empty)
    else:
        bank.match_resident_row(pointer, count, output_gpu, reject_empty,
                                literal_gpu=literal_gpu)
    return pointer, count


def _feedback(bank, staged, pointer, count, literal_gpu, mask_gpu, mode, seed,
              probability_gpu=None, polarity=0, scale=1.0, pcg_gpu=None):
    if staged.kind == "sparse":
        if isinstance(bank, ClauseBankSparseCUDA) and bank.feedback_rng == "cpu":
            bank.feedback_resident_row(pointer, literal_gpu, mask_gpu, mode,
                                       seed, probability_gpu=probability_gpu,
                                       polarity=polarity, scale=scale,
                                       pcg_gpu=pcg_gpu)
        else:
            bank.feedback_resident_row(pointer, literal_gpu, mask_gpu, mode, seed)
    else:
        bank.feedback_resident_row(pointer, count, mask_gpu, mode, seed,
                                   probability_gpu=probability_gpu,
                                   polarity=polarity, scale=scale,
                                   literal_gpu=literal_gpu)


def _class_seed(bank, class_id):
    """Keep each bank's RNG cursor while separating equal-seeded class streams."""
    seed = int(bank.rng.randint(1, 2**31 - 1))
    return np.uint32(seed ^ ((int(class_id) * 0x9e3779b9) & 0xffffffff))


def fit_cuda_lists(model, encoded, sample_indices, targets, not_targets,
                   clause_active, literal_active, collect_update_p=False):
    """Train one ordered epoch with no per-example clause or score downloads."""
    from tmu.clause_bank import clause_bank_tensor_core as core
    if getattr(model, "type_iii_feedback", False):
        raise ValueError("CUDA sparse/set lists do not implement Type III feedback")
    if int(model.T) < 1 or int(model.number_of_clauses) < 2 or int(model.number_of_clauses) % 2:
        raise ValueError("CUDA list classification requires positive T and even clauses")
    class_ids, banks, owner = _owner_and_rows(model)
    bank = banks[0]
    cpu_set_feedback = (isinstance(bank, ClauseBankSetsCUDA)
                        and bank.feedback_rng == "cpu")
    cpu_sparse_feedback = (isinstance(bank, ClauseBankSparseCUDA)
                           and bank.feedback_rng == "cpu")
    cpu_list_feedback = cpu_set_feedback or cpu_sparse_feedback
    cuda = core.cuda
    staged = stage_list_rows(bank, encoded)
    kernel = ListKernels()
    clauses = int(model.number_of_clauses)
    active = np.ascontiguousarray(clause_active, dtype=np.int32)
    literal = (bank._packed_literal_mask(literal_active) if staged.kind == "sets"
               else np.ascontiguousarray(literal_active, dtype=np.uint32).reshape(-1))
    if active.shape != (len(class_ids), clauses):
        raise ValueError("CUDA list clause masks must have one row per class")
    if isinstance(bank, ClauseBankSparseCUDA) and literal.size != bank.number_of_ta_chunks:
        raise ValueError("CUDA sparse literal mask width is incorrect")
    from tmu.clause_bank.tensor_type_iii import validate_ordered_schedule
    sample_indices, targets, not_targets = validate_ordered_schedule(
        sample_indices, targets, not_targets, staged.rows, class_ids)
    active_gpu = cuda.mem_alloc(max(active.nbytes, 4))
    cuda.memcpy_htod(active_gpu, active)
    literal_gpu = None
    if literal is not None:
        literal_gpu = cuda.mem_alloc(max(literal.nbytes, 4))
        cuda.memcpy_htod(literal_gpu, literal)
    fired_gpu = cuda.mem_alloc(max(clauses * 4, 4))
    probability_gpu = cuda.mem_alloc(4)
    gate_gpu = cuda.mem_alloc(max(clauses * 4, 4))
    weights_gpu = owner.prepare()
    pcg_gpu = None
    if cpu_sparse_feedback or (cpu_set_feedback and model.weighted_clauses):
        pcg_gpu = getattr(model, "_set_pcg_gpu", None)
        if pcg_gpu is None:
            pcg_gpu = cuda.mem_alloc(8)
            cuda.memcpy_htod(pcg_gpu, np.array([model._set_pcg_state], np.uint64))
            model._set_pcg_gpu = pcg_gpu
        if cpu_sparse_feedback:
            for member in banks:
                member.bind_model_pcg(pcg_gpu)
    history = None
    if collect_update_p:
        initial = np.full(len(targets), np.nan, np.float32)
        history = (cuda.mem_alloc(max(initial.nbytes, 4)),
                   cuda.mem_alloc(max(initial.nbytes, 4)))
        if initial.size:
            cuda.memcpy_htod(history[0], initial)
            cuda.memcpy_htod(history[1], initial)
    launched = False
    try:
        for step, sample in enumerate(sample_indices):
            for role, class_id in ((1, int(targets[step])),
                                   (0, int(not_targets[step]))):
                if class_id < 0:
                    continue
                bank = banks[class_ids.index(class_id)]
                active_row = int(active_gpu) + class_ids.index(class_id) * clauses * 4
                weights_row = int(weights_gpu) + class_id * clauses * 4
                launched = True
                pointer, count = _match(bank, staged, int(sample), literal_gpu,
                                        fired_gpu, False)
                kernel.decide.prepared_call(
                    (1, 1, 1), (256, 1, 1), fired_gpu, weights_row,
                    active_row, probability_gpu, clauses, int(model.T), role,
                    int(bool(model.confidence_driven_updating)))
                if history is not None:
                    kernel.store.prepared_call(
                        (1, 1, 1), (1, 1, 1), history[0 if role else 1],
                        probability_gpu, step)
                if model.weighted_clauses:
                    launched = True
                    if cpu_list_feedback:
                        kernel.weight_pcg.prepared_call(
                            (1, 1, 1), (256, 1, 1), fired_gpu, weights_row,
                            active_row, probability_gpu, clauses, role,
                            pcg_gpu, gate_gpu)
                    else:
                        kernel.weight.prepared_call(
                            ((clauses + 255) // 256, 1, 1), (256, 1, 1),
                            fired_gpu, weights_row, active_row, probability_gpu,
                            clauses, role,
                            _class_seed(bank, class_id))
                for mode, selected, enabled, scale in (
                        (1, 1 if role else 2, model.type_i_feedback,
                         model.type_i_p),
                        (2, 2 if role else 1, model.type_ii_feedback,
                         model.type_ii_p)):
                    if not enabled:
                        continue
                    if cpu_set_feedback:
                        launched = True
                        _feedback(bank, staged, pointer, count, literal_gpu,
                                  active_row, mode, 0, probability_gpu,
                                  selected, scale)
                        continue
                    if cpu_sparse_feedback:
                        launched = True
                        _feedback(bank, staged, pointer, count, literal_gpu,
                                  active_row, mode, 0, probability_gpu,
                                  selected, scale, pcg_gpu)
                        continue
                    kernel.gate.prepared_call(
                        ((clauses + 255) // 256, 1, 1), (256, 1, 1),
                        active_row, probability_gpu, gate_gpu, clauses,
                        selected, float(scale),
                        _class_seed(bank, class_id))
                    launched = True
                    _feedback(bank, staged, pointer, count, literal_gpu, gate_gpu,
                              mode, _class_seed(bank, class_id))
    finally:
        if launched:
            try:
                core._CTX.synchronize()
            finally:
                if model.weighted_clauses:
                    owner.trained()
    if history is None:
        return {"update_p_target": None, "update_p_not_target": None}
    result = [np.empty(len(targets), np.float32) for _ in range(2)]
    if len(targets):
        cuda.memcpy_dtoh(result[0], history[0])
        cuda.memcpy_dtoh(result[1], history[1])
    return {"update_p_target": result[0], "update_p_not_target": result[1]}


def predict_cuda_lists(model, encoded, clip_class_sum=False,
                       return_class_sums=False):
    """Return model labels, optionally transferring full score rows once."""
    from tmu.clause_bank import clause_bank_tensor_core as core
    class_ids, banks, owner = _owner_and_rows(model)
    bank = banks[0]
    staged = stage_list_rows(bank, encoded)
    cuda = core.cuda
    kernel = ListKernels()
    clauses = int(model.number_of_clauses)
    slots = max(class_ids) + 1
    rows = staged.rows
    result = np.empty(rows, np.int64)
    if rows == 0:
        return (result, np.empty((0, slots), np.int32)) if return_class_sums else result
    weights_gpu = owner.prepare()
    literal_gpu = None
    if staged.kind == "sparse":
        full = np.full(bank.number_of_ta_chunks, 0xffffffff, np.uint32)
        literal_gpu = cuda.mem_alloc(max(full.nbytes, 4))
        cuda.memcpy_htod(literal_gpu, full)
    fired_gpu = cuda.mem_alloc(max(clauses * 4, 4))
    scores_gpu = cuda.mem_alloc(rows * slots * 4)
    cuda.memset_d8(scores_gpu, 0, rows * slots * 4)
    for sample in range(rows):
        for class_id, member in zip(class_ids, banks):
            _match(member, staged, sample, literal_gpu, fired_gpu, True)
            kernel.score.prepared_call(
                (1, 1, 1), (256, 1, 1), fired_gpu,
                int(weights_gpu) + class_id * clauses * 4,
                int(scores_gpu) + sample * slots * 4, class_id, clauses)
    scores = None
    if return_class_sums:
        scores = np.empty((rows, slots), np.int32)
        cuda.memcpy_dtoh(scores, scores_gpu)
        if clip_class_sum:
            scores = np.clip(scores, -model.T, model.T)
        result[:] = np.argmax(scores, axis=1)
        return result, scores
    labels_gpu = cuda.mem_alloc(rows * 4)
    kernel.argmax.prepared_call(
        ((rows + 255) // 256, 1, 1), (256, 1, 1),
        scores_gpu, labels_gpu, rows, slots, int(bool(clip_class_sum)), int(model.T))
    labels = np.empty(rows, np.uint32)
    cuda.memcpy_dtoh(labels, labels_gpu)
    return labels.astype(np.int64)
