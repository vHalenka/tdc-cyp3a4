"""Exact native random stream for resident flat Tensor classification."""

import os

import numpy as np

from tmu.clause_bank.tensor_data import encoded_rows
from tmu.clause_bank.tensor_lifetime import async_upload


def select_feedback_rng(model, bank):
    choice = getattr(model, "feedback_rng", "parallel")
    if choice == "parallel":
        return "parallel"
    reason = None
    if getattr(model, "training_mode", "frozen") not in ("frozen", "online"):
        reason = "frozen or online training"
    elif (getattr(model, "training_mode", "frozen") == "frozen"
          and int(model.batch_size) != 1):
        reason = "batch_size=1 for frozen native-order feedback"
    elif bank.number_of_patches != 1 or bank.fuzzy_pattern or bank.patch_scales:
        reason = "one flat, non-fuzzy patch"
    elif model.type_iii_feedback:
        reason = "Type I/II feedback without Type III"
    elif bank.reuse_random_feedback:
        reason = "reuse_random_feedback=0"
    elif getattr(model, "max_weight", None) is not None:
        reason = "unbounded signed weights"
    elif int(model.T) <= 0:
        reason = "T > 0"
    elif model.seed == 0 and float(bank.s) > 1:
        reason = "a nonzero seed; native PCG with seed 0 cannot draw unique feedback literals"
    elif float(bank.s) <= 1 and int(bank.boost_true_positive_feedback) != 1:
        reason = "boost_true_positive_feedback=1 when s <= 1"
    if reason is not None:
        if choice == "cpu":
            raise ValueError(f"feedback_rng='cpu' requires {reason}")
        return "parallel"
    return "cpu"


def run_flat_cpu_epoch(model, class_ids, banks, owner, encoded,
                       sample_index, targets, not_targets, clause_active,
                       literal_active, collect_update_p):
    from tmu.clause_bank import clause_bank_tensor_core as core

    bank = banks[0]
    core._ensure_context()
    cuda = core.cuda
    for member in banks:
        member._push()
    clauses = int(bank.number_of_clauses)
    chunks = int(bank.number_of_ta_chunks)
    encoded = encoded_rows(encoded)
    if encoded.ndim != 2 or encoded.shape[1] != chunks:
        raise ValueError("flat encoded rows have the wrong shape")
    index = np.ascontiguousarray(sample_index, dtype=np.int32)
    targets = np.ascontiguousarray(targets, dtype=np.int32)
    negative = np.ascontiguousarray(not_targets, dtype=np.int32)
    active = np.ascontiguousarray(clause_active, dtype=np.int32)
    literal = np.ascontiguousarray(literal_active, dtype=np.uint32).reshape(-1)
    if active.shape != (len(class_ids), clauses) or literal.shape != (chunks,):
        raise ValueError("flat feedback masks have the wrong shape")
    if index.shape != targets.shape or index.shape != negative.shape:
        raise ValueError("flat training schedule has the wrong shape")
    class_slot = {int(value): slot for slot, value in enumerate(class_ids)}
    if any(int(t) not in class_slot or (int(n) >= 0 and int(n) not in class_slot)
           for t, n in zip(targets, negative)):
        raise ValueError("flat training schedule names an unknown class")

    allocations = []

    def allocate(size):
        allocation = cuda.mem_alloc(max(size, 4))
        allocations.append(allocation)
        return allocation

    def upload(values):
        allocation = allocate(values.nbytes)
        if values.nbytes:
            async_upload(bank, allocation, values, cuda=cuda)
        return allocation

    active_gpu = upload(active)
    literal_gpu = upload(literal)
    x_gpu = bank._upload_x(encoded)
    weights_gpu = owner.prepare()
    votes_gpu = allocate(clauses)
    decisions_gpu = allocate(clauses)
    masks_gpu = allocate(clauses * chunks * 4)
    pcg_gpu = getattr(model, "_set_pcg_gpu", None)
    if pcg_gpu is None:
        pcg_gpu = upload(np.array([model._set_pcg_state], np.uint64))
        model._set_pcg_gpu = pcg_gpu
    positive_p = np.full(len(index), np.nan, dtype=np.float32)
    negative_p = np.full(len(index), np.nan, dtype=np.float32)
    history_gpu = allocate(len(index) * 8) if collect_update_p else None
    fused = os.getenv("TMU_FLAT_CPU_FUSED", "auto").lower()
    if fused not in ("auto", "on", "off"):
        raise ValueError("TMU_FLAT_CPU_FUSED must be auto, on, or off")
    fused = fused != "off" and class_ids == list(range(len(class_ids)))
    model._flat_cpu_epoch_launches = 0
    model._flat_cpu_step_launches = 0
    launched = False
    try:
        if fused and len(index):
            pointers = upload(np.array([int(member._ta_gpu) for member in banks], dtype=np.uintp))
            schedule = upload(np.concatenate((index, targets, negative)))
            fn = core._tc_module().get_function("tc_flat_cpu_epoch")
            fn.prepare("P" * 13 + "i" * 5 + "I" + "i" * 7 + "f" + "d" * 2)
            bank._launch_policy().fixed("tc_flat_cpu_epoch", fn, 1, 128,
                "fixed ordered native-RNG ownership")
            for start in range(0, len(index), 256):
                stop = min(start + 256, len(index))
                fn.prepared_call(
                    (1, 1, 1), (128, 1, 1),
                    pointers, x_gpu, weights_gpu,
                    active_gpu, literal_gpu, votes_gpu, decisions_gpu,
                    masks_gpu, pcg_gpu,
                    (int(history_gpu) + start * 8) if history_gpu is not None else 0,
                    int(schedule) + start * 4,
                    int(schedule) + (len(index) + start) * 4,
                    int(schedule) + (2 * len(index) + start) * 4,
                    stop - start, clauses, chunks, int(bank.number_of_literals),
                    int(bank.number_of_state_bits_ta),
                    int(bank._filter) & 0xffffffff, int(model.T),
                    int(bool(model.weighted_clauses)), int(bool(model.type_i_feedback)),
                    int(bool(model.type_ii_feedback)), int(bool(model.confidence_driven_updating)),
                    int(bank.boost_true_positive_feedback), int(bank.max_included_literals),
                    float(bank.s), float(model.type_i_p), float(model.type_ii_p))
                model._flat_cpu_epoch_launches += 1
                launched = True
        elif not fused:
            fn = core._tc_module().get_function("tc_flat_cpu_step")
            fn.prepare("P" * 10 + "i" * 5 + "I" + "i" * 8 + "f" + "d" * 2)
            bank._launch_policy().fixed("tc_flat_cpu_step", fn, 1, 128,
                "fixed ordered native-RNG ownership")
            for step, sample in enumerate(index):
                for role, class_id in ((1, int(targets[step])), (0, int(negative[step]))):
                    if class_id < 0:
                        continue
                    slot = class_slot[class_id]
                    member = banks[slot]
                    x_row = int(x_gpu) + int(sample) * chunks * 4
                    active_row = int(active_gpu) + slot * clauses * 4
                    weight_row = int(weights_gpu) + slot * clauses * 4
                    fn.prepared_call(
                        (1, 1, 1), (128, 1, 1),
                        member._ta_gpu, x_row, weight_row,
                        active_row, literal_gpu, votes_gpu, decisions_gpu,
                        masks_gpu, pcg_gpu, history_gpu if history_gpu is not None else 0,
                        2 * step + (0 if role else 1), clauses, chunks,
                        int(bank.number_of_literals), int(bank.number_of_state_bits_ta),
                        int(bank._filter) & 0xffffffff, int(model.T),
                        int(bool(model.weighted_clauses)), int(bool(model.type_i_feedback)),
                        int(bool(model.type_ii_feedback)), int(bool(model.confidence_driven_updating)),
                        int(role), int(bank.boost_true_positive_feedback),
                        int(bank.max_included_literals), float(bank.s),
                        float(model.type_i_p), float(model.type_ii_p))
                    model._flat_cpu_step_launches += 1
                    launched = True
        if collect_update_p:
            values = np.empty(2 * len(index), np.float32)
            if values.size:
                cuda.memcpy_dtoh(values, history_gpu)
                positive_p[:] = values[::2]
                negative_p[:] = values[1::2]
                negative_p[negative < 0] = np.nan
    finally:
        if launched:
            from tmu.clause_bank.tensor_lifetime import retain_until_complete
            retain_until_complete(bank, encoded, *allocations, cuda=cuda)
            for member in banks:
                member._host_valid = False
                member._host_newer = False
                member._prediction_generation = getattr(member, "_prediction_generation", 0) + 1
            owner.trained()
    return {"update_p_target": positive_p, "update_p_not_target": negative_p}
