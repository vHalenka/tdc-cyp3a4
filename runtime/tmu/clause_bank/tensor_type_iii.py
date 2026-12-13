"""Ordered resident classifier epoch for Type III feedback.

Each sample updates its target class before its sampled negative class. The
score, probability, weight change, and packed TA feedback stay on the GPU.
"""
import numpy as np

from tmu.clause_bank.tensor_data import encoded_rows


def validate_ordered_schedule(sample_index, targets, not_targets, rows, class_ids):
    order = np.asarray(sample_index)
    positive = np.asarray(targets)
    negative = np.asarray(not_targets)
    if (order.ndim != 1 or positive.shape != order.shape or negative.shape != order.shape
            or any(value.dtype.kind not in 'iu' for value in (order, positive, negative))
            or np.any(order < 0) or np.any(order >= rows)
            or np.any(order > np.iinfo(np.int32).max)):
        raise ValueError('Ordered sample schedule has invalid rows or shape')
    classes = np.asarray(class_ids, dtype=np.int32)
    if (not np.all(np.isin(positive, classes))
            or not np.all((negative == -1) | np.isin(negative, classes))):
        raise ValueError('Ordered target class is missing from the model')
    return tuple(np.ascontiguousarray(value, dtype=np.int32)
                 for value in (order, positive, negative))


def ordered_probability(score, T, is_target, confidence_driven=False):
    if T <= 0:
        raise ValueError('T must be positive')
    clipped = min(max(int(score), -int(T)), int(T))
    if confidence_driven:
        return (T - abs(clipped)) / T
    return (T - clipped if is_target else T + clipped) / (2 * T)


def run_type_iii_epoch(bank, class_ids, banks, weights, encoded, sample_index,
                       targets, not_targets, clause_active, literal_active, T,
                       type_i_p=1., type_ii_p=1., weighted=False, do_type_i=True,
                       do_type_ii=True, confidence_driven=False,
                       collect_update_p=False, weight_owner=None, data_key=None):
    """Run exactly ordered batch-one Type I/II/III classification updates."""
    from tmu.clause_bank.clause_bank_tensor_core import cuda, _tc_module, _ensure_context

    if not all(getattr(item, 'enable_type_iii', False) for item in banks):
        raise ValueError('All banks must enable Type III feedback')
    if any(getattr(item, 'patch_scales', ()) for item in banks):
        raise ValueError('Ordered Type III currently supports one patch scale')
    if len(class_ids) != len(banks) or len(weights) != len(banks):
        raise ValueError('Class banks and weights must have equal lengths')
    if not class_ids or int(T) < 1:
        raise ValueError('Ordered Type III requires classes and positive T')
    for item in banks:
        specificity = item.s[0] if isinstance(item.s, (tuple, list, np.ndarray)) else item.s
        if not np.isfinite(float(specificity)) or float(specificity) <= 0:
            raise ValueError('Type III s must be positive and finite')
        if not np.isfinite(float(item.d)) or float(item.d) <= 0:
            raise ValueError('Type III d must be positive and finite')
    encoded = encoded_rows(encoded)
    order, target, negative = validate_ordered_schedule(
        sample_index, targets, not_targets, len(encoded), class_ids)
    clauses, chunks, patches = (int(bank.number_of_clauses),
                                int(bank.number_of_ta_chunks), int(bank.number_of_patches))
    active = np.asarray(clause_active, dtype=np.int32)
    literal = np.asarray(literal_active, dtype=np.uint32)
    slots = max(class_ids) + 1
    if active.shape != (slots, clauses) or literal.shape != (chunks,):
        raise ValueError('Clause and literal dropout masks have incompatible shape')
    if int(np.prod(encoded.shape[1:])) != chunks * patches:
        raise ValueError('Encoded row width does not match the clause bank')
    for item in banks:
        if item.number_of_clauses != clauses or item.number_of_ta_chunks != chunks or item.number_of_patches != patches:
            raise ValueError('Type III banks must share one geometry')
        item._push()
    if not len(order):
        empty = np.empty(0, np.float32)
        return dict(update_p_target=empty, update_p_not_target=empty.copy()) if collect_update_p else {}
    _ensure_context()
    module = _tc_module()
    match = module.get_function('tc_ordered_match')
    match.prepare('PPPPiiiiI')
    decide = module.get_function('tc_ordered_decide')
    decide.prepare('PPPPiiii')
    update = module.get_function('tc_ordered_weight')
    update.prepare('PPPPiiI')
    feedback = module.get_function('tc_ordered_feedback')
    feedback.prepare('PPPPPPPPiiiiiiiffffiiiII')
    x_gpu = bank._upload_x(encoded)
    active_gpu = bank._upload_array('ordered_active', active, np.int32)
    literal_gpu = bank._upload_array('ordered_literal', literal, np.uint32)
    fired_gpu = bank._tc_buf('ordered_fired', clauses * 4)
    probability_gpu = bank._tc_buf('ordered_probability', 4)
    if weight_owner is not None:
        weights_gpu = weight_owner.prepare()
    else:
        packed = np.zeros((slots, clauses), np.int32)
        for class_id, row in zip(class_ids, weights):
            packed[class_id] = row
        weights_gpu = bank._upload_array('ordered_weights', packed, np.int32)
    by_class = dict(zip(class_ids, banks))
    positive_p = np.empty(len(order), np.float32) if collect_update_p else None
    negative_p = np.full(len(order), np.nan, np.float32) if collect_update_p else None
    try:
        for position, row in enumerate(order):
            row_gpu = int(x_gpu) + int(row) * patches * chunks * 4
            for is_target, class_id in ((True, int(target[position])), (False, int(negative[position]))):
                if class_id < 0:
                    continue
                item = by_class[class_id]
                active_row = int(active_gpu) + class_id * clauses * 4
                weight_row = int(weights_gpu) + class_id * clauses * 4
                match.prepared_call(((clauses + 255) // 256, 1, 1), (256, 1, 1),
                                    item._ta_gpu, row_gpu, literal_gpu, fired_gpu,
                                    clauses, chunks, int(item.number_of_state_bits_ta),
                                    patches, int(item._filter) & 0xffffffff)
                decide.prepared_call((1, 1, 1), (256, 1, 1), fired_gpu, weight_row,
                                     active_row, probability_gpu, clauses, int(T),
                                     int(bool(is_target)), int(bool(confidence_driven)))
                if collect_update_p:
                    value = np.empty(1, np.float32)
                    cuda.memcpy_dtoh(value, probability_gpu)
                    (positive_p if is_target else negative_p)[position] = value[0]
                if weighted:
                    update.prepared_call(((clauses + 255) // 256, 1, 1), (256, 1, 1),
                                         fired_gpu, weight_row, active_row, probability_gpu,
                                         clauses, int(bool(is_target)),
                                         int(item.rng.randint(1, 2**31 - 1)) & 0xffffffff)
                specificity = item.s[0] if isinstance(item.s, (tuple, list, np.ndarray)) else item.s
                feedback.prepared_call(((clauses + 127) // 128, 1, 1), (128, 1, 1),
                                       item._ta_gpu, item._ind_gpu, item._target_gpu,
                                       row_gpu, active_row, literal_gpu, fired_gpu,
                                       probability_gpu, clauses, chunks,
                                       int(item.number_of_state_bits_ta),
                                       int(item.number_of_state_bits_ind), patches,
                                       int(item.max_included_literals),
                                       int(item.boost_true_positive_feedback),
                                       float(1.0 / float(specificity)), float(type_i_p),
                                       float(type_ii_p), float(item.d),
                                       int(bool(is_target)), int(bool(do_type_i)),
                                       int(bool(do_type_ii)),
                                       int(item.rng.randint(1, 2**31 - 1)) & 0xffffffff,
                                       int(item._filter) & 0xffffffff)
    finally:
        for item in banks:
            item._host_valid = False
            item._ind_host_valid = False
            item._host_newer = False
            item._prediction_generation = getattr(item, '_prediction_generation', 0) + 1
        if hasattr(encoded, '_allocation'):
            from tmu.clause_bank.tensor_lifetime import retain_until_complete
            retain_until_complete(bank, encoded, cuda=cuda)
        if weight_owner is not None:
            if weighted:
                weight_owner.trained()
        elif weighted:
            cuda.memcpy_dtoh(packed, weights_gpu)
            for class_id, row in zip(class_ids, weights):
                row[:] = packed[class_id]
    return (dict(update_p_target=positive_p, update_p_not_target=negative_p)
            if collect_update_p else {})
