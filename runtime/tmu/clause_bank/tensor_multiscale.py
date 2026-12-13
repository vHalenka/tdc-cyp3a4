"""Geometry for one Tensor classifier with several convolution patch sizes."""

from dataclasses import dataclass
import numpy as np
from tmu.clause_bank.tensor_lifetime import async_upload


@dataclass(frozen=True)
class PatchScale:
    width: int
    height: int
    features: int
    literals: int
    chunks: int
    patches: int
    mask_filter: int
    max_included: int


def parse_patch_dims(patch_dim):
    if patch_dim is None:
        return None
    if isinstance(patch_dim, (list, tuple)) and len(patch_dim) == 2 and all(
            isinstance(x, (int, np.integer)) and not isinstance(x, (bool, np.bool_)) for x in patch_dim):
        patch_dim = [patch_dim]
    if not isinstance(patch_dim, (list, tuple)) or not patch_dim:
        raise ValueError("patch_dim must be a pair or a nonempty list of pairs")
    pairs = []
    for pair in patch_dim:
        if (not isinstance(pair, (list, tuple)) or len(pair) != 2
                or any(isinstance(x, (bool, np.bool_)) or not isinstance(x, (int, np.integer)) for x in pair)):
            raise ValueError("patch_dim must contain integer (width, height) pairs")
        width, height = map(int, pair)
        if width < 1 or height < 1:
            raise ValueError("patch_dim sizes must be positive")
        pairs.append((width, height))
    return tuple(pairs)


def patch_scales(X_shape, patch_dim, max_included_literals=None):
    pairs = parse_patch_dims(patch_dim) or ()
    dim_x = int(X_shape[1])
    dim_y = int(X_shape[2]) if len(X_shape) >= 3 else 1
    dim_z = int(np.prod(X_shape[3:])) if len(X_shape) > 3 else 1
    scales = []
    for width, height in pairs:
        if width > dim_x or height > dim_y:
            raise ValueError("patch size exceeds input image")
        features = width * height * dim_z + dim_x - width + dim_y - height
        literals = 2 * features
        chunks = (literals + 31) // 32
        patches = (dim_x - width + 1) * (dim_y - height + 1)
        remainder = literals % 32
        mask_filter = (1 << remainder) - 1 if remainder else 0xffffffff
        cap = literals if not max_included_literals else min(literals, int(max_included_literals))
        scales.append(PatchScale(width, height, features, literals, chunks, patches, mask_filter, cap))
    return tuple(scales)


class MultiScaleEncoded:
    """Keep each patch size's encoded rows together through model caches."""

    def __init__(self, scale_data):
        self.scale_data = tuple(scale_data)
        self.shape = self.scale_data[0].shape

    def __len__(self):
        return len(self.scale_data[0])

    def __getitem__(self, rows):
        return MultiScaleEncoded([data[rows] for data in self.scale_data])


def _score_scale(bank, scale_index, x_gpu, state, sums, n, slots,
                 reject_empty, write_fired, seed=0, class0=-1,
                 class1=-1, launch_slots=None):
    scale = bank.patch_scales[scale_index]
    with bank._using_scale(scale_index):
        if scale.patches > 1:
            bank._conv_match(
                x_gpu, state["masks"], state["counts"], state["weights"],
                state["fired"], state["patch"], sums, n, slots,
                reject_empty, write_fired, seed=seed, class0=class0,
                class1=class1, launch_slots=launch_slots)
        else:
            bank._imma(
                x_gpu, state["masks"], state["counts"], state["weights"],
                state["fired"], sums, n, slots, reject_empty, write_fired)


def _add_scores(bank, dst, src, count):
    bank._ms_add_fn.prepared_call(
        ((count + 255) // 256, 1, 1), (256, 1, 1), dst, src, count)


def mask_training_weights(bank, weights, active, name, count, kernel=None):
    """Mask training votes on CUDA without mutating the feedback weight rows."""
    if kernel is None:
        from tmu.clause_bank.clause_bank_tensor_core import _tc_module
        kernel = _tc_module().get_function("tc_ms_mask_weights")
        kernel.prepare("PPPi")
    masked = bank._tc_buf(name, max(int(count) * 4, 4))
    kernel.prepared_call(
        ((int(count) + 255) // 256, 1, 1), (256, 1, 1),
        weights, active, masked, int(count))
    return masked


def run_multiscale_epoch(bank, class_ids, banks, weights, encoded,
                         sample_index, targets, not_targets, clause_active,
                         literal_active, T, type_i_p, type_ii_p, weighted,
                         do_type_i, do_type_ii, confidence_driven=False,
                         collect_update_p=False, weight_owner=None, **_unused):
    """Score all scales together, then feed the same sum back to each TA bank."""
    from tmu.clause_bank import clause_bank_tensor_core as core
    cuda = core.cuda
    if not isinstance(encoded, MultiScaleEncoded):
        raise TypeError("multi-scale training requires encoded rows for every patch size")
    scales = bank.patch_scales
    if not isinstance(literal_active, (list, tuple)) or len(literal_active) != len(scales):
        raise ValueError("one literal mask is required per patch size")
    if int(T) < 1:
        raise ValueError("T must be positive")
    for item in banks:
        item._push()
    slots = max(map(int, class_ids)) + 1
    clauses = bank.number_of_clauses
    states = []
    for index, scale in enumerate(scales):
        _, ptrs, packed_w, active = bank._pack_slots(
            class_ids, banks, weights, clause_active, scale_index=index)
        literal = np.ascontiguousarray(literal_active[index], dtype=np.uint32).reshape(-1)
        if literal.size != scale.chunks:
            raise ValueError("literal mask does not match patch size")
        state = {"host_weights": packed_w}
        for name, host in (("ptrs", ptrs),
                           ("active", np.ascontiguousarray(active)),
                           ("literal", literal)):
            pointer = bank._tc_buf(f"ms_{name}_{index}", max(host.nbytes, 4))
            async_upload(bank, pointer, host, cuda=cuda)
            state[name] = pointer
        if weight_owner is None:
            pointer = bank._tc_buf(f"ms_weights_{index}", max(packed_w.nbytes, 4))
            async_upload(bank, pointer, packed_w, cuda=cuda)
            state["weights"] = pointer
        else:
            state["weights"] = weight_owner.scale_owners[index].prepare()
        for name, size in (("masks", slots * clauses * scale.chunks * 4),
                           ("counts", slots * clauses * 4),
                           ("included", slots * clauses * 4)):
            state[name] = bank._tc_buf(f"ms_{name}_{index}", max(size, 4))
        states.append(state)
    order = np.ascontiguousarray(sample_index, dtype=np.int32)
    targets = np.ascontiguousarray(targets, dtype=np.int32)
    not_targets = np.ascontiguousarray(not_targets, dtype=np.int32)
    target_ps = np.full(len(order), np.nan, dtype=np.float32) if collect_update_p else None
    negative_ps = np.full(len(order), np.nan, dtype=np.float32) if collect_update_p else None
    batch_size = max(1, min(int(bank.train_batch), 64))
    mask_kernel = core._tc_module().get_function("tc_ms_mask_weights")
    mask_kernel.prepare("PPPi")
    update_started = False
    try:
        for start in range(0, len(order), batch_size):
            stop = min(start + batch_size, len(order))
            n = stop - start
            idx = np.ascontiguousarray(order[start:stop])
            target = np.ascontiguousarray(targets[start:stop])
            negative = np.ascontiguousarray(not_targets[start:stop])
            idx_gpu = bank._tc_buf("ms_idx", n * 4)
            tgt_gpu = bank._tc_buf("ms_tgt", n * 4)
            neg_gpu = bank._tc_buf("ms_neg", n * 4)
            async_upload(bank, idx_gpu, idx, cuda=cuda)
            async_upload(bank, tgt_gpu, target, cuda=cuda)
            async_upload(bank, neg_gpu, negative, cuda=cuda)
            class0, class1, launch_slots = bank._participating_launch(target, negative, slots)
            global_sums = bank._tc_buf("ms_global_sums", n * slots * 4)
            cuda.memset_d8(global_sums, 0, n * slots * 4)
            for index, scale in enumerate(scales):
                state = states[index]
                stride = scale.patches * scale.chunks
                x_gpu = bank._tc_buf(f"ms_x_{index}", max(n * stride * 4, 4))
                bank._gather_fn.prepared_call(
                    ((n * stride + 255) // 256, 1, 1), (256, 1, 1),
                    bank._upload_x(encoded.scale_data[index]), idx_gpu,
                    x_gpu, n, stride)
                state["x"] = x_gpu
                with bank._using_scale(index):
                    bank._extract(state["ptrs"], state["literal"], state["masks"],
                                  state["counts"], state["included"], slots, 1)
                state["fired"] = bank._tc_buf(f"ms_fired_{index}", slots * clauses * n)
                state["patch"] = bank._tc_buf(f"ms_patch_{index}", slots * clauses * n * 4)
                temp = bank._tc_buf(f"ms_score_{index}", n * slots * 4)
                score_weights = mask_training_weights(
                    bank, state["weights"], state["active"],
                    f"ms_score_weights_{index}", slots * clauses, mask_kernel)
                score_state = dict(state, weights=score_weights)
                _score_scale(bank, index, x_gpu, score_state, temp, n, slots, 0, 1,
                             seed=int(bank.rng.randint(1, 2**31 - 1)),
                             class0=class0, class1=class1, launch_slots=launch_slots)
                _add_scores(bank, global_sums, temp, n * slots)
            if collect_update_p:
                scored = np.empty((n, slots), dtype=np.int32)
                cuda.memcpy_dtoh(scored, global_sums)
                clipped = np.clip(scored, -T, T)
                rows = np.arange(n)
                if confidence_driven:
                    target_ps[start:stop] = (T - np.abs(clipped[rows, target])) / T
                else:
                    target_ps[start:stop] = (T - clipped[rows, target]) / (2 * T)
                valid = negative >= 0
                if confidence_driven:
                    negative_ps[start + rows[valid]] = (T - np.abs(clipped[rows[valid], negative[valid]])) / T
                else:
                    negative_ps[start + rows[valid]] = (T + clipped[rows[valid], negative[valid]]) / (2 * T)
            for index, scale in enumerate(scales):
                state = states[index]
                feedback_fn = bank._fb_conv_fn if scale.patches > 1 else bank._fb_fn
                launch = bank._feedback_launch(n, scale.chunks, feedback_fn,
                    "tc_feedback_conv" if scale.patches > 1 else "tc_feedback")
                args = (
                    state["ptrs"], state["weights"], state["x"], state["fired"],
                    global_sums, tgt_gpu, neg_gpu, state["active"], state["literal"],
                    state["included"], n, clauses, slots, scale.chunks,
                    bank.number_of_state_bits_ta, int(T),
                    float(1.0 / float(bank.s)), bank.boost_true_positive_feedback,
                    scale.max_included, int(bool(weighted)), float(type_i_p),
                    float(type_ii_p), int(bool(do_type_i)), int(bool(do_type_ii)),
                    int(bool(confidence_driven)), np.uint32(scale.mask_filter),
                    np.uint32(bank.rng.randint(1, 2**31 - 1)), state["masks"],
                    state["counts"], class0, class1,
                )
                if scale.patches > 1:
                    args += (state["patch"], scale.patches)
                update_started = True
                feedback_fn.prepared_call(
                    launch.grid(clauses, launch_slots), (launch.threads, 1, 1),
                    *args, shared_size=launch.shared_bytes)
    finally:
        if update_started:
            if any(hasattr(value, '_allocation') for value in encoded.scale_data):
                from tmu.clause_bank.tensor_lifetime import retain_until_complete
                retain_until_complete(bank, encoded, cuda=cuda)
            if weight_owner is None:
                for index, state in enumerate(states):
                    cuda.memcpy_dtoh(state["host_weights"], state["weights"])
                    begin = index * clauses
                    for row, class_id in enumerate(class_ids):
                        weights[row][begin:begin + clauses] = state["host_weights"][int(class_id)]
            else:
                weight_owner.trained()
            for member in banks:
                member._host_valid = False
                member._prediction_generation = getattr(member, "_prediction_generation", 0) + 1
    return {"update_p_target": target_ps, "update_p_not_target": negative_ps}


def predict_multiscale_sums(bank, class_ids, banks, weights, encoded,
                            _return_labels=False, _class_order=None,
                            _clip_class_sum=False, _T=None, weight_owner=None):
    from tmu.clause_bank import clause_bank_tensor_core as core
    cuda = core.cuda
    if not isinstance(encoded, MultiScaleEncoded):
        raise TypeError("multi-scale prediction requires encoded rows for every patch size")
    for member in banks:
        member._push()
    prepared = [bank._prediction_setup(
        class_ids, banks, weights, index,
        weight_owner=(weight_owner.scale_owners[index] if weight_owner is not None else None))
                for index in range(len(bank.patch_scales))]
    rows = len(encoded)
    slots = prepared[0]["slots"]
    result = np.empty((rows,) if _return_labels else (rows, slots),
                      dtype=np.uint32 if _return_labels else np.int32)
    for start in range(0, rows, 1024):
        stop = min(start + 1024, rows)
        n = stop - start
        global_sums = bank._tc_buf("ms_predict_sums", n * slots * 4)
        cuda.memset_d8(global_sums, 0, n * slots * 4)
        for index, state in enumerate(prepared):
            x_gpu = bank._upload_x(encoded.scale_data[index][start:stop])
            temp = bank._tc_buf(f"ms_predict_temp_{index}", n * slots * 4)
            view = {"masks": state["masks"], "counts": state["counts"],
                    "weights": state["weights"],
                    "fired": bank._tc_buf(f"ms_predict_fired_{index}", 4),
                    "patch": bank._tc_buf(f"ms_predict_patch_{index}", 4)}
            _score_scale(bank, index, x_gpu, view, temp, n, slots, 1, 0,
                         seed=int(bank.rng.randint(1, 2**31 - 1)))
            _add_scores(bank, global_sums, temp, n * slots)
        if _return_labels:
            result[start:stop] = bank._download_prediction_labels(
                global_sums, n, slots, _class_order, _clip_class_sum, _T)
        else:
            cuda.memcpy_dtoh(result[start:stop], global_sums)
    return result


def multiscale_clause_outputs(bank, encoded, sample):
    from tmu.clause_bank import clause_bank_tensor_core as core
    if not isinstance(encoded, MultiScaleEncoded):
        raise TypeError("multi-scale inspection requires encoded rows for every patch size")
    if not 0 <= int(sample) < len(encoded):
        raise IndexError("sample is outside encoded rows")
    width = bank.number_of_clauses
    ones = np.ones(width * len(bank.patch_scales), dtype=np.int32)
    output = []
    for index in range(len(bank.patch_scales)):
        state = bank._prediction_setup([0], [bank], [ones], index)
        fired = np.empty(width, dtype=np.uint8)
        fired_gpu = bank._tc_buf(f"ms_inspect_fired_{index}", max(width, 4))
        patch_gpu = bank._tc_buf(f"ms_inspect_patch_{index}", max(width * 4, 4))
        sums_gpu = bank._tc_buf(f"ms_inspect_sums_{index}", 4)
        row = encoded.scale_data[index][int(sample):int(sample) + 1]
        view = {"masks": state["masks"], "counts": state["counts"],
                "weights": state["weights"], "fired": fired_gpu,
                "patch": patch_gpu}
        _score_scale(bank, index, bank._upload_x(row), view, sums_gpu, 1, 1, 1, 1)
        core.cuda.memcpy_dtoh(fired, fired_gpu)
        output.append(fired.astype(np.uint32))
    return np.concatenate(output)
