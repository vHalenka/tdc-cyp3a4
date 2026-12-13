"""Fuzzy Pattern TM vote and launch helpers.

The scalar vote is an executable oracle for the CUDA path. The Julia rule
starts every clause at LF. The default caps nonempty short clauses at their length.
"""

import math

import numpy as np

from tmu.clause_bank.tensor_multiscale import mask_training_weights
from tmu.clause_bank.tensor_lifetime import async_upload, retain_until_complete


# Keep in step with TC_FP_LIST_CAPACITY in tensor_fuzzy.cuh.
_LIST_CAPACITY = 128
_PARALLEL_FEEDBACK_MIN_ROWS = 8
_FROZEN_MAX_ROWS = 64
_BMMA_TRAIN_BATCH = 32
_BMMA_TRAIN_PARTITIONS = 8
ALL_NEGATIVE_CLASSES = -2  # See tc_fp_feedback_role.


def validate_live_fptm_options(threshold, reinforcement_cap, fuzzy_pattern, training_mode, bits, clauses):
    if threshold is not None and (isinstance(threshold, (bool, np.bool_))
            or not isinstance(threshold, (int, np.integer)) or not 1 <= threshold <= 255):
        raise ValueError("fptm_include_threshold must be an integer from 1 through 255")
    if reinforcement_cap not in ("literal_count", "julia"):
        raise ValueError("fptm_reinforcement_cap must be 'literal_count' or 'julia'")
    if not fuzzy_pattern or training_mode not in ("online", "async") or bits != 8 or clauses > 512:
        raise ValueError("A custom FPTM inclusion threshold or reinforcement cap requires online or async FPTM with "
                         "8-bit automata and at most 512 clauses per class")


def _use_julia_vote(vote):
    if vote not in ("length_capped", "julia"):
        raise ValueError("vote must be 'length_capped' or 'julia'")
    return vote == "julia"


def fuzzy_kernel_lf(bank):
    """Return the signed LF argument for the Tensor fuzzy CUDA kernels."""
    lf = bank.literal_failures
    return -lf if getattr(bank, "fptm_vote", "length_capped") == "julia" else lf


def fuzzy_clause_vote(included, failed, literal_failures, *, vote="length_capped"):
    included = int(included)
    failed = int(failed)
    lf = int(literal_failures)
    if included < 0 or failed < 0 or lf < 1:
        raise ValueError("included and failed must be nonnegative and LF >= 1")
    initial = lf if _use_julia_vote(vote) or not included else min(included, lf)
    return max(0, initial - failed)


def fuzzy_votes_from_masks(encoded, masks, counts, literal_failures, *, vote="length_capped"):
    """Slow scalar oracle for flat encoded rows and frozen include masks."""
    encoded = np.asarray(encoded, dtype=np.uint32)
    masks = np.asarray(masks, dtype=np.uint32)
    counts = np.asarray(counts, dtype=np.int32)
    if masks.ndim != 2 or encoded.ndim != 2 or masks.shape[1] != encoded.shape[1]:
        raise ValueError("encoded rows and masks must share a chunk width")
    missed = np.bitwise_and(masks[None], np.bitwise_not(encoded[:, None]))
    failures = np.unpackbits(missed.view(np.uint8), axis=-1).sum(axis=-1)
    initial = literal_failures if _use_julia_vote(vote) else np.where(
        (counts > 0) & (counts < literal_failures), counts, literal_failures)
    return np.maximum(0, initial - failures).astype(np.int32)


def _build_lists(bank, masks, counts, lists, slots):
    bank._time_call("fuzzy_build_lists", bank._fp_build_lists_fn.prepared_call,
                    (slots * bank.number_of_clauses, 1, 1), (128, 1, 1),
                    masks, counts, lists, bank.number_of_ta_chunks)


def _score_fuzzy(bank, cuda, x, masks, counts, weights, sums, rows, slots, lists, *, training=False):
    shape = (rows, slots, bank.number_of_clauses, bank.number_of_ta_chunks, fuzzy_kernel_lf(bank))
    if lists is not None and training:
        bank._time_call("fuzzy_score_lists", bank._fp_score_train_lists_fn.prepared_call,
                        (rows, slots, 1), (128, 1, 1), x, masks, counts, lists, weights, sums, *shape[1:])
    elif lists is not None:
        bank._time_call("fuzzy_score_lists", bank._fp_score_lists_fn.prepared_call,
                        ((rows + 31) // 32, slots, 1), (128, 1, 1),
                        x, masks, counts, lists, weights, sums, 0, *shape)
    elif getattr(bank, "_profile_enabled", False):
        bank._time_call("fuzzy_clear_scores", cuda.memset_d8, sums, 0, rows * slots * 4)
        bank._time_call("fuzzy_score_masks", bank._fp_score_fn.prepared_call,
                        (rows, slots, 1), (128, 1, 1), x, masks, counts, weights, sums, *shape)
    else:
        cuda.memset_d8(sums, 0, rows * slots * 4)
        bank._fp_score_fn.prepared_call((rows, slots, 1), (128, 1, 1),
                                        x, masks, counts, weights, sums, *shape)


def _has_feedback_workspace(bank, cuda, buffers, baseline):
    if sum(size for _, size in buffers) <= baseline:
        return True
    cached = getattr(bank, "_tc_scratch", {})
    needed = sum(size for name, size in buffers if cached.get(name, (None, 0))[1] < size)
    if not needed:
        return True
    memory_info = getattr(cuda, "mem_get_info", None)
    if memory_info is None:
        return False
    free, _ = memory_info()
    # Wide FPTM index maps can exceed 512 MiB on large GPUs. Retain the
    # free-memory fraction and a fixed 2 GiB ceiling before allocating.
    return needed <= min(2 * 1024**3, free // 8)


def _parallel_feedback_buffers(bank, cuda, rows, slots):
    clauses = bank.number_of_clauses
    draws = bank.fuzzy_updates
    if (bank.number_of_ta_chunks < 64 or rows < _PARALLEL_FEEDBACK_MIN_ROWS
            or bank.number_of_state_bits_ta != 8
            or max(slots, clauses) > 65535):
        return None
    if draws > 32 and rows > _FROZEN_MAX_ROWS:
        return None
    entries = rows * slots * clauses
    address_bytes = entries * draws * 8
    # The fixed 32 MiB allowance excluded wide, high-clause batches from
    # parallel feedback even when their device had room for the workspace.
    workspace = getattr(getattr(bank, "_runtime", None), "partial_bytes", 0)
    buffers = (("fp_feedback_actions", entries), ("fp_feedback_addresses", address_bytes))
    if not _has_feedback_workspace(bank, cuda, buffers, max(32 * 1024**2, workspace)):
        return None
    try:
        return (bank._tc_buf("fp_feedback_actions", entries),
                bank._tc_buf("fp_feedback_addresses", address_bytes))
    except cuda.MemoryError:
        return None


def _bmma_training_partials(bank, cuda, rows, slots):
    runtime = getattr(bank, "_runtime", None)
    clauses = bank.number_of_clauses
    if (runtime is None or runtime.matcher != "bmma" or rows != _BMMA_TRAIN_BATCH
            or bank.number_of_ta_chunks < 2048 or clauses < 128):
        return None
    nbytes = _BMMA_TRAIN_PARTITIONS * rows * slots * clauses * 4
    if nbytes > runtime.partial_bytes:
        return None
    try:
        return bank._tc_buf("fp_train_bmma_partial", nbytes)
    except cuda.MemoryError:
        return None


def _indexed_refresh_buffers(bank, cuda, slots):
    clauses = slots * bank.number_of_clauses
    index_bytes = clauses * bank.number_of_ta_chunks * 4
    count_bytes = clauses * 4
    buffers = (("fp_refresh_counts", count_bytes), ("fp_indexed_draws", index_bytes))
    if not bank.fuzzy_updates or not _has_feedback_workspace(bank, cuda, buffers, bank._runtime.partial_bytes):
        return None
    try:
        next_counts = bank._tc_buf("fp_refresh_counts", count_bytes)
        indexed = bank._tc_buf("fp_indexed_draws", index_bytes)
        return indexed, next_counts
    except cuda.MemoryError:
        return None


def _run_live(bank, cuda, class_ids, banks, encoded, x_gpu, ptrs, weights, active,
              literal, metadata, slots, T, type_i_p, type_ii_p, do_i, do_ii,
              skip_scale, collect_update_p, asynchronous):
    order, targets, negatives = metadata
    rows = len(order)
    clauses, chunks = bank.number_of_clauses, bank.number_of_ta_chunks
    info = np.empty((4, rows), dtype=np.int32)
    info[:3] = metadata
    info_gpu = bank._tc_buf("fp_online_metadata", info.nbytes)
    masks = bank._tc_buf("fp_masks", slots * clauses * chunks * 4)
    counts = bank._tc_buf("fp_counts", slots * clauses * 4)
    included = bank._tc_buf("fp_included", slots * clauses * 4)
    scores_gpu = bank._tc_buf("fp_online_scores", rows * slots * 4) if collect_update_p else 0
    window = max(1, min(bank.batch_size, 32)) if asynchronous else 32
    threshold = int(getattr(bank, "fptm_include_threshold", None) or 0)
    julia_cap = getattr(bank, "fptm_reinforcement_cap", "literal_count") == "julia"
    threshold_flags = threshold | (int(julia_cap) << 8)
    kernel = bank._fp_async_fn if asynchronous else bank._fp_online_fn
    kernel_name = "fuzzy_async" if asynchronous else "fuzzy_online"
    lock_args = ()
    if asynchronous:
        locks = bank._tc_buf("fp_async_locks", slots * clauses * 4)
        cuda.memset_d32_async(locks, 0, slots * clauses)
        lock_args = (locks,)
    bank._extract(ptrs, literal, masks, counts, included, slots, 1)
    # Keep the scalar path's NumPy bounded draws and per-image hash input.
    initial_rng = bank.rng.get_state()
    try:
        info[3] = bank.rng.randint(1, 2**31 - 1, size=rows)
        async_upload(bank, info_gpu, info, cuda=cuda)
    except BaseException:
        bank.rng.set_state(initial_rng)
        raise
    try:
        for start in range(0, rows, window):
            stop = min(start + window, rows)
            bank._time_call(
                kernel_name, kernel.prepared_call, (slots, stop - start if asynchronous else 1, 1), (256, 1, 1),
                ptrs, x_gpu, info_gpu, weights, active, literal, masks, counts, scores_gpu,
                start, stop, rows, slots, clauses, chunks,
                bank.number_of_features, fuzzy_kernel_lf(bank), bank.max_included_literals,
                bank.fuzzy_updates, int(T), float(type_i_p), float(type_ii_p), int(do_i), int(do_ii),
                np.uint32(bank._filter), skip_scale, threshold_flags, *lock_args,
                shared_size=clauses * (8 if asynchronous else 4))
    finally:
        if hasattr(encoded, "_allocation"):
            retain_until_complete(bank, encoded, cuda=cuda)
        for member in banks:
            member._host_valid = False
            member._prediction_generation = getattr(member, "_prediction_generation", 0) + 1
    target_p = np.full(rows, np.nan, dtype=np.float32)
    negative_p = np.full(rows, np.nan, dtype=np.float32)
    if collect_update_p:
        sums = np.empty((rows, slots), dtype=np.int32)
        cuda.memcpy_dtoh(sums, scores_gpu)
        clipped = np.clip(sums, -T, T)
        target_scores = clipped[np.arange(rows), targets]
        target_p[:] = (T - target_scores) / (2 * T)
        sampled = negatives >= 0
        negative_p[sampled] = (T + clipped[np.flatnonzero(sampled), negatives[sampled]]) / (2 * T)
        all_classes = negatives == ALL_NEGATIVE_CLASSES
        if len(class_ids) > 1 and np.any(all_classes):
            mean = (clipped[all_classes][:, class_ids].sum(axis=1) - target_scores[all_classes]) / (len(class_ids) - 1)
            negative_p[all_classes] = (T + mean) / (2 * T)
    return {"update_p_target": target_p, "update_p_not_target": negative_p}


def run_fuzzy_epoch(bank, class_ids, banks, weights, encoded, sample_index,
                    targets, not_targets, clause_active, literal_active, T,
                    type_i_p, type_ii_p, do_type_i, do_type_ii,
                    collect_update_p=False, fptm_type_ib="fixed_draws", **_unused):
    from tmu.clause_bank import clause_bank_tensor_core as core
    cuda = core.cuda
    if T <= 0:
        raise ValueError("T must be positive")
    mode = getattr(bank, "training_mode", "frozen")
    threshold = getattr(bank, "fptm_include_threshold", None)
    reinforcement_cap = getattr(bank, "fptm_reinforcement_cap", "literal_count")
    if threshold is not None or reinforcement_cap != "literal_count":
        validate_live_fptm_options(threshold, reinforcement_cap, True, mode,
                                   bank.number_of_state_bits_ta, bank.number_of_clauses)
    if reinforcement_cap == "julia" and not 1 <= bank.max_included_literals <= np.iinfo(np.int32).max:
        raise ValueError("fptm_reinforcement_cap='julia' requires a positive int32 max_included_literals")
    for member in banks:
        member._push()
    n_slots, pointers, packed_weights, packed_active = bank._pack_slots(
        class_ids, banks, weights, clause_active)
    chunks = bank.number_of_ta_chunks
    clauses = bank.number_of_clauses
    ptrs_gpu = bank._tc_buf("fp_ptrs", pointers.nbytes)
    weights_gpu = bank._tc_buf("fp_weights", packed_weights.nbytes)
    active_gpu = bank._tc_buf("fp_active", packed_active.nbytes)
    literal = np.ascontiguousarray(literal_active, dtype=np.uint32)
    literal_gpu = bank._tc_buf("fp_literal", max(literal.nbytes, 4))
    for dst, src in ((ptrs_gpu, pointers), (weights_gpu, packed_weights),
                     (active_gpu, np.ascontiguousarray(packed_active)),
                     (literal_gpu, literal)):
        async_upload(bank, dst, src, cuda=cuda)
    score_weights_gpu = mask_training_weights(
        bank, weights_gpu, active_gpu, "fp_score_weights", n_slots * clauses)
    x_gpu = bank._upload_x(encoded)
    metadata = np.asarray((sample_index, targets, not_targets), dtype=np.int32, order="C")
    order, targets, not_targets = metadata
    online = mode == "online"
    skip_scale = -1.0
    if fptm_type_ib == "bernoulli":
        s = float(bank.s)
        if math.isinf(s):
            skip_scale = math.inf
        else:
            skip_scale = 0.0 if s == 1 else -1.0 / math.log1p(-1.0 / s)
    live_supported = bank.number_of_state_bits_ta == 8 and clauses <= 512
    if mode == "async" and (not live_supported or bank.max_weight is not None):
        raise ValueError("Async FPTM requires 8-bit automata, at most 512 clauses per class, and fixed weights")
    if mode in ("online", "async") and live_supported and len(order):
        return _run_live(bank, cuda, class_ids, banks, encoded, x_gpu, ptrs_gpu,
                         score_weights_gpu, active_gpu, literal_gpu, metadata, n_slots, T,
                         type_i_p, type_ii_p, do_type_i, do_type_ii, skip_scale, collect_update_p,
                         asynchronous=mode == "async")
    metadata_gpu = None
    if len(order):
        try:
            metadata_gpu = bank._tc_buf("fp_batch_metadata", metadata.nbytes)
            async_upload(bank, metadata_gpu, metadata, cuda=cuda)
        except cuda.MemoryError:
            metadata_gpu = None
    target_ps = np.full(len(order), np.nan, dtype=np.float32) if collect_update_p else None
    negative_ps = np.full(len(order), np.nan, dtype=np.float32) if collect_update_p else None
    batch_size = 1 if online else max(1, min(bank.train_batch, _FROZEN_MAX_ROWS))
    parallel_feedback = None
    if skip_scale < 0:
        parallel_feedback = _parallel_feedback_buffers(bank, cuda, min(batch_size, len(order)), n_slots)
    refresh = None
    if parallel_feedback is not None and bank.fuzzy_updates > 32:
        # Avoid scanning the full draw list at every automaton word.
        refresh = _indexed_refresh_buffers(bank, cuda, n_slots)
        if refresh is None:
            parallel_feedback = None
    lists = None
    if getattr(bank, "tensor_matcher", "auto") == "included_literals" and len(order):
        try:
            lists = bank._tc_buf("fp_literal_lists", n_slots * clauses * _LIST_CAPACITY * 4)
        except cuda.MemoryError:
            pass
    # Scoring and feedback routing use the same frozen clause strengths.
    # Score collection keeps its separate kernel to preserve the seed draw
    # after its synchronous metrics readback.
    fuse = (parallel_feedback is not None and not collect_update_p and lists is None
            and getattr(bank, "tensor_matcher", "auto") == "auto" and clauses <= 2048)
    bmma_partials = _bmma_training_partials(bank, cuda, min(batch_size, len(order)), n_slots) if fuse else None
    # Carry masks and counts through the fused matcher for the measured
    # wide, regularly occupied banks with at least two full fitting batches.
    carry_fused_masks = (fuse and bank._runtime.matcher == "bmma"
                         and batch_size >= 16 and len(order) >= 2 * batch_size
                         and 5 <= n_slots <= 10 and len(class_ids) == n_slots
                         and 1024 <= chunks <= 4096 and 64 <= clauses <= 320)
    if refresh is None and (bmma_partials is not None or carry_fused_masks):
        refresh = _indexed_refresh_buffers(bank, cuda, n_slots)
    if refresh is not None:
        indexed, next_counts = refresh
        count_bytes = n_slots * clauses * 4
        index_entries = n_slots * clauses * chunks
    bmma_panels = (clauses + 7) // 8
    bmma_tiles = (chunks + 8 * _BMMA_TRAIN_PARTITIONS - 1) // (8 * _BMMA_TRAIN_PARTITIONS)
    group = 16 if clauses >= 16 else 8
    score_threads = min(128, ((clauses * group + 31) // 32) * 32)
    feedback = (float(type_i_p), float(type_ii_p), int(do_type_i), int(do_type_ii))
    features, lf, draws = bank.number_of_features, fuzzy_kernel_lf(bank), bank.fuzzy_updates
    update_started = False
    try:
        for start in range(0, len(order), batch_size):
            stop = min(start + batch_size, len(order))
            n = stop - start
            bmma_batch = bmma_partials is not None and n == _BMMA_TRAIN_BATCH
            if metadata_gpu is None:
                batch_metadata = np.ascontiguousarray(metadata[:, start:stop])
                buffer = bank._tc_buf("fp_batch_metadata_slice", batch_metadata.nbytes)
                async_upload(bank, buffer, batch_metadata, cuda=cuda)
                indices_gpu, stride = int(buffer), n * 4
            else:
                indices_gpu, stride = int(metadata_gpu) + start * 4, order.nbytes
            target_gpu = indices_gpu + stride
            negative_gpu = target_gpu + stride
            batch_x = bank._tc_buf("fp_x", max(n * chunks * 4, 4))
            bank._gather_fn.prepared_call(
                ((n * chunks + 255) // 256, 1, 1), (256, 1, 1),
                x_gpu, indices_gpu, batch_x, n, chunks)
            if start == 0 or refresh is None:
                masks = bank._tc_buf("fp_masks", n_slots * clauses * chunks * 4)
                counts = bank._tc_buf("fp_counts", n_slots * clauses * 4)
                included = bank._tc_buf("fp_included", n_slots * clauses * 4)
                bank._extract(ptrs_gpu, literal_gpu, masks, counts, included, n_slots, 1)
            sums_gpu = bank._tc_buf("fp_sums", n * n_slots * 4)
            parallel = parallel_feedback is not None and n >= _PARALLEL_FEEDBACK_MIN_ROWS
            fused = fuse and parallel
            if fused:
                actions, addresses = parallel_feedback
                seed = np.uint32(bank.rng.randint(1, 2**31 - 1))
                if bmma_batch:
                    bank._time_call("fuzzy_feedback_bmma_match", bank._fp_bmma_train_match_fn.prepared_call,
                                    ((n + 15) // 16, n_slots, bmma_panels * _BMMA_TRAIN_PARTITIONS), (32, 1, 1),
                                    batch_x, masks, bmma_partials, n, clauses, n_slots, chunks,
                                    bmma_panels, bmma_tiles)
                    bank._time_call("fuzzy_feedback_bmma_route", bank._fp_bmma_train_route_fn.prepared_call,
                                    (n, n_slots, 1), (256, 1, 1), ptrs_gpu, bmma_partials, counts,
                                    score_weights_gpu, target_gpu, negative_gpu, active_gpu, sums_gpu,
                                    actions, addresses, n, n_slots, clauses, _BMMA_TRAIN_PARTITIONS,
                                    features, lf, draws, int(T), *feedback, seed,
                                    next_counts if refresh is not None else 0, shared_size=clauses)
                else:
                    bank._time_call("fuzzy_feedback_fused", bank._fp_score_prepare_fns[group].prepared_call,
                                    (n, n_slots, 1), (score_threads, 1, 1), ptrs_gpu, batch_x, masks,
                                    counts, score_weights_gpu, sums_gpu, target_gpu, negative_gpu,
                                    active_gpu, actions, addresses, n, n_slots, clauses, chunks,
                                    features, lf, draws, int(T), *feedback, seed, shared_size=clauses * 4)
            else:
                if lists is not None:
                    _build_lists(bank, masks, counts, lists, n_slots)
                _score_fuzzy(bank, cuda, batch_x, masks, counts, score_weights_gpu,
                             sums_gpu, n, n_slots, lists, training=True)
            if collect_update_p:
                sums = np.empty((n, n_slots), dtype=np.int32)
                cuda.memcpy_dtoh(sums, sums_gpu)
                clipped = np.clip(sums, -T, T)
                rows = np.arange(n)
                target_ps[start:stop] = (T - clipped[rows, targets[start:stop]]) / (2 * T)
                valid = not_targets[start:stop] >= 0
                negative_ps[start + rows[valid]] = (
                    T + clipped[rows[valid], not_targets[start:stop][valid]]) / (2 * T)
                all_classes = not_targets[start:stop] == ALL_NEGATIVE_CLASSES
                if len(class_ids) > 1 and np.any(all_classes):
                    sums_by_class = clipped[all_classes][:, class_ids].sum(axis=1)
                    target_sums = clipped[rows[all_classes], targets[start:stop][all_classes]]
                    mean_negative_sum = (sums_by_class - target_sums) / (len(class_ids) - 1)
                    negative_ps[start + rows[all_classes]] = (T + mean_negative_sum) / (2 * T)
            update_started = True
            if not fused:
                seed = np.uint32(bank.rng.randint(1, 2**31 - 1))
            inputs = (ptrs_gpu, batch_x, masks, counts, sums_gpu, target_gpu,
                      negative_gpu, active_gpu)
            if parallel:
                actions, addresses = parallel_feedback
                if not fused:
                    warps = 1 if clauses * n_slots <= 16 else 4
                    bank._time_call("fuzzy_feedback_prepare", bank._fp_prepare_feedback_fn.prepared_call,
                                    ((n + warps - 1) // warps, clauses, n_slots), (32 * warps, 1, 1),
                                    *inputs, actions, addresses, n, n_slots, clauses, chunks,
                                    features, lf, draws, int(T), *feedback, seed)
                apply_grid = ((chunks + 63) // 64, clauses, n_slots)
                apply_inputs = (ptrs_gpu, batch_x, counts, active_gpu, literal_gpu, actions, addresses)
                apply_shape = (n, clauses, chunks, bank.max_included_literals, draws, np.uint32(bank._filter))
                if refresh is not None:
                    cuda.memset_d32_async(indexed, 0, index_entries)
                    bank._time_call("fuzzy_feedback_index", bank._fp_index_feedback_fn.prepared_call,
                                    (clauses, n_slots, 1), (128, 1, 1), ptrs_gpu, active_gpu, actions,
                                    addresses, indexed, n, clauses, chunks, draws)
                    # Tensor Core routing already seeded the next counts. The
                    # short batch's fused route uses the same frozen counts.
                    if not bmma_batch:
                        cuda.memcpy_dtod_async(next_counts, counts, count_bytes)
                    bank._time_call("fuzzy_feedback_apply_indexed", bank._fp_apply_indexed_refresh_fn.prepared_call,
                                    apply_grid, (64, 1, 1), *apply_inputs, indexed, *apply_shape, masks, next_counts)
                    counts, next_counts = next_counts, counts
                else:
                    bank._time_call("fuzzy_feedback_apply", bank._fp_apply_feedback8_fn.prepared_call,
                                    apply_grid, (64, 1, 1), *apply_inputs, *apply_shape)
            else:
                bank._time_call("fuzzy_feedback_scalar", bank._fp_feedback_fn.prepared_call,
                    (clauses, n_slots, 1), (1, 1, 1), *inputs, literal_gpu, n, n_slots, clauses,
                    chunks, bank.number_of_state_bits_ta, features, lf,
                    bank.max_included_literals, draws, int(T), *feedback,
                    np.uint32(bank._filter), seed, skip_scale)
    finally:
        if update_started:
            if hasattr(encoded, '_allocation'):
                retain_until_complete(bank, encoded, cuda=cuda)
            for member in banks:
                member._host_valid = False
                member._prediction_generation = getattr(member, "_prediction_generation", 0) + 1
    return {"update_p_target": target_ps, "update_p_not_target": negative_ps}


def predict_fuzzy_sums(bank, class_ids, banks, weights, encoded,
                       _return_labels=False, _class_order=None,
                       _clip_class_sum=False, _T=None, weight_owner=None):
    from tmu.clause_bank import clause_bank_tensor_core as core
    cuda = core.cuda
    for member in banks:
        member._push()
    setup = bank._prediction_setup(class_ids, banks, weights, weight_owner=weight_owner)
    slots = setup["slots"]
    clauses = bank.number_of_clauses
    chunks = bank.number_of_ta_chunks
    rows = len(encoded)
    result = np.empty((rows,) if _return_labels else (rows, slots),
                      dtype=np.uint32 if _return_labels else np.int32)
    if not rows:
        return result
    lists = None
    if getattr(bank, "tensor_matcher", "auto") == "included_literals":
        if "fp_literal_lists" not in setup:
            try:
                lists = cuda.mem_alloc(slots * clauses * _LIST_CAPACITY * 4)
            except cuda.MemoryError:
                pass
            if lists is not None:
                _build_lists(bank, setup["masks"], setup["counts"], lists, slots)
                setup["fp_literal_lists"] = lists
        lists = setup.get("fp_literal_lists")
    grouped = chunks >= 64 and clauses <= 2048 and getattr(bank, "tensor_matcher", "auto") == "auto"
    score_threads = 64 if clauses >= 128 else min(128, ((clauses + 1) // 2) * 32)
    row_limit = max(1, min(rows, 2048))
    partial = None
    panels = (clauses + 7) // 8
    runtime = getattr(bank, "_runtime", None)
    if grouped and clauses >= 32 and rows >= 512 and runtime is not None and runtime.matcher == "bmma":
        partial_bytes = row_limit * slots * panels * 4
        if partial_bytes <= runtime.partial_bytes:
            try:
                partial = bank._tc_buf("fp_bmma_partial", partial_bytes)
            except cuda.MemoryError:
                pass
    bmma_threads = 256 if chunks >= 2048 else 32
    bmma_rows = bmma_threads // 2
    for start in range(0, rows, row_limit):
        stop = min(start + row_limit, rows)
        n = stop - start
        x_gpu = bank._upload_x(encoded[start:stop])
        sums_gpu = bank._tc_buf("fp_predict_sums", n * slots * 4)
        if partial is not None and n >= 128:
            bank._time_call("fuzzy_score_bmma", bank._fp_score_bmma_fn.prepared_call,
                            ((n + bmma_rows - 1) // bmma_rows, slots, panels), (bmma_threads, 1, 1),
                            x_gpu, setup["masks"], setup["counts"], setup["weights"], partial,
                            n, clauses, slots, chunks, fuzzy_kernel_lf(bank))
            bank._time_call("fuzzy_bmma_reduce", bank._reduce_fn.prepared_call,
                            ((n * slots + 255) // 256, 1, 1), (256, 1, 1),
                            partial, sums_gpu, n, slots, panels, 0)
        elif grouped:
            bank._time_call("fuzzy_score_grouped", bank._fp_score_grouped_fn.prepared_call,
                            (n, slots, 1), (score_threads, 1, 1), setup["pointers"], x_gpu,
                            setup["masks"], setup["counts"], setup["weights"], sums_gpu,
                            n, slots, clauses, chunks, fuzzy_kernel_lf(bank))
        else:
            _score_fuzzy(bank, cuda, x_gpu, setup["masks"], setup["counts"],
                         setup["weights"], sums_gpu, n, slots, lists)
        if _return_labels:
            result[start:stop] = bank._download_prediction_labels(
                sums_gpu, n, slots, _class_order, _clip_class_sum, _T)
        else:
            cuda.memcpy_dtoh(result[start:stop], sums_gpu)
    return result
