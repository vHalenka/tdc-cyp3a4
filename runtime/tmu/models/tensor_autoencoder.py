"""Target-conditioned sparse examples for shared Tensor clause banks."""

import os
import numpy as np


def sample_conditioned_rows(X, target, value, accumulation, rng):
    """OR rows with the requested target value, matching TMU's example rule."""
    if accumulation < 1:
        raise ValueError("accumulation must be positive")
    if X.shape[0] == 0:
        raise ValueError("autoencoder needs at least one example")
    column = np.asarray(X[:, target].toarray()).reshape(-1) if hasattr(X, "toarray") else np.asarray(X[:, target]).reshape(-1)
    eligible = np.flatnonzero(column == value)
    if eligible.size == 0:
        eligible = np.arange(X.shape[0])
    chosen = eligible[rng.randint(eligible.size, size=int(accumulation))]
    rows = X[chosen]
    if hasattr(rows, "toarray"):
        rows = rows.toarray()
    return np.bitwise_or.reduce(np.asarray(rows, dtype=np.uint32), axis=0)


def mask_target_literals(literal_active, target, n_features, feature_negation):
    result = np.array(literal_active, dtype=np.uint32, copy=True)
    for literal in ((target, target + n_features) if feature_negation else (target,)):
        result[literal // 32] &= np.uint32(~(1 << (literal % 32)) & 0xffffffff)
    return result


def is_tensor_model(model):
    return model.platform.upper().replace("_", "") in ("TENSOR", "TENSORCORE", "CUDARESIDENT", "GPURESIDENT")


def _literal_active(model):
    bank = model.clause_bank
    keep = model.rng.rand(bank.number_of_literals) >= model.literal_drop_p
    if not model.feature_negation:
        keep[bank.number_of_literals // 2:] = False
    bits = np.zeros(bank.number_of_ta_chunks, dtype="<u4")
    packed = np.packbits(keep, bitorder="little")
    bits.view(np.uint8)[:packed.size] = packed
    return bits.astype(np.uint32, copy=False)


def _plan_autoencoder_targets(model, active, order, label_rng):
    """Draw ordered labels and consume the unused Type III choice per head."""
    probability = np.asarray(model.feature_true_probability)[active[order]]
    labels = (label_rng.random_sample(len(order)) <= probability).astype(np.int32)
    model.rng.choice(2, size=len(order))
    return labels


def _weight_owner(model):
    from tmu.weight_bank.weight_bank_cuda import ResidentWeights
    from tmu.clause_bank import clause_bank_tensor_core as tensor_core
    classes = list(range(model.number_of_classes))
    rows = [model.weight_banks[i] for i in classes]
    owner = getattr(model, "_tensor_weight_owner", None)
    if owner is None or not owner.matches(classes, rows):
        owner = ResidentWeights(classes, rows, tensor_core.cuda)
        model._tensor_weight_owner = owner
    return owner


def _parallel_kernel_choice(bank, compatible):
    """Use the measured fused path when this bank can launch cooperatively."""
    if compatible:
        return "reference"
    requested = os.getenv("TMU_AUTOENCODER_PARALLEL_KERNEL", "auto").strip().lower()
    if requested not in ("auto", "reference", "fused"):
        raise ValueError("TMU_AUTOENCODER_PARALLEL_KERNEL must be auto, reference, or fused")
    if requested != "auto":
        return requested
    if getattr(bank, "_runtime", None) is None:
        return "reference"
    from tmu.clause_bank.tensor_graph import driver, GraphUnavailable, DriverError
    try:
        return "fused" if driver().cooperative_supported() else "reference"
    except (GraphUnavailable, DriverError, OSError):
        return "reference"


def fit_tensor_autoencoder(model, X, number_of_examples, shuffle=True, gate_updates=True):
    """Train target heads with target literals masked throughout each batch."""
    from tmu.clause_bank.tensor_autoencoder import TensorAutoencoderSampler

    if model.type_iii_feedback:
        raise ValueError("Type III feedback is not supported by Tensor autoencoder training")
    if hasattr(X, "tocsr"):
        X = X.tocsr()
    else:
        X = np.ascontiguousarray(X, dtype=(np.uint8 if getattr(X, "dtype", None) == np.dtype(np.uint8) else np.uint32))
        X = X.reshape(X.shape[0], -1)
    model.init(X, None)
    bank = model.clause_bank
    target_masking = bool(getattr(model, "target_masking", False))
    # Release optional inference retention before allocating fit buffers.
    bank._sparse_encoded_cache = None
    bank._sparse_metadata_cache = None
    bank._shared_match_cache = None
    bank._ae_hidden_index_cache = None
    scratch = getattr(bank, "_tc_scratch", {})
    scratch.pop("ae_hidden_mismatch", None)
    scratch.pop("ae_hidden_scores", None)
    from tmu.models.tensor_shared_cpu import SharedCPUCompatibleEpoch, select_feedback_rng
    # Older checkpoints and lightweight adapters retain their parallel path.
    compatible = (hasattr(model, "feedback_rng") and select_feedback_rng(model) == "cpu")
    parallel_choice = _parallel_kernel_choice(bank, compatible)
    active = np.ascontiguousarray(model.output_active, dtype=np.uint32)
    if active.ndim != 1 or np.any(active >= X.shape[1]):
        raise ValueError("output_active must contain valid feature indices")
    sampler = getattr(model, "_tensor_sampler", None)
    if sampler is None or not sampler.matches(X, active):
        sampler = TensorAutoencoderSampler(bank, X, active)
        model._tensor_sampler = sampler
    sampler.target_masking = target_masking
    label_rng = getattr(model, "_tensor_label_rng", None)
    if label_rng is None:
        # CPU examples draw labels from the bank stream, while native feedback
        # uses a separate C stream. Tensor feedback also draws from bank.rng,
        # so clone its initial state to keep subsequent label draws aligned.
        label_rng = np.random.RandomState()
        label_rng.set_state(bank.rng.get_state())
        model._tensor_label_rng = label_rng
    sampling_rng = getattr(model, "_tensor_sampling_rng", None)
    if sampling_rng is None:
        # Native autoencoder row selection uses C's stream, independent of the
        # model and clause bank streams that draw update choices and labels.
        sampling_rng = np.random.RandomState(getattr(model, "seed", None))
        model._tensor_sampling_rng = sampling_rng
    clause_active = (model.rng.rand(model.number_of_clauses) >= model.clause_drop_p).astype(np.int32)
    literal_active = _literal_active(model)
    stage_literal_masks = getattr(sampler, "stage_literal_masks", None)
    staged_masks = (stage_literal_masks(literal_active, model.feature_negation or target_masking)
                    if (compatible or parallel_choice == "fused") and callable(stage_literal_masks) else None)
    batch_choice = os.getenv("TMU_AUTOENCODER_CPU_BATCH", "auto").lower() if compatible else "off"
    if batch_choice not in ("auto", "off"):
        raise ValueError("TMU_AUTOENCODER_CPU_BATCH must be 'auto' or 'off'")
    sample_cpu_batch = getattr(sampler, "sample_cpu_batch", None)
    batch_enabled = (batch_choice == "auto" and staged_masks is not None
                     and callable(sample_cpu_batch))
    parallel_batch_choice = (os.getenv("TMU_AUTOENCODER_PARALLEL_BATCH", "auto").lower()
                             if parallel_choice == "fused" else "off")
    if parallel_batch_choice not in ("auto", "off"):
        raise ValueError("TMU_AUTOENCODER_PARALLEL_BATCH must be 'auto' or 'off'")
    sample_parallel_batch = getattr(sampler, "sample_parallel_batch", None)
    parallel_batch_enabled = (parallel_batch_choice == "auto" and staged_masks is not None
                              and callable(sample_parallel_batch))
    independent_streams = len({id(model.rng), id(label_rng), id(sampling_rng), id(bank.rng)}) == 4
    if not independent_streams:
        batch_enabled = parallel_batch_enabled = False
    epoch_choice = (os.getenv("TMU_AUTOENCODER_PARALLEL_EPOCHS", "auto").lower()
                    if parallel_choice == "fused" else "off")
    if epoch_choice not in ("auto", "off"):
        raise ValueError("TMU_AUTOENCODER_PARALLEL_EPOCHS must be 'auto' or 'off'")
    epochs_enabled = (epoch_choice == "auto" and parallel_batch_enabled and gate_updates
                      and hasattr(bank, "_runtime"))
    owner = _weight_owner(model)
    weights_gpu = owner.prepare()
    trainer = SharedCPUCompatibleEpoch.for_model(model) if compatible else None
    order = np.arange(model.number_of_classes, dtype=np.int32)
    n_features = X.shape[1]
    try:
        remaining = int(number_of_examples)
        while remaining > 0:
            if epochs_enabled and remaining > 1:
                from tmu.models.tensor_autoencoder_plan import plan_parallel_epochs
                from tmu.clause_bank.tensor_autoencoder_parallel import parallel_train_epochs
                plan = plan_parallel_epochs(model, active, order, label_rng, sampling_rng,
                                            remaining, shuffle)
                if plan is not None:
                    batch = sample_parallel_batch(plan.flat_order, plan.flat_labels,
                                                  model.accumulation, sampling_rng)
                    if batch is not None:
                        encoded, head_ids_gpu, labels_gpu = batch
                        trained = parallel_train_epochs(
                            bank, encoded, weights_gpu, clause_active, staged_masks,
                            head_ids_gpu, labels_gpu, plan.flat_feedback_seeds,
                            plan.gate_draws, model.T, model.type_i_p, model.type_ii_p,
                            bool(model.squared_weight_update_p))
                        if trained:
                            remaining -= plan.outer_count
                            del batch, encoded, head_ids_gpu, labels_gpu, plan
                            continue
                        # Staging failed before feedback. Finish the queued row
                        # encoding before releasing its source allocations.
                        from tmu.clause_bank import clause_bank_tensor_core as core
                        core._CTX.synchronize()
                        del batch, encoded, head_ids_gpu, labels_gpu
                    plan.rollback()
                epochs_enabled = False
            remaining -= 1
            if shuffle:
                model.rng.shuffle(order)
            if gate_updates:
                draws = model.rng.random(model.number_of_clauses)
                training_clause_active = sampler.gate(weights_gpu, clause_active, draws, model.T)
            else:
                training_clause_active = clause_active
            if (batch_enabled or parallel_batch_enabled) and len(order):
                # Labels and Type III choices use host streams independent of
                # libc row sampling and device feedback. Snapshot them so a
                # pre-launch allocation failure can replay the old path.
                model_rng_before = model.rng.get_state()
                label_rng_before = label_rng.get_state()
                ordered_labels = _plan_autoencoder_targets(model, active, order, label_rng)
                batch = (sample_cpu_batch(order, ordered_labels, model.accumulation)
                         if batch_enabled else sample_parallel_batch(
                             order, ordered_labels, model.accumulation, sampling_rng))
                if batch is not None:
                    encoded, head_ids_gpu, labels_gpu = batch
                    if batch_enabled:
                        trainer.train(
                            encoded, weights_gpu, training_clause_active, staged_masks, 6,
                            targets=head_ids_gpu, labels=labels_gpu,
                            per_target_literals=True,
                            squared=bool(model.squared_weight_update_p))
                    else:
                        from tmu.clause_bank.tensor_autoencoder_parallel import parallel_train_batch
                        seeds = bank.rng.randint(
                            1, 2**31 - 1, size=(len(order), 2)).astype(np.uint32)
                        parallel_train_batch(
                            bank, encoded, weights_gpu, training_clause_active, staged_masks,
                            head_ids_gpu, labels_gpu, seeds, model.T, model.type_i_p,
                            model.type_ii_p, bool(model.squared_weight_update_p))
                    continue
                model.rng.set_state(model_rng_before)
                label_rng.set_state(label_rng_before)
            # Preserve the original per-example, per-target output order.
            for target in order:
                target = int(target)
                target_true_p = float(model.feature_true_probability[active[target]])
                label = int(label_rng.random_sample() <= target_true_p)
                masked = (staged_masks[target] if staged_masks is not None else
                          mask_target_literals(literal_active, int(active[target]), n_features,
                                               model.feature_negation or target_masking))
                encoded = (sampler.sample_cpu(target, np.array([label], np.int32), model.accumulation)
                           if compatible else sampler.sample(
                               target, np.array([label], np.int32), model.accumulation, sampling_rng))
                # CPU update draws this choice even when Type III is disabled.
                model.rng.choice(2)
                target_weight_gpu = int(weights_gpu) + target * model.number_of_clauses * 4
                if compatible:
                    trainer.train(
                        encoded, target_weight_gpu, training_clause_active, masked, 6,
                        targets=np.zeros(1, np.int32), labels=np.array([label], np.int32),
                        squared=bool(model.squared_weight_update_p))
                    continue
                if parallel_choice == "fused":
                    from tmu.clause_bank.tensor_autoencoder_parallel import parallel_train_one
                    decision_seed = int(bank.rng.randint(1, 2**31 - 1))
                    feedback_seed = int(bank.rng.randint(1, 2**31 - 1))
                    parallel_train_one(
                        bank, encoded, target_weight_gpu, training_clause_active, masked,
                        label, model.T, model.type_i_p, model.type_ii_p,
                        bool(model.squared_weight_update_p), decision_seed, feedback_seed)
                    continue
                # The original rule evaluates clauses with all literals. The
                # target mask limits feedback only; it does not change the vote.
                fired, counts = bank.match_batch_device(encoded, None, reject_empty=False)
                plan_class = np.array([[0]], dtype=np.int32)
                target_weight_gpu = int(weights_gpu) + target * model.number_of_clauses * 4
                bank.shared_train_batch(
                    encoded, fired, counts, masked, target_weight_gpu, training_clause_active, 6,
                    np.zeros(1, dtype=np.int32), plan_class=plan_class,
                    labels=np.array([label], dtype=np.int32),
                    n_classes=1, n_groups=1,
                    T=model.T, max_positive=model.number_of_clauses, weighted=True,
                    confidence=bool(model.squared_weight_update_p),
                    type_i_p=model.type_i_p, type_ii_p=model.type_ii_p, max_steps=1,
                    collect_update_p=False,
                )
    finally:
        if trainer is not None:
            trainer.close()
        owner.trained()


def _predict_hidden_targets(model, encoded, owner):
    """Score each head with both polarities of its own target excluded."""
    from tmu.models.tensor_autoencoder_hidden_predict import predict_hidden_fast

    fast = predict_hidden_fast(model, encoded, owner)
    if fast is not None:
        return fast
    return _predict_hidden_targets_reference(model, encoded, owner)


def _predict_hidden_targets_reference(model, encoded, owner):
    """Per-head masked matcher retained for unsupported shapes or allocation pressure."""
    from tmu.clause_bank import clause_bank_tensor_core as core

    bank = model.clause_bank
    n = len(encoded)
    heads = int(model.number_of_classes)
    scores = np.empty((n, heads), np.uint32)
    if not n or not heads:
        return scores
    clauses = int(model.number_of_clauses)
    features = int(bank.number_of_features)
    base_mask = np.full(int(bank.number_of_ta_chunks), 0xffffffff, np.uint32)
    masks = [mask_target_literals(base_mask, int(feature), features, True)
             for feature in model.output_active]
    weights_gpu = int(owner.prepare())
    cuda = core.cuda
    for start in range(0, n, 4096):
        stop = min(start + 4096, n)
        rows = stop - start
        batch = encoded[start:stop]
        for head, literal_mask in enumerate(masks):
            match, _ = bank.match_batch_device(batch, literal_mask, reject_empty=True)
            output = bank._tc_buf("ae_hidden_score", rows * 4)
            weight_row = weights_gpu + head * clauses * 4
            bank._score_shared_fn.prepared_call(
                ((rows + 7) // 8, 1, 1), (256, 1, 1),
                match.clause_major, weight_row, output, rows, clauses, 1)
            bank._threshold_shared_fn.prepared_call(
                ((rows + 255) // 256, 1, 1), (256, 1, 1), output, rows)
            column = np.empty(rows, np.uint32)
            cuda.memcpy_dtoh(column, output)
            scores[start:stop, head] = column
    return scores


def predict_tensor_autoencoder(model, X):
    from scipy.sparse import issparse

    owner = _weight_owner(model)
    if issparse(X):
        from tmu.clause_bank.tensor_sparse_encoding import prepare_sparse_X_device
        encoded = prepare_sparse_X_device(model.clause_bank, X)
    else:
        dense = np.asarray(X, dtype=(np.uint8 if getattr(X, "dtype", None) == np.dtype(np.uint8) else np.uint32))
        dense = np.ascontiguousarray(dense.reshape(dense.shape[0], -1))
        encoded = model.clause_bank.prepare_X_device(dense)
    if getattr(model, "target_masking", False):
        return _predict_hidden_targets(model, encoded, owner)
    rows = [model.weight_banks[i]._staging_weights() for i in range(model.number_of_classes)]
    return model.clause_bank.score_weights(
        encoded, rows, True, _return_binary=True, weight_owner=owner)


def transform_tensor_autoencoder(model, X, dtype=np.uint32):
    """Return clause activations; output weight vectors remain ``get_weights``."""
    from scipy.sparse import issparse

    if issparse(X):
        from tmu.clause_bank.tensor_sparse_encoding import prepare_sparse_X_device
        encoded = prepare_sparse_X_device(model.clause_bank, X)
    else:
        dense = np.asarray(X, dtype=(np.uint8 if getattr(X, "dtype", None) == np.dtype(np.uint8) else np.uint32))
        dense = np.ascontiguousarray(dense.reshape(dense.shape[0], -1))
        encoded = model.clause_bank.prepare_X_device(dense)
    fired, _ = model.clause_bank.match_batch(encoded, None, reject_empty=True)
    return np.ascontiguousarray(fired, dtype=dtype)
