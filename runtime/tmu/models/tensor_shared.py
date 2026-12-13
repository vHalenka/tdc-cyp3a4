"""Tensor-core training for models that share one clause bank.

The include mask stays fixed for a minibatch, as it does for the vanilla
classifier. Weight updates still follow each model's sample order.
"""
import numpy as np

from tmu.weight_bank.weight_bank_cuda import ResidentWeights


class FeedbackSteps:
    def __init__(self, number_of_clauses):
        self.number_of_clauses = int(number_of_clauses)
        self.rows = []
        self.update_p = []
        self.masks = []

    def add(self, row, update_p, mask):
        mask = np.ascontiguousarray(mask, dtype=np.uint8).reshape(-1)
        if mask.shape[0] != self.number_of_clauses:
            raise ValueError("Feedback mask must contain one entry per clause")
        if not np.any(mask):
            return
        self.rows.append(int(row))
        self.update_p.append(float(update_p))
        self.masks.append(mask)

    def flush(self, bank, encoded, fired, literal_active, counts, type_i_p, type_ii_p):
        if not self.rows:
            return
        bank.apply_masked_feedback(
            encoded,
            fired,
            np.asarray(self.rows, dtype=np.int32),
            np.asarray(self.update_p, dtype=np.float32),
            np.stack(self.masks),
            literal_active,
            counts,
            type_i_p=type_i_p,
            type_ii_p=type_ii_p,
        )
        self.rows.clear()
        self.update_p.clear()
        self.masks.clear()


def make_literal_active(rng, number_of_literals, number_of_chunks, drop_p, feature_negation):
    keep = rng.rand(number_of_literals) >= drop_p
    if not feature_negation:
        keep[number_of_literals // 2:] = False
    # The TA format uses the low bit for the first literal. Explicit little
    # endian words keep that format independent of the host byte order.
    literal_active = np.zeros(number_of_chunks, dtype="<u4")
    packed = np.packbits(keep, bitorder="little")
    literal_active.view(np.uint8)[:packed.size] = packed
    return literal_active.astype(np.uint32, copy=False)


def make_clause_active(rng, number_of_clauses, drop_p):
    return (rng.rand(number_of_clauses) >= drop_p).astype(np.int32)


def polarity_mask(clause_active, weights, reinforce, gate=None):
    active = np.asarray(clause_active).reshape(-1) != 0
    if gate is not None:
        active = active & (np.asarray(gate).reshape(-1) != 0)
    positive = np.asarray(weights).reshape(-1) >= 0
    mask = np.zeros(active.shape[0], dtype=np.uint8)
    if reinforce:
        mask[active & positive] = 1
        mask[active & ~positive] = 2
    else:
        mask[active & ~positive] = 1
        mask[active & positive] = 2
    return mask


def uniform_mask(clause_active, kind):
    mask = np.zeros(np.asarray(clause_active).reshape(-1).shape[0], dtype=np.uint8)
    mask[np.asarray(clause_active).reshape(-1) != 0] = np.uint8(kind)
    return mask


def as_output(fired_row):
    return np.ascontiguousarray(fired_row, dtype=np.uint32)


def as_active(clause_active):
    return np.ascontiguousarray(clause_active, dtype=np.uint32)


class _BatchScratch:
    """Reusable masks and dots for one frozen minibatch.

    Weight updates stay on the host random stream. The clause bank still
    applies the recorded Type I/II masks in one device launch per minibatch.
    """

    def __init__(self, n_clauses, capacity):
        self.rows = np.empty(capacity, dtype=np.int32)
        self.update_p = np.empty(capacity, dtype=np.float32)
        self.masks = np.zeros((capacity, n_clauses), dtype=np.uint8)
        self.count = 0
        self.fired_i = np.empty(n_clauses, dtype=np.int32)
        self.weighted = np.empty(n_clauses, dtype=np.int32)
        self.pos = np.empty(n_clauses, dtype=bool)
        self.type_i = np.empty(n_clauses, dtype=bool)
        self.use = np.empty(n_clauses, dtype=bool)
        self.sel = np.empty(n_clauses, dtype=bool)
        self.output_u = np.empty(n_clauses, dtype=np.uint32)
        self.gate_u = np.empty(n_clauses, dtype=np.uint32)

    def dot(self, weights, fired_row, clause_active, active_all):
        self.fired_i[:] = fired_row
        if active_all:
            total = np.dot(weights, self.fired_i)
        else:
            np.multiply(weights, clause_active, out=self.weighted)
            total = np.dot(self.weighted, self.fired_i)
        return int(np.int32(total))

    def dot_ready(self, weights, clause_active, active_all):
        if active_all:
            total = np.dot(weights, self.fired_i)
        else:
            np.multiply(weights, clause_active, out=self.weighted)
            total = np.dot(self.weighted, self.fired_i)
        return int(np.int32(total))

    def load_output(self, fired_row):
        self.output_u[:] = fired_row
        return self.output_u

    def _store(self, row, update_p):
        self.rows[self.count] = int(row)
        self.update_p[self.count] = float(update_p)
        self.count += 1

    def add_uniform(self, row, update_p, active_bool, kind, active_all):
        mask = self.masks[self.count]
        if active_all:
            mask.fill(kind)
        else:
            if not active_bool.any():
                return
            mask.fill(0)
            np.copyto(mask, np.uint8(kind), where=active_bool)
        self._store(row, update_p)

    def add_polarity(self, row, update_p, weights, active_bool, reinforce, gate=None):
        if gate is None:
            np.copyto(self.use, active_bool)
        else:
            np.logical_and(active_bool, gate, out=self.use)
        if not self.use.any():
            return
        np.greater_equal(weights, 0, out=self.pos)
        if reinforce:
            np.copyto(self.type_i, self.pos)
        else:
            np.logical_not(self.pos, out=self.type_i)
        np.logical_not(self.type_i, out=self.pos)
        np.logical_and(self.use, self.pos, out=self.sel)
        mask = self.masks[self.count]
        mask.fill(0)
        np.copyto(mask, np.uint8(2), where=self.sel)
        np.logical_and(self.use, self.type_i, out=self.sel)
        np.copyto(mask, np.uint8(1), where=self.sel)
        self._store(row, update_p)

    def flush(self, bank, encoded, fired, literal_active, counts, type_i_p, type_ii_p):
        count = self.count
        if count == 0:
            return
        bank.apply_masked_feedback(
            encoded,
            fired,
            self.rows[:count],
            self.update_p[:count],
            self.masks[:count],
            literal_active,
            counts,
            type_i_p=type_i_p,
            type_ii_p=type_ii_p,
        )
        self.count = 0


def clipped_dot(clause_active, weights, outputs, low, high):
    total = np.dot(
        np.asarray(clause_active).reshape(-1) * np.asarray(weights).reshape(-1),
        np.asarray(outputs).reshape(-1),
    ).astype(np.int32)
    return int(np.clip(total, low, high))


def minibatch_size(model):
    return max(1, min(int(model.batch_size), 64))


def _freeze_size(model, n_samples):
    # Small epochs learn better when the include mask refreshes often.
    # Large epochs keep the wider freeze the tensor matcher is built for.
    cap = 64 if int(n_samples) >= 2048 else 16
    return max(1, min(int(model.batch_size), cap))


_MODE_REGRESSION = 0
_MODE_COALESCED = 1
_MODE_OVO = 2
_MODE_MULTIOUTPUT = 3
_MODE_MULTITASK = 4
_MODE_MULTICHANNEL = 5


def _device_ready(model, n_classes, n_groups=1):
    bank = model.clause_bank
    if not hasattr(bank, "shared_train_batch") or getattr(bank, "fuzzy_pattern", False):
        return False
    return int(model.T) > 0 and int(n_classes) <= 64 and int(n_groups) <= 8


def _shared_encoding_budget(bank):
    """Leave ample room for training scratch and the encoder's raw staging."""
    from tmu.clause_bank.clause_bank_tensor_core import cuda
    driver_error = getattr(cuda, "Error", RuntimeError)
    try:
        free, total = cuda.mem_get_info()
    except (AttributeError, driver_error):
        return 0
    return min(128 * 1024**2, int(total) // 64,
               max(0, int(free) - 128 * 1024**2) // 4)


def _retire_shared_encoding(bank, encoded):
    from tmu.clause_bank.tensor_lifetime import retain_until_complete
    retain_until_complete(bank, encoded)


def _prepare_X(bank, X):
    """Reuse one content-validated dense encoding across shared model epochs.

    The cache lives in serialization-transient scratch. Include raw staging in
    its budget because an EncodedData handle owns the final queued encoder
    input too. Misses retire old handles before allocating their replacements.
    TMU_SHARED_ENCODING_CACHE selects auto (two misses, eight fresh bypasses),
    on (always validate), or off (fresh preparation without fingerprinting).
    """
    prepare_device = getattr(bank, "prepare_X_device", None)
    if prepare_device is None or getattr(bank, "fuzzy_pattern", False):
        return bank.prepare_X(X)
    import os
    mode = os.environ.get("TMU_SHARED_ENCODING_CACHE", "auto").strip().lower()
    if mode not in ("auto", "on", "off"):
        raise ValueError("TMU_SHARED_ENCODING_CACHE must be auto, on, or off")
    scratch = getattr(bank, "_tc_scratch", None)
    if not isinstance(scratch, dict):
        return prepare_device(X)
    control = scratch.get("shared_encoding_control")
    if control is None or control["mode"] != mode:
        control = {"mode": mode, "misses": 0, "bypass": 0}
        scratch["shared_encoding_control"] = control
    if mode == "off" or (mode == "auto" and control["bypass"]):
        cached = scratch.pop("shared_encoded_input", None)
        if cached is not None:
            _retire_shared_encoding(bank, cached[1])
        control["bypass"] = max(0, control["bypass"] - 1)
        return prepare_device(X)
    from tmu.clause_bank.tensor_data import EncodedData
    from tmu.util.encoded_data_cache import array_digest

    cached = scratch.get("shared_encoded_input")
    eligible = (isinstance(X, np.ndarray) and X.ndim > 0
                and not X.dtype.hasobject and not getattr(bank, "patch_scales", None))
    key = None
    if eligible:
        rows = int(X.shape[0])
        encoded_bytes = rows * int(bank.number_of_patches) * int(bank.number_of_ta_chunks) * 4
        row_bytes = (int(X.size) // rows) * 4 if rows else 0
        raw_bytes = max(row_bytes, min(64 * 1024**2, int(X.size) * 4))
        eligible = encoded_bytes + raw_bytes <= _shared_encoding_budget(bank)
        if eligible:
            key = (X.shape, X.dtype, tuple(bank.dim), tuple(bank.patch_dim),
                   int(bank.number_of_features), int(bank.number_of_patches),
                   int(bank.number_of_ta_chunks), array_digest(X))
            if cached is not None and cached[0] == key:
                control["misses"] = 0
                return cached[1]
    if mode == "auto":
        control["misses"] = control["misses"] + 1 if key is not None else 0
        # Initial fill counts as a miss: changing streams hash twice per ten
        # preparations. Stable hits reset this counter and retain warm reuse.
        if control["misses"] >= 2:
            control["misses"], control["bypass"], key = 0, 8, None
    if cached is not None:
        scratch.pop("shared_encoded_input")
        _retire_shared_encoding(bank, cached[1])
        del cached
    encoded = prepare_device(X)
    # Host fallbacks under memory pressure must not become a resident cache.
    if key is not None and isinstance(encoded, EncodedData):
        scratch["shared_encoded_input"] = (key, encoded)
    return encoded


def _encoded_rows(encoded, rows):
    selected = encoded[rows]
    # Device handles gather their own rows. NumPy coercion would download them
    # only to upload them again in the matcher or feedback call.
    if isinstance(selected, np.ndarray):
        return np.ascontiguousarray(selected)
    return selected


def _pack_banks(banks):
    return np.stack([np.asarray(bank.get_weights(), dtype=np.int32) for bank in banks], axis=0)


def _unpack_banks(banks, packed):
    for index, bank in enumerate(banks):
        bank.get_weights()[:] = packed[index]


def _resident_weights(model, class_ids):
    """Keep one packed allocation through successive Tensor epochs.

    WeightBankCUDA tracks public NumPy aliases and synchronizes only exposed
    rows. Importing the driver here keeps CPU model imports CUDA-free.
    """
    class_ids = tuple(int(i) for i in class_ids)
    rows = tuple(model.weight_banks[i] for i in class_ids)
    owner = getattr(model, "_tensor_weight_owner", None)
    if owner is None or not owner.matches(class_ids, rows):
        if owner is not None:
            owner.detach()
        from tmu.clause_bank import clause_bank_tensor_core
        owner = ResidentWeights(class_ids, rows, clause_bank_tensor_core.cuda)
        model._tensor_weight_owner = owner
    return owner


def shared_model_state(model):
    """Snapshot device weights for pickle without serializing CUDA allocations."""
    epoch = getattr(model, "_shared_cpu_epoch", None)
    if epoch is not None:
        epoch.snapshot()
    owner = getattr(model, "_tensor_weight_owner", None)
    if owner is not None:
        owner.snapshot()
    if getattr(model, "_tensor_cpu_update_ps", None) is not None:
        model.read_update_ps()
    state = model.__dict__.copy()
    state.pop("_tensor_weight_owner", None)
    state.pop("_shared_cpu_epoch", None)
    state.pop("_tensor_cpu_update_ps", None)
    return state


def _score_rows(model, class_ids):
    if hasattr(model.clause_bank, "shared_train_batch"):
        return _resident_weights(model, class_ids)
    return [model.weight_banks[i].get_weights() for i in class_ids]


def _batch_slices(count, size):
    for start in range(0, int(count), int(size)):
        yield start, min(start + int(size), int(count))


def require_no_type_iii(model):
    if getattr(model, "type_iii_feedback", False):
        raise RuntimeError("TensorCore training does not implement Type III feedback")


def _run_minibatches(model, encoded_batch_fn, samples, consume):
    bank = model.clause_bank
    size = minibatch_size(model)
    for start in range(0, len(samples), size):
        chunk = samples[start:start + size]
        encoded, fired, counts = encoded_batch_fn(chunk)
        steps = FeedbackSteps(bank.number_of_clauses)
        for local, sample in enumerate(chunk):
            consume(local, sample, fired, steps)
        steps.flush(
            bank, encoded, fired, model.literal_active, counts,
            model.type_i_p, model.type_ii_p,
        )


def fit_regressor(model, X, Y, shuffle):
    bank = model.clause_bank
    if model.max_y - model.min_y == 0:
        encoded_Y = np.zeros(Y.shape[0], dtype=np.int32)
    else:
        encoded_Y = ((Y - model.min_y) / (model.max_y - model.min_y) * model.T).astype(np.int32)
    clause_active = make_clause_active(model.rng, model.number_of_clauses, model.clause_drop_p)
    model.literal_active = make_literal_active(
        model.rng, bank.number_of_literals, bank.number_of_ta_chunks,
        model.literal_drop_p, model.feature_negation,
    )
    order = np.arange(X.shape[0])
    if shuffle:
        model.rng.shuffle(order)
    encoded_all = _prepare_X(bank, X)
    weights = model.weight_bank.get_weights()
    active_bool = clause_active != 0
    active_all = bool(active_bool.all())
    active_u = np.ascontiguousarray(clause_active, dtype=np.uint32)
    threshold = int(model.T)
    scratch = _BatchScratch(bank.number_of_clauses, minibatch_size(model))
    for start, stop in _batch_slices(len(order), minibatch_size(model)):
        chunk = order[start:stop]
        encoded = _encoded_rows(encoded_all, chunk)
        fired, counts = bank.match_batch(encoded, model.literal_active, reject_empty=False)
        targets = encoded_Y[chunk]
        for local in range(chunk.shape[0]):
            prediction = scratch.dot(weights, fired[local], clause_active, active_all)
            if prediction < 0:
                prediction = 0
            elif prediction > threshold:
                prediction = threshold
            encoded_y = int(targets[local])
            if prediction == encoded_y:
                continue
            error = prediction - encoded_y
            update_p = (error / threshold) ** 2
            below = prediction < encoded_y
            scratch.add_uniform(local, update_p, active_bool, 1 if below else 2, active_all)
            if model.weighted_clauses:
                outputs = scratch.load_output(fired[local])
                if below:
                    model.weight_bank.increment(outputs, update_p, active_u, False)
                else:
                    model.weight_bank.decrement(outputs, update_p, active_u, False)
        scratch.flush(
            bank, encoded, fired, model.literal_active, counts, model.type_i_p, model.type_ii_p)


def _regress_device(model, encoded_all, order, encoded_Y, clause_active):
    bank = model.clause_bank
    packed = np.array(model.weight_bank.get_weights(), dtype=np.int32, copy=True).reshape(1, -1)
    gpu, host = bank.stage_shared_weights(packed)
    order = np.asarray(order, dtype=np.int64)
    try:
        for start, stop in _batch_slices(len(order), _freeze_size(model, len(order))):
            chunk = order[start:stop]
            encoded = _encoded_rows(encoded_all, chunk)
            fired, counts = getattr(bank, "match_batch_device", bank.match_batch)(encoded, model.literal_active, reject_empty=False)
            bank.shared_train_batch(
                encoded, fired, counts, model.literal_active, gpu, clause_active,
                _MODE_REGRESSION, np.zeros(stop - start, dtype=np.int32),
                aux=np.ascontiguousarray(encoded_Y[chunk], dtype=np.int32),
                n_classes=1, n_groups=1, T=model.T, max_positive=model.number_of_clauses,
                weighted=bool(model.weighted_clauses), type_i_p=model.type_i_p,
                type_ii_p=model.type_ii_p, max_steps=1,
                **({"collect_update_p": False} if hasattr(bank, "read_shared_update_p") else {}),
            )
    finally:
        bank.pull_shared_weights(gpu, host)
        model.weight_bank.get_weights()[:] = host.reshape(-1)


def predict_regressor(model, X):
    fired, _counts = model.clause_bank.match_batch(_prepare_X(model.clause_bank, X), None, True)
    prediction = np.dot(fired.astype(np.int32), model.weight_bank.get_weights()).astype(np.int32)
    span = model.max_y - model.min_y
    return prediction * span / model.T + model.min_y


def _coalesced_schedule(model, shuffled_index, labels):
    classes = int(model.number_of_classes)
    order = np.asarray(shuffled_index, dtype=np.int64)
    capacity = (len(order) // classes) * classes
    schedule = np.empty((capacity, 2), dtype=np.int64)
    if not model.output_balancing:
        schedule[:, 0] = order[:capacity]
        schedule[:, 1] = labels[order[:capacity]]
        return schedule

    example_indexes = np.empty(classes, dtype=np.int64)
    class_observed = np.zeros(classes, dtype=bool)
    example_counter = 0
    written = 0
    for sample in order:
        target = labels[sample]
        if not class_observed[target]:
            example_indexes[target] = sample
            class_observed[target] = True
            example_counter += 1
        if example_counter == classes:
            example_counter = 0
            class_observed.fill(False)
            schedule[written:written + classes, 0] = example_indexes
            schedule[written:written + classes, 1] = labels[example_indexes]
            written += classes
    return schedule[:written]


def _record_polarity_update(model, steps, row, outputs, class_id, update_p, reinforce, clause_active):
    bank = model.weight_banks[class_id]
    weights = bank.get_weights()
    steps.add(row, update_p, polarity_mask(clause_active, weights, reinforce))
    active = as_active(clause_active)
    if reinforce:
        if (weights >= 0).sum() < model.max_positive_clauses:
            bank.increment(outputs, update_p, active, True)
    else:
        bank.decrement(outputs, update_p, active, True)


def _coalesced_input_rows(bank, X, classes, alignment=1):
    capacity = getattr(bank, "input_batch_rows", None)
    if capacity is None:
        return max(1, len(X))
    return max(1, int(capacity(X, alignment=alignment, slots=classes, shared=True)))


def _coalesced_inputs(bank, X, schedule, rows):
    if rows >= len(X):
        yield (
            _prepare_X(bank, X),
            np.ascontiguousarray(schedule[:, 0]),
            np.ascontiguousarray(schedule[:, 1], dtype=np.int32),
        )
        return
    # Stream the already chosen epoch order. Local indices address only this
    # input chunk; every intermediate chunk ends on a frozen batch boundary.
    for start, stop in _batch_slices(len(schedule), rows):
        chunk = schedule[start:stop]
        yield (
            _prepare_X(bank, X[chunk[:, 0]]),
            np.arange(stop - start, dtype=np.int32),
            np.ascontiguousarray(chunk[:, 1], dtype=np.int32),
        )


def _coalesced_minibatches(inputs, batch):
    for encoded, samples, targets in inputs:
        for start, stop in _batch_slices(len(samples), batch):
            yield _encoded_rows(encoded, samples[start:stop]), targets[start:stop]


def fit_coalesced(model, X, Y, shuffle):
    require_no_type_iii(model)
    bank = model.clause_bank
    labels = np.ascontiguousarray(Y, dtype=np.uint32)
    model.clause_active = make_clause_active(model.rng, model.number_of_clauses, model.clause_drop_p)
    model.literal_active = make_literal_active(
        model.rng, bank.number_of_literals, bank.number_of_ta_chunks,
        model.literal_drop_p, model.feature_negation,
    )
    order = np.arange(X.shape[0])
    if shuffle:
        model.rng.shuffle(order)
    schedule = _coalesced_schedule(model, order, labels)
    model.update_ps = np.zeros(model.number_of_classes)
    model._tensor_cpu_update_ps = None
    model._tensor_update_p_available = False
    from tmu.models.tensor_shared_cpu import select_feedback_rng, train_coalesced_compatible
    compatible = select_feedback_rng(model) == "cpu"
    if len(schedule) == 0:
        return
    if compatible:
        train_coalesced_compatible(model, X, schedule)
        return

    device = _device_ready(model, model.number_of_classes, 1)
    batch = _freeze_size(model, len(schedule)) if device else minibatch_size(model)
    rows = _coalesced_input_rows(bank, X, model.number_of_classes, batch)
    inputs = _coalesced_inputs(bank, X, schedule, rows)
    if device:
        _coalesced_device(model, inputs, batch)
        return

    classes = int(model.number_of_classes)
    banks = [model.weight_banks[class_id] for class_id in range(classes)]
    active_bool = model.clause_active != 0
    active_all = bool(active_bool.all())
    active_u = as_active(model.clause_active)
    threshold = model.T
    scratch = _BatchScratch(bank.number_of_clauses, minibatch_size(model) * 2)
    update_ps = model.update_ps
    for encoded, targets in _coalesced_minibatches(inputs, batch):
        fired, counts = bank.match_batch(encoded, model.literal_active, reject_empty=False)
        for local, target in enumerate(targets):
            target = int(target)
            outputs = scratch.load_output(fired[local])
            scratch.fired_i[:] = fired[local]
            weights = banks[target].get_weights()
            class_sum = scratch.dot_ready(weights, model.clause_active, active_all)
            class_sum = min(threshold, max(-threshold, class_sum))
            update_p = (threshold - class_sum) / (2 * threshold)
            scratch.add_polarity(local, update_p, weights, active_bool, True)
            if (weights >= 0).sum() < model.max_positive_clauses:
                banks[target].increment(outputs, update_p, active_u, True)

            update_ps.fill(0)
            for class_id in range(classes):
                if class_id == target:
                    continue
                other_sum = scratch.dot_ready(
                    banks[class_id].get_weights(), model.clause_active, active_all)
                other_sum = min(threshold, max(-threshold, other_sum))
                update_ps[class_id] = (threshold + other_sum) / (2 * threshold)
            total_p = update_ps.sum()
            if total_p == 0:
                continue
            if model.focused_negative_sampling:
                not_target = int(model.rng.choice(classes, p=update_ps / total_p))
            else:
                not_target = int(model.rng.randint(classes))
                while not_target == target:
                    not_target = int(model.rng.randint(classes))
            weights = banks[not_target].get_weights()
            update_p = float(update_ps[not_target])
            scratch.add_polarity(local, update_p, weights, active_bool, False)
            banks[not_target].decrement(outputs, update_p, active_u, True)
        scratch.flush(
            bank, encoded, fired, model.literal_active, counts, model.type_i_p, model.type_ii_p)


def _coalesced_device(model, inputs, batch):
    bank = model.clause_bank
    banks = [model.weight_banks[class_id] for class_id in range(model.number_of_classes)]
    owner = _resident_weights(model, range(len(banks)))
    gpu = owner.prepare()
    last = None
    try:
        for encoded_all, samples, targets in inputs:
            last = bank.shared_coalesced_epoch(
                encoded_all, samples, targets, gpu, model.clause_active, model.literal_active,
                model.number_of_classes, model.T, int(model.max_positive_clauses),
                bool(model.focused_negative_sampling), model.type_i_p, model.type_ii_p,
                batch,
                **({"collect_update_p": bool(getattr(model, "collect_update_ps", False))} if hasattr(bank, "read_shared_update_p") else {}),
            )
            if last is not None:
                continue
            for encoded, batch_targets in _coalesced_minibatches(
                    ((encoded_all, samples, targets),), batch):
                fired, counts = getattr(bank, "match_batch_device", bank.match_batch)(encoded, model.literal_active, reject_empty=False)
                last = bank.shared_train_batch(
                    encoded, fired, counts, model.literal_active, gpu, model.clause_active,
                    _MODE_COALESCED, batch_targets, n_classes=model.number_of_classes,
                    n_groups=1, T=model.T, max_positive=int(model.max_positive_clauses),
                    focused=bool(model.focused_negative_sampling), weighted=True,
                    type_i_p=model.type_i_p, type_ii_p=model.type_ii_p, max_steps=2,
                    **({"collect_update_p": bool(getattr(model, "collect_update_ps", False))} if hasattr(bank, "read_shared_update_p") else {}),
                )
    finally:
        owner.trained()
    model._tensor_update_p_available = last is not None and bool(getattr(model, "collect_update_ps", False))


def predict_coalesced(model, X, clip_class_sum, return_class_sums=True):
    weights = _score_rows(model, range(model.number_of_classes))
    bank = model.clause_bank
    rows = _coalesced_input_rows(bank, X, model.number_of_classes)
    if not return_class_sums and hasattr(bank, "predict_weight_labels"):
        labels = np.empty(len(X), dtype=np.uint32)
        for start, stop in _batch_slices(len(X), rows):
            labels[start:stop] = bank.predict_weight_labels(
                _prepare_X(bank, X[start:stop] if rows < len(X) else X),
                weights, clip_class_sum, model.T)
        return labels, None
    if len(X) == 0:
        sums = np.empty((0, model.number_of_classes), dtype=np.int32)
    elif rows >= len(X):
        sums = bank.score_weights(_prepare_X(bank, X), weights, True)
    else:
        sums = np.empty((len(X), model.number_of_classes), dtype=np.int32)
        for start, stop in _batch_slices(len(X), rows):
            sums[start:stop] = bank.score_weights(_prepare_X(bank, X[start:stop]), weights, True)
    if clip_class_sum:
        sums = np.clip(sums, -model.T, model.T)
    return np.argmax(sums, axis=1).astype(np.uint32), sums


def fit_one_vs_one(model, X, Y, shuffle):
    bank = model.clause_bank
    labels = np.ascontiguousarray(Y, dtype=np.uint32)
    clause_active = make_clause_active(model.rng, model.number_of_clauses, model.clause_drop_p)
    model.literal_active = make_literal_active(
        model.rng, bank.number_of_literals, bank.number_of_ta_chunks,
        model.literal_drop_p, model.feature_negation,
    )
    order = np.arange(X.shape[0])
    if shuffle:
        model.rng.shuffle(order)
    encoded_all = _prepare_X(bank, X)
    classes = model.number_of_classes
    if classes < 2:
        raise ValueError("One-vs-one classification requires at least two classes")
    if _device_ready(model, classes):
        return _one_vs_one_device(model, encoded_all, order, labels, clause_active, classes)
    active_bool = clause_active != 0
    active_all = bool(active_bool.all())
    active_u = np.ascontiguousarray(clause_active, dtype=np.uint32)
    threshold = int(model.T)
    banks = [model.weight_banks[output] for output in range(classes * (classes - 1))]
    scratch = _BatchScratch(bank.number_of_clauses, minibatch_size(model) * 2)
    for start, stop in _batch_slices(len(order), minibatch_size(model)):
        chunk = order[start:stop]
        encoded = _encoded_rows(encoded_all, chunk)
        fired, counts = bank.match_batch(encoded, model.literal_active, reject_empty=False)
        for local, sample in enumerate(chunk):
            target = int(labels[int(sample)])
            other = int(model.rng.randint(classes))
            while other == target:
                other = int(model.rng.randint(classes))
            outputs = scratch.load_output(fired[local])
            first = target * (classes - 1) + other - int(other > target)
            weights = banks[first].get_weights()
            class_sum = scratch.dot(weights, fired[local], clause_active, active_all)
            class_sum = min(threshold, max(-threshold, class_sum))
            update_p = (threshold - class_sum) / (2 * threshold)
            scratch.add_polarity(local, update_p, weights, active_bool, True)
            banks[first].increment(outputs, update_p, active_u, True)

            second = other * (classes - 1) + target - int(target > other)
            weights = banks[second].get_weights()
            class_sum = scratch.dot(weights, fired[local], clause_active, active_all)
            class_sum = min(threshold, max(-threshold, class_sum))
            update_p = (threshold + class_sum) / (2 * threshold)
            scratch.add_polarity(local, update_p, weights, active_bool, False)
            banks[second].decrement(outputs, update_p, active_u, True)
        scratch.flush(
            bank, encoded, fired, model.literal_active, counts, model.type_i_p, model.type_ii_p)


def _one_vs_one_device(model, encoded_all, order, labels, clause_active, classes):
    bank = model.clause_bank
    outputs = classes * (classes - 1)
    banks = [model.weight_banks[output] for output in range(outputs)]
    owner = _resident_weights(model, range(len(banks)))
    gpu = owner.prepare()
    order = np.asarray(order, dtype=np.int64)
    try:
        for start, stop in _batch_slices(len(order), _freeze_size(model, len(order))):
            chunk = order[start:stop]
            targets = np.empty(stop - start, dtype=np.int32)
            others = np.empty(stop - start, dtype=np.int32)
            for local, sample in enumerate(chunk):
                target = int(labels[sample])
                other = int(model.rng.randint(classes))
                while other == target:
                    other = int(model.rng.randint(classes))
                targets[local] = target
                others[local] = other
            encoded = _encoded_rows(encoded_all, chunk)
            fired, counts = getattr(bank, "match_batch_device", bank.match_batch)(encoded, model.literal_active, reject_empty=False)
            bank.shared_train_batch(
                encoded, fired, counts, model.literal_active, gpu, clause_active,
                _MODE_OVO, targets, aux=others, n_classes=classes, n_groups=1, T=model.T,
                max_positive=model.number_of_clauses, weighted=True,
                type_i_p=model.type_i_p, type_ii_p=model.type_ii_p, max_steps=2,
                **({"collect_update_p": False} if hasattr(bank, "read_shared_update_p") else {}),
            )
    finally:
        owner.trained()


def predict_one_vs_one(model, X):
    classes = model.number_of_classes
    n_outputs = classes * (classes - 1)
    weights = _score_rows(model, range(n_outputs))
    bank = model.clause_bank
    encoded = _prepare_X(bank, X)
    if (hasattr(bank, "predict_grouped_weight_labels") and classes >= 2
            and isinstance(model.T, (int, np.integer))
            and 0 <= model.T <= np.iinfo(np.int32).max):
        return bank.predict_grouped_weight_labels(encoded, weights, classes - 1, model.T)
    sums = bank.score_weights(encoded, weights, True)
    class_sums = np.zeros((sums.shape[0], classes), dtype=np.int32)
    for class_id in range(classes):
        block = sums[:, class_id * (classes - 1):(class_id + 1) * (classes - 1)]
        class_sums[:, class_id] = np.clip(block, -model.T, model.T).sum(axis=1)
    return np.argmax(class_sums, axis=1).astype(np.uint32)


def fit_multioutput(model, X, Y, shuffle):
    bank = model.clause_bank
    model.clause_active = make_clause_active(model.rng, model.number_of_clauses, model.clause_drop_p)
    model.literal_active = make_literal_active(
        model.rng, bank.number_of_literals, bank.number_of_ta_chunks,
        model.literal_drop_p, model.feature_negation,
    )
    order = np.arange(X.shape[0])
    if shuffle:
        model.rng.shuffle(order)
    encoded_all = _prepare_X(bank, X)
    positive_index = [np.where(row == 1)[0] for row in Y]
    negative_index = [np.where(row == 0)[0] for row in Y]
    from tmu.models.tensor_shared_cpu import select_feedback_rng, train_multioutput_compatible
    if select_feedback_rng(model) == "cpu":
        train_multioutput_compatible(model, encoded_all, order, Y)
        model._wcomb_dirty = True
        return
    if _device_ready(model, model.number_of_classes):
        _multioutput_device(model, encoded_all, order, positive_index, negative_index)
        model._wcomb_dirty = True
        return

    classes = int(model.number_of_classes)
    active_bool = model.clause_active != 0
    active_all = bool(active_bool.all())
    active_u = np.ascontiguousarray(model.clause_active, dtype=np.uint32)
    threshold_t = int(model.T)
    banks = [model.weight_banks[class_id] for class_id in range(classes)]
    scratch = _BatchScratch(bank.number_of_clauses, minibatch_size(model) * classes)
    class_targets = np.full(classes, threshold_t, dtype=np.float64)
    targets = class_targets.copy()
    sums = np.empty(classes, dtype=np.int32)
    negative_rate = model.q / max(1, classes - 1)
    for start, stop in _batch_slices(len(order), minibatch_size(model)):
        chunk = order[start:stop]
        encoded = _encoded_rows(encoded_all, chunk)
        fired, counts = bank.match_batch(encoded, model.literal_active, reject_empty=False)
        for local, sample in enumerate(chunk):
            sample = int(sample)
            outputs = scratch.load_output(fired[local])
            scratch.fired_i[:] = fired[local]
            for class_id, weight_bank in enumerate(banks):
                class_sum = scratch.dot_ready(
                    weight_bank.get_weights(), model.clause_active, active_all)
                sums[class_id] = min(threshold_t, max(-threshold_t, class_sum))
            targets[:] = class_targets
            targets[negative_index[sample]] *= -1
            update_ps = (targets - sums) / (2 * targets)
            for class_id in positive_index[sample]:
                class_id = int(class_id)
                update_p = float(update_ps[class_id])
                weights = banks[class_id].get_weights()
                scratch.add_polarity(local, update_p, weights, active_bool, True)
                if int((weights >= 0).sum()) < int(model.max_positive_clauses):
                    banks[class_id].increment(outputs, update_p, active_u, True)
                update_ps[class_id] = 0.0
            if np.sum(update_ps) == 0:
                continue
            draw = model.rng.random_sample(classes)
            negatives = np.array(negative_index[sample], copy=True)
            model.rng.shuffle(negatives)
            for class_id in negatives:
                if draw[class_id] <= negative_rate:
                    class_id = int(class_id)
                    update_p = float(update_ps[class_id])
                    weights = banks[class_id].get_weights()
                    scratch.add_polarity(local, update_p, weights, active_bool, False)
                    banks[class_id].decrement(outputs, update_p, active_u, True)
        scratch.flush(
            bank, encoded, fired, model.literal_active, counts, model.type_i_p, model.type_ii_p)
    model.wcomb = np.column_stack(
        [model.weight_banks[class_id].get_weights() for class_id in range(model.number_of_classes)])


def _multioutput_device(model, encoded_all, order, positive_index, negative_index):
    bank = model.clause_bank
    classes = int(model.number_of_classes)
    banks = [model.weight_banks[class_id] for class_id in range(classes)]
    owner = _resident_weights(model, range(len(banks)))
    gpu = owner.prepare()
    order = np.asarray(order, dtype=np.int64)
    threshold = float(model.q) / max(1, classes - 1)
    try:
        for start, stop in _batch_slices(len(order), _freeze_size(model, len(order))):
            chunk = order[start:stop]
            width = stop - start
            plan_class = np.full((width, classes), -1, dtype=np.int32)
            plan_kind = np.zeros((width, classes), dtype=np.int32)
            is_positive = np.zeros((width, classes), dtype=np.int32)
            for local, sample in enumerate(chunk):
                positives = positive_index[int(sample)]
                negatives = np.array(negative_index[int(sample)], copy=True)
                is_positive[local, positives] = 1
                draw = model.rng.random_sample(classes)
                model.rng.shuffle(negatives)
                slot = 0
                for class_id in positives:
                    plan_class[local, slot] = int(class_id)
                    plan_kind[local, slot] = 1
                    slot += 1
                for class_id in negatives:
                    if draw[int(class_id)] <= threshold:
                        plan_class[local, slot] = int(class_id)
                        plan_kind[local, slot] = 2
                        slot += 1
            encoded = _encoded_rows(encoded_all, chunk)
            fired, counts = getattr(bank, "match_batch_device", bank.match_batch)(encoded, model.literal_active, reject_empty=False)
            bank.shared_train_batch(
                encoded, fired, counts, model.literal_active, gpu, model.clause_active,
                _MODE_MULTIOUTPUT, np.zeros(width, dtype=np.int32),
                plan_class=plan_class, plan_kind=plan_kind, is_positive=is_positive,
                n_classes=classes, n_groups=1, T=model.T,
                max_positive=int(model.max_positive_clauses), weighted=True,
                type_i_p=model.type_i_p, type_ii_p=model.type_ii_p, max_steps=classes,
                **({"collect_update_p": False} if hasattr(bank, "read_shared_update_p") else {}),
            )
    finally:
        owner.trained()


def predict_multioutput(model, X, clip_class_sum, return_class_sums=True):
    weights = _score_rows(model, range(model.number_of_classes))
    if not return_class_sums and hasattr(model.clause_bank, "predict_weight_binary"):
        return model.clause_bank.predict_weight_binary(
            _prepare_X(model.clause_bank, X), weights,
            clip_class_sum=clip_class_sum, T=model.T), None
    sums = model.clause_bank.score_weights(_prepare_X(model.clause_bank, X), weights, True)
    if clip_class_sum:
        sums = np.clip(sums, -model.T, model.T)
    return (sums >= 0).astype(np.uint32), sums


def _task_matrix(task_input):
    if hasattr(task_input, "toarray"):
        task_input = task_input.toarray()
    return np.ascontiguousarray(task_input, dtype=(np.uint8 if getattr(task_input, "dtype", None) == np.dtype(np.uint8) else np.uint32))


def fit_multitask(model, X, Y, shuffle):
    require_no_type_iii(model)
    bank = model.clause_bank
    model.clause_active = make_clause_active(model.rng, model.number_of_clauses, model.clause_drop_p)
    model.literal_active = make_literal_active(
        model.rng, bank.number_of_literals, bank.number_of_ta_chunks,
        model.literal_drop_p, model.feature_negation,
    )
    task_input = [_task_matrix(X[task]) for task in range(model.number_of_classes)]
    order = np.arange(task_input[0].shape[0])
    if shuffle:
        model.rng.shuffle(order)
    classes = model.number_of_classes
    if _device_ready(model, classes, classes):
        return _multitask_device(model, task_input, order, Y, classes)
    encoded_task = [bank.prepare_X(task_input[task]) for task in range(classes)]

    active_bool = model.clause_active != 0
    active_all = bool(active_bool.all())
    active_u = np.ascontiguousarray(model.clause_active, dtype=np.uint32)
    threshold = int(model.T)
    banks = [model.weight_banks[class_id] for class_id in range(classes)]
    class_index = np.arange(classes, dtype=np.uint32)
    identity = class_index.copy()
    gate = np.empty(bank.number_of_clauses, dtype=bool)
    average = np.empty(bank.number_of_clauses, dtype=np.float32)
    scratch = _BatchScratch(bank.number_of_clauses, minibatch_size(model) * classes)
    for start, stop in _batch_slices(len(order), minibatch_size(model)):
        chunk = order[start:stop]
        stacked = np.stack([encoded_task[task][chunk] for task in range(classes)], axis=1)
        encoded = np.ascontiguousarray(stacked.reshape(chunk.shape[0] * classes, -1))
        fired, counts = bank.match_batch(encoded, model.literal_active, reject_empty=False)
        for local, sample in enumerate(chunk):
            class_index[:] = identity
            model.rng.shuffle(class_index)
            average.fill(0)
            for class_id in range(classes):
                average += np.abs(banks[class_id].get_weights())
            average /= classes
            np.clip(average, 0, threshold, out=average)
            draw = model.rng.random(bank.number_of_clauses)
            np.less_equal(draw, (threshold - average) / threshold, out=gate)
            np.logical_and(gate, active_bool, out=gate)
            for class_id in class_index:
                class_id = int(class_id)
                row = local * classes + class_id
                weights = banks[class_id].get_weights()
                class_sum = scratch.dot(weights, fired[row], model.clause_active, active_all)
                class_sum = min(threshold, max(-threshold, class_sum))
                positive = Y[class_id][int(sample)] == 1
                if model.confidence_driven_updating:
                    update_p = (threshold - abs(class_sum)) / threshold
                elif positive:
                    update_p = (threshold - class_sum) / (2 * threshold)
                else:
                    update_p = (threshold + class_sum) / (2 * threshold)
                scratch.add_polarity(row, update_p, weights, active_bool, positive, gate=gate)
                outputs = scratch.load_output(fired[row])
                if positive:
                    scratch.gate_u[:] = gate
                    banks[class_id].increment(outputs, update_p, scratch.gate_u, True)
                else:
                    banks[class_id].decrement(outputs, update_p, active_u, True)
        scratch.flush(
            bank, encoded, fired, model.literal_active, counts, model.type_i_p, model.type_ii_p)


def _multitask_device(model, task_input, order, Y, classes):
    bank = model.clause_bank
    banks = [model.weight_banks[class_id] for class_id in range(classes)]
    owner = _resident_weights(model, range(len(banks)))
    gpu = owner.prepare()
    order = np.asarray(order, dtype=np.int64)
    try:
        for start, stop in _batch_slices(len(order), _freeze_size(model, len(order))):
            chunk = order[start:stop]
            width = stop - start
            class_order = np.empty((width, classes), dtype=np.int32)
            task_labels = np.empty((width, classes), dtype=np.int32)
            draws = np.empty((width, model.number_of_clauses), dtype=np.float32)
            class_index = np.arange(classes, dtype=np.int32)
            for local, sample in enumerate(chunk):
                model.rng.shuffle(class_index)
                class_order[local] = class_index
                draws[local] = model.rng.random(model.number_of_clauses)
                for task in range(classes):
                    task_labels[local, task] = int(Y[task][int(sample)] == 1)
            stacked = np.stack([task_input[task][chunk] for task in range(classes)], axis=1)
            encoded = _prepare_X(bank, np.ascontiguousarray(stacked.reshape(width * classes, *stacked.shape[2:])))
            fired, counts = getattr(bank, "match_batch_device", bank.match_batch)(encoded, model.literal_active, reject_empty=False)
            bank.shared_train_batch(
                encoded, fired, counts, model.literal_active, gpu, model.clause_active,
                _MODE_MULTITASK, np.zeros(width, dtype=np.int32),
                labels=task_labels, draws=draws, order=class_order, n_classes=classes,
                n_groups=classes, T=model.T, max_positive=model.number_of_clauses,
                weighted=True, confidence=bool(model.confidence_driven_updating),
                type_i_p=model.type_i_p, type_ii_p=model.type_ii_p, max_steps=classes,
                **({"collect_update_p": False} if hasattr(bank, "read_shared_update_p") else {}),
            )
    finally:
        owner.trained()


def predict_multitask(model, X):
    predictions = {}
    for task in range(model.number_of_classes):
        encoded = _prepare_X(model.clause_bank, _task_matrix(X[task]))
        weights = _score_rows(model, range(model.number_of_classes))
        if hasattr(model.clause_bank, "predict_weight_binary"):
            predictions[task] = model.clause_bank.predict_weight_binary(
                encoded, weights, head=task)[:, 0]
        else:
            sums = model.clause_bank.score_weights(encoded, weights, True)[:, task]
            predictions[task] = (sums >= 0).astype(np.uint32)
    return predictions


def fit_multichannel(model, X, Y, shuffle):
    bank = model.clause_bank
    labels = np.ascontiguousarray(Y, dtype=np.uint32)
    clause_active = make_clause_active(model.rng, model.number_of_clauses, model.clause_drop_p)
    model.literal_active = make_literal_active(
        model.rng, bank.number_of_literals, bank.number_of_ta_chunks,
        model.literal_drop_p, model.feature_negation,
    )
    channels = X.shape[0]
    order = np.arange(X.shape[1])
    if shuffle:
        model.rng.shuffle(order)
    from tmu.models.tensor_shared_cpu import select_feedback_rng, train_multichannel_compatible
    if select_feedback_rng(model) == "cpu":
        return train_multichannel_compatible(model, X, order, labels, clause_active, channels)
    if _device_ready(model, model.number_of_classes, channels):
        return _multichannel_device(model, X, order, labels, clause_active, channels)
    encoded_channel = [bank.prepare_X(X[channel]) for channel in range(channels)]

    active_bool = clause_active != 0
    active_all = bool(active_bool.all())
    active_u = np.ascontiguousarray(clause_active, dtype=np.uint32)
    threshold = int(model.T)
    classes = int(model.number_of_classes)
    banks = [model.weight_banks[class_id] for class_id in range(classes)]
    scratch = _BatchScratch(bank.number_of_clauses, minibatch_size(model) * 2 * channels)

    def apply_class(local, fired, class_id, reinforce):
        bounds = model.global_T[class_id]
        weights = banks[class_id].get_weights()
        totals = [
            min(threshold, max(-threshold, scratch.dot(
                weights, fired[local * channels + channel], clause_active, active_all)))
            for channel in range(channels)
        ]
        global_sum = int(np.sum(totals))
        low = int(bounds[0])
        high = int(bounds[1])
        if global_sum < -low:
            global_sum = -low
        elif global_sum > high:
            global_sum = high
        if reinforce:
            global_update = (high - global_sum) / (low + high)
        else:
            global_update = (low + global_sum) / (low + high)
        for channel in range(channels):
            if reinforce:
                local_update = (threshold - totals[channel]) / (2 * threshold)
            else:
                local_update = (threshold + totals[channel]) / (2 * threshold)
            update_p = min(local_update, global_update)
            row = local * channels + channel
            live = banks[class_id].get_weights()
            scratch.add_polarity(row, update_p, live, active_bool, reinforce)
            outputs = scratch.load_output(fired[row])
            if reinforce:
                banks[class_id].increment(outputs, update_p, active_u, True)
            else:
                banks[class_id].decrement(outputs, update_p, active_u, True)

    for start, stop in _batch_slices(len(order), minibatch_size(model)):
        chunk = order[start:stop]
        stacked = np.stack([encoded_channel[channel][chunk] for channel in range(channels)], axis=1)
        encoded = np.ascontiguousarray(stacked.reshape(chunk.shape[0] * channels, -1))
        fired, counts = bank.match_batch(encoded, model.literal_active, reject_empty=False)
        for local, sample in enumerate(chunk):
            target = int(labels[int(sample)])
            apply_class(local, fired, target, True)
            other = int(model.rng.randint(classes))
            while other == target:
                other = int(model.rng.randint(classes))
            apply_class(local, fired, other, False)
        scratch.flush(
            bank, encoded, fired, model.literal_active, counts, model.type_i_p, model.type_ii_p)


def _multichannel_device(model, X, order, labels, clause_active, channels):
    bank = model.clause_bank
    classes = int(model.number_of_classes)
    banks = [model.weight_banks[class_id] for class_id in range(classes)]
    owner = _resident_weights(model, range(len(banks)))
    gpu = owner.prepare()
    order = np.asarray(order, dtype=np.int64)
    bounds = np.zeros((classes, 2), dtype=np.int32)
    for class_id in range(classes):
        bounds[class_id, 0] = int(model.global_T[class_id][0])
        bounds[class_id, 1] = int(model.global_T[class_id][1])
    try:
        for start, stop in _batch_slices(len(order), _freeze_size(model, len(order))):
            chunk = order[start:stop]
            width = stop - start
            targets = np.empty(width, dtype=np.int32)
            others = np.empty(width, dtype=np.int32)
            for local, sample in enumerate(chunk):
                target = int(labels[int(sample)])
                other = int(model.rng.randint(classes))
                while other == target:
                    other = int(model.rng.randint(classes))
                targets[local] = target
                others[local] = other
            stacked = np.stack([X[channel][chunk] for channel in range(channels)], axis=1)
            encoded = _prepare_X(bank, np.ascontiguousarray(stacked.reshape(width * channels, *stacked.shape[2:])))
            fired, counts = getattr(bank, "match_batch_device", bank.match_batch)(encoded, model.literal_active, reject_empty=False)
            bank.shared_train_batch(
                encoded, fired, counts, model.literal_active, gpu, clause_active,
                _MODE_MULTICHANNEL, targets, aux=others, bounds=bounds.reshape(-1),
                n_classes=classes, n_groups=channels, T=model.T,
                max_positive=model.number_of_clauses, weighted=True,
                type_i_p=model.type_i_p, type_ii_p=model.type_ii_p, max_steps=2 * channels,
                **({"collect_update_p": False} if hasattr(bank, "read_shared_update_p") else {}),
            )
    finally:
        owner.trained()


def predict_multichannel(model, X):
    channels = X.shape[0]
    classes = model.number_of_classes
    weights = _score_rows(model, range(classes))
    if hasattr(model.clause_bank, "predict_multichannel_labels"):
        encoded = [_prepare_X(model.clause_bank, X[channel]) for channel in range(channels)]
        prediction = model.clause_bank.predict_multichannel_labels(
            encoded, weights, model.T, model.global_T, X.shape[1])
        if prediction is not None:
            return prediction
    scores = []
    for channel in range(channels):
        encoded = _prepare_X(model.clause_bank, X[channel])
        scores.append(model.clause_bank.score_weights(encoded, weights, True))
    n_samples = X.shape[1]
    best = np.full(n_samples, -np.iinfo(np.int32).max, dtype=np.int32)
    prediction = np.zeros(n_samples, dtype=np.uint32)
    for class_id in range(classes):
        alive = np.ones(n_samples, dtype=bool)
        for channel in range(channels):
            alive &= np.clip(scores[channel][:, class_id], -model.T, model.T) >= 0
        bounds = model.global_T[class_id]
        score = np.clip(alive.astype(np.int32), -bounds[0], bounds[1])
        take = score > best
        prediction[take] = class_id
        best[take] = score[take]
    return prediction
