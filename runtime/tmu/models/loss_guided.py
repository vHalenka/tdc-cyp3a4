"""Counterfactual clause feedback and real-valued weights (arXiv:2611.26114)."""

import numpy as np
from scipy.special import expit, logsumexp, softmax


def validate_loss_guided(enabled, loss, learning_rate, feedback_rate):
    if not isinstance(enabled, (bool, np.bool_)):
        raise TypeError("loss_guided must be boolean")
    if loss not in ("ce", "sce", "asl", "mse"):
        raise ValueError("loss must be ce, sce, asl, or mse")
    if not np.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("learning_rate must be finite and positive")
    if not np.isfinite(feedback_rate) or feedback_rate <= 0:
        raise ValueError("feedback_rate must be finite and positive")


class LossGuided:
    """Equations 3–8, with one optional feedback decision per clause.

    A nonbinary clause vote is ablated to zero when active and changed to
    one when inactive. Its observed magnitude scales the weight gradient.
    """

    def __init__(self, outputs, clauses, rng, *, learning_rate=1.0,
                 feedback_rate=1.0, loss="ce", independent=False,
                 sce_alpha=1.0, sce_beta=1.0, sce_clip=1e-4,
                 asl_gamma_pos=0.0, asl_gamma_neg=4.0, asl_clip=0.01, weights=None):
        validate_loss_guided(True, loss, learning_rate, feedback_rate)
        if (loss == "sce" and independent) or (loss == "asl" and not independent):
            raise ValueError("SCE requires categorical targets and ASL requires independent targets")
        if loss == "mse" and (outputs != 1 or independent):
            raise ValueError("MSE requires one continuous output")
        if not (0 < sce_clip < 1 and 0 <= asl_clip < 1):
            raise ValueError("Invalid loss clipping")
        if not all(np.isfinite(x) and x >= 0 for x in
                   (sce_alpha, sce_beta, asl_gamma_pos, asl_gamma_neg)):
            raise ValueError("Loss exponents and coefficients must be finite and nonnegative")
        self.weights = (rng.uniform(-1, 1, (outputs, clauses)).astype(np.float32)
                        if weights is None else weights)
        self.scale = 2.0 / clauses
        self.rng = rng
        self.learning_rate = learning_rate
        self.feedback_rate = feedback_rate
        self.loss = loss
        self.independent = independent
        self.sce_alpha = sce_alpha
        self.sce_beta = -sce_beta * np.log(sce_clip)
        self.asl_gamma_pos = asl_gamma_pos
        self.asl_gamma_neg = asl_gamma_neg
        self.asl_clip = asl_clip

    def probabilities(self, votes):
        logits = np.asarray(votes) * self.scale
        return expit(logits) if self.independent else softmax(logits, axis=-1)

    def _categorical(self, logits, shift, target):
        centered = logits - logits.max()
        probabilities = np.exp(centered)
        probabilities /= probabilities.sum()
        # Sum of relative changes to the normalizer. This avoids constructing
        # all counterfactual probabilities and retains small differences.
        if np.max(np.abs(shift)) < 0.5:
            change = np.log1p(np.sum(probabilities[:, None] * np.expm1(shift), axis=0))
        else:
            change = logsumexp(centered[:, None] + shift, axis=0) - logsumexp(centered)
        delta = shift[target] - change
        gradient = probabilities.copy()
        gradient[target] -= 1
        if self.loss == "sce":
            # delta is log(p_flipped / p); reverse CE falls as p increases.
            if np.max(delta) < 0.5:
                reverse = probabilities[target] * np.expm1(delta)
            else:
                reverse = np.exp(np.minimum(centered[target] - logsumexp(centered) + delta, 0)) - probabilities[target]
            delta = self.sce_alpha * delta + self.sce_beta * reverse
            gradient *= self.sce_alpha + self.sce_beta * probabilities[target]
        return delta, gradient

    def _asymmetric(self, logits, target):
        p = expit(logits)
        clipped_neg = np.maximum(p - self.asl_clip, 0)
        focus = np.where(target, expit(-logits), clipped_neg)
        gamma = np.where(target, self.asl_gamma_pos, self.asl_gamma_neg)
        neg_ce = np.logaddexp(0, logits) if self.asl_clip == 0 else -np.log1p(-clipped_neg)
        ce = np.where(target, np.logaddexp(0, -logits), neg_ce)
        return p, focus, gamma, ce

    def _independent(self, logits, shift, target):
        y = np.asarray(target, dtype=bool)
        direction = np.where(y, -1.0, 1.0)
        signed_logits = direction * logits
        if self.loss == "ce":
            p = expit(signed_logits)
            if np.max(np.abs(shift)) < 0.5:
                relative = p[:, None] * np.expm1(direction[:, None] * shift)
                return -np.log1p(relative).sum(axis=0), direction * p
            original = np.logaddexp(0, signed_logits)
            counterfactual = np.logaddexp(0, signed_logits[:, None] + direction[:, None] * shift)
            return (original[:, None] - counterfactual).sum(axis=0), direction * p

        flipped = logits[:, None] + shift
        p, focus, gamma, ce = self._asymmetric(logits, y)
        _, flipped_focus, _, flipped_ce = self._asymmetric(flipped, y[:, None])
        power = focus ** gamma
        delta = (power[:, None] * ce[:, None] - flipped_focus ** gamma[:, None] * flipped_ce).sum(axis=0)
        df_dz = direction * p * expit(-logits)
        neg_dce = p if self.asl_clip == 0 else df_dz / (1 - np.maximum(p - self.asl_clip, 0))
        dce_dz = np.where(y, -focus, neg_dce)
        d_power = np.divide(gamma * power, focus, out=np.zeros_like(focus), where=focus > 0)
        gradient = np.where((~y) & (focus == 0), 0, power * dce_dz + ce * d_power * df_dz)
        return delta, gradient

    def signal(self, firing, target, active=None):
        firing = np.asarray(firing, dtype=np.float32)
        if active is not None:
            firing = firing * active
        logits = (self.weights @ firing).astype(np.float64) * self.scale
        flip = np.where(firing != 0, -firing, 1)
        shift = self.weights.astype(np.float64) * (self.scale * flip)
        if self.loss == "mse":
            error = logits - target
            return -shift[0] * (error[0] + 0.5 * shift[0]), error
        if self.independent:
            return self._independent(logits, shift, target)
        return self._categorical(logits, shift, int(target))

    def step(self, firing, target, active=None, uniforms=None, *, type_i=1.0, type_ii=1.0):
        firing = np.asarray(firing, dtype=np.float32)
        delta, gradient = self.signal(firing, target, active)
        updates = feedback_decisions(firing, delta, active, uniforms, self.rng, self.feedback_rate, type_i, type_ii)
        if active is not None:
            firing = firing * active
        self.weights -= (self.learning_rate * gradient).astype(np.float32)[:, None] * firing
        return updates

    def step_private(self, firing, target, active=None, *, type_i=1.0, type_ii=1.0):
        """A private-bank clause changes only its own output logit."""
        firing = np.asarray(firing, dtype=np.float32)
        observed = firing if active is None else firing * active
        logits = np.einsum("ij,ij->i", self.weights, observed).astype(np.float64) * self.scale
        centered = logits - logits.max()
        p = np.exp(centered)
        normalizer = p.sum()
        p /= normalizer
        shift = self.weights.astype(np.float64) * (self.scale * np.where(observed != 0, -observed, 1))
        if np.max(np.abs(shift)) < 0.5:
            change = np.log1p(p[:, None] * np.expm1(shift))
        else:
            # For each row, the other logits are common to all its flips.
            remainder = [logsumexp(np.delete(centered, i)) for i in range(len(centered))]
            change = np.logaddexp(np.asarray(remainder)[:, None], centered[:, None] + shift) - np.log(normalizer)
        delta = -change
        delta[target] += shift[target]
        gradient = p.copy()
        gradient[target] -= 1
        if self.loss == "sce":
            reverse = np.exp(np.minimum(centered[target] - np.log(normalizer) + delta, 0)) - p[target]
            delta = self.sce_alpha * delta + self.sce_beta * reverse
            gradient *= self.sce_alpha + self.sce_beta * p[target]
        self.weights -= (self.learning_rate * gradient).astype(np.float32)[:, None] * observed
        return feedback_decisions(firing, delta, active, None, self.rng, self.feedback_rate, type_i, type_ii)

    def step_rows(self, firing, targets, rows, active=None, *, type_i=1.0, type_ii=1.0):
        """Optimize only the observed Bernoulli outputs of a sample."""
        weights = self.weights[rows]
        firing = np.asarray(firing, dtype=np.float32)
        observed = firing if active is None else firing * active
        logits = (weights @ observed).astype(np.float64) * self.scale
        shift = weights.astype(np.float64) * (self.scale * np.where(observed != 0, -observed, 1))
        delta, gradient = self._independent(logits, shift, targets)
        self.weights[rows] = weights - (self.learning_rate * gradient).astype(np.float32)[:, None] * observed
        return feedback_decisions(firing, delta, active, None, self.rng, self.feedback_rate, type_i, type_ii)


def feedback_decisions(firing, delta, active, uniforms, rng, rate, type_i=1.0, type_ii=1.0):
    fired = firing != 0
    type_i_mask = fired == (delta < 0)
    eligible = (delta != 0) & (fired | type_i_mask)
    if active is not None:
        eligible &= active != 0
    if uniforms is None:
        uniforms = rng.random_sample(fired.shape)
    p = -np.expm1(-rate * np.abs(delta))
    selected = eligible & (uniforms < p * np.where(type_i_mask, type_i, type_ii))
    return np.where(selected, np.where(type_i_mask, 1, -1), 0).astype(np.int32)


class LossGuidedWeightRow:
    def __init__(self, state, output):
        self.state, self.output = state, output

    def get_weights(self):
        return self.state.weights[self.output]


def init_weight_rows(model, independent=False, outputs=None):
    outputs = model.number_of_classes if outputs is None else outputs
    state = model._loss_guided_state = LossGuided(outputs, model.number_of_clauses, model.rng,
                                                 independent=independent, **model._loss_options)
    for output in range(outputs):
        model.weight_banks.insert(output, LossGuidedWeightRow(state, output))


def training_masks(model, bank, shape):
    rng = model.rng
    active = rng.random_sample(shape) >= model.clause_drop_p
    literal_active = rng.random_sample(bank.number_of_literals) >= model.literal_drop_p
    clause_mask = None if model.clause_drop_p == 0 else active
    concept_literals = getattr(bank, "literals_are_concepts", False)
    if concept_literals and model.literal_drop_p == 0:
        return clause_mask, None
    if not concept_literals and not model.feature_negation:
        literal_active[bank.number_of_literals // 2:] = False
    padded = np.zeros(bank.number_of_ta_chunks * 32, np.uint8)
    padded[:bank.number_of_literals] = literal_active
    literals = np.packbits(padded, bitorder="little").view(np.uint32)
    return clause_mask, literals


def apply_bank_feedback(bank, encoded, sample, literals, updates):
    type_i = updates > 0
    if np.any(type_i):
        specificity = getattr(bank, "clause_specificity", None)
        if specificity is None:
            bank.type_i_feedback(1.0, type_i.astype(np.uint32), literals, encoded, sample)
        else:
            for value in np.unique(specificity[type_i]):
                mask = (type_i & (specificity == value)).astype(np.uint32)
                bank._scalar_feedback(1.0, mask, literals, encoded, sample, 1, specificity=value)
    type_ii = updates < 0
    if np.any(type_ii):
        bank.type_ii_feedback(1.0, type_ii.astype(np.uint32), literals, encoded, sample)


def fit_conditioned_outputs(model, x_csr, x_csc, examples, shuffle):
    """Use the model's target-conditioned rows and Bernoulli loss."""
    bank, state = model.clause_bank, model._loss_guided_state
    tensor = hasattr(bank, "match_batch_device")
    if tensor:
        from tmu.models.tensor_autoencoder import sample_conditioned_rows
    else:
        encoded = bank.prepare_X_autoencoder(x_csr, x_csc, model.output_active)
    active, literals = training_masks(model, bank, model.number_of_clauses)
    visible = np.broadcast_to(literals, (model.number_of_classes, len(literals))).copy()
    for output, target in enumerate(model.output_active):
        for feature in (int(target), int(target) + bank.number_of_features):
            visible[output, feature//32] &= ~np.uint32(1 << (feature % 32))
    for _ in range(examples):
        order = model.rng.permutation(model.number_of_classes) if shuffle else range(model.number_of_classes)
        for output in order:
            target = int(model.output_active[output])
            probability = model.feature_true_probability[target]
            if tensor:
                y = model.rng.random_sample() <= probability
                row = sample_conditioned_rows(x_csr, target, int(y), model.accumulation, model.rng)
                x = bank.prepare_X(row.reshape(1, -1))
            else:
                x, y = bank.produce_autoencoder_example(encoded, output, probability, model.accumulation)
            firing = bank.calculate_clause_outputs_update(visible[output], x, 0)
            updates = state.step_rows(firing, [y], slice(output, output+1), active,
                                      type_i=model.type_i_p, type_ii=model.type_ii_p)
            apply_bank_feedback(bank, x, 0, visible[output], updates)


def conditioned_output_labels(model, x):
    from scipy.sparse import csr_matrix
    x = csr_matrix(x)
    bank = model.clause_bank
    weights = model._loss_guided_state.weights
    result = np.empty((x.shape[0], len(weights)), np.uint32)
    for start in range(0, x.shape[0], 128):
        end = min(start+128, x.shape[0])
        encoded = bank.prepare_X(x[start:end].toarray().astype(np.uint32))
        if hasattr(bank, "match_batch"):
            firing = bank.match_batch(encoded, reject_empty=True)[0]
        else:
            firing = np.array([bank.calculate_clause_outputs_predict(encoded, row).copy()
                               for row in range(end-start)])
        result[start:end] = firing.astype(np.float32) @ weights.T >= 0
    return result


def fit_shared_bank(model, x, y, shuffle, *, independent=False):
    bank = model.clause_bank
    targets = np.asarray(y)
    state = model._loss_guided_state
    rows = x.shape[0]
    if state.loss == "mse":
        if targets.shape != (rows,) or not np.all(np.isfinite(targets)):
            raise ValueError("Y must contain one finite numeric target per sample")
    elif independent:
        if (targets.shape != (rows, model.number_of_classes)
                or np.any((targets != 0) & (targets != 1))):
            raise ValueError("Y must contain a binary target vector per sample")
    elif (targets.shape != (rows,) or targets.dtype.kind not in "iub"
          or np.any((targets < 0) | (targets >= model.number_of_classes))):
        raise ValueError("Y must contain one initialized class index per sample")
    tensor = hasattr(bank, "match_batch_device") and not getattr(bank, "patch_scales", ())
    encoder = bank.prepare_X_device if tensor else bank.prepare_X
    encoded = model.train_encoder_cache.get_encoded_data(x, encoder_func=encoder)
    rng = model.rng
    active, literals = training_masks(model, bank, model.number_of_clauses)
    order = rng.permutation(len(targets)) if shuffle else np.arange(len(targets))
    if tensor:
        from tmu.clause_bank.flat_loss_guided import train

        return train(model, encoded, targets, order, active, literals)
    for i in order:
        firing = bank.calculate_clause_outputs_update(literals, encoded, int(i))
        updates = state.step(firing, targets[i], active, type_i=model.type_i_p, type_ii=model.type_ii_p)
        apply_bank_feedback(bank, encoded, int(i), literals, updates)


def shared_bank_votes(model, x):
    bank = model.clause_bank
    tensor = hasattr(bank, "match_batch_device") and not getattr(bank, "patch_scales", ())
    encoder = bank.prepare_X_device if tensor else bank.prepare_X
    encoded = model.test_encoder_cache.get_encoded_data(x, encoder_func=encoder)
    if tensor:
        from tmu.clause_bank.flat_loss_guided import predict_votes

        return predict_votes(model, encoded)
    weights = model._loss_guided_state.weights
    rows = x.shape[0]
    result = np.empty((rows, len(weights)), np.float32)
    # Bound the temporary firing matrix, then use a matrix product to score all
    # output classes for each batch.
    block = max(1, min(256, 1_048_576 // weights.shape[1]))
    for start in range(0, rows, block):
        end = min(rows, start + block)
        firing = np.empty((end - start, weights.shape[1]), np.float32)
        for row, i in enumerate(range(start, end)):
            firing[row] = bank.calculate_clause_outputs_predict(encoded, i)
        result[start:end] = firing @ weights.T
    return result


def fit_private_banks(model, x, targets, shuffle):
    from tmu.clause_bank.private_loss_batches import supports_ordered_loss_batches, train

    banks = [model.clause_banks[i] for i in range(model.number_of_classes)]
    if supports_ordered_loss_batches(banks):
        return train(model, banks, x, targets, shuffle)
    encoder = getattr(banks[0], "prepare_X_loss_guided", banks[0].prepare_X)
    encoded = model.train_encoder_cache.get_encoded_data(x, encoder_func=encoder)
    state = model._loss_guided_state
    active, literals = training_masks(model, banks[0], state.weights.shape)
    firing = np.empty(state.weights.shape, np.float32)
    order = model.rng.permutation(len(targets)) if shuffle else range(len(targets))
    for i in order:
        i = int(i)
        for j, bank in enumerate(banks):
            firing[j] = bank.calculate_clause_outputs_update(literals, encoded, i)
        updates = state.step_private(firing, targets[i], active,
                                     type_i=model.type_i_p if model.type_i_feedback else 0,
                                     type_ii=model.type_ii_p if model.type_ii_feedback else 0)
        for bank, update in zip(banks, updates):
            apply_bank_feedback(bank, encoded, i, literals, update)


def private_bank_votes(model, x):
    banks = [model.clause_banks[i] for i in range(model.number_of_classes)]
    weights = model._loss_guided_state.weights
    tensor = hasattr(banks[0], "match_batch_device")
    encoder = banks[0].prepare_X_device if tensor else banks[0].prepare_X
    encoded = model.test_encoder_cache.get_encoded_data(x, encoder_func=encoder)
    rows = x.shape[0]
    result = np.empty((rows, len(banks)), np.float32)
    block = min(1024, max(1, 1_048_576 // weights.shape[1]))
    for j, bank in enumerate(banks):
        for start in range(0, rows, block):
            end = min(rows, start + block)
            if tensor:
                outputs = bank.match_batch(encoded[start:end], reject_empty=True)[0]
            else:
                outputs = np.array([bank.calculate_clause_outputs_predict(encoded, i).copy()
                                    for i in range(start, end)])
            result[start:end, j] = outputs.astype(np.float32) @ weights[j]
    return result
