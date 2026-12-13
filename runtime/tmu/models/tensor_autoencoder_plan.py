"""Bounded host planning for experimental multi-outer Tensor AE training."""

from dataclasses import dataclass
from typing import Callable

import numpy as np

from tmu.models.tensor_autoencoder import _plan_autoencoder_targets


@dataclass
class ParallelEpochPlan:
    """Host draws for several ordered outer updates, before device launch."""

    orders: np.ndarray
    labels: np.ndarray
    gate_draws: np.ndarray
    feedback_seeds: np.ndarray
    rollback: Callable[[], None]

    @property
    def outer_count(self):
        return self.orders.shape[0]

    @property
    def flat_order(self):
        return self.orders.reshape(-1)

    @property
    def flat_labels(self):
        return self.labels.reshape(-1)

    @property
    def flat_feedback_seeds(self):
        return self.feedback_seeds.reshape(-1, 2)


def plan_parallel_epochs(model, active, order, label_rng, sampling_rng,
                         outer_count, shuffle, max_bytes=8 * 1024 * 1024,
                         max_outer=64):
    """Plan bounded outer updates while preserving the scalar host streams.

    `order` advances through the planned shuffles. `rollback` restores it and
    all four RNGs if staging fails before any device feedback is launched.
    The independent sampling RNG is snapshotted but drawn only by the sampler.
    """
    if not isinstance(order, np.ndarray) or order.ndim != 1:
        raise ValueError("order must be a one-dimensional NumPy array")
    heads = len(order)
    clauses = int(model.number_of_clauses)
    chunks = int(model.clause_bank.number_of_ta_chunks)
    if heads == 0 or clauses < 1 or chunks < 1 or int(outer_count) < 1:
        return None
    if len(active) != heads:
        raise ValueError("active and order must contain the same number of heads")
    bank_rng = model.clause_bank.rng
    # Moving bank seeds ahead of sampler draws is exact only for independent
    # streams. Unusual user-supplied aliases must use the original loop.
    if len({id(model.rng), id(label_rng), id(sampling_rng), id(bank_rng)}) != 4:
        return None
    # Encoded rows, four metadata ints, two feedback seeds, and gate draws.
    bytes_per_outer = heads * (chunks * 4 + 16 + 8) + clauses * 4
    capacity = min(int(max_outer), int(outer_count), int(max_bytes) // bytes_per_outer)
    if capacity < 1:
        return None

    before = (model.rng.get_state(), label_rng.get_state(),
              sampling_rng.get_state(), bank_rng.get_state(), order.copy())

    def rollback():
        model.rng.set_state(before[0])
        label_rng.set_state(before[1])
        sampling_rng.set_state(before[2])
        bank_rng.set_state(before[3])
        order[:] = before[4]

    try:
        orders = np.empty((capacity, heads), dtype=np.int32)
        labels = np.empty((capacity, heads), dtype=np.int32)
        gate_draws = np.empty((capacity, clauses), dtype=np.float32)
        feedback_seeds = np.empty((capacity, heads, 2), dtype=np.uint32)
        for outer in range(capacity):
            if shuffle:
                model.rng.shuffle(order)
            orders[outer] = order
            # The existing sampler.gate casts these float64 draws to float32.
            gate_draws[outer] = model.rng.random(clauses)
            labels[outer] = _plan_autoencoder_targets(model, active, order, label_rng)
            feedback_seeds[outer] = bank_rng.randint(
                1, 2**31 - 1, size=(heads, 2))
    except MemoryError:
        rollback()
        return None
    return ParallelEpochPlan(orders, labels, gate_draws, feedback_seeds, rollback)
