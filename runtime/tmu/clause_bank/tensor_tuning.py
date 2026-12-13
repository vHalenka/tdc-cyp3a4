"""Cooperative launch planning and tuning isolated from live learning state."""
from dataclasses import dataclass, replace
import os
import statistics

import numpy as np


STRIDED_INPUT_CACHE = 'tc_online_pair_epoch8_strided_input_cache'
STRIDED_MATCHING = {False: 'tc_online_pair_epoch8_strided_register_hits',
                    True: 'tc_online_pair_epoch8_strided_prefetch'}


@dataclass(frozen=True)
class CooperativePlan:
    name: str
    threads: int
    blocks: int
    cached: bool = False


class CooperativeTuner:
    def __init__(self, cuda, module, binary, kernel_factory):
        self.cuda, self.module, self.binary = cuda, module, binary
        self.kernel_factory = kernel_factory
        self.kernels, self.resources, self.occupancy, self.choices = {}, {}, {}, {}
        self.plan_cache = {}
        self.unavailable_matching = set()
        self.last_measurement = None

    def kernel(self, name):
        if name not in self.kernels:
            maximum = self.module.get_function(name).get_attribute(
                self.cuda.function_attribute.MAX_THREADS_PER_BLOCK)
            kernel = self.kernel_factory(self.binary, name, 'P' * 16 + 'i' * 10 + 'f' * 3 + 'i' * 3 + 'I')
            self.resources[name] = (kernel.supported(), maximum)
            self.kernels[name] = kernel
        return self.kernels[name]

    @staticmethod
    def candidate_thread_counts(maximum):
        widths = tuple(n for n in (128, 256, 512, 1024) if n <= maximum)
        return widths or ((maximum // 32 * 32,) if maximum >= 32 else ())

    def plans(self, bank, slots):
        runtime = bank._runtime
        clauses, chunks, bits = bank.number_of_clauses, bank.number_of_ta_chunks, bank.number_of_state_bits_ta
        packed = getattr(bank, "tensor_matcher", "auto") == "clause_packed"
        signature = (clauses, chunks, bits, slots, runtime.max_threads_per_block, runtime.multiprocessor_count, packed)
        if signature in self.plan_cache:
            return self.plan_cache[signature]
        names = [('tc_online_pair_epoch8_2barriers' if bits == 8 else 'tc_online_pair_epoch_2barriers',
                  False, False)]
        if bits == 8 and chunks <= 64 and slots <= 32:
            names.append(('tc_online_pair_epoch8_input_cache', True, True))
        if bits == 8 and 32 < chunks <= 64:
            names.append((STRIDED_INPUT_CACHE, True, False))
        if packed:
            names = [('tc_online_pair_epoch8_clause_packed' if bits == 8 else
                      'tc_online_pair_epoch_clause_packed', False, False)]
            if bits == 8 and chunks <= 64:
                names.append(('tc_online_pair_epoch8_clause_packed_cache', True, False))
        plans = []
        for name, cached, fixed_clauses in names:
            kernel = self.kernel(name)
            supported, maximum = self.resources[name]
            if not supported:
                continue
            maximum = min(maximum, runtime.max_threads_per_block)
            widths = self.candidate_thread_counts(maximum)
            if packed and clauses <= 32 and maximum >= 64:
                widths = (64, *widths)
            for count in widths:
                key = name, count
                if key not in self.occupancy:
                    self.occupancy[key] = kernel.active_blocks(count)
                groups = (clauses + count // 32 - 1) // (count // 32)
                if packed and clauses <= 32:
                    groups = 1
                blocks = min(groups, self.occupancy[key] * runtime.multiprocessor_count // 2)
                if blocks > 0 and (not fixed_clauses or clauses <= blocks * (count // 32)):
                    plans.append(CooperativePlan(name, count, blocks, cached))
        self.plan_cache[signature] = tuple(plans)
        return self.plan_cache[signature]

    def with_matching_defaults(self, plans, bank, *, weighted):
        """Prefer the measured matching kernel at the original resident geometry."""
        name = STRIDED_MATCHING.get(weighted)
        runtime = bank._runtime
        if (name is None or name in self.unavailable_matching or bank.number_of_ta_chunks != 49
                or bank.number_of_clauses < 512 or runtime.compute_capability != (8, 9)
                or not any(p.name == STRIDED_INPUT_CACHE and p.threads == 512 for p in plans)):
            return plans
        try:
            kernel = self.kernel(name)
        except self.cuda.LogicError:
            # Reference modules and sampler builds may omit the optimized export.
            self.unavailable_matching.add(name)
            return plans
        supported, maximum = self.resources[name]
        if not supported:
            return plans
        choices = []
        for plan in plans:
            if plan.name == STRIDED_INPUT_CACHE and plan.threads == 512 and plan.threads <= maximum:
                key = name, plan.threads
                if key not in self.occupancy:
                    self.occupancy[key] = kernel.active_blocks(plan.threads)
                warps = plan.blocks * (plan.threads // 32)
                if (self.occupancy[key] * runtime.multiprocessor_count >= 2 * plan.blocks
                        and (weighted or bank.number_of_clauses <= 32 * warps)):
                    choices.append(replace(plan, name=name))
            choices.append(plan)
        return tuple(choices)

    @staticmethod
    def incumbent(plans, bank):
        clauses = int(bank.number_of_clauses)
        packed_small = getattr(bank, "tensor_matcher", "auto") == "clause_packed" and clauses <= 32

        def cost(plan):
            # Each warp walks its share of the class in strides. The planner
            # has already capped blocks at half the grid's compiled residency.
            warps = plan.blocks * (plan.threads // 32)
            passes = (clauses + warps - 1) // warps
            if packed_small:
                return passes, not plan.cached, plan.threads
            # Favor smaller blocks when they cover a class in one pass.
            # For equal strided work, larger blocks publish fewer partial sums.
            width = plan.threads if passes <= 1 else -plan.threads
            return plan.threads not in (256, 512), passes, not plan.cached, width

        return min(plans, key=cost)

    @staticmethod
    def needs_tuning(bank, slots, rows):
        mode = os.getenv('TMU_TENSOR_TUNE', 'auto').strip().lower()
        if mode not in {'auto', 'on', 'off'}:
            raise ValueError('Tensor tuning mode must be auto, off, or on')
        # Timing candidate kernels requires waiting on CUDA events. Keep fit
        # asynchronous by selecting a static plan in auto mode;
        # host-side calibration is available only when explicitly requested.
        return mode == 'on' and rows >= 256 and bank.number_of_state_bits_ta == 8

    def benchmark(self, plans, incumbent, scratch, launch, context):
        """Compare reset GPU copies; no live sampler, RNG or model is called."""
        timings = {plan: [] for plan in plans}
        start, end = self.cuda.Event(), self.cuda.Event()
        for trial in range(3):
            for plan in plans if trial % 2 == 0 else tuple(reversed(plans)):
                scratch.reset()
                context.synchronize()
                start.record()
                launch(plan, scratch.state)
                end.record()
                end.synchronize()
                timings[plan].append(float(start.time_till(end)))
        medians = {plan: statistics.median(values) for plan, values in timings.items()}
        winner = min(plans, key=medians.get)
        # Keep the established plan unless a repeatable margin pays for change.
        if (medians[winner] >= medians[incumbent] * .95
                or max(timings[winner]) >= min(timings[incumbent])):
            winner = incumbent
        self.last_measurement = dict(selected=winner, milliseconds=timings)
        return winner


class TuningScratch:
    """Device copies of every writable model buffer, with rebuilt TA pointers.

    Inputs, masks describing dropout, schedules and RNG seeds remain read-only.
    The only download is the small pointer table, never the automata themselves.
    """
    def __init__(self, cuda, state, slots, clauses, chunks, bits, rows, blocks, collect):
        self.cuda, self.live, self.owners = cuda, state, []
        self.state, self.copies = dict(state), []

        def allocate(size):
            owner = cuda.mem_alloc(max(4, size))
            self.owners.append(owner)
            return owner

        pointers = np.empty(slots, dtype=np.uint64)
        cuda.memcpy_dtoh(pointers, state['ptrs'])
        ta_bytes = clauses * chunks * bits * 4
        ta = allocate(int(np.count_nonzero(pointers)) * ta_bytes)
        offset = 0
        for i, source in enumerate(pointers):
            if source:
                pointers[i] = int(ta) + offset
                self.copies.append((int(pointers[i]), int(source), ta_bytes))
                offset += ta_bytes
        self.state['ptrs'] = allocate(pointers.nbytes)
        cuda.memcpy_htod(self.state['ptrs'], pointers)
        for name, size in [('weights', slots * clauses * 4), ('masks', slots * clauses * chunks * 4),
                           ('counts', slots * clauses * 4), ('included', slots * clauses * 4)]:
            self.state[name] = allocate(size)
            self.copies.append((self.state[name], state[name], size))
        self.state.update(fired=allocate(slots * clauses), partial=allocate(blocks * 2 * 4),
                          sums=allocate(16), selected=allocate(rows * 8) if collect else None)

    def reset(self):
        for destination, source, size in self.copies:
            self.cuda.memcpy_dtod(destination, source, size)
        self.cuda.memset_d8(self.state['sums'], 0, 16)
