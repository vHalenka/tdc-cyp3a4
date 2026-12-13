"""Ordered flat training graphs and boundary-only diagnostic downloads.

The kernels consume immutable schedules and the original host RNG seeds. Graph
capture never runs feedback; failure before replay can safely use direct calls.
"""
import os
import numpy as np

from tmu.clause_bank.tensor_graph import CudaGraph, CooperativeKernel, DriverError, GraphUnavailable, driver
from tmu.clause_bank.tensor_lifetime import async_upload, retain_until_complete
from tmu.clause_bank.tensor_tuning import CooperativeTuner, TuningScratch


def plan_slot_flags(targets, negatives):
    """Keep every class shared by consecutive samples in its physical slot."""
    distinct = (negatives >= 0) & (negatives != targets)
    crosses = ((targets[1:] == negatives[:-1]) & distinct[:-1]) | (
        (negatives[1:] == targets[:-1]) & distinct[1:])
    flags = np.zeros(len(targets), np.uint32)
    flags[1:] = np.bitwise_xor.accumulate(crosses, dtype=np.uint32)
    return (flags << 31).view(np.int32)


def cooperative_schedule(indices, targets, negatives, *, stable_slots):
    data = np.stack((indices, targets, negatives))
    if stable_slots:
        # Bit 30 marks the schedule. Bit 31 assigns target to physical slot 1.
        data[1] |= plan_slot_flags(targets, negatives) | np.int32(1 << 30)
    return data


def update_probabilities(selected, negatives, T, confidence):
    clipped = np.clip(selected, -int(T), int(T))
    if confidence:
        result = (int(T) - np.abs(clipped)) / float(T)
    else:
        result = np.empty(clipped.shape, dtype=np.float64)
        result[:, 0] = (int(T) - clipped[:, 0]) / float(2 * int(T))
        result[:, 1] = (int(T) + clipped[:, 1]) / float(2 * int(T))
    result = result.astype(np.float32)
    result[np.asarray(negatives) < 0, 1] = np.nan
    return dict(update_p_target=result[:, 0].copy(), update_p_not_target=result[:, 1].copy())


class FlatEpochGraph:
    def __init__(self, cuda, module, binary=None):
        self.cuda = cuda
        self.binary = binary
        self.tuner = CooperativeTuner(cuda, module, binary, CooperativeKernel)
        self.cooperative = self.tuner.kernels
        self.cooperative_replays = 0
        self.online_match = module.get_function('tc_flat_online_match')
        self.online_match.prepare('PPPPPPPPPPiiii')
        self.gather = module.get_function('tc_flat_graph_gather')
        self.gather.prepare('PPPiiPPi')
        self.collect = module.get_function('tc_collect_update_sums')
        self.collect.prepare('PPPPiiiPPi')
        self.advance = module.get_function('tc_graph_advance')
        self.advance.prepare('Pi')
        self.buffers = {}
        self.graphs = {}
        self.key = None
        self.stream = cuda.Stream()
        self.keepalive = ()
        self.replays = 0
        self.captures = 0
        self.reason = 'not initialized'
        self.started = False

    def close(self):
        if self.keepalive:
            retain_until_complete(self, self.keepalive, cuda=self.cuda)
        for graph in self.graphs.values():
            graph.close()
        self.graphs.clear()
        self.key = None
        self.keepalive = ()

    def buffer(self, name, size):
        current = self.buffers.get(name)
        if current is None or current[1] < max(4, size):
            replacement = (self.cuda.mem_alloc(max(4, size)), max(4, size))
            if current is not None:
                retain_until_complete(self, current[0], cuda=self.cuda)
            self.close()
            current = replacement
            self.buffers[name] = current
        return current[0]

    def run_cooperative(self, bank, state, feedback, indices, targets, negatives,
                        seeds, slots, collect, T, confidence, context):
        """Run bounded ordered epochs in CUDA when the whole grid can reside."""
        mode = os.getenv('TMU_TENSOR_PERSISTENT', 'auto').strip().lower()
        if mode not in {'auto', 'on', 'off'}:
            raise ValueError('Tensor persistent mode must be auto, off, or on')
        if mode == 'off' or self.binary is None:
            return None
        bits = int(bank.number_of_state_bits_ta)
        clauses = int(bank.number_of_clauses)
        packed = getattr(bank, "tensor_matcher", "auto") == "clause_packed"
        if (mode == 'off' or self.binary is None or np.any(negatives == -2)
                or np.any(targets < 0) or np.any(targets >= slots)
                or np.any(negatives >= slots)):
            return None
        tune = self.tuner.needs_tuning(bank, slots, len(indices)) and not packed
        forced = tune and os.getenv('TMU_TENSOR_TUNE', 'auto').strip().lower() == 'on'
        if mode == 'auto' and not forced and not packed and (bits != 8 or clauses < 512 or len(indices) < 1024):
            return None
        cuda = self.cuda
        # Eligibility/setup errors occur before any learning, so fallback is safe.
        try:
            plans = self.tuner.plans(bank, slots)
            matching_defaults = getattr(self.tuner, 'with_matching_defaults', None)
            if matching_defaults is not None:
                plans = matching_defaults(plans, bank, weighted=bool(feedback[5]))
        except (GraphUnavailable, DriverError, cuda.Error):
            return None
        if not plans:
            return None
        rows = len(indices)
        chunks = int(bank.number_of_ta_chunks)
        choice_key = (clauses, chunks, bits, slots, feedback, min(rows, 256), bool(collect), packed,
                      os.getenv('TMU_TENSOR_TUNE', 'auto').strip().lower())
        plan = self.tuner.choices.get(choice_key, self.tuner.incumbent(plans, bank))
        pending = tune and choice_key not in self.tuner.choices
        max_blocks = max(p.blocks for p in plans) if pending else plan.blocks
        data = cooperative_schedule(indices, targets, negatives,
                                    stable_slots=(not packed and slots <= (1 << 30)
                                                  and state.get('distinct_class_storage', False)))
        data_gpu = self.buffer('schedule_data', data.nbytes)
        seed_values = np.asarray(seeds, dtype=np.uint32)
        seed_gpu = self.buffer('cooperative_seeds', seed_values.nbytes)
        fired = self.buffer('fired', slots * clauses)
        partial = self.buffer('cooperative_partial', max_blocks * 2 * 4)
        sums = self.buffer('cooperative_sums', 16)
        selected = self.buffer('selected', rows * 8) if collect else None
        bitmap = None
        if packed:
            tiles = slots * ((clauses + 31) // 32) * chunks
            bitmap = self.buffer('cooperative_clause_bitmap', tiles * 33 * 4)
            pack = getattr(self, 'clause_pack', None)
            if pack is None:
                pack = self.clause_pack = self.tuner.module.get_function('tc_online_clause_pack')
                pack.prepare('PPiii')
            pack.prepared_call(((tiles + 3) // 4, 1, 1), (128, 1, 1),
                               state['masks'], bitmap, clauses, slots, chunks)
        async_upload(self, data_gpu, data, cuda=cuda)
        async_upload(self, seed_gpu, seed_values, cuda=cuda)
        cuda.memset_d8(sums, 0, 16)

        def launch(plan, work, start, count):
            pointers = (work['ptrs'], work['weights'], work['x'],
                        int(data_gpu) + start * 4,
                        int(data_gpu) + (rows + start) * 4,
                        int(data_gpu) + (2 * rows + start) * 4,
                        int(seed_gpu) + start * 4, work['active'], work['literal'],
                        work['masks'], bitmap if packed else work['counts'], work['included'],
                        work['fired'], work['partial'], work['sums'],
                        int(work['selected']) + start * 8 if collect else 0)
            scalars = (count, clauses, slots, chunks, bits, int(T), plan.blocks,
                       feedback[3], feedback[4], feedback[5], feedback[2],
                       feedback[6], feedback[7], feedback[8], feedback[9],
                       feedback[10], feedback[11])
            self.tuner.kernel(plan.name).launch((2 * plan.blocks, 1, 1),
                                                (plan.threads, 1, 1), (*pointers, *scalars))

        if pending:
            try:
                scratch = TuningScratch(cuda, state, slots, clauses, chunks, bits,
                                        256, max_blocks, collect)
            except (MemoryError, cuda.MemoryError):
                scratch = None
            if scratch is not None:
                # Only independent GPU copies learn during calibration. An error
                # in a launched kernel propagates; poisoned contexts are not retried.
                self.started = True
                plan = self.tuner.benchmark(plans, plan, scratch,
                    lambda candidate, work: launch(candidate, work, 0, 256), context)
                del scratch
                self.tuner.choices[choice_key] = plan
        self.cooperative_plan = plan
        self.started = True
        work = dict(state, fired=fired, partial=partial, sums=sums, selected=selected)
        # Bounded launches retain device-side order. Never retry live feedback.
        limit = min(4096, max(1, (4096 * 2000 * 49) // max(1, clauses * chunks)))
        for start in range(0, rows, limit):
            launch(plan, work, start, min(limit, rows - start))
            self.cooperative_replays += 1
            self.replays += 1
        self.reason = 'ordered cooperative clause-packed online' if packed else 'ordered cooperative online'
        if collect:
            host = np.empty((rows, 2), dtype=np.int32)
            cuda.memcpy_dtoh(host, selected)
            return update_probabilities(host, negatives, T, confidence)
        return dict(update_p_target=None, update_p_not_target=None)

    def run(self, bank, state, feedback, indices, targets, negatives, seeds,
            batch_size, slots, collect, T, confidence, context):
        self.started = False
        cuda = self.cuda
        rows = len(indices)
        steps = len(seeds)
        clauses = int(bank.number_of_clauses)
        chunks = int(bank.number_of_ta_chunks)
        runtime = bank._runtime
        # Optimized archived banks expose the extended feedback ABI through
        # their scale dummy allocation. The root bank also has fuzzy_pattern,
        # but its graph kernel retains the original argument layout.
        extended = hasattr(bank, '_scale_dummy')
        online = batch_size == 1
        feature_major = (not online and not extended
                         and getattr(bank, "tensor_matcher", "auto") == "feature_major")
        if online:
            result = self.run_cooperative(bank, state, feedback, indices, targets,
                                          negatives, seeds, slots, collect, T,
                                          confidence, context)
            if result is not None:
                return result
            if getattr(bank, "tensor_matcher", "auto") == "clause_packed":
                return None
        feedback_fn = bank._fb_fn if extended else bank._fb_graph_fn
        # Schedule construction is vectorized even for batch_size=1.
        starts = np.arange(steps, dtype=np.int32) * batch_size
        sizes = np.minimum(batch_size, rows - starts)
        panels = (clauses + 7) // 8
        max_span = int(sizes.max()) * slots
        prepared_reduce = None
        # The prepared layout is private to this feedback kernel. Diagnostics,
        # custom reducers and partial panel groups still require raw scores.
        if (not extended and not online and not collect and not feature_major
                and not getattr(bank, "fuzzy_pattern", False)
                and bank._reduce_fn is getattr(bank, "_reduce_default_fn", None)
                and 0 < int(T) <= 0x3fffffff
                and max_span <= 2048 and 32 <= panels <= runtime.max_grid_z
                and max_span * panels * 4 <= runtime.partial_bytes):
            prepared_reduce = getattr(bank, "_reduce_tile16_feedback_fn", None)
            if prepared_reduce is not None:
                feedback_fn = bank._fb_graph_prepared_fn
        schedule = np.zeros((steps, 8), dtype=np.int32)
        schedule[:, 0], schedule[:, 1], schedule[:, 7] = starts, sizes, seeds
        schedule[:, 3:5] = -1
        schedule[:, 5] = slots
        if batch_size == 1 and slots > 2:
            valid = ((targets >= 0) & (targets < slots) & (negatives != -2) & (negatives < slots))
            other = np.where((negatives < 0) | (negatives == targets), targets, negatives)
            schedule[valid, 3] = np.minimum(targets, other)[valid]
            schedule[valid, 4] = np.maximum(targets, other)[valid]
            schedule[valid, 5] = np.where(other == targets, 1, 2)[valid]
        if online:
            schedule[:, 2] = indices
            schedule[:, 6] = 1
        feedback_slots = int(schedule[:, 5].max())
        data = np.stack((indices, targets, negatives))
        data_gpu = self.buffer('schedule_data', data.nbytes)
        schedule_gpu = self.buffer('steps', schedule.nbytes)
        base = self.buffer('base', 4)
        batch_x = self.buffer('x', min(rows, batch_size) * chunks * 4)
        fired = self.buffer('fired', min(rows, batch_size) * slots * clauses)
        sums = self.buffer('sums', min(rows, batch_size) * slots * 4)
        if feature_major:
            feature_matcher = bank._feature_matcher()
            feature_workspace = feature_matcher.workspace(
                self.buffer, min(rows, batch_size), slots, clauses, chunks)
        selected = self.buffer('selected', rows * 8) if collect else None
        target_gpu, negative_gpu = int(data_gpu) + rows * 4, int(data_gpu) + rows * 8
        async_upload(self, data_gpu, data, cuda=cuda)
        async_upload(self, schedule_gpu, schedule, cuda=cuda)
        cuda.memset_d8(base, 0, 4)
        plans = {}
        max_partial = 4
        for n in set(sizes.tolist()):
            tile = threads = cap = 0
            if not feature_major:
                tile, threads = getattr(bank, "_match_launch", runtime.match_launch)(n, panels, slots)
                cap = min(runtime.max_grid_z, max(1, runtime.partial_bytes // (n * slots * 4)))
                max_partial = max(max_partial, min(panels, cap) * n * slots * 4)
            launch = (bank._feedback_launch(n, chunks, feedback_fn,
                "tc_feedback" if extended else (
                    "tc_feedback_graph_prepared" if prepared_reduce is not None else "tc_feedback_graph"))
                if hasattr(bank, "_feedback_launch") else runtime.feedback_launch(n, chunks))
            if launch.shared_bytes > 48 * 1024:
                feedback_fn.set_attribute(cuda.function_attribute.MAX_DYNAMIC_SHARED_SIZE_BYTES, launch.shared_bytes)
            plans[n] = (tile, threads, cap, launch)
        partial = self.buffer('partial', panels * feedback_slots * 4 if online else max_partial)
        finished = self.buffer('finished', feedback_slots * 4) if online else None
        if online:
            cuda.memset_d8(finished, 0, feedback_slots * 4)
        chunk = 128
        shapes = [tuple(sizes[start:start + chunk].tolist()) for start in range(0, steps, chunk)]
        key = (tuple((name, int(value)) for name, value in sorted(state.items())),
               tuple(int(v) if not isinstance(v, float) else v for v in feedback),
               tuple(sorted((name, int(value[0])) for name, value in self.buffers.items())),
               tuple(sorted(set(shapes))), rows, slots, clauses, chunks, collect, runtime, online, feature_major,
               int(getattr(bank, "fuzzy_updates", 0)), int(getattr(bank, "number_of_features", 0)), feedback_slots,
               id(bank._reduce_fn), id(bank._reduce_tile16_fn), id(prepared_reduce), id(feedback_fn),
               id(bank._bmma_fn), id(bank._imma_fn),
               tuple(sorted((n, tile, threads, launch.threads, launch.shared_bytes)
                            for n, (tile, threads, cap, launch) in plans.items())))
        if key != self.key:
            self.close()
            match = bank._bmma_fn if runtime.matcher == 'bmma' else bank._imma_fn

            def record(shape):
                for offset, n in enumerate(shape):
                    tile, threads, cap, launch = plans[n]
                    if online:
                        self.online_match.prepared_async_call(
                            (panels, feedback_slots, 1), (256, 1, 1), self.stream,
                            state['x'], state['masks'], state['counts'], state['weights'],
                            fired, sums, partial, finished, schedule_gpu, base,
                            offset, clauses, chunks, feedback_slots)
                    else:
                        self.gather.prepared_async_call(
                            ((n * chunks + 255) // 256, 1, 1), (256, 1, 1), self.stream,
                            state['x'], data_gpu, batch_x, n, chunks, schedule_gpu, base, offset)
                    if feature_major:
                        feature_matcher.launch(bank, feature_workspace, batch_x, state['masks'],
                                               state['counts'], state['weights'], fired, sums,
                                               n, slots, False, True, stream=self.stream)
                    elif not online:
                        for done in range(0, panels, cap):
                            group = min(cap, panels - done)
                            args = (batch_x, state['masks'], state['counts'], state['weights'], fired, partial,
                                    n, clauses, slots, chunks, 0, 1, done)
                            if extended:
                                args += (0, 0, 0, bank._scale_dummy)
                            match.prepared_async_call(
                                ((n + tile - 1) // tile, slots, group), (threads, 1, 1), self.stream, *args)
                            reduce_fn, outputs_per_block = bank._reduce_fn, 256
                            # Keep panel-group accumulation and custom reducers intact.
                            if (0 < n * slots <= 2048 and group >= 32
                                    and not getattr(bank, "fuzzy_pattern", False)
                                    and bank._reduce_fn is bank._reduce_default_fn):
                                reduce_fn, outputs_per_block = bank._reduce_tile16_fn, 16
                            if prepared_reduce is not None:
                                prepared_reduce.prepared_async_call(
                                    ((n * slots + 15) // 16, 1, 1), (256, 1, 1), self.stream,
                                    partial, sums, n, slots, group, target_gpu, negative_gpu,
                                    schedule_gpu, base, offset, int(T), int(confidence))
                            else:
                                reduce_fn.prepared_async_call(
                                    ((n * slots + outputs_per_block - 1) // outputs_per_block, 1, 1),
                                    (256, 1, 1), self.stream,
                                    partial, sums, n, slots, group, int(done > 0))
                    if collect:
                        self.collect.prepared_async_call(
                            ((n + 255) // 256, 1, 1), (256, 1, 1), self.stream,
                            sums, target_gpu, negative_gpu, selected, n, slots, 0, schedule_gpu, base, offset)
                    args = (state['ptrs'], state['weights'], state['x'] if online else batch_x, fired, sums,
                            target_gpu, negative_gpu, state['active'], state['literal'], state['included'],
                            n, clauses, slots, chunks, *feedback)
                    if extended:
                        args += (0, int(bank.fuzzy_updates), int(bank.number_of_features),
                                 bank._scale_dummy, 1)
                    args += (state['masks'], state['counts'], -1, -1, schedule_gpu, base,
                             -offset - 1 if extended else offset)
                    feedback_fn.prepared_async_call(
                        launch.grid(clauses, feedback_slots), (launch.threads, 1, 1), self.stream,
                        *args, shared_size=launch.shared_bytes)
                self.advance.prepared_async_call((1, 1, 1), (1, 1, 1), self.stream, base, len(shape))

            try:
                for shape in set(shapes):
                    self.graphs[shape] = CudaGraph.capture(self.stream, lambda shape=shape: record(shape))
                    self.captures += 1
            except (GraphUnavailable, DriverError, cuda.Error) as error:
                self.close()
                self.buffers.clear()
                self.reason = f'capture unavailable: {error}'
                return None
            self.key = key
            self.keepalive = (tuple(state.values()), tuple(self.buffers.values()), bank._scale_dummy if extended else None)
            if feature_major:
                self.keepalive += (feature_matcher,)
        # Never catch/retry an error after the first replay: feedback may have run.
        driver().order_streams(0, int(self.stream.handle))
        self.started = True
        for shape in shapes:
            self.graphs[shape].launch()
            self.replays += 1
        driver().order_streams(int(self.stream.handle), 0)
        self.reason = 'ordered flat feature-major replay' if feature_major else 'ordered flat replay'
        if collect:
            host = np.empty((rows, 2), dtype=np.int32)
            cuda.memcpy_dtoh(host, selected)
            return update_probabilities(host, negatives, T, confidence)
        return dict(update_p_target=None, update_p_not_target=None)


def try_flat_epoch(bank, module, context, cuda, state, feedback, indices, targets,
                   negatives, seeds, batch_size, slots, collect, T, confidence, indexed=False, binary=None):
    mode = os.getenv('TMU_TENSOR_GRAPH', 'auto').strip().lower()
    if mode not in {'auto', 'on', 'off'}:
        raise ValueError('Tensor graph mode must be auto, off, or on')
    runtime = getattr(bank, '_runtime', None)
    if (mode == 'off' or not len(indices) or bank._profile_enabled
            or getattr(bank, 'fuzzy_pattern', False) or runtime is None
            or runtime.matcher not in {'bmma', 'imma'}):
        return None
    packed = getattr(bank, "tensor_matcher", "auto") == "clause_packed"
    if mode == 'auto' and not packed and (len(seeds) < 256 or indexed):
        return None
    runner = getattr(bank, '_flat_epoch_graph', None)
    try:
        if runner is None:
            runner = FlatEpochGraph(cuda, module, binary)
            bank._flat_epoch_graph = runner
        return runner.run(bank, state, feedback, indices, targets, negatives, seeds,
                          batch_size, slots, collect, T, confidence, context)
    except cuda.MemoryError:
        # Allocation/capture preparation can fall back. Once calibration or
        # live replay begins, propagate errors instead of retrying the context.
        if runner is not None:
            if runner.started:
                raise
            runner.close()
            runner.buffers.clear()
        return None


class UpdateSums:
    """Collect two integer scores per sample without a per-batch host barrier."""
    def __init__(self, bank, module, cuda, rows):
        self.cuda = cuda
        self.rows = rows
        self.device = bank._tc_buf('update_selected_sums', max(4, rows * 8))
        self.kernel = module.get_function('tc_collect_update_sums')
        self.kernel.prepare('PPPPiiiPPi')

    def record(self, sums, targets, negatives, n, slots, start):
        self.kernel.prepared_call(
            ((n + 255) // 256, 1, 1), (256, 1, 1), sums, targets, negatives,
            self.device, n, slots, start, 0, 0, 0)

    def finish(self, negatives, T, confidence):
        host = np.empty((self.rows, 2), dtype=np.int32)
        if self.rows:
            self.cuda.memcpy_dtoh(host, self.device)
        return update_probabilities(host, negatives, T, confidence)
