"""Ordered resident GPU regression epochs and bounded CUDA graph replay."""
import os
import statistics

import numpy as np
from tmu.clause_bank.tensor_lifetime import async_upload

from tmu.clause_bank.tensor_graph import CudaGraph, CooperativeKernel, DriverError, GraphUnavailable, driver


class RegressionEpoch:
    def __init__(self, cuda, module, binary=None):
        self.cuda = cuda
        self.stream = cuda.Stream()
        self.buffers = {}
        self.graphs = {}
        self.key = None
        self.replays = 0
        self.captures = 0
        self.binary = binary
        self.module = module
        self.resident_resources = {}
        self.resident_choices = {}
        self.resident_replays = 0
        self.resident_calibrations = 0
        self.resident_plan = None
        self.cooperative = {}
        self.cooperative_replays = 0
        self.small_replays = 0
        self.small = {}
        self.max_registers = cuda.Context.get_device().get_attribute(
            cuda.device_attribute.MAX_REGISTERS_PER_BLOCK)
        for capacity in (1, 2, 4):
            for per_thread in (1, 2):
                suffix = '' if per_thread == 1 else 'x2'
                fn = module.get_function('tc_regression_small' + str(capacity) + suffix)
                fn.prepare('P' * 8 + 'i' * 8 + 'If')
                self.small[capacity, per_thread] = fn
        self.feedback = module.get_function("tc_regression_feedback")
        self.feedback.prepare("P" * 16 + "i" * 6 + "f" + "i" * 3 + "I")
        self.cpu_plan = module.get_function("tc_regression_cpu_plan")
        self.cpu_plan.prepare("P" * 16 + "i" * 9 + "If")
        self.cpu_apply = module.get_function("tc_regression_cpu_apply")
        self.cpu_apply.prepare("P" * 12 + "i" * 7 + "I")
        self.cpu_fused = {}
        self.cpu_fused_replays = 0
        for capacity in (1, 2, 4):
            fn = module.get_function('tc_regression_cpu_fused' + str(capacity))
            fn.prepare('P' * 8 + 'i' * 8 + 'If')
            self.cpu_fused[capacity] = fn
        self.feedback_static_shared = self.feedback.get_attribute(
            cuda.function_attribute.SHARED_SIZE_BYTES)
        self.mask_weights = module.get_function("tc_regression_weights")
        self.mask_weights.prepare("PPPi")
        self.cpu_mask_weights = module.get_function('tc_regression_cpu_weights')
        self.cpu_mask_weights.prepare('PPPi')
        self.online_match = module.get_function("tc_flat_online_match")
        self.online_match.prepare("PPPPPPPPPPiiii")
        self.gather = module.get_function("tc_flat_graph_gather")
        self.gather.prepare("PPPiiPPi")
        self.advance = module.get_function("tc_graph_advance")
        self.advance.prepare("Pi")

    def close(self):
        for graph in self.graphs.values():
            graph.close()
        self.graphs.clear()
        self.key = None
        self.keepalive = ()

    def buffer(self, name, size):
        size = max(4, int(size))
        old = self.buffers.get(name)
        if old is None or old[1] < size:
            replacement = (self.cuda.mem_alloc(size), size)
            if old is not None:
                from tmu.clause_bank.tensor_lifetime import retain_until_complete
                retain_until_complete(self, old[0], cuda=self.cuda)
            self.close()
            self.buffers[name] = replacement
        return self.buffers[name][0]

    def run(self, bank, encoded, targets, weights, active, literal, indices,
            T, weighted, batch_size, weight_owner=None, feedback_rng='parallel'):
        from tmu.clause_bank.clause_bank_tensor_core import _CTX
        cuda = self.cuda
        rows = len(indices)
        clauses = int(bank.number_of_clauses)
        chunks = int(bank.number_of_ta_chunks)
        bits = int(bank.number_of_state_bits_ta)
        steps = (rows + batch_size - 1) // batch_size
        starts = np.arange(steps, dtype=np.int32) * batch_size
        sizes = np.minimum(batch_size, rows - starts)
        schedule = np.zeros((steps, 8), dtype=np.int32)
        schedule[:, 0], schedule[:, 1], schedule[:, 5] = starts, sizes, 1
        if batch_size == 1:
            schedule[:, 2], schedule[:, 6] = indices, 1
        uploads = dict(active=active, literal=literal,
                       indices=indices, targets=targets,
                       steps=schedule,
                       ptrs=np.array([int(bank._ta_gpu)], dtype=np.uint64))
        if feedback_rng == 'parallel':
            # Parallel feedback uses one key per original sample. The CPU
            # compatible stream is independent and leaves bank.rng untouched.
            uploads['seeds'] = bank.rng.randint(
                1, 2**31 - 1, size=rows).astype(np.uint32)
        if weight_owner is None:
            uploads['weights'] = weights
        buffers = {name: self.buffer(name, value.nbytes) for name, value in uploads.items()}
        if feedback_rng == 'cpu':
            pcg_state = getattr(bank, '_regression_pcg_gpu', None)
            if pcg_state is None:
                pcg_state = cuda.mem_alloc(8)
                async_upload(self, pcg_state,
                             np.array([bank._regression_pcg_state], dtype=np.uint64), cuda=cuda)
                bank._regression_pcg_gpu = pcg_state
            buffers['pcg_state'] = pcg_state
        if weight_owner is not None:
            buffers['weights'] = weight_owner.prepare()
        x = bank._upload_x(encoded)
        if feedback_rng == 'cpu' and batch_size == 1:
            mode = os.getenv('TMU_REGRESSION_CPU_FUSED', 'auto').strip().lower()
            if mode not in {'auto', 'on', 'off'}:
                raise ValueError('TMU_REGRESSION_CPU_FUSED must be auto, on, or off')
            if mode != 'off':
                if self.run_cpu_fused(bank, buffers, uploads, x, rows, T, weighted):
                    if weight_owner is None:
                        cuda.memcpy_dtoh(weights, buffers['weights'])
                    elif weighted:
                        weight_owner.trained()
                    return
        n = min(rows, batch_size)
        panels = (clauses + 7) // 8
        for name, size in dict(base=4, score_weights=clauses * 4,
                               masks=clauses * chunks * 4, counts=clauses * 4,
                               included=clauses * 4, fired=clauses * n,
                               sums=n * 4, x=n * chunks * 4,
                               partial=panels * n * 4, finished=4).items():
            buffers[name] = self.buffer(name, size)
        if feedback_rng == 'cpu':
            for name, size in dict(cpu_decisions=clauses * 4,
                                   cpu_includes=clauses * 4,
                                   cpu_feedback=clauses * chunks * 4).items():
                buffers[name] = self.buffer(name, size)
        for name, value in uploads.items():
            async_upload(self, buffers[name], value, cuda=cuda)
        cuda.memset_d8(buffers['base'], 0, 4)
        cuda.memset_d8(buffers['finished'], 0, 4)
        bank._extract(buffers['ptrs'], buffers['literal'], buffers['masks'],
                      buffers['counts'], buffers['included'], 1, 1)
        weight_mask = self.cpu_mask_weights if feedback_rng == 'cpu' else self.mask_weights
        weight_mask.prepared_call(((clauses + 255) // 256, 1, 1),
                (256, 1, 1), buffers['weights'], buffers['active'],
                buffers['score_weights'], clauses)
        max_shared = max(8, n * 4)
        if max_shared + self.feedback_static_shared > 48 * 1024:
            self.feedback.set_attribute(cuda.function_attribute.MAX_DYNAMIC_SHARED_SIZE_BYTES, max_shared)
        mode = os.getenv('TMU_TENSOR_GRAPH', 'auto').strip().lower()
        if mode not in {'auto', 'on', 'off'}:
            raise ValueError('Tensor graph mode must be auto, off, or on')
        use_graph = mode != 'off' and (mode == 'on' or steps >= 16)
        shapes = [tuple(sizes[start:start + 128].tolist()) for start in range(0, steps, 128)]
        # Resolve CUDA resource queries before graph capture. Captured launches
        # are immutable and must be rebuilt when their calculated shape changes.
        plans = {}
        for count in set(sizes.tolist()):
            tile, threads = bank._match_launch(count, panels, 1)
            launch = bank._feedback_launch(count, chunks, self.feedback, "tc_regression_feedback")
            plans[count] = tile, threads, launch
        key = (tuple(sorted((name, int(value)) for name, value in buffers.items())),
               int(bank._ta_gpu), int(x), rows, clauses, chunks, bits, int(T),
               bool(weighted), batch_size, float(bank.s), int(bank._filter),
               int(bank.boost_true_positive_feedback), int(bank.max_included_literals),
               tuple(sorted(set(shapes))), bank._runtime,
               id(self.feedback), id(bank._bmma_fn), id(bank._imma_fn),
               tuple(sorted((count, tile, threads, launch.threads, launch.shared_bytes)
                            for count, (tile, threads, launch) in plans.items())))
        if feedback_rng == 'parallel' and batch_size == 1 and self.run_cooperative(bank, buffers, x, rows, T, weighted):
            if weight_owner is None:
                cuda.memcpy_dtoh(weights, buffers['weights'])
            elif weighted:
                weight_owner.trained()
            return
        match = bank._bmma_fn if bank._runtime.matcher == 'bmma' else bank._imma_fn

        def record(shape):
            for offset, count in enumerate(shape):
                if batch_size == 1:
                    self.online_match.prepared_async_call((panels, 1, 1), (256, 1, 1), self.stream,
                        x, buffers['masks'], buffers['counts'], buffers['score_weights'],
                        buffers['fired'], buffers['sums'], buffers['partial'], buffers['finished'],
                        buffers['steps'], buffers['base'], offset, clauses, chunks, 1)
                else:
                    self.gather.prepared_async_call(((count * chunks + 255) // 256, 1, 1),
                        (256, 1, 1), self.stream, x, buffers['indices'], buffers['x'],
                        count, chunks, buffers['steps'], buffers['base'], offset)
                    tile, threads, _launch = plans[count]
                    # Bound grid Z, preserving int32 accumulation across groups.
                    cap = bank._runtime.max_grid_z
                    for done in range(0, panels, cap):
                        group = min(cap, panels - done)
                        match.prepared_async_call(((count + tile - 1) // tile, 1, group),
                            (threads, 1, 1), self.stream, buffers['x'], buffers['masks'],
                            buffers['counts'], buffers['score_weights'], buffers['fired'],
                            buffers['partial'], count, clauses, 1, chunks, 0, 1, done)
                        bank._reduce_fn.prepared_async_call(((count + 255) // 256, 1, 1),
                            (256, 1, 1), self.stream, buffers['partial'], buffers['sums'],
                            count, 1, group, int(done > 0))
                if feedback_rng == 'cpu':
                    for sample in range(count):
                        self.cpu_plan.prepared_async_call((1, 1, 1), (1, 1, 1), self.stream,
                            buffers['pcg_state'], bank._ta_gpu, buffers['weights'],
                            buffers['score_weights'], x, buffers['fired'], buffers['sums'],
                            buffers['targets'], buffers['indices'], buffers['active'],
                            buffers['literal'], buffers['cpu_decisions'], buffers['cpu_includes'],
                            buffers['cpu_feedback'], buffers['steps'], buffers['base'],
                            offset, sample, count, clauses, chunks, bits, int(T),
                            int(bank.number_of_literals), int(weighted), int(bank._filter),
                            float(bank.s))
                        self.cpu_apply.prepared_async_call(((clauses + 127) // 128, 1, 1),
                            (128, 1, 1), self.stream, bank._ta_gpu, x, buffers['indices'],
                            buffers['literal'], buffers['masks'], buffers['counts'],
                            buffers['included'], buffers['cpu_decisions'], buffers['cpu_includes'],
                            buffers['cpu_feedback'], buffers['steps'], buffers['base'],
                            offset, sample, clauses, chunks, bits,
                            int(bank.boost_true_positive_feedback),
                            int(bank.max_included_literals), int(bank._filter))
                else:
                    _tile, _threads, launch = plans[count]
                    self.feedback.prepared_async_call((clauses, 1, 1), (launch.threads, 1, 1), self.stream,
                        bank._ta_gpu, buffers['weights'], buffers['score_weights'], x,
                        buffers['fired'], buffers['sums'], buffers['targets'], buffers['indices'],
                        buffers['active'], buffers['literal'], buffers['masks'], buffers['counts'],
                        buffers['included'], buffers['steps'], buffers['base'], buffers['seeds'],
                        offset, count, clauses, chunks, bits, int(T), 1.0 / float(bank.s),
                        int(bank.boost_true_positive_feedback), int(bank.max_included_literals),
                        int(weighted), int(bank._filter), shared_size=max(8, count * 4))
            self.advance.prepared_async_call((1, 1, 1), (1, 1, 1), self.stream,
                                            buffers['base'], len(shape))

        if use_graph and self.key != key:
            self.close()
            try:
                for shape in set(shapes):
                    self.graphs[shape] = CudaGraph.capture(self.stream, lambda shape=shape: record(shape))
                    self.captures += 1
            except (GraphUnavailable, DriverError, cuda.Error):
                self.close()
                use_graph = False
            else:
                self.key = key
                self.keepalive = (encoded, bank._ta_gpu, tuple(buffers.values()))
        # Staging/extraction runs on the default stream; graph replay uses
        # a private capture stream. Express both dependencies on the GPU.
        driver().order_streams(0, int(self.stream.handle))
        for shape in shapes:
            if use_graph:
                self.graphs[shape].launch()
                self.replays += 1
            else:
                record(shape)
        driver().order_streams(int(self.stream.handle), 0)
        if weight_owner is None:
            cuda.memcpy_dtoh(weights, buffers['weights'])
        elif weighted:
            weight_owner.trained()

    def run_cpu_fused(self, bank, buffers, uploads, x, rows, T, weighted):
        clauses = int(bank.number_of_clauses)
        chunks = int(bank.number_of_ta_chunks)
        if (int(bank.number_of_state_bits_ta) != 8 or clauses > 1024 or
                chunks > 4 or rows > 1024):
            return False
        threads = ((clauses + 31) // 32) * 32
        if threads > bank._runtime.max_threads_per_block:
            return False
        capacity = next(value for value in (1, 2, 4) if chunks <= value)
        fn = self.cpu_fused[capacity]
        registers_per_warp = ((fn.num_regs * 32 + 255) // 256) * 256
        if (threads // 32) * registers_per_warp > self.max_registers:
            return False
        for name in ('active', 'literal', 'indices', 'targets'):
            async_upload(self, buffers[name], uploads[name], cuda=self.cuda)
        if 'weights' in uploads:
            async_upload(self, buffers['weights'], uploads['weights'], cuda=self.cuda)
        fn.prepared_call((1, 1, 1), (threads, 1, 1),
                         bank._ta_gpu, buffers['weights'], x, buffers['indices'],
                         buffers['targets'], buffers['active'], buffers['literal'],
                         buffers['pcg_state'], rows, clauses, chunks, int(T),
                         int(bank.number_of_literals),
                         int(bank.boost_true_positive_feedback),
                         int(bank.max_included_literals), int(weighted),
                         int(bank._filter), float(bank.s))
        self.cpu_fused_replays += 1
        return True

    def run_small(self, bank, buffers, x, rows, T, weighted):
        clauses, chunks = int(bank.number_of_clauses), int(bank.number_of_ta_chunks)
        bits = int(bank.number_of_state_bits_ta)
        max_threads = min(1024, bank._runtime.max_threads_per_block)
        per_thread = 1 if clauses <= max_threads else 2
        threads = ((clauses + per_thread * 32 - 1) // (per_thread * 32)) * 32
        if bits == 8 and clauses <= max_threads * 2 and chunks <= 4:
            capacity = next(value for value in (1, 2, 4) if chunks <= value)
            fn = self.small[capacity, per_thread]
            if threads * fn.num_regs <= self.max_registers:
                args = (bank._ta_gpu, buffers['weights'], x, buffers['indices'],
                        buffers['targets'], buffers['seeds'], buffers['active'], buffers['literal'])
                for start in range(0, rows, 4096):
                    fn.prepared_call((1, 1, 1), (threads, 1, 1), *args,
                        start, min(4096, rows - start), clauses, chunks, int(T),
                        int(bank.boost_true_positive_feedback), int(bank.max_included_literals),
                        int(weighted), int(bank._filter), 1.0 / float(bank.s))
                    self.small_replays += 1
                return True
        return False

    def _resident_candidates(self, bank):
        """Return at most three resource-checked cached-state launch plans."""
        if (self.binary is None or int(bank.number_of_state_bits_ta) != 8
                or not 0 < int(bank.number_of_ta_chunks) <= 64
                or self.max_registers <= 0):
            return ()
        chunks, clauses = int(bank.number_of_ta_chunks), int(bank.number_of_clauses)
        if chunks <= 8:
            specs = ((8, 1, 512), (8, 1, 256), (4, 2, 256))
        elif chunks <= 16:
            specs = ((16, 1, 256), (8, 2, 256), (16, 1, 512))
        elif chunks <= 32:
            specs = ((16, 2, 256), (8, 4, 256), (16, 2, 512))
        elif chunks <= 56:
            specs = ((16, 4, 256), (8, 7, 256), (8, 7, 128))
        else:
            specs = ((16, 4, 256), (8, 8, 256), (8, 8, 128))
        plans = []
        for group, words, threads in specs:
            name = f'tc_regression_resident{group}w{words}'
            key = name, threads
            if key not in self.resident_resources:
                fn = self.module.get_function(name)
                kernel = CooperativeKernel(self.binary, name, 'P' * 9 + 'i' * 8 + 'If')
                allowed = (threads <= bank._runtime.max_threads_per_block
                           and threads <= fn.get_attribute(self.cuda.function_attribute.MAX_THREADS_PER_BLOCK)
                           and threads * fn.num_regs <= self.max_registers
                           and kernel.supported())
                occupancy = kernel.active_blocks(threads) if allowed else 0
                self.resident_resources[key] = kernel, occupancy
            kernel, occupancy = self.resident_resources[key]
            blocks = (clauses + threads // group - 1) // (threads // group)
            if blocks <= occupancy * bank._runtime.multiprocessor_count:
                plans.append((name, threads, blocks, kernel))
        return tuple(plans)

    @staticmethod
    def _resident_arguments(bank, buffers, x, partial, ta=None, weights=None):
        return (bank._ta_gpu if ta is None else ta,
                buffers['weights'] if weights is None else weights,
                x, buffers['indices'], buffers['targets'], buffers['seeds'],
                buffers['active'], buffers['literal'], partial)

    @staticmethod
    def _resident_launch(plan, pointers, bank, start, rows, T, weighted):
        _name, threads, blocks, kernel = plan
        kernel.launch((blocks, 1, 1), (threads, 1, 1), (*pointers, int(start), int(rows),
            int(bank.number_of_clauses), int(bank.number_of_ta_chunks), int(T),
            int(bank.boost_true_positive_feedback), int(bank.max_included_literals),
            int(weighted), int(bank._filter), 1.0 / float(bank.s)))

    def _calibrate_resident(self, bank, buffers, x, rows, T, weighted, plans):
        """Only independent TA/weight/partial copies learn during calibration."""
        cuda = self.cuda
        ta_bytes, weight_bytes = bank.clause_bank.nbytes, int(bank.number_of_clauses) * 4
        # Allocate every writable pointer before issuing any calibration work.
        ta_copy = cuda.mem_alloc(max(4, ta_bytes))
        weight_copy = cuda.mem_alloc(max(4, weight_bytes))
        partial_copy = cuda.mem_alloc(max(plan[2] for plan in plans) * 8)
        pointers = self._resident_arguments(bank, buffers, x, partial_copy, ta_copy, weight_copy)
        timings = {plan[:3]: [] for plan in plans}
        start_event, stop_event = cuda.Event(), cuda.Event()
        # Warm every launch on copies before timing. Lazy CUDA function loading
        # and the first driver call must not bias one short candidate sample.
        for plan in plans:
            cuda.memcpy_dtod(ta_copy, bank._ta_gpu, ta_bytes)
            cuda.memcpy_dtod(weight_copy, buffers['weights'], weight_bytes)
            self._resident_launch(plan, pointers, bank, 0, min(8, rows), T, weighted)
            stop_event.record()
            stop_event.synchronize()
        # Reset both state copies for each timed pass, including after warmup.
        # Two short passes reduce order effects without a long initial fit.
        for trial in range(2):
            for plan in plans if not trial else tuple(reversed(plans)):
                cuda.memcpy_dtod(ta_copy, bank._ta_gpu, ta_bytes)
                cuda.memcpy_dtod(weight_copy, buffers['weights'], weight_bytes)
                start_event.record()
                self._resident_launch(plan, pointers, bank, 0, min(32, rows), T, weighted)
                stop_event.record()
                stop_event.synchronize()
                timings[plan[:3]].append(float(start_event.time_till(stop_event)))
        measured = {key: statistics.median(values) for key, values in timings.items()}
        incumbent = plans[0]
        winner = min(plans, key=lambda plan: measured[plan[:3]])
        if measured[winner[:3]] >= measured[incumbent[:3]] * 0.95:
            winner = incumbent
        self.resident_calibrations += 1
        return winner

    def run_resident(self, bank, buffers, x, rows, T, weighted):
        mode = os.getenv('TMU_TENSOR_TUNE', 'auto').strip().lower()
        if mode not in {'auto', 'on', 'off'}:
            raise ValueError('Tensor tuning mode must be auto, off, or on')
        # Eligibility and allocation failures happen before live feedback.
        try:
            plans = self._resident_candidates(bank)
        except (GraphUnavailable, DriverError, self.cuda.Error):
            return False
        if not plans:
            return False
        runtime = bank._runtime
        key = (int(bank.number_of_clauses), int(bank.number_of_ta_chunks),
               int(bank.number_of_state_bits_ta), int(T), bool(weighted),
               float(bank.s), int(bank.boost_true_positive_feedback),
               int(bank.max_included_literals), int(bank._filter),
               runtime.compute_capability, runtime.multiprocessor_count,
               runtime.max_threads_per_block, int(self.max_registers), mode,
               tuple(plan[:3] for plan in plans))
        plan = self.resident_choices.get(key)
        if plan is None:
            plan = plans[0]
            # Wide-bank initial feedback poorly predicts trained-epoch cost.
            # Keep the measured first eligible plan in auto mode; explicit
            # tuning remains available for other devices and workloads.
            tune = mode == 'on'
            if len(plans) > 1 and tune:
                try:
                    plan = self._calibrate_resident(bank, buffers, x, rows, T, weighted, plans)
                except (MemoryError, self.cuda.MemoryError):
                    # No live pointer was modified. The deterministic first
                    # eligible plan remains safe under VRAM pressure.
                    plan = plans[0]
            self.resident_choices[key] = plan
        self.resident_plan = plan[:3]
        try:
            partial = self.buffer('resident_partial', plan[2] * 8)
        except self.cuda.MemoryError:
            return False
        pointers = self._resident_arguments(bank, buffers, x, partial)
        limit = min(4096, max(1, (4096 * 2000 * 49) // max(1,
            int(bank.number_of_clauses) * int(bank.number_of_ta_chunks))))
        # Never retry a launched kernel: live learning may already have run.
        for start in range(0, rows, limit):
            self._resident_launch(plan, pointers, bank, start, min(limit, rows - start), T, weighted)
            self.resident_replays += 1
        return True

    def run_cooperative(self, bank, buffers, x, rows, T, weighted):
        mode = os.getenv('TMU_TENSOR_PERSISTENT', 'auto').strip().lower()
        if mode not in {'auto', 'on', 'off'}:
            raise ValueError('Tensor persistent mode must be auto, off, or on')
        if mode == 'off' or (mode == 'auto' and rows < 256):
            return False
        clauses, chunks = int(bank.number_of_clauses), int(bank.number_of_ta_chunks)
        bits = int(bank.number_of_state_bits_ta)
        if self.run_small(bank, buffers, x, rows, T, weighted):
            return True
        if self.run_resident(bank, buffers, x, rows, T, weighted):
            return True
        if self.binary is None:
            return False
        name = 'tc_regression_online8' if bits == 8 else 'tc_regression_online'
        panels = (clauses + 7) // 8
        # Failures before a launch are safe to fall back to graph replay.
        try:
            if name not in self.cooperative:
                self.cooperative[name] = CooperativeKernel(self.binary, name, 'P' * 13 + 'i' * 9 + 'If')
            kernel = self.cooperative[name]
            if not kernel.supported() or panels > kernel.active_blocks(256) * bank._runtime.multiprocessor_count:
                return False
        except (GraphUnavailable, DriverError, self.cuda.Error):
            return False
        args = (bank._ta_gpu, buffers['weights'], x, buffers['indices'],
                buffers['targets'], buffers['seeds'], buffers['active'],
                buffers['literal'], buffers['masks'], buffers['counts'],
                buffers['included'], buffers['partial'], buffers['sums'])
        limit = min(4096, max(1, (4096 * 2000 * 49) // max(1, clauses * chunks)))
        for start in range(0, rows, limit):
            kernel.launch((panels, 1, 1), (256, 1, 1), (*args, start,
                min(limit, rows - start), clauses, chunks, bits, int(T),
                int(bank.boost_true_positive_feedback), int(bank.max_included_literals),
                int(weighted), int(bank._filter), 1.0 / float(bank.s)))
            self.cooperative_replays += 1
        return True


def validate_encoded(bank, encoded_X):
    shape = getattr(encoded_X, 'shape', ())
    if len(shape) != 2 or shape[1] != bank.number_of_ta_chunks:
        raise ValueError('encoded_X must contain packed rows with one word per TA chunk')
    if np.dtype(getattr(encoded_X, 'dtype', None)) != np.dtype(np.uint32):
        raise ValueError('encoded_X must have dtype uint32')
    if len(encoded_X) > np.iinfo(np.int32).max:
        raise ValueError('too many encoded rows for regression sample indices')


def fit_regression(bank, encoded_X, encoded_Y, weights, clause_active,
                   literal_active, sample_order, T, weighted_clauses, batch_size,
                   weight_owner=None, feedback_rng='parallel'):
    from tmu.clause_bank import clause_bank_tensor_core as backend
    from tmu.clause_bank.clause_bank_tensor_core import _ensure_context, _tc_module, cuda
    bank._require_imma()
    _ensure_context()
    if (not isinstance(T, (int, np.integer)) or isinstance(T, (bool, np.bool_))
            or not 0 < T <= np.iinfo(np.int32).max):
        raise ValueError('T must be a positive int32 integer for regression')
    if (not isinstance(batch_size, (int, np.integer)) or isinstance(batch_size, (bool, np.bool_))
            or not 0 < batch_size <= np.iinfo(np.int32).max):
        raise ValueError('batch_size must be a positive int32 integer')
    if feedback_rng not in ('parallel', 'cpu'):
        raise ValueError('feedback_rng must be parallel or cpu')
    if feedback_rng == 'cpu' and bank.s <= 1.0 and bank.boost_true_positive_feedback != 1:
        raise ValueError('CPU-compatible feedback RNG requires boost with s <= 1')
    validate_encoded(bank, encoded_X)
    if (not isinstance(weights, np.ndarray) or weights.dtype != np.int32
            or weights.shape != (bank.number_of_clauses,)
            or not weights.flags.c_contiguous or not weights.flags.aligned
            or not weights.flags.writeable):
        raise ValueError('weights must be a writable, contiguous, aligned int32 vector with one entry per clause')
    raw_indices = np.asarray(sample_order)
    if raw_indices.ndim == 1 and not raw_indices.size:
        raw_indices = np.empty(0, dtype=np.int32)
    if (raw_indices.ndim != 1 or raw_indices.dtype.kind not in 'iu'
            or raw_indices.size > np.iinfo(np.int32).max
            or np.any(raw_indices < 0) or np.any(raw_indices >= len(encoded_X))):
        raise ValueError('sample_order must contain valid integer encoded row indices')
    targets = np.ascontiguousarray(encoded_Y, dtype=np.int32)
    indices = np.ascontiguousarray(raw_indices, dtype=np.int32)
    active = np.ascontiguousarray(clause_active, dtype=np.int32)
    literal = np.ascontiguousarray(literal_active, dtype=np.uint32)
    if targets.shape != (len(encoded_X),):
        raise ValueError('encoded_Y must have one target per encoded row')
    if active.shape != weights.shape or literal.shape != (bank.number_of_ta_chunks,):
        raise ValueError('regression dropout masks have incompatible shapes')
    if not len(indices):
        return
    if feedback_rng == 'cpu' and not hasattr(bank, '_regression_pcg_state'):
        bank._regression_pcg_state = int(bank.seed) if bank.seed is not None else 0xcafef00dd15ea5e5
    if feedback_rng == 'cpu' and bank._regression_pcg_state == 0 and bank.s > 1.0:
        raise ValueError('CPU-compatible feedback RNG cannot use seed 0 with s > 1')
    bank._push()
    runner = bank._tc_scratch.get('regression_epoch')
    if runner is None:
        runner = RegressionEpoch(cuda, _tc_module(), backend._TC_BINARY)
        bank._tc_scratch['regression_epoch'] = runner
    # Shared decision words use four bytes each. Preserve the caller's frozen
    # batch exactly rather than silently splitting it into different snapshots.
    shared_bytes = max(8, min(int(batch_size), len(indices)) * 4) + runner.feedback_static_shared
    if shared_bytes > bank._runtime.shared_memory_per_block:
        raise ValueError('regression batch_size exceeds available GPU feedback shared memory')
    try:
        runner.run(bank, encoded_X, targets, weights, active, literal, indices,
                   int(T), bool(weighted_clauses), int(batch_size), weight_owner,
                   feedback_rng=feedback_rng)
    finally:
        if hasattr(encoded_X, '_allocation'):
            from tmu.clause_bank.tensor_lifetime import retain_until_complete
            retain_until_complete(bank, encoded_X, cuda=cuda)
    bank._host_valid = False
    bank._prediction_generation = getattr(bank, '_prediction_generation', 0) + 1
