"""Reference-style asynchronous epochs over TMU's existing device clause banks.

Cached signed votes are indexed by original example, never shuffled position.
The caches and cuRAND state persist across epochs and checkpoints; changes to
inputs, masks or externally editable state rebuild votes before further learning.
"""
from pathlib import Path
import hashlib
import os
import numpy as np


def _required_vote_bytes(max_weight, weights):
    if max_weight is None or max_weight > 32767:
        return 4
    lower = min(-max_weight, int(weights.min()))
    upper = max(max_weight, int(weights.max()))
    if lower >= -128 and upper <= 127:
        return 1
    return 2 if lower >= -32768 and upper <= 32767 else 4


def _literal_rng_bound(threshold):
    """Exclusive bound on the raw XORWOW words accepted by curand_uniform."""
    lo, hi = 0, 1 << 32
    while lo < hi:
        mid = (lo + hi) // 2
        # Scaling by a power of two is exact, including with CUDA's fused add.
        uniform = np.float32(float(np.float32(mid)) * 2.**-32 + 2.**-33)
        if float(uniform) <= threshold:
            lo = mid + 1
        else:
            hi = mid
    return lo


def _weight_signature(weights):
    return hashlib.blake2b(np.ascontiguousarray(weights, dtype=np.int32).tobytes(), digest_size=16).digest()


def validate_schedule(rows, targets, n_rows, class_ids, regression=False):
    rows, targets = np.asarray(rows), np.asarray(targets)
    if (rows.ndim != 1 or targets.shape != rows.shape or
            (rows.size and rows.dtype.kind not in 'iu') or
            (targets.size and targets.dtype.kind not in 'iu')):
        raise ValueError('Async rows and targets must be equally sized integer vectors')
    if np.any(rows < 0) or np.any(rows >= n_rows) or np.any(rows > np.iinfo(np.int32).max):
        raise ValueError('Async sample index out of range')
    if not regression and not np.all(np.isin(targets, class_ids)):
        raise ValueError('Async target is not a class in the model')
    return np.ascontiguousarray(rows, dtype=np.int32), np.ascontiguousarray(targets, dtype=np.int32)


class AsyncEpoch:
    """Own one geometry's persistent cache, RNG and reusable device buffers."""

    def __init__(self, spec, seed):
        self.spec = tuple(spec)
        self.seed = int(seed)
        owners = self.spec[0] * self.spec[1]
        self.threads = 32 if owners <= 32 else 64 if owners <= 64 else 128
        self.blocks = (owners + self.threads - 1) // self.threads
        self.cache_key = None
        self.buffers = {}
        self._ready = False
        self._transposed = True
        self._vote_row_major = True
        self._vote_bytes = None
        self._snapshot = None
        self.cache_rebuilds = 0
        self.grouped = False

    def ensure(self):
        config = getattr(self, '_learning_config', None)
        vote_format = (self._vote_row_major, getattr(self, '_requested_vote_bytes', self._vote_bytes) or 4)
        unroll_rng = getattr(self, '_unroll_rng', False)
        integer_rng = getattr(self, '_integer_rng', True)
        grouped = getattr(self, 'grouped', False)
        slots, clauses, chunks, bits, literals, regression = self.spec
        if grouped and (regression or self.blocks * self.threads < slots * clauses):
            raise ValueError("hybrid classification needs a distinct CUDA thread for every clause")
        variant = vote_format, unroll_rng, integer_rng, grouped
        if (self._ready and self._compiled_config == config
                and self._compiled_variant == variant):
            return
        was_ready = self._ready
        import pycuda.driver as cuda
        from pycuda.compiler import compile as compile_cuda
        self.cuda = cuda
        defines = dict(CLASSES=slots, CLAUSES=clauses, CHUNKS=chunks,
                       STATE_BITS=bits, LITERALS=literals, REGRESSION=int(regression),
                       TMU_ASYNC_ROW_MAJOR_VOTES=int(vote_format[0]),
                       TMU_ASYNC_VOTE_BYTES=vote_format[1],
                       TMU_ASYNC_UNROLL_RNG=int(unroll_rng),
                       TMU_ASYNC_TA_STRIDE=clauses if getattr(self, '_transposed', True) else 1)
        if grouped:
            defines['TMU_ASYNC_GROUP_TILE'] = 8
        if config is not None:
            defines.update(TMU_ASYNC_T=config[0], TMU_ASYNC_INV_S=repr(config[1]),
                           TMU_ASYNC_BOOST=config[2], TMU_ASYNC_FULL_LITERALS=int(config[3]),
                           TMU_ASYNC_ALL_CLAUSES=int(config[4]), TMU_ASYNC_FULL_BUDGET=int(config[5]),
                           TMU_ASYNC_DIAGNOSTICS=int(config[6]))
            if integer_rng:
                defines['TMU_ASYNC_LITERAL_RNG_BOUND'] = f'{_literal_rng_bound(config[1])}ull'
        source = '\n'.join(f'#define {key} {value}' for key, value in defines.items())
        source += '\n' + Path(__file__).with_name('cuda').joinpath('tensor_async.cu').read_text()
        binary = compile_cuda(source, no_extern_c=True)
        if getattr(self, '_graph', None) is not None:
            self._discard_graph()
        self.module = cuda.module_from_buffer(binary)
        self.update = self.module.get_function('async_update')
        self.update.prepare('P' * 11 + 'i' * 4 + 'd' + 'i' * 4 + 'f' * 2 + 'i' * 3)
        self.initialize = self.module.get_function('async_cache_init')
        self.initialize.prepare('P' * 7 + 'i')
        self.widen_votes = self.module.get_function('async_widen_votes')
        self.widen_votes.prepare('PPQi')
        if getattr(self, '_transposed', True):
            self.to_shadow = self.module.get_function('async_to_shadow')
            self.to_shadow.prepare('PP')
            self.from_shadow = self.module.get_function('async_from_shadow')
            self.from_shadow.prepare('PP')
        seed = self.module.get_function('async_seed')
        seed.prepare('PQi')
        if not was_ready:
            runtime = getattr(self, '_launch_runtime', None)
            owners = slots * clauses
            default_threads = 32 if owners <= 32 else 64 if owners <= 64 else 128
            default_grid = (owners + default_threads - 1) // default_threads, default_threads
            if (runtime is not None and self._snapshot is None
                    and (self.blocks, self.threads) == default_grid
                    and getattr(self, '_adapt_launch', True)):
                from tmu.clause_bank.tensor_launch import LaunchPolicy
                policy = LaunchPolicy(runtime, binary)
                plan = policy.independent('async_update', self.update, owners, preferred=128,
                                          allowed=(32, 64, 128))
                self.blocks, self.threads = plan.blocks, plan.threads
                self.launch_details = policy.snapshot()['async_update']
            # curandStateXORWOW is <=64 bytes. Allocate conservatively; the kernel
            # uses sizeof(curandState) as its stride. The padding is checkpointed too.
            self.rng_bytes = self.blocks * self.threads * 64
            rng = self.buffer('rng', self.rng_bytes)
            cuda.memset_d8(rng, 0, self.rng_bytes)
            seed.prepared_call((self.blocks, 1, 1), (self.threads, 1, 1), rng,
                               self.seed, self.blocks * self.threads)
            if self._snapshot is not None:
                for name, host in self._snapshot.items():
                    cuda.memcpy_htod(self.buffer(name, host.nbytes), host)
                self._snapshot = None
        self._compiled_config = config
        self._compiled_variant = variant
        self._ready = True

    def buffer(self, name, size, replace=False):
        size = max(4, int(size))
        old = self.buffers.get(name)
        if old is None or old[1] < size or replace:
            replacement = (self.cuda.mem_alloc(size), size)
            if old is not None:
                from tmu.clause_bank.tensor_lifetime import retain_until_complete
                retain_until_complete(self, old[0], cuda=self.cuda)
            self.buffers[name] = replacement
        return self.buffers[name][0]

    def upload(self, name, host):
        ptr = self.buffer(name, host.nbytes)
        if host.nbytes:
            from tmu.clause_bank.tensor_lifetime import async_upload
            async_upload(self, ptr, host, cuda=self.cuda)
        return ptr

    def invalidate(self):
        self.cache_key = None

    def _discard_graph(self):
        from tmu.clause_bank.tensor_lifetime import retain_until_complete
        retain_until_complete(self, self._graph, self.module, cuda=self.cuda)
        self._graph = None

    def _update_batches(self, grid, block, prefix, suffix, size, batch, mode):
        def launch_batches(stream=None):
            for start in range(0, size, batch):
                args = (*prefix, start, min(batch, size - start), *suffix)
                if stream is None:
                    self.update.prepared_call(grid, block, *args)
                else:
                    self.update.prepared_async_call(grid, block, stream, *args)

        batches = (size + batch - 1) // batch
        if mode == 'off' or batches > 2048 or (mode == 'auto' and batches < 64):
            launch_batches()
            return
        from tmu.clause_bank.graph_replay import _optional_failure
        from tmu.clause_bank.tensor_graph import CudaGraph, DriverError, GraphUnavailable, driver

        key = (grid, block, size, batch, *(int(p) for p in prefix), suffix)
        current = getattr(self, '_graph', None)
        if current is None or current[0] != key:
            if current is not None:
                self._discard_graph()
            previous = getattr(self, '_graph_candidate', None)
            self._graph_candidate = key
            if mode == 'auto' and previous != key:
                launch_batches()
                return
            if getattr(self, '_graph_unavailable', False):
                launch_batches()
                return
            try:
                # CU_STREAM_NON_BLOCKING is missing from older PyCUDA enums.
                stream = self.cuda.Stream(flags=1)
                graph = CudaGraph.capture(stream, lambda: launch_batches(stream))
            except (DriverError, GraphUnavailable, self.cuda.Error) as error:
                if not _optional_failure(error, self.cuda):
                    raise
                self._graph_unavailable = True
                launch_batches()
                return
            current = self._graph = (key, graph, stream, prefix)
        _, graph, stream, _ = current
        api = driver()
        api.order_streams(0, int(stream.handle))
        try:
            graph.launch()
        finally:
            try:
                api.order_streams(int(stream.handle), 0)
            except (DriverError, GraphUnavailable):
                # The graph may have executed already. Wait for it rather
                # than dropping its state or starting the batches again.
                stream.synchronize()

    def __getstate__(self):
        state = {key: self.__dict__[key] for key in (
            'spec', 'seed', 'threads', 'blocks', 'cache_key', 'cache_rebuilds', '_transposed',
            '_vote_bytes', '_vote_row_major')}
        snapshot = self._snapshot
        if self._ready:
            self.cuda.Context.synchronize()
            snapshot = {}
            for name in ('rng', 'votes', 'scores'):
                if name in self.buffers:
                    ptr, size = self.buffers[name]
                    host = np.empty(size, np.uint8)
                    self.cuda.memcpy_dtoh(host, ptr)
                    snapshot[name] = host
        state['_snapshot'] = snapshot
        key = state['cache_key']
        owner = getattr(self, '_weight_owner', None)
        if key is not None and owner is not None:
            owner.snapshot()
            marker = (int(owner.device), owner.generation)
            if owner.detached or len(key) != 7 or key[5] != marker:
                # Host edits flushed by snapshot changed weights after the vote
                # cache was last updated. Never attest those old votes as valid.
                key = state['cache_key'] = None
            else:
                weights = np.stack([row._staging_weights() for row in owner.rows])
                key = state['cache_key'] = (*key[:5], ('resident-checkpoint', _weight_signature(weights)), *key[6:])
        if key and isinstance(key[0], tuple) and key[0][0] == 'device':
            # Allocation identity is process-local; rebuild cached votes after
            # restoring a checkpoint instead of serializing a device handle.
            state['cache_key'] = None
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._transposed = state.get('_transposed', True)
        self._vote_bytes = state.get('_vote_bytes', 4)
        self._vote_row_major = state.get('_vote_row_major', True)
        self.buffers = {}
        self._ready = False
        key = self.cache_key
        if (key is not None and len(key) == 7 and isinstance(key[5], tuple)
                and len(key[5]) == 2 and isinstance(key[5][0], (int, np.integer))):
            # Older checkpoints carried a process-local resident pointer and no
            # weight-content commitment. Keep their RNG, but rebuild stale votes.
            self.cache_key = None
        if '_vote_row_major' not in state and self._snapshot is not None:
            self._snapshot = self._snapshot.copy()
            if self.cache_key is None:
                self._snapshot.pop('votes', None)
                self._snapshot.pop('scores', None)
            elif 'votes' in self._snapshot:
                owners = self.spec[0] * self.spec[1]
                rows = self.cache_key[1][0]
                votes = self._snapshot['votes'].view(np.int32)[:owners * rows].reshape(owners, rows)
                self._snapshot['votes'] = np.ascontiguousarray(votes.T).ravel().view(np.uint8)

    def _rebind_checkpoint_cache(self, current_key, packed_weights):
        saved = self.cache_key
        if (saved is not None and len(saved) == 7 and isinstance(saved[5], tuple)
                and len(saved[5]) == 2 and saved[5][0] == 'resident-checkpoint'):
            if (saved[:5] == current_key[:5] and saved[6:] == current_key[6:]
                    and saved[5][1] == _weight_signature(packed_weights)):
                self.cache_key = current_key

    def run(self, bank, class_ids, banks, weights, encoded, sample_index,
            targets, clause_active, literal_active, T, type_i_p=1., type_ii_p=1.,
            weighted=False, do_type_i=True, do_type_ii=True,
            confidence_driven=False, collect_update_p=False, data_key=None,
            batch_size=None, weight_owner=None):
        from tmu.clause_bank.clause_bank_tensor_core import _commit_device_epoch
        from tmu.clause_bank.tensor_data import encoded_rows
        from tmu.clause_bank.tensor_regression import validate_encoded
        validate_encoded(bank, encoded)
        if len(weights) != len(banks) or any(
                not isinstance(w, np.ndarray) or w.dtype != np.int32
                or w.shape != (bank.number_of_clauses,) or not w.flags.c_contiguous
                or not w.flags.aligned or not w.flags.writeable for w in weights):
            raise ValueError('Async weights must be writable contiguous int32 clause vectors')
        literal = np.ascontiguousarray(literal_active, np.uint32)
        if literal.shape != (bank.number_of_ta_chunks,):
            raise ValueError('Async literal mask must contain one word per TA chunk')
        regression = bool(self.spec[-1])
        indices, labels = validate_schedule(sample_index, targets, len(encoded), class_ids, regression)
        if not len(indices):
            return dict(update_p_target=np.empty(0, np.float32),
                        update_p_not_target=np.empty(0, np.float32))
        if int(T) < 1:
            raise ValueError('T must be positive for async training')
        if regression and (np.any(labels < 0) or np.any(labels > T)):
            raise ValueError('Encoded regression targets must be between zero and T')
        self._launch_runtime = getattr(bank, '_runtime', None)
        graph_mode = os.getenv('TMU_TENSOR_GRAPH', 'auto').strip().lower()
        if graph_mode not in {'auto', 'off', 'on'}:
            raise ValueError('Tensor graph mode must be auto, off, or on')
        if self._launch_runtime is None or getattr(bank, '_profile_enabled', False):
            graph_mode = 'off'
        for b in banks:
            b._push()
        slots, pointers, packed_weights, active = bank._pack_slots(class_ids, banks, weights, clause_active)
        if class_ids != list(range(slots)):
            raise ValueError('Async class banks must cover contiguous class ids')
        if np.any(packed_weights == np.iinfo(np.int32).min):
            raise ValueError('Async weights cannot equal INT32_MIN')
        encoded = encoded_rows(encoded)
        if data_key is None:
            if hasattr(encoded, '_allocation'):
                # The immutable handle itself retains its allocation, so its
                # address cannot be recycled while this vote cache is live.
                data_key = ('device', encoded)
            else:
                data_key = hashlib.blake2b(np.asarray(encoded).tobytes(), digest_size=16).digest()
        def key():
            return (data_key, tuple(encoded.shape), tuple(class_ids), active.tobytes(),
                    literal.tobytes(), (packed_weights.tobytes() if weight_owner is None
                                        else (int(weight_owner.device), weight_owner.generation)),
                    tuple(getattr(b, '_prediction_generation', 0) for b in banks))
        if weight_owner is not None:
            weight_owner.prepare()
        current_key = key()
        self._weight_owner = weight_owner
        if weight_owner is not None:
            self._rebind_checkpoint_cache(current_key, packed_weights)
        inv_s = float(1. if bank.s <= 0 else 1. / bank.s)
        valid = np.full(bank.number_of_ta_chunks, 0xffffffff, np.uint32)
        remainder = bank.number_of_literals % 32
        if remainder:
            valid[-1] = (1 << remainder) - 1
        self._learning_config = (int(T), inv_s, int(bank.boost_true_positive_feedback),
                                 bool(np.all((literal & valid) == valid)), bool(np.all(active)),
                                 bank.max_included_literals >= bank.number_of_literals,
                                 bool(collect_update_p)) if np.isfinite(inv_s) else None
        max_weight = getattr(bank, 'max_weight', None)
        previous_bytes = self._vote_bytes
        vote_cap = max_weight if weighted else 0
        compact = (getattr(self, '_compact_votes', True) and previous_bytes != 4
                   and vote_cap is not None and vote_cap <= 32767)
        # Other training modes can leave authoritative weights only on the
        # device. A bound from our own last update also covers dirty weights.
        if (compact and weight_owner is not None and weight_owner.dirty
                and getattr(self, '_bounded_weight_generation', None) !=
                (weight_owner, weight_owner.generation)):
            weight_owner.snapshot()
            for cls, row in zip(class_ids, weight_owner.rows):
                packed_weights[cls] = row._staging_weights()
            if np.any(packed_weights == np.iinfo(np.int32).min):
                raise ValueError('Async weights cannot equal INT32_MIN')
        required = _required_vote_bytes(vote_cap, packed_weights) if compact else 4
        next_vote_bytes = self._requested_vote_bytes = max(previous_bytes or 0, required)
        self.ensure()
        root_pointers = None
        if getattr(self, '_transposed', True):
            total_words = slots * bank.number_of_clauses * bank.number_of_ta_chunks * bank.number_of_state_bits_ta
            shadow = self.buffer('ta_shadow', total_words * 4)
            root_pointers = self.upload('root_pointers', pointers)
            transpose_grid = ((total_words + 255) // 256, 1, 1)
            self.to_shadow.prepared_call(transpose_grid, (256, 1, 1), root_pointers, shadow)
            bank_bytes = bank.number_of_clauses * bank.number_of_ta_chunks * bank.number_of_state_bits_ta * 4
            pointers = np.asarray([int(shadow) + cls * bank_bytes for cls in range(slots)], dtype=np.uint64)
        weights_gpu = (self.upload('weights', packed_weights) if weight_owner is None
                       else weight_owner.prepare())
        args = [self.upload('pointers', pointers), weights_gpu,
                self.upload('active', active), self.upload('literal', literal)]
        x = bank._upload_x(encoded)
        rows, clauses = len(encoded), bank.number_of_clauses
        vote_count = slots * clauses * rows
        previous_votes = self.buffers.get('votes')
        rebuild = current_key != self.cache_key
        widen = not rebuild and previous_votes is not None and previous_bytes < next_vote_bytes
        if rebuild or widen:
            self.cache_key = None
        votes = self.buffer('votes', vote_count * next_vote_bytes, replace=widen)
        scores = self.buffer('scores', slots * rows * 4)
        grid, block = (self.blocks, 1, 1), (self.threads, 1, 1)
        if rebuild:
            self.cuda.memset_d32(scores, 0, slots * rows)
            self.initialize.prepared_call(grid, block, *args, x, votes, scores, rows)
            self.cache_rebuilds += 1
        elif widen:
            from tmu.clause_bank.tensor_lifetime import retain_until_complete
            self.widen_votes.prepared_call(((vote_count + 255) // 256, 1, 1), (256, 1, 1),
                                           previous_votes[0], votes, vote_count, previous_bytes)
            retain_until_complete(self, previous_votes[0], cuda=self.cuda)
        self._vote_bytes = next_vote_bytes
        order = self.upload('order', indices)
        label_ptr = self.upload('labels', labels)
        probabilities = 0
        if collect_update_p:
            probabilities = self.buffer('probabilities', len(indices) * slots * 4)
            self.cuda.memset_d32(probabilities, 0, len(indices) * slots)
        batch = max(1, int(bank.batch_size if batch_size is None else batch_size))
        prefix = (self.buffers['rng'][0], *args, x, votes, scores, order, label_ptr, probabilities, rows)
        suffix = (int(T), inv_s, int(bank.boost_true_positive_feedback), int(bank.max_included_literals),
                  int(bool(weighted)), int(max_weight or np.iinfo(np.int32).max),
                  float(type_i_p), float(type_ii_p),
                  int(bool(do_type_i)), int(bool(do_type_ii)), int(bool(confidence_driven)))
        try:
            self._update_batches(grid, block, prefix, suffix, len(indices), batch, graph_mode)
            if root_pointers is not None:
                self.from_shadow.prepared_call(transpose_grid, (256, 1, 1), shadow, root_pointers)
        finally:
            if hasattr(encoded, '_allocation'):
                from tmu.clause_bank.tensor_lifetime import retain_until_complete
                retain_until_complete(bank, encoded, cuda=self.cuda)
        if weight_owner is None:
            self.cuda.memcpy_dtoh(packed_weights, args[1])
            _commit_device_epoch(class_ids, banks, weights, packed_weights)
        else:
            weight_owner.trained()
            self._bounded_weight_generation = (weight_owner, weight_owner.generation)
            for member in banks:
                member._host_valid = False
                member._prediction_generation = getattr(member, '_prediction_generation', 0) + 1
        self.cache_key = key()
        if not collect_update_p:
            return {}
        probabilities_host = np.empty((len(indices), slots), np.float32)
        self.cuda.memcpy_dtoh(probabilities_host, probabilities)
        if regression:
            return dict(update_p_target=probabilities_host[:, 0],
                        update_p_not_target=np.full(len(indices), np.nan, np.float32))
        positive = probabilities_host[np.arange(len(indices)), labels]
        negative = ((probabilities_host.sum(axis=1) - positive) / (slots - 1)
                    if slots > 1 else np.full(len(indices), np.nan, np.float32))
        return dict(update_p_target=positive, update_p_not_target=negative)


def train_async(bank, class_ids, banks, weights, encoded, sample_index, targets,
                clause_active, literal_active, T, regression=False, grouped=False, **kwargs):
    if not regression and bank.number_of_clauses % 2:
        raise ValueError("Async classification requires an even number of clauses")
    spec = (max(class_ids) + 1, bank.number_of_clauses, bank.number_of_ta_chunks,
            bank.number_of_state_bits_ta, bank.number_of_literals, bool(regression))
    epoch = getattr(bank, '_async_epoch', None)
    if epoch is None or epoch.spec != spec:
        seed = bank.seed if bank.seed is not None else bank.rng.randint(1, 2**31 - 1)
        epoch = bank._async_epoch = AsyncEpoch(spec, seed)
    epoch.grouped = grouped
    return epoch.run(bank, class_ids, banks, weights, encoded, sample_index,
                     targets, clause_active, literal_active, T, **kwargs)
