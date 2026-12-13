"""Replay existing ordered GraphTM operations, independently of graph shape."""
import time
import numpy as np
from .tensor_graph import CudaGraph, DriverError, GraphUnavailable, driver

CHUNK_SIZE = 64
MAX_OPERATIONS = 300000
MIN_AUTO_EXAMPLES = 64
MAX_SHUFFLE_AUTO_EXAMPLES = 4096


class Recorder:
    def __init__(self):
        self.commands = []

    def kernel(self, function, grid, block, arguments):
        self._append(('kernel', function, grid, block, tuple(arguments)))

    def memset(self, pointer, value, count):
        if count: self._append(('memset', pointer, value, count))

    def _append(self, command):
        if len(self.commands) >= MAX_OPERATIONS:
            raise GraphUnavailable('Graph replay operation budget exceeded')
        self.commands.append(command)


class Plan:
    def __init__(self, key, source, stream, commands, executables, targets, shuffled=False):
        self.key, self.source, self.stream = key, source, stream
        # Commands retain allocations/functions; source owns offset pointer views.
        self.commands, self.executables, self.targets = commands, executables, targets
        self.shuffled=shuffled

    def close(self):
        for executable in self.executables: executable.close()
        self.executables.clear()

    def __del__(self):
        try: self.close()
        except Exception: pass


def stats(owner):
    if not hasattr(owner, '_graph_replay_stats'):
        owner._graph_replay_stats = dict(builds=0, cache_hits=0, launches=0, epochs=0,
            fallbacks=0, build_seconds=0.0, command_count=0, chunks=0, status='unused')
    return owner._graph_replay_stats


def retire(owner):
    plan = getattr(owner, '_graph_replay_plan', None)
    if plan is not None:
        from .tensor_lifetime import retain_until_complete
        # Default-stream work is ordered after every launch before returning.
        retain_until_complete(owner, plan, cuda=owner.cuda)
        owner._graph_replay_plan = None


def key_for(owner, graphs, labels, order, targets):
    roots = ('inputs','node_types','offsets','sources','destinations','edge_types',
             'weights','hypervectors','training_rng')
    pointers = tuple(int(owner.buffers[name][0]) for name in roots)
    matchers = tuple(m.replay_identity for m in owner.matchers)
    return (id(graphs), owner.topology_key, pointers, matchers, repr(owner.config),
            None if labels is None else np.asarray(labels).tobytes(),
            ('shuffled',len(order)) if not np.array_equal(order,np.arange(len(order))) else order.tobytes(),
            None if targets is None else int(targets))


def _record(owner, labels, order, targets,chunk_size=CHUNK_SIZE):
    recorder = Recorder()
    banks = owner.matchers
    metadata = [bank.capture_metadata() for bank in banks]
    weights_newer = getattr(owner, '_device_weights_newer', False)
    owner._graph_recorder = recorder
    for bank in banks: bank.set_recorder(recorder)
    boundaries = []
    try:
        for position, index in enumerate(order):
            label = None if targets is not None else int(labels[index])
            owner._train_step_device_prepared(label, int(index), targets)
            if (position + 1) % chunk_size == 0:
                boundaries.append(len(recorder.commands))
        if not boundaries or boundaries[-1] != len(recorder.commands):
            boundaries.append(len(recorder.commands))
    finally:
        owner._graph_recorder = None
        owner._device_weights_newer = weights_newer
        for bank, saved in zip(banks,metadata):
            bank.set_recorder(None)
            bank.restore_metadata(saved)
    return recorder.commands, boundaries


def _build(owner, graphs, labels, order, targets, key):
    shuffled=not np.array_equal(order,np.arange(len(order)))
    commands,boundaries = _record(owner, labels, np.arange(len(order)) if shuffled else order, targets,
        chunk_size=1 if shuffled else CHUNK_SIZE)
    # CU_STREAM_NON_BLOCKING=1 is missing from some PyCUDA enum surfaces.
    stream = owner.cuda.Stream(flags=1)
    executables = []
    begin = 0
    try:
        for end in boundaries:
            chunk = commands[begin:end]
            def operation():
                for command in chunk:
                    if command[0] == 'kernel':
                        _,function,grid,block,arguments = command
                        function.prepared_async_call(grid,block,stream,*arguments)
                    else:
                        _,pointer,value,count = command
                        owner.cuda.memset_d32_async(pointer,value,count,stream)
            executables.append(CudaGraph.capture(stream, operation))
            begin = end
    except BaseException:
        for executable in executables: executable.close()
        raise
    return Plan(key, graphs, stream, commands, executables, targets,shuffled)


def _optional_failure(error, cuda):
    if isinstance(error,GraphUnavailable): return True
    if isinstance(error,DriverError): return error.code in {2,801,*range(900,911)}
    memory = getattr(cuda,'MemoryError',())
    if isinstance(error,memory): return True
    logic = getattr(cuda,'LogicError',())
    if isinstance(error,logic):
        message = str(error).lower()
        return ('captur' in message and any(token in message for token in
            ('not supported','not permitted','unsupported','invalidated','previous error')))
    return False


def try_epoch(owner, graphs, labels, order, targets=None):
    """Return True only if learning was submitted through replay.

    Recording/capture never execute learning. Only known construction failures
    may fall back. A launch failure always propagates to avoid duplicate updates.
    """
    info = stats(owner)
    from .tensor_lifetime import prune_completed
    prune_completed(owner)
    policy = owner.config.get('training_replay','auto')
    plan = getattr(owner, '_graph_replay_plan', None)
    if plan is not None and (plan.source is not graphs or policy == 'off'):
        retire(owner)
        plan = None
    reason = None
    if policy == 'off': reason = 'disabled'
    elif not hasattr(owner.cuda,'Stream') or not hasattr(owner.cuda,'memset_d32_async'):
        reason = 'CUDA graph stream operations unavailable'
    elif any(m.profiling_enabled for m in owner.matchers):
        reason = 'per-operation timing enabled'
    elif policy == 'auto' and len(order) < MIN_AUTO_EXAMPLES:
        reason = 'tiny batch'
    elif policy == 'auto' and len(order)>MAX_SHUFFLE_AUTO_EXAMPLES and not np.array_equal(order,np.arange(len(order))):
        reason = 'shuffled capture memory budget'
    if reason is not None:
        info['status'] = reason
        if policy == 'on': raise GraphUnavailable(reason)
        return False
    owner._ensure_training_rng()
    key = key_for(owner,graphs,labels,order,targets)
    if getattr(owner,'_graph_replay_failed_key',None) == key and policy == 'auto':
        info['status'] = 'previous capture unavailable'
        return False
    plan = getattr(owner, '_graph_replay_plan', None)
    if plan is None or plan.key != key:
        if plan is not None: retire(owner)
        started = time.perf_counter()
        try:
            plan = _build(owner,graphs,labels,order,targets,key)
        except Exception as error:
            if not _optional_failure(error,owner.cuda): raise
            info['build_seconds'] += time.perf_counter()-started
            info['fallbacks'] += 1
            info['status'] = str(error)
            owner._graph_replay_failed_key = key
            if policy == 'on': raise
            return False
        owner._graph_replay_plan = plan
        info['build_seconds'] += time.perf_counter()-started
        info['builds'] += 1
        info['command_count'],info['chunks'] = len(plan.commands),len(plan.executables)
    else:
        info['cache_hits'] += 1
    api = driver()
    handle = int(plan.stream.handle)
    api.order_streams(0, handle)
    # A later chunk can fail after earlier chunks mutated device state.
    # Invalidate host caches before the first submission; never retry here.
    for matcher in owner.matchers:
        matcher.mark_device_modified(masks_current=True)
    owner._device_weights_newer = True
    # Failure here can follow partial execution; never retry serially.
    try:
        execution=(plan.executables[int(i)] for i in order) if plan.shuffled else plan.executables
        for executable in execution:
            executable.launch()
            info['launches'] += 1
    except BaseException:
        info['status'] = 'launch failed; not retried'
        raise
    finally:
        api.order_streams(handle, 0)
    for matcher in owner.matchers:
        matcher.mark_device_modified(max(0,len(order)-1), masks_current=True)
    info['epochs'] += 1
    info['status'] = 'replayed'
    return True
