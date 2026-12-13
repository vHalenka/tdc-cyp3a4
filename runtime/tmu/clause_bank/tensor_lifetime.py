"""Own default-stream inputs without a device barrier.

Completion polling releases queued dependencies and recycles small pinned
upload buffers and events. No in-flight upload buffer is reused or overwritten.
"""

_PINNED_POOL_MAX_BYTES = 8 * 1024 * 1024
_PINNED_POOL_MAX_SLOTS = 32
_EVENT_POOL_MAX_SLOTS = 32


class _PinnedUpload:
    __slots__ = ("array", "key", "cached")

    def __init__(self, array, key, cached):
        self.array = array
        self.key = key
        self.cached = cached


def prune_completed(owner):
    """Recycle completed default-stream dependencies without waiting."""
    scratch = getattr(owner, "_tc_scratch", {})
    pending = scratch.get("pending_cuda", [])
    completed = 0
    for event, dependencies in pending:
        if event is None or not event.query():
            break
        completed += 1
        for dependency in dependencies:
            if isinstance(dependency, _PinnedUpload) and dependency.cached:
                pool = scratch["pinned_upload_pool"]
                pool["available"].setdefault(dependency.key, []).append(dependency)
        events = scratch.setdefault("completion_event_pool", [])
        if len(events) < _EVENT_POOL_MAX_SLOTS:
            events.append(event)
    if completed:
        del pending[:completed]


def retain_until_complete(owner, *dependencies, cuda=None):
    """Retain inputs until work already queued on the default stream completes.

    Call immediately after dispatch while every input is still referenced.
    The owner must outlive its queued work, as for its other CUDA scratch.
    Drivers without event support retain dependencies until owner destruction.
    Returned events are internal and may be recycled after completion.
    """
    if cuda is None:
        from tmu.clause_bank.clause_bank_tensor_core import cuda
    if not hasattr(owner, "_tc_scratch"):
        owner._tc_scratch = {}
    scratch = owner._tc_scratch
    pending = scratch.setdefault("pending_cuda", [])
    try:
        prune_completed(owner)
        pool = scratch.get("completion_event_pool", [])
        if pool:
            event = pool.pop()
        else:
            event_type = getattr(cuda, "Event", None)
            flags = getattr(getattr(cuda, "event_flags", None), "DISABLE_TIMING", None)
            event = (event_type(flags=flags) if flags is not None else event_type()) if event_type else None
    except Exception:
        # Dispatch may already have happened. Unknown completion must never
        # release its inputs, including when event allocation itself fails.
        pending.append((None, dependencies))
        raise
    pending.append((event, dependencies))
    if event is not None:
        try:
            event.record()
        except Exception:
            pending[-1] = (None, dependencies)
            raise
    return event


def _pinned_staging(owner, source, cuda):
    pool = owner._tc_scratch.setdefault("pinned_upload_pool", {
        "available": {}, "bytes": 0, "slots": 0})
    key = (source.shape, source.dtype)
    available = pool["available"].get(key)
    if available:
        slot = available.pop()
        if not available:
            del pool["available"][key]
        return slot
    cached = (pool["slots"] < _PINNED_POOL_MAX_SLOTS
              and pool["bytes"] + source.nbytes <= _PINNED_POOL_MAX_BYTES)
    staged = cuda.pagelocked_empty(source.shape, source.dtype)
    if cached:
        pool["slots"] += 1
        pool["bytes"] += source.nbytes
    # Overflow remains transient: never wait just to obtain a reusable slot.
    return _PinnedUpload(staged, key, cached)


def async_upload(owner, destination, array, cuda=None):
    """Queue a stable pinned snapshot, recycling completed staging when possible.

    The cache retains at most 8 MiB in 32 slots per owner. Concurrent uploads
    exceeding that cache use transient pinned inputs, retained until completion.
    The caller may immediately mutate or release its original NumPy input.
    """
    import numpy as np
    if cuda is None:
        from tmu.clause_bank.clause_bank_tensor_core import cuda
    source = np.ascontiguousarray(array)
    if not source.nbytes:
        return destination
    if not (hasattr(cuda, "pagelocked_empty") and hasattr(cuda, "memcpy_htod_async")):
        cuda.memcpy_htod(destination, source)
        return destination
    if not hasattr(owner, "_tc_scratch"):
        owner._tc_scratch = {}
    prune_completed(owner)
    slot = _pinned_staging(owner, source, cuda)
    np.copyto(slot.array, source)
    try:
        cuda.memcpy_htod_async(destination, slot.array)
    except Exception:
        owner._tc_scratch.setdefault("pending_cuda", []).append((None, (slot, destination)))
        raise
    retain_until_complete(owner, slot, destination, cuda=cuda)
    return destination
