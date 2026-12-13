"""Compact, explicit inspection of resident bit-sliced TA state.

Partial reads never make ``clause_bank`` authoritative. Inspection scratch and
its bounded word cache share the bank's existing transient CUDA scratch owner.
"""
from collections import OrderedDict
from pathlib import Path

import numpy as np


_KERNEL_SOURCE = (Path(__file__).with_name("cuda") / "tensor_inspection.cuh").read_text()


def _driver():
    import pycuda.driver as cuda
    return cuda


def _scratch(bank):
    return bank._tc_scratch.setdefault("inspection", {})


def _geometry(bank, scale=0):
    scale = int(scale)
    if scale == 0:
        return (bank.clause_bank, int(bank.number_of_ta_chunks),
                int(bank.number_of_literals), int(bank._filter), scale)
    scales = getattr(bank, "patch_scales", ())
    if scale < 0 or scale >= len(scales):
        raise IndexError("patch scale is outside this clause bank")
    geometry = scales[scale]
    return (bank._scale_host_extra[scale - 1], int(geometry.chunks),
            int(getattr(geometry, "literals", geometry.chunks * 32)),
            int(getattr(geometry, "mask_filter", 0xffffffff)), scale)


def _device(bank, scale):
    return bank._ta_gpu if scale == 0 else bank._scale_ta_extra[scale - 1]


def _indices(size, start, count):
    indices = []
    for index in range(start, start + count):
        if index < -size or index >= size:
            raise IndexError(f"index {index} is out of bounds for axis 0 with size {size}")
        indices.append(index % size)
    return indices


def _read_words(bank, host, scale, start, count):
    indices = _indices(host.size, start, count)
    if bank._host_valid:
        return host[indices]
    device = _device(bank, scale)
    scratch = _scratch(bank)
    generation = getattr(bank, "_prediction_generation", 0)
    if scratch.get("generation") != generation:
        scratch["generation"] = generation
        scratch["words"] = OrderedDict()
    cache = scratch["words"]
    keys = [(int(device), index) for index in indices]
    if all(key in cache for key in keys):
        result = np.asarray([cache[key] for key in keys], dtype=np.uint32)
        for key in keys:
            cache.move_to_end(key)
        return result
    result = np.empty(count, dtype=np.uint32)
    begin = 0
    while begin < count:
        end = begin + 1
        while end < count and indices[end] == indices[end - 1] + 1:
            end += 1
        _driver().memcpy_dtoh(result[begin:end], int(device) + indices[begin] * 4)
        begin = end
    for key, word in zip(keys, result):
        cache[key] = word
        cache.move_to_end(key)
    while len(cache) > 4096:
        cache.popitem(last=False)
    return result


def _buffer(bank, name, size):
    buffers = _scratch(bank).setdefault("buffers", {})
    previous = buffers.get(name)
    if previous is None or previous[1] < size:
        previous = (_driver().mem_alloc(max(size, 4)), size)
        buffers[name] = previous
    return previous[0]


def _kernel(bank, name):
    functions = _scratch(bank).setdefault("functions", {})
    if name not in functions:
        from tmu.clause_bank.clause_bank_tensor_core import _tc_module
        functions[name] = _tc_module().get_function(name)
    return functions[name]


def _launch(bank, name, count, *args):
    _kernel(bank, name)(*args, block=(256, 1, 1), grid=((count + 255) // 256, 1, 1))


def get_ta_state(bank, clause, ta, scale=0):
    host, chunks, _, _, scale = _geometry(bank, scale)
    bits = int(bank.number_of_state_bits_ta)
    start = int(clause * chunks * bits + (ta // 32) * bits)
    # NumPy indexes the first word before evaluating the bit shift.
    _indices(host.size, start, 1)
    mask = 1 << (ta % 32)
    words = _read_words(bank, host, scale, start, bits)
    return sum(1 << bit for bit, word in enumerate(words) if int(word) & mask)


def get_ta_action(bank, clause, ta, scale=0):
    threshold = getattr(bank, "fptm_include_threshold", None)
    if threshold is not None:
        return np.bool_(get_ta_state(bank, clause, ta, scale) >= threshold)
    host, chunks, _, _, scale = _geometry(bank, scale)
    bits = int(bank.number_of_state_bits_ta)
    start = int(clause * chunks * bits + (ta // 32) * bits + bits - 1)
    # NumPy indexes the first word before evaluating the bit shift.
    _indices(host.size, start, 1)
    mask = 1 << (ta % 32)
    word = _read_words(bank, host, scale, start, 1)[0]
    return np.bool_(int(word) & mask != 0)


def number_of_include_actions(bank, clause):
    host, chunks, _, tail_filter, scale = _geometry(bank)
    bits = int(bank.number_of_state_bits_ta)
    start = int(clause) * chunks * bits + bits - 1
    start, stop, stride = slice(start, start + chunks * bits, bits).indices(host.size)
    count = len(range(start, stop, stride))
    threshold = getattr(bank, "fptm_include_threshold", None)
    if threshold is not None:
        if not count:
            return 0
        row = start // (chunks * bits)
        planes = host.reshape(-1, chunks, bits)[row]
        if not bank._host_valid:
            planes = np.empty_like(planes)
            _driver().memcpy_dtoh(planes, int(_device(bank, scale)) + row * planes.nbytes)
        actions = _threshold_words(planes, threshold)
        actions[-1] &= np.uint32(tail_filter)
        return sum(int(word).bit_count() for word in actions)
    if bank._host_valid:
        return sum((int(word) & (tail_filter if i == chunks - 1 else 0xffffffff)).bit_count()
                   for i, word in enumerate(host[start:stop:stride]))
    if not count:
        return 0
    result = np.empty(1, dtype=np.uint32)
    output = _buffer(bank, "count", result.nbytes)
    _launch(bank, "inspect_count", 1, _device(bank, scale), output,
            np.int64(start), np.int32(stride), np.int32(count),
            np.int32(chunks), np.uint32(tail_filter))
    _driver().memcpy_dtoh(result, output)
    return int(result[0])


def _threshold_words(planes, threshold):
    included = np.full(planes.shape[:-1], np.uint32(0xffffffff))
    for plane in range(planes.shape[-1]):
        if threshold & (1 << plane):
            included &= planes[..., plane]
        else:
            included |= planes[..., plane]
    return included


def _action_words(bank):
    host, chunks, literals, _, scale = _geometry(bank)
    clauses, bits = int(bank.number_of_clauses), int(bank.number_of_state_bits_ta)
    threshold = getattr(bank, "fptm_include_threshold", None)
    if threshold is not None:
        if not bank._host_valid:
            bank._pull()
        planes = host.reshape(clauses, chunks, bits)
        return _threshold_words(planes, threshold), literals
    if bank._host_valid:
        return host.reshape(clauses, chunks, bits)[:, :, -1], literals
    actions = np.empty((clauses, chunks), dtype=np.uint32)
    if actions.size:
        output = _buffer(bank, "actions", actions.nbytes)
        _launch(bank, "inspect_words", actions.size, _device(bank, scale), output,
                np.int64(bits - 1), np.int32(bits), np.int32(actions.size))
        _driver().memcpy_dtoh(actions, output)
    return actions, literals


def get_literals(bank):
    if not bank.number_of_clauses:
        return np.empty(0, dtype=np.int8)
    actions, literals = _action_words(bank)
    packed = np.ascontiguousarray(actions, dtype="<u4").view(np.uint8)
    return np.unpackbits(packed, axis=1, bitorder="little")[:, :literals].astype(np.int8)


def calculate_literal_clause_frequency(bank, clause_active):
    active = np.asarray(clause_active, dtype=np.uint32).reshape(-1)
    if active.size != bank.number_of_clauses:
        raise ValueError("clause_active must contain one entry per clause")
    if not bank.number_of_clauses:
        return np.zeros(bank.number_of_literals, dtype=np.uint32)
    if bank._host_valid or getattr(bank, "fptm_include_threshold", None) is not None:
        return get_literals(bank)[active != 0].sum(axis=0, dtype=np.uint32)
    _, chunks, literals, _, scale = _geometry(bank)
    frequency = np.empty(literals, dtype=np.uint32)
    if not literals:
        return frequency
    active_device = _buffer(bank, "active", active.nbytes)
    output = _buffer(bank, "frequency", frequency.nbytes)
    _driver().memcpy_htod(active_device, np.ascontiguousarray(active))
    _launch(bank, "inspect_frequency", literals, _device(bank, scale), active_device, output,
            np.int32(bank.number_of_clauses), np.int32(chunks),
            np.int32(bank.number_of_state_bits_ta), np.int32(literals))
    _driver().memcpy_dtoh(frequency, output)
    return frequency
