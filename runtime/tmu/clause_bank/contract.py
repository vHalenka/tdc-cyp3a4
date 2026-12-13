"""Shared CPU/Tensor clause-bank contracts. No device initialization on import.

State access covers automaton bit planes, not model weights or RNG. Existing
bank/model checkpoints remain the authoritative complete serialization format.
Borrowed storage belongs to the bank; callers report mutations explicitly.
"""
from dataclasses import dataclass
import operator
from typing import Protocol, runtime_checkable
import numpy as np

@dataclass(frozen=True)
class ClauseBankRegion:
    clauses: int
    literals: int
    chunks: int
    state_bits: int
    patches: int = 1

    @property
    def shape(self):
        return self.clauses, self.chunks, self.state_bits

    @property
    def literal_filter(self):
        tail = self.literals % 32
        return (1 << tail) - 1 if tail else 0xffffffff

@runtime_checkable
class ClauseBankInterface(Protocol):
    backend: str
    @property
    def regions(self) -> tuple[ClauseBankRegion, ...]: ...
    def read_state(self, region=0, out=None): ...
    def write_state(self, planes, region=0): ...
    def match_packed(self, inputs, reject_empty=False): ...


def region_index(index, regions):
    if isinstance(index, (bool, np.bool_)):
        raise IndexError('State region must be an integer index')
    try: index = operator.index(index)
    except TypeError as error: raise IndexError('State region must be an integer index') from error
    if not 0 <= index < len(regions):
        raise IndexError('State region is outside this clause bank')
    return index


def checked_planes(value, geometry, *, writable=False):
    if (not isinstance(value, np.ndarray) or value.dtype != np.uint32
            or value.shape != geometry.shape or not value.flags.c_contiguous or not value.flags.aligned
            or (writable and not value.flags.writeable)):
        raise ValueError(f'Automaton planes must be aligned contiguous uint32 {geometry.shape}')
    return value


def bank_regions(bank):
    scales = getattr(bank, 'patch_scales', ())
    if scales:
        return tuple(ClauseBankRegion(int(bank.number_of_clauses), int(s.literals), int(s.chunks),
            int(bank.number_of_state_bits_ta), int(s.patches)) for s in scales)
    return (ClauseBankRegion(int(bank.number_of_clauses), int(bank.number_of_literals),
        int(bank.number_of_ta_chunks), int(bank.number_of_state_bits_ta), int(bank.number_of_patches)),)


_POPCOUNT = np.array([i.bit_count() for i in range(256)], dtype=np.uint8)

def _popcount(words):
    words = np.ascontiguousarray(words, dtype=np.uint32)
    return _POPCOUNT[words.view(np.uint8).reshape(*words.shape, 4)].sum(axis=-1, dtype=np.int32)


def match_packed_cpu(x, layer, literals):
    """Existing native GraphTM patch matcher, unchanged, over independent rows.

    Convolution pooling, typed gates, graph edges and feedback belong to the
    executor. Empty clauses match; padded literal bits are always ignored.
    """
    if (not isinstance(x, np.ndarray) or x.dtype != np.uint32 or x.ndim != 2
            or x.shape[1] != (literals + 31) // 32 or not x.flags.c_contiguous or not x.flags.aligned
            or not isinstance(layer, np.ndarray) or layer.dtype != np.uint32 or layer.ndim != 3
            or layer.shape[1] != x.shape[1] or not layer.flags.c_contiguous or not layer.flags.aligned):
        raise ValueError('Packed node inputs and automaton state have incompatible uint32 geometry')
    mask = np.full((int(literals) + 31) // 32, 0xffffffff, dtype=np.uint32)
    if literals % 32: mask[-1] = (1 << (literals % 32)) - 1
    masks = layer[:, :, -1] & mask
    counts = _popcount(masks).sum(axis=1, dtype=np.int32)
    if not len(x): return np.empty((0, len(layer)), bool), counts
    try:
        from tmu.tmulib import ffi, lib
    except ImportError:
        failures = np.empty((len(x), len(layer)), np.int32)
        for c, include in enumerate(masks):
            failures[:, c] = _popcount(x & include).sum(axis=1, dtype=np.int32)
        failures[:] = counts - failures
        return failures == 0, counts
    outputs = np.empty((len(layer), len(x)), np.uint32)
    lib.cb_calculate_clause_outputs_patchwise(
        ffi.cast('unsigned int *', layer.ctypes.data), len(layer), int(literals),
        layer.shape[-1], len(x), ffi.cast('unsigned int *', outputs.ctypes.data),
        ffi.cast('unsigned int *', x.ctypes.data))
    return np.ascontiguousarray(outputs.T, dtype=bool), counts


class CPUClauseBankInterface:
    backend = 'CPU'
    def __init__(self, bank): self.bank = bank

    @property
    def regions(self): return bank_regions(self.bank)

    def read_state(self, region=0, out=None):
        index = region_index(region, self.regions)
        geometry = self.regions[index]
        result = self.bank.clause_bank.reshape(geometry.shape)
        if out is None: return result.copy()
        checked_planes(out, geometry, writable=True)
        np.copyto(out, result)
        return out

    def write_state(self, planes, region=0):
        index = region_index(region, self.regions)
        geometry = self.regions[index]
        checked_planes(planes, geometry)
        np.copyto(self.bank.clause_bank.reshape(geometry.shape), planes)
        self.bank.incremental_clause_evaluation_initialized = False

    def match_packed(self, inputs, reject_empty=False):
        geometry = self.regions[0]
        if (not isinstance(inputs, np.ndarray) or inputs.ndim != 2
                or inputs.shape[1] != geometry.patches * geometry.chunks):
            raise ValueError('Packed samples must contain all patch literal rows')
        packed = inputs.reshape(-1, geometry.chunks)
        hits, counts = match_packed_cpu(packed, self.bank.clause_bank.reshape(geometry.shape), geometry.literals)
        if geometry.patches > 1:
            hits = hits.reshape(len(inputs), geometry.patches, geometry.clauses).any(axis=1)
        if reject_empty: hits &= counts[None, :] > 0
        return hits, counts
