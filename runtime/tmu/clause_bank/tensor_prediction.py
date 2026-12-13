"""Owned prediction metadata, independent of mutable training scratch."""
import weakref
import numpy as np
from tmu.clause_bank.tensor_lifetime import async_upload
from tmu.util.encoded_data_cache import array_digest


def prediction_setup(bank, class_ids, banks, weights, scale_index=0, weight_owner=None):
    from tmu.clause_bank.clause_bank_tensor_core import cuda
    for item in banks:
        item._push()
    scales = getattr(bank, "patch_scales", ())
    scale = scales[scale_index] if scales else None
    chunks = int(scale.chunks if scale else bank.number_of_ta_chunks)
    mask_filter = int(scale.mask_filter if scale else bank._filter)
    if weight_owner is not None:
        weight_owner.prepare()
    rows = [np.asarray(row, dtype=np.int32) for row in weights] if weight_owner is None else None
    # Host arrays remain mutable through public aliases. Hash all bytes;
    # object identity alone cannot validate cached device weights.
    key = (tuple(int(c) for c in class_ids),
           tuple((weakref.ref(item), int(item._scale_device(scale_index) if hasattr(item, "_scale_device") else item._ta_gpu),
                  getattr(item, "_prediction_generation", 0)) for item in banks),
           (tuple((row.shape, array_digest(row)) for row in rows) if rows is not None
            # The cached result retains the allocation, so its address cannot
            # be reused while this key is live. An owner's Python id can be.
            else (int(weight_owner.device), weight_owner.generation)),
           chunks, mask_filter, int(bank.number_of_clauses), int(bank.number_of_state_bits_ta),
           bool(getattr(bank, "fuzzy_pattern", False)), int(getattr(bank, "literal_failures", 0)))
    cache = getattr(bank, "_prediction_cache", {})
    previous = cache.get(scale_index)
    if previous is not None and previous[0] == key:
        return previous[1]
    # Release superseded metadata before allocating its replacement. Each
    # scale owns storage, so training scratch can never overwrite a cache hit.
    cache.pop(scale_index, None)
    del previous
    bank._prediction_cache = cache
    active = np.ones(int(bank.number_of_clauses), dtype=np.int32)
    options = dict(scale_index=scale_index) if hasattr(bank, "_scale_device") else {}
    slots, pointers, packed, _ = bank._pack_slots(
        class_ids, banks, rows if rows is not None else
        [row._staging_weights() for row in weight_owner.rows], active, **options)
    literal = np.full(chunks, np.uint32(0xffffffff))
    result = dict(slots=slots)
    for name, value in (("pointers", pointers), ("literal", literal)):
        allocation = cuda.mem_alloc(max(value.nbytes, 4))
        async_upload(bank, allocation, value, cuda=cuda)
        result[name] = allocation
    result["weights"] = weight_owner.device if weight_owner is not None else cuda.mem_alloc(max(packed.nbytes, 4))
    if weight_owner is None:
        async_upload(bank, result["weights"], packed, cuda=cuda)
    clauses = int(bank.number_of_clauses)
    for name, size in (("masks", slots * clauses * chunks * 4),
                       ("counts", slots * clauses * 4), ("included", slots * clauses * 4)):
        result[name] = cuda.mem_alloc(max(size, 4))
    extract_options = dict(chunks=chunks, mask_filter=mask_filter) if hasattr(bank, "_scale_device") else {}
    bank._extract(result["pointers"], result["literal"], result["masks"],
                  result["counts"], result["included"], slots, 0, **extract_options)
    cache[scale_index] = (key, result)
    return result
