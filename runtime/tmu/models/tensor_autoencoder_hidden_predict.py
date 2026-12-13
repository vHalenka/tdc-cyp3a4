"""Resident target-masked prediction for flat Tensor autoencoder banks."""

import numpy as np


def predict_hidden_fast(model, encoded, owner, batch_rows=128):
    """Return binary scores, or None when the exact fast path cannot be staged."""
    from tmu.clause_bank import clause_bank_tensor_core as core

    bank = model.clause_bank
    n = len(encoded)
    heads = int(model.number_of_classes)
    clauses = int(model.number_of_clauses)
    chunks = int(bank.number_of_ta_chunks)
    features = int(bank.number_of_features)
    try:
        active = np.asarray(model.output_active, dtype=np.uint32)
    except (TypeError, ValueError):
        return None
    if (bank.number_of_patches != 1 or getattr(bank, "patch_scales", ())
            or chunks != (2 * features + 31) // 32 or features <= 0
            or clauses <= 0 or heads <= 0 or n <= 0
            or int(encoded.shape[1]) != chunks
            or active.ndim != 1 or len(active) != heads
            or np.any(active >= features)):
        return None
    cuda = core.cuda
    core._ensure_context()
    bank._push()
    bank._require_imma()
    key = (int(bank._ta_gpu), getattr(bank, "_prediction_generation", 0),
           clauses, chunks, int(bank.number_of_state_bits_ta), int(bank._filter), features)
    cached = getattr(bank, "_ae_hidden_index_cache", None)
    if cached is not None and cached[0] != key:
        bank._ae_hidden_index_cache = None
        cached = None
    module = core._tc_module()
    index_fn = module.get_function("tc_ae_hidden_index")
    index_fn.prepare("PPPPiii")
    mismatch_fn = module.get_function("tc_ae_hidden_mismatch")
    mismatch_fn.prepare("PPPPPiiii")
    score_fn = module.get_function("tc_ae_hidden_score")
    score_fn.prepare("PPPPPiii")
    # Stage every allocation, including the first row upload, before the
    # optional extraction and scoring kernels enter the stream.
    try:
        rows = min(batch_rows, n)
        scores = np.empty((n, heads), np.uint32)
        weights = int(owner.prepare())
        head_host = np.ascontiguousarray(active)
        head_gpu = cuda.mem_alloc(max(head_host.nbytes, 4))
        cuda.memcpy_htod(head_gpu, head_host)
        mismatch_gpu = bank._tc_buf("ae_hidden_mismatch", rows * clauses * 4)
        score_gpu = bank._tc_buf("ae_hidden_scores", rows * heads * 4)
        first_x = bank._upload_x(encoded[:rows])
        if cached is None:
            ids_gpu = cuda.mem_alloc(max(clauses * 32 * 4, 4))
            only_gpu = cuda.mem_alloc(max(clauses * 4, 4))
            shared = getattr(bank, "_shared_match_cache", None)
            if shared is not None and shared[0] != key[:6]:
                bank._shared_match_cache = None
                shared = None
            if shared is not None:
                masks, counts, _ = shared[1]
                extraction = None
            else:
                ptrs_host = np.array([int(bank._ta_gpu)], np.uint64)
                literal_host = np.full(chunks, 0xffffffff, np.uint32)
                ptrs_gpu = cuda.mem_alloc(ptrs_host.nbytes)
                lit_gpu = cuda.mem_alloc(max(literal_host.nbytes, 4))
                masks = cuda.mem_alloc(max(bank._mask_bytes(1), 4))
                counts = cuda.mem_alloc(max(clauses * 4, 4))
                included = cuda.mem_alloc(max(clauses * 4, 4))
                cuda.memcpy_htod(ptrs_gpu, ptrs_host)
                cuda.memcpy_htod(lit_gpu, literal_host)
                extraction = (ptrs_gpu, lit_gpu, included)
        else:
            ids_gpu, only_gpu, masks, counts = cached[1:5]
    except (MemoryError, cuda.MemoryError):
        # Optional fast-path allocations must not crowd out the exact legacy
        # matcher when staging fails. Earlier prediction work may be in flight.
        core._CTX.synchronize()
        bank._ae_hidden_index_cache = None
        bank._shared_match_cache = None
        scratch = getattr(bank, "_tc_scratch", {})
        scratch.pop("ae_hidden_mismatch", None)
        scratch.pop("ae_hidden_scores", None)
        return None

    if cached is None:
        if extraction is not None:
            ptrs_gpu, lit_gpu, included = extraction
            bank._extract(ptrs_gpu, lit_gpu, masks, counts, included, 1, 0)
            bank._shared_match_cache = (key[:6], (masks, counts, included),
                                        (ptrs_gpu, lit_gpu), {})
        index_fn.prepared_call(
            ((clauses + 3) // 4, 1, 1), (128, 1, 1),
            masks, counts, ids_gpu, only_gpu, clauses, chunks, features)
        bank._ae_hidden_index_cache = (key, ids_gpu, only_gpu, masks, counts)
    for start in range(0, n, batch_rows):
        stop = min(start + batch_rows, n)
        batch = encoded[start:stop]
        current_rows = stop - start
        x_gpu = first_x if start == 0 else bank._upload_x(batch)
        mismatch_fn.prepared_call(
            ((current_rows * clauses + 255) // 256, 1, 1), (256, 1, 1),
            x_gpu, masks, counts, ids_gpu, mismatch_gpu,
            current_rows, clauses, chunks, features)
        score_fn.prepared_call(
            ((current_rows * heads + 7) // 8, 1, 1), (256, 1, 1),
            mismatch_gpu, only_gpu, weights, head_gpu, score_gpu,
            current_rows, clauses, heads)
        cuda.memcpy_dtoh(scores[start:stop], score_gpu)
    return scores
