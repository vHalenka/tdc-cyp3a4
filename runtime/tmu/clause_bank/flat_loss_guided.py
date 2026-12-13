"""Resident, ordered loss-guided training for shared Tensor clause banks."""

from pathlib import Path

import numpy as np

from tmu.clause_bank.clause_bank_cuda import load_cuda_kernel
from tmu.clause_bank.clause_bank_tensor_core import _ensure_context, cuda
from tmu.clause_bank.tensor_data import EncodedData
from tmu.clause_bank.tensor_graph import CooperativeKernel


_module = None
_cached_epoch = None
_weight_extrema = None


def _kernels():
    global _module, _cached_epoch, _weight_extrema
    context = _ensure_context()
    if _module is not None:
        return _module
    directory = Path(__file__).with_name("cuda")
    source = "\n".join(directory.joinpath(name).read_text() for name in
                       ("tensor_ta_update.cuh", "graph_loss_guided.cu", "flat_loss_guided.cu"))
    module, binary = load_cuda_kernel([], "cuda/graph.cu", return_binary=True, extra_source=source)
    signature = "P"*17 + "i"*9 + "I" + "f"*10
    epoch = CooperativeKernel(binary, "flat_loss_epoch", signature)
    if not epoch.supported():
        raise RuntimeError("Loss-guided Tensor training requires cooperative CUDA launches")
    seed = module.get_function("graph_init_rng")
    seed.prepare("PiI")
    masks = module.get_function("flat_loss_pack_masks")
    masks.prepare("PPPPPiii")
    patches = module.get_function("flat_loss_pack_patches")
    patches.prepare("PPPiii")
    score = module.get_function("flat_loss_scores")
    score.prepare("PPPii")
    feedback_table = module.get_function("flat_loss_build_half_table")
    feedback_table.prepare("")
    feedback_table.prepared_call((8, 1, 1), (128, 1, 1))
    # The cooperative driver and PyCUDA load separate module instances.
    half_table, _ = module.get_global("flat_loss_half_table")
    resident = epoch.active_blocks(128) * context.get_device().multiprocessor_count
    _cached_epoch = CooperativeKernel(binary, "flat_loss_cached_epoch", signature)
    _weight_extrema = module.get_function("flat_loss_weight_extrema")
    _weight_extrema.prepare("PPii")
    _module = module, epoch, seed, masks, patches, score, int(half_table), resident
    return _module


def _upload(bank, name, value, dtype):
    return bank._upload_array("loss_guided_" + name, value, dtype)


def _use_patch_bitmaps(clauses, patches):
    return clauses >= 1000 and patches >= 128


def _use_word_feedback(specificity, chunks):
    return specificity == 2 and chunks >= 24


def _use_cached_extrema(clauses, classes, mode, rows, patches):
    return patches == 1 and mode < 2 and classes >= 8 and clauses >= 512 and rows >= 128


def train(model, encoded, targets, order, active, literals):
    bank, state = model.clause_bank, model._loss_guided_state
    if getattr(model, "_loss_guided_device_error", False):
        raise RuntimeError("Loss-guided weights could not be recovered after a CUDA failure")
    if not len(order):
        return
    _, epoch, initialize_rng, pack_masks, pack_patches, _, half_table, resident = _kernels()
    clauses = state.weights.shape[1]
    classes = state.weights.shape[0]
    blocks = min((clauses + 127) // 128, resident)
    if blocks < 1:
        raise RuntimeError("CUDA cannot schedule a loss-guided training block")
    chunks, bits, patches = (int(bank.number_of_ta_chunks), int(bank.number_of_state_bits_ta),
                             int(bank.number_of_patches))
    if bank.patch_scales:
        raise ValueError("Loss-guided Tensor training requires one patch geometry")
    s = float(bank.s)
    if not np.isfinite(s) or s <= 0:
        raise ValueError("s must be positive and finite")
    if not _use_word_feedback(s, chunks):
        half_table = 0
    mode = {"ce": 2 if state.independent else 0, "sce": 1, "asl": 3, "mse": 4}[state.loss]
    extrema = 0
    if _use_cached_extrema(clauses, classes, mode, len(order), patches):
        if blocks <= _cached_epoch.active_blocks(128) * cuda.Context.get_device().multiprocessor_count:
            try:
                extrema = bank._tc_buf("loss_guided_extrema", clauses * 8)
            except cuda.MemoryError:
                pass
            else:
                epoch = _cached_epoch
    bank._push()
    label_dtype = np.float32 if state.loss == "mse" else np.int32
    weights = _upload(bank, "weights", state.weights, np.float32)
    if extrema:
        _weight_extrema.prepared_call(((clauses + 127)//128, 1, 1), (128, 1, 1),
                                      weights, extrema, classes, clauses)
    literals = _upload(bank, "literals", literals, np.uint32)
    if active is None:
        active = np.ones(clauses, np.uint8)
    active = _upload(bank, "active", active, np.uint8)
    rand = bank._tc_buf("loss_guided_random", clauses * 4)
    seed = int(model.rng.randint(1, 2**32, dtype=np.uint32))
    initialize_rng.prepared_call(((clauses + 127)//128, 1, 1), (128, 1, 1),
                                 rand, clauses, seed)
    firing = bank._tc_buf("loss_guided_firing", clauses)
    partial = bank._tc_buf("loss_guided_partial", blocks * classes * 4)
    stats = bank._tc_buf("loss_guided_stats", classes * 16)
    window = min(int(bank.batch_size), max(8, min(128, 32_000_000 // (clauses * patches))))
    patch_tiles = ((patches + 31) // 32) * chunks
    mask_bytes = 8 * clauses * chunks + clauses * 4
    bitmap_bytes = window * patch_tiles * 32 * 4 if _use_patch_bitmaps(clauses, patches) else 0
    masks = addresses = counts = bitmaps = 0
    free_bytes = int(cuda.mem_get_info()[0])
    if (bitmap_bytes or (patches == 1 and chunks >= 24)) and mask_bytes + bitmap_bytes <= free_bytes // 4:
        name = "loss_guided_bitmaps" if bitmap_bytes else "loss_guided_text_masks"
        try:
            masks = int(bank._tc_buf(name, mask_bytes + bitmap_bytes))
            addresses = masks + clauses * chunks * 4
            counts = addresses + clauses * chunks * 4
            bitmaps = masks + mask_bytes if bitmap_bytes else 0
        except cuda.MemoryError:
            masks = addresses = counts = bitmaps = 0
    if counts:
        pack_masks.prepared_call(((clauses + 127)//128, 1, 1), (128, 1, 1),
                                 bank._ta_gpu, literals, masks, addresses, counts, clauses, chunks, bits)
    options = (clauses, classes, chunks, bits, patches, int(bank.max_included_literals),
               int(bank.boost_true_positive_feedback), mode, int(bank._filter) & 0xffffffff, 1/s,
               state.learning_rate, state.feedback_rate, model.type_i_p, model.type_ii_p,
               state.sce_alpha, state.sce_beta, state.asl_gamma_pos, state.asl_gamma_neg, state.asl_clip)
    resident_rows = isinstance(encoded, EncodedData) or encoded.nbytes < int(cuda.mem_get_info()[0]) // 2
    if resident_rows:
        try:
            encoded_device = bank._upload_x(encoded)
        except cuda.MemoryError:
            if isinstance(encoded, EncodedData):
                raise
            resident_rows = False
    if resident_rows:
        schedule = _upload(bank, "schedule", order, np.int32)
        labels = _upload(bank, "targets", targets, label_dtype)
    else:
        row_bytes = encoded.nbytes // len(encoded)
        window = min(window, max(1, int(cuda.mem_get_info()[0]) // (4 * row_bytes)))
    bank._host_valid = False
    bank._host_newer = False
    bank._prediction_generation = getattr(bank, "_prediction_generation", 0) + 1
    try:
        for start in range(0, len(order), window):
            count = min(window, len(order)-start)
            if resident_rows:
                sample_pointer = int(schedule) + start * 4
            else:
                ids = order[start:start+count]
                encoded_device = bank._upload_x(encoded[ids])
                sample_pointer = _upload(bank, "schedule", np.arange(count), np.int32)
                labels = _upload(bank, "targets", targets[ids], label_dtype)
            if bitmaps:
                pack_patches.prepared_call(((count * patch_tiles + 3) // 4, 1, 1), (128, 1, 1),
                                           encoded_device, sample_pointer, bitmaps, count, patches, chunks)
            epoch.launch((blocks, 1, 1), (128, 1, 1),
                         (bank._ta_gpu, encoded_device, sample_pointer, labels, literals,
                          active, weights, rand, firing, partial, stats, masks, addresses, counts, bitmaps,
                          half_table, extrema, count, *options))
    finally:
        # Earlier windows may already have updated automata. Keep their
        # corresponding real weights when a later submission fails.
        model._loss_guided_device_error = True
        cuda.memcpy_dtoh(state.weights, weights)
        model._loss_guided_device_error = False


def predict_votes(model, encoded):
    if getattr(model, "_loss_guided_device_error", False):
        raise RuntimeError("Loss-guided weights could not be recovered after a CUDA failure")
    bank, state = model.clause_bank, model._loss_guided_state
    _, _, _, _, _, score, _, _ = _kernels()
    classes, clauses = state.weights.shape
    weights = _upload(bank, "weights", state.weights, np.float32)
    out = np.empty((len(encoded), classes), np.float32)
    block = max(1, min(1024, 1_048_576//clauses))
    workspace = bank._tc_buf("loss_guided_predict", block * classes * 4)
    for start in range(0, len(encoded), block):
        end = min(start + block, len(encoded))
        matches, _ = bank.match_batch_device(encoded[start:end], reject_empty=True)
        score.prepared_call(((end-start)*classes, 1, 1), (128, 1, 1),
                            matches.sample_major, weights, workspace, classes, clauses)
        cuda.memcpy_dtoh(out[start:end], workspace)
    return out
