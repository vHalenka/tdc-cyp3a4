"""Experimental one-sample fused parallel Tensor autoencoder update.

The caller supplies the two existing bank RNG draws: decision seed first,
feedback seed second. This is an opt-in path for parallel feedback only.
"""

import os
import weakref

import numpy as np

from tmu.clause_bank.tensor_data import EncodedData, encoded_rows
from tmu.clause_bank.tensor_graph import CooperativeKernel, DriverError, GraphUnavailable, driver


_SIGNATURE = "P" * 7 + "i" * 8 + "f" * 3 + "I" * 3
_BATCH_SIGNATURE = "P" * 10 + "i" * 9 + "f" * 3 + "I"
_EPOCH_SIGNATURE = "P" * 12 + "i" * 9 + "f" * 3 + "I"
_KERNELS = weakref.WeakKeyDictionary()
_BATCH_KERNELS = weakref.WeakKeyDictionary()
_KERNELS8 = weakref.WeakKeyDictionary()
_BATCH_KERNELS8 = weakref.WeakKeyDictionary()
_EPOCH_KERNELS = weakref.WeakKeyDictionary()
_EPOCH_KERNELS8 = weakref.WeakKeyDictionary()
_EPOCH_MIRROR_KERNELS8 = weakref.WeakKeyDictionary()


def parallel_launch_blocks(clauses, multiprocessors, resident_per_sm, supported, warps=4):
    """Bound a cooperative grid by occupancy; retain a local-barrier fallback."""
    clauses = int(clauses)
    multiprocessors = int(multiprocessors)
    resident_per_sm = int(resident_per_sm)
    warps = int(warps)
    if min(clauses, multiprocessors, resident_per_sm, warps) < 1:
        raise ValueError("parallel autoencoder launch geometry must be positive")
    if not supported:
        return 1
    return min((clauses + warps - 1) // warps,
               4 * multiprocessors, resident_per_sm * multiprocessors)


def select_parallel_bits(bits, setting):
    """Select the register-only 8-bit path unless generic is requested."""
    setting = str(setting).strip().lower()
    if setting not in ("auto", "generic"):
        raise ValueError("TMU_AUTOENCODER_PARALLEL_BITS must be auto or generic")
    return "bits8" if int(bits) == 8 and setting == "auto" else "generic"


def select_parallel_mirror(bits, clauses, chunks, setting):
    """Use a bounded action-plane mirror when interleaved TA exceeds L2 scale."""
    setting = str(setting).strip().lower()
    if setting not in ("auto", "off", "on"):
        raise ValueError("TMU_AUTOENCODER_PARALLEL_MIRROR must be auto, off, or on")
    action_bytes = int(clauses) * int(chunks) * 4
    if int(bits) != 8 or action_bytes > 128 * 1024**2:
        return False
    if setting == "on":
        return True
    return setting == "auto" and int(clauses) >= 4096 and action_bytes * 8 >= 64 * 1024**2


def validate_parallel_batch_shapes(encoded_shape, literal_shape, heads_shape,
                                   labels_shape, seeds_shape, chunks):
    """Check metadata geometry without materializing any resident arrays."""
    if len(encoded_shape) != 2 or encoded_shape[0] < 1 or encoded_shape[1] != chunks:
        raise ValueError("fused autoencoder batch needs packed input rows")
    samples = int(encoded_shape[0])
    if (len(literal_shape) != 2 or literal_shape[0] < 1 or
            literal_shape[1] != chunks):
        raise ValueError("fused autoencoder per-head literals have wrong shape")
    if (tuple(heads_shape) != (samples,) or tuple(labels_shape) != (samples,) or
            tuple(seeds_shape) != (samples, 2)):
        raise ValueError("fused autoencoder metadata must align with samples")
    return samples, int(literal_shape[0])


def validate_parallel_epoch_shapes(encoded_shape, literal_shape, heads_shape,
                                   labels_shape, seeds_shape, draws_shape,
                                   chunks, clauses):
    """Check that flat samples contain every head once per outer gate."""
    samples, heads = validate_parallel_batch_shapes(
        encoded_shape, literal_shape, heads_shape, labels_shape,
        seeds_shape, chunks)
    if samples % heads:
        raise ValueError("fused autoencoder epochs need one sample per head and outer step")
    outer = samples // heads
    if tuple(draws_shape) != (outer, clauses):
        raise ValueError("fused autoencoder gate draws must match outer steps and clauses")
    return outer, heads, samples


def _kernel(bank, name="tc_autoencoder_parallel_one", signature=_SIGNATURE,
            cache=_KERNELS):
    from tmu.clause_bank import clause_bank_tensor_core as core

    cached = cache.get(bank)
    if cached is not None:
        return cached
    module = core._tc_module()
    function = module.get_function(name)
    function.prepare(signature)
    wanted_threads = 256 if int(bank.number_of_ta_chunks) >= 64 else 128
    max_threads = min(wanted_threads, int(bank._runtime.max_threads_per_block))
    attribute = getattr(core.cuda.function_attribute, "MAX_THREADS_PER_BLOCK", None)
    if attribute is not None:
        max_threads = min(max_threads, int(function.get_attribute(attribute)))
    threads = (max_threads // 32) * 32
    if threads < 32:
        raise RuntimeError("fused autoencoder kernel needs at least one warp")
    cooperative = None
    occupancy = 1
    try:
        if driver().cooperative_supported():
            cooperative = CooperativeKernel(core._TC_BINARY, name, signature)
            occupancy = cooperative.active_blocks(threads)
            if occupancy <= 0:
                cooperative = None
                occupancy = 1
    except (GraphUnavailable, DriverError):
        cooperative = None
    blocks = parallel_launch_blocks(
        bank.number_of_clauses, bank._runtime.multiprocessor_count,
        occupancy, cooperative is not None, threads // 32)
    bank._launch_policy().fixed(name, function, blocks, threads,
        "calculated resident grid; one warp owns each clause", cooperative=blocks > 1)
    result = (function, cooperative, threads, blocks)
    cache[bank] = result
    return result


def parallel_train_one(bank, encoded, weight_gpu, clause_active, literal_active,
                       label, T, type_i_p, type_ii_p, squared,
                       decision_seed, feedback_seed):
    """Apply one exact parallel-mode AE step with one CUDA launch.

    Weight decisions use the unmasked frozen match; feedback uses the target
    literal mask. The two seeds are consumed by the caller in their old order.
    """
    from tmu.clause_bank import clause_bank_tensor_core as core

    if int(bank.number_of_patches) != 1 or getattr(bank, "fuzzy_pattern", False):
        raise ValueError("fused autoencoder training requires flat, non-fuzzy input")
    rows = encoded_rows(encoded)
    chunks = int(bank.number_of_ta_chunks)
    clauses = int(bank.number_of_clauses)
    if rows.ndim != 2 or rows.shape != (1, chunks):
        raise ValueError("fused autoencoder training needs one packed input row")
    literal = (literal_active if isinstance(literal_active, EncodedData) else
               np.ascontiguousarray(literal_active, dtype=np.uint32).reshape(-1))
    if literal.shape != (chunks,) or clause_active.shape != (clauses,):
        raise ValueError("fused autoencoder masks have incompatible shapes")
    if int(T) <= 0:
        raise ValueError("T must be greater than zero for Tensor training")
    if not 1 <= int(bank.number_of_state_bits_ta) <= 16:
        raise ValueError("fused autoencoder state bits must be between 1 and 16")

    bank._require_imma()
    core._ensure_context()
    bank._push()
    variant = select_parallel_bits(
        bank.number_of_state_bits_ta,
        os.getenv("TMU_AUTOENCODER_PARALLEL_BITS", "auto"))
    if variant == "bits8":
        function, cooperative, threads, blocks = _kernel(
            bank, "tc_autoencoder_parallel_one_bits8", _SIGNATURE, _KERNELS8)
    else:
        function, cooperative, threads, blocks = _kernel(bank)

    x_gpu = bank._upload_x(rows)
    active_gpu = bank._upload_array("ae_parallel_active", clause_active, np.int32)
    literal_gpu = bank._upload_array("ae_parallel_literal", literal, np.uint32)
    partial_gpu = bank._tc_buf("ae_parallel_partial", blocks * 4)
    probability_gpu = bank._tc_buf("ae_parallel_probability", 4)
    s_value = bank.s[0] if isinstance(bank.s, (tuple, list, np.ndarray)) else bank.s
    inv_s = 1.0 if float(s_value) <= 0 else 1.0 / float(s_value)
    arguments = (
        bank._ta_gpu, x_gpu, weight_gpu, active_gpu, literal_gpu,
        partial_gpu, probability_gpu,
        clauses, chunks, int(bank.number_of_state_bits_ta), int(T),
        int(label != 0), int(bool(squared)), int(bank.boost_true_positive_feedback),
        int(bank.max_included_literals),
        float(type_i_p), float(type_ii_p), float(inv_s),
        int(bank._filter) & 0xffffffff,
        int(decision_seed) & 0xffffffff, int(feedback_seed) & 0xffffffff,
    )
    if blocks == 1:
        bank._time_call("ae_parallel_one", function.prepared_call,
                        (1, 1, 1), (threads, 1, 1), *arguments)
    else:
        bank._time_call("ae_parallel_one", cooperative.launch,
                        (blocks, 1, 1), (threads, 1, 1), arguments)
    from tmu.clause_bank.tensor_lifetime import retain_until_complete
    retain_until_complete(bank, rows, literal, arguments, cuda=core.cuda)
    bank._host_valid = False
    bank._host_newer = False
    bank._prediction_generation = getattr(bank, "_prediction_generation", 0) + 1
    return True


def parallel_train_batch(bank, encoded, weights_gpu, clause_active,
                         per_head_literals, heads, labels, seeds, T,
                         type_i_p, type_ii_p, squared):
    """Apply ordered parallel-mode AE steps in one cooperative launch.

    ``heads`` index rows of both the resident weight matrix and literal-mask
    matrix. ``seeds[:, 0]`` and ``seeds[:, 1]`` hold the existing per-head
    decision and feedback draws in order.
    """
    from tmu.clause_bank import clause_bank_tensor_core as core

    if int(bank.number_of_patches) != 1 or getattr(bank, "fuzzy_pattern", False):
        raise ValueError("fused autoencoder training requires flat, non-fuzzy input")
    rows = encoded_rows(encoded)
    chunks = int(bank.number_of_ta_chunks)
    samples, head_count = validate_parallel_batch_shapes(
        rows.shape, per_head_literals.shape, heads.shape, labels.shape,
        seeds.shape, chunks)
    clauses = int(bank.number_of_clauses)
    if clause_active.shape != (clauses,):
        raise ValueError("fused autoencoder active mask has the wrong shape")
    if int(T) <= 0:
        raise ValueError("T must be greater than zero for Tensor training")
    if not 1 <= int(bank.number_of_state_bits_ta) <= 16:
        raise ValueError("fused autoencoder state bits must be between 1 and 16")

    bank._require_imma()
    core._ensure_context()
    bank._push()
    variant = select_parallel_bits(
        bank.number_of_state_bits_ta,
        os.getenv("TMU_AUTOENCODER_PARALLEL_BITS", "auto"))
    if variant == "bits8":
        function, cooperative, threads, blocks = _kernel(
            bank, "tc_autoencoder_parallel_batch_bits8", _BATCH_SIGNATURE,
            _BATCH_KERNELS8)
    else:
        function, cooperative, threads, blocks = _kernel(
            bank, "tc_autoencoder_parallel_batch", _BATCH_SIGNATURE, _BATCH_KERNELS)
    x_gpu = bank._upload_x(rows)
    active_gpu = bank._upload_array("ae_parallel_batch_active", clause_active, np.int32)
    literal_gpu = bank._upload_array("ae_parallel_batch_literal", per_head_literals, np.uint32)
    heads_gpu = bank._upload_array("ae_parallel_batch_heads", heads, np.int32)
    labels_gpu = bank._upload_array("ae_parallel_batch_labels", labels, np.int32)
    seeds_gpu = bank._upload_array("ae_parallel_batch_seeds", seeds, np.uint32)
    partial_gpu = bank._tc_buf("ae_parallel_batch_partial", blocks * 4)
    probability_gpu = bank._tc_buf("ae_parallel_batch_probability", 4)
    s_value = bank.s[0] if isinstance(bank.s, (tuple, list, np.ndarray)) else bank.s
    inv_s = 1.0 if float(s_value) <= 0 else 1.0 / float(s_value)
    arguments = (
        bank._ta_gpu, x_gpu, weights_gpu, active_gpu, literal_gpu,
        heads_gpu, labels_gpu, seeds_gpu, partial_gpu, probability_gpu,
        samples, head_count, clauses, chunks, int(bank.number_of_state_bits_ta),
        int(T), int(bool(squared)), int(bank.boost_true_positive_feedback),
        int(bank.max_included_literals),
        float(type_i_p), float(type_ii_p), float(inv_s),
        int(bank._filter) & 0xffffffff,
    )
    if blocks == 1:
        bank._time_call("ae_parallel_batch", function.prepared_call,
                        (1, 1, 1), (threads, 1, 1), *arguments)
    else:
        bank._time_call("ae_parallel_batch", cooperative.launch,
                        (blocks, 1, 1), (threads, 1, 1), arguments)
    from tmu.clause_bank.tensor_lifetime import retain_until_complete
    retain_until_complete(bank, rows, per_head_literals, heads, labels, seeds, arguments, cuda=core.cuda)
    bank._host_valid = False
    bank._host_newer = False
    bank._prediction_generation = getattr(bank, "_prediction_generation", 0) + 1
    return True


def parallel_train_epochs(bank, encoded, weights_gpu, base_clause_active,
                          per_head_literals, heads, labels, seeds, gate_draws,
                          T, type_i_p, type_ii_p, squared):
    """Apply ordered outer steps with a weight-dependent gate before each.

    Samples are flattened as ``outer * head_count + local_head``. Their
    device head IDs may be shuffled within each outer step. The caller plans
    draws and seed pairs in the existing RNG order before this launch.
    """
    from tmu.clause_bank import clause_bank_tensor_core as core

    if int(bank.number_of_patches) != 1 or getattr(bank, "fuzzy_pattern", False):
        raise ValueError("fused autoencoder training requires flat, non-fuzzy input")
    rows = encoded_rows(encoded)
    chunks = int(bank.number_of_ta_chunks)
    clauses = int(bank.number_of_clauses)
    outer, head_count, samples = validate_parallel_epoch_shapes(
        rows.shape, per_head_literals.shape, heads.shape, labels.shape,
        seeds.shape, gate_draws.shape, chunks, clauses)
    if base_clause_active.shape != (clauses,):
        raise ValueError("fused autoencoder base clause mask has the wrong shape")
    if int(T) <= 0:
        raise ValueError("T must be greater than zero for Tensor training")
    if not 1 <= int(bank.number_of_state_bits_ta) <= 16:
        raise ValueError("fused autoencoder state bits must be between 1 and 16")

    bank._require_imma()
    core._ensure_context()
    bank._push()
    try:
        variant = select_parallel_bits(
            bank.number_of_state_bits_ta,
            os.getenv("TMU_AUTOENCODER_PARALLEL_BITS", "auto"))
        mirror_gpu = None
        if variant == "bits8":
            if select_parallel_mirror(
                    bank.number_of_state_bits_ta, clauses, chunks,
                    os.getenv("TMU_AUTOENCODER_PARALLEL_MIRROR", "auto")):
                try:
                    mirror_gpu = bank._tc_buf("ae_parallel_epoch_mirror", clauses * chunks * 4)
                except core.cuda.MemoryError:
                    # The mirror is optional; retain the existing bits8 path.
                    getattr(bank, "_tc_scratch", {}).pop("ae_parallel_epoch_mirror", None)
            if mirror_gpu is not None:
                function, cooperative, threads, blocks = _kernel(
                    bank, "tc_autoencoder_parallel_epochs_bits8_mirror",
                    _EPOCH_SIGNATURE + "P", _EPOCH_MIRROR_KERNELS8)
                if cooperative is None:
                    getattr(bank, "_tc_scratch", {}).pop("ae_parallel_epoch_mirror", None)
                    mirror_gpu = None
            if mirror_gpu is None:
                function, cooperative, threads, blocks = _kernel(
                    bank, "tc_autoencoder_parallel_epochs_bits8", _EPOCH_SIGNATURE,
                    _EPOCH_KERNELS8)
        else:
            function, cooperative, threads, blocks = _kernel(
                bank, "tc_autoencoder_parallel_epochs", _EPOCH_SIGNATURE,
                _EPOCH_KERNELS)
        x_gpu = bank._upload_x(rows)
        active_gpu = bank._upload_array("ae_parallel_epoch_active", base_clause_active, np.int32)
        literal_gpu = bank._upload_array("ae_parallel_epoch_literal", per_head_literals, np.uint32)
        heads_gpu = bank._upload_array("ae_parallel_epoch_heads", heads, np.int32)
        labels_gpu = bank._upload_array("ae_parallel_epoch_labels", labels, np.int32)
        seeds_gpu = bank._upload_array("ae_parallel_epoch_seeds", seeds, np.uint32)
        draws_gpu = bank._upload_array("ae_parallel_epoch_draws", gate_draws, np.float32)
        gate_gpu = bank._tc_buf("ae_parallel_epoch_gate", clauses * 4)
        partial_gpu = bank._tc_buf("ae_parallel_epoch_partial", blocks * 4)
        probability_gpu = bank._tc_buf("ae_parallel_epoch_probability", 4)
        s_value = bank.s[0] if isinstance(bank.s, (tuple, list, np.ndarray)) else bank.s
        inv_s = 1.0 if float(s_value) <= 0 else 1.0 / float(s_value)
        arguments = (
            bank._ta_gpu, x_gpu, weights_gpu, active_gpu, literal_gpu,
            heads_gpu, labels_gpu, seeds_gpu, draws_gpu, gate_gpu,
            partial_gpu, probability_gpu,
            outer, head_count, clauses, chunks, int(bank.number_of_state_bits_ta),
            int(T), int(bool(squared)), int(bank.boost_true_positive_feedback),
            int(bank.max_included_literals),
            float(type_i_p), float(type_ii_p), float(inv_s),
            int(bank._filter) & 0xffffffff,
        )
        if mirror_gpu is not None:
            arguments += (mirror_gpu,)
    except (MemoryError, core.cuda.MemoryError):
        # No feedback has launched, so the caller may replay the reference
        # path. Release optional epoch staging before that replay allocates.
        scratch = getattr(bank, "_tc_scratch", None)
        if scratch is not None:
            for name in tuple(scratch):
                if name.startswith("ae_parallel_epoch_"):
                    scratch.pop(name, None)
        return False
    if mirror_gpu is not None:
        initializer = core._tc_module().get_function("tc_autoencoder_parallel_mirror_init")
        initializer.prepare("PPii")
        grid = min((clauses * chunks + 255) // 256, 1024)
        bank._time_call("ae_parallel_mirror_init", initializer.prepared_call,
                        (grid, 1, 1), (256, 1, 1), mirror_gpu, bank._ta_gpu,
                        clauses, chunks)
    if blocks == 1:
        bank._time_call("ae_parallel_epochs", function.prepared_call,
                        (1, 1, 1), (threads, 1, 1), *arguments)
    else:
        bank._time_call("ae_parallel_epochs", cooperative.launch,
                        (blocks, 1, 1), (threads, 1, 1), arguments)
    from tmu.clause_bank.tensor_lifetime import retain_until_complete
    retain_until_complete(bank, rows, per_head_literals, heads, labels, seeds, gate_draws, arguments, cuda=core.cuda)
    bank._host_valid = False
    bank._host_newer = False
    bank._prediction_generation = getattr(bank, "_prediction_generation", 0) + 1
    return True
