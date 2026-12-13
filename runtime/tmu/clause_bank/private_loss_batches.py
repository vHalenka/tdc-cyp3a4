"""Ordered private Tensor training with resident inputs and fused feedback."""

import numpy as np

from tmu.clause_bank.tensor_data import EncodedData


def supports_ordered_loss_batches(banks):
    first = banks[0]
    if not hasattr(first, "match_batch_device"):
        return False
    from tmu.clause_bank.clause_bank_tensor_core import ClauseBankTensorCore

    return (type(first) is ClauseBankTensorCore and first.batch_size > 1
            and len(banks) <= 65535 and not first.patch_scales
            and getattr(first, "tensor_matcher", "auto") == "auto")


def train(model, banks, values, targets, shuffle):
    from tmu.clause_bank.clause_bank_tensor_core import _tc_module, cuda
    from tmu.models.loss_guided import training_masks

    bank = banks[0]
    encoded = model.train_encoder_cache.get_encoded_data(values, encoder_func=bank.prepare_X_device)
    state = model._loss_guided_state
    active, literal = training_masks(model, bank, state.weights.shape)
    order = model.rng.permutation(len(targets)) if shuffle else np.arange(len(targets))
    if not len(order):
        return

    for item in banks:
        item._push()
    classes, clauses = state.weights.shape
    pointers = bank._upload_array("ordered_loss_banks", [int(item._ta_gpu) for item in banks], np.uint64)
    literals = bank._upload_array("ordered_loss_literals", literal, np.uint32)
    firing = np.empty((classes, clauses), np.uint8)
    fired = bank._tc_buf("ordered_loss_firing", firing.nbytes)
    controls = np.zeros((classes, clauses + 2), np.int32)
    feedback = bank._tc_buf("ordered_loss_controls", controls.nbytes)
    launch = _tc_module().get_function("tc_ordered_private_loss_step")
    launch.prepare("PPPPPPiiiiiifI")
    grid = ((clauses + 127) // 128, classes, 1)
    chunks, patches = int(bank.number_of_ta_chunks), int(bank.number_of_patches)
    specificity = bank.s[0] if isinstance(bank.s, (tuple, list, np.ndarray)) else bank.s
    if not np.isfinite(specificity) or float(specificity) <= 0:
        raise ValueError("s must be positive and finite")
    options = (clauses, chunks, int(bank.number_of_state_bits_ta), patches,
               int(bank.max_included_literals), int(bank.boost_true_positive_feedback),
               1.0 / float(specificity), int(bank._filter) & 0xffffffff)
    type_i = model.type_i_p if model.type_i_feedback else 0
    type_ii = model.type_ii_p if model.type_ii_feedback else 0
    row_bytes = chunks * patches * 4

    # The default stream orders input staging, feedback, and matching. When
    # the encoder fell back to host memory, bound the shuffle gather by VRAM.
    resident = isinstance(encoded, EncodedData)
    batch = int(bank.batch_size)
    if not resident:
        batch = min(batch, max(1, int(cuda.mem_get_info()[0]) // (4 * row_bytes)))
    previous = 0
    for start in range(0, len(order), batch):
        indices = order[start:start + batch]
        x_device = int(encoded) if resident else int(bank._upload_x(encoded[indices]))
        for local, sample in enumerate(indices):
            current = x_device + (int(sample) if resident else local) * row_bytes
            launch.prepared_call(grid, (128, 1, 1), pointers, previous, current,
                                 literals, feedback, fired, *options)
            cuda.memcpy_dtoh(firing, fired)
            updates = state.step_private(firing, targets[sample], active, type_i=type_i, type_ii=type_ii)
            previous = 0
            if updates.any():
                controls[:, 2:] = updates
                for cls, (item, decisions) in enumerate(zip(banks, updates)):
                    for mode, selected in enumerate((decisions > 0, decisions < 0)):
                        if selected.any():
                            controls[cls, mode] = item.rng.randint(1, 2**31 - 1)
                            item._host_valid = item._host_newer = False
                            item._prediction_generation = getattr(item, "_prediction_generation", 0) + 1
                cuda.memcpy_htod(feedback, controls)
                previous = current
        if not resident and previous:
            launch.prepared_call(grid, (128, 1, 1), pointers, previous, 0,
                                 literals, feedback, fired, *options)
            previous = 0
    if previous:
        launch.prepared_call(grid, (128, 1, 1), pointers, previous, 0,
                             literals, feedback, fired, *options)
    if previous or not resident:
        cuda.Context.synchronize()
