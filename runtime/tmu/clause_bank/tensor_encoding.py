"""Select dense input storage without expanding byte arrays on the host."""
import numpy as np


def raw_input(X, rows, features):
    dtype = np.uint8 if getattr(X, "dtype", None) == np.dtype(np.uint8) else np.uint32
    return np.require(X, dtype=dtype, requirements=["C", "A"]).reshape(rows, features)


def encoding_kernel(bank, raw, patches=False):
    if raw.dtype != np.uint8:
        return bank._encode_patch_fn if patches else bank._encode_fn
    attribute = "_encode_patch_u8_fn" if patches else "_encode_u8_fn"
    function = getattr(bank, attribute, None)
    if function is None:
        from tmu.clause_bank.clause_bank_tensor_core import _tc_module
        function = _tc_module().get_function("tc_encode_patches_u8" if patches else "tc_encode_flat_u8")
        function.prepare("PPiiiiiiii" if patches else "PPii")
        setattr(bank, attribute, function)
    return function
