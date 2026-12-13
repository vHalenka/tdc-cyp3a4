"""Explicit resident CUDA-core clause bank with packed-bit clause matching.

State extraction, feedback, reductions, and checkpoint behavior are shared
with ClauseBankTensorCore. Only the two matching kernels change. The runtime
marker prevents a Tensor Core graph matcher from replacing this path.
"""
from dataclasses import replace

from tmu.clause_bank.clause_bank_cuda import load_cuda_kernel
from tmu.clause_bank.clause_bank_tensor_core import ClauseBankTensorCore


class ClauseBankCUDAResident(ClauseBankTensorCore):
    """Device-resident learning with ordinary CUDA integer matching lanes."""

    _native_cuda_resident = True

    def _initialize_device_state(self):
        super()._initialize_device_state()
        module, binary = load_cuda_kernel([], "cuda/native_resident.cu", return_binary=True)
        self._imma_fn = module.get_function("native_match_flat")
        self._imma_fn.prepare("PPPPPPiiiiiii")
        self._conv_match_fn = module.get_function("native_match_conv")
        self._conv_match_fn.prepare("PPPPPPPiiiiiiiIiii")
        self._runtime = replace(self._runtime, matcher="native_cuda")
        self._native_launch_binary = binary
        self._launch_policy().bind("native_match_flat", self._imma_fn, binary)
        self._launch_policy().bind("native_match_conv", self._conv_match_fn, binary)

    def _training_mode(self):
        from tmu.models.base import validate_training_configuration

        mode = getattr(self, "training_mode", "frozen")
        validate_training_configuration("TENSOR", mode, getattr(self, "max_weight", None))
        return mode

    def fit_regression(self, encoded_X, encoded_Y, weights, clause_active,
                       literal_active, sample_order, T, weighted_clauses,
                       batch_size=1, data_key=None, feedback_rng='parallel'):
        if self._training_mode() != "frozen":
            return super().fit_regression(
                encoded_X, encoded_Y, weights, clause_active, literal_active,
                sample_order, T, weighted_clauses, batch_size=batch_size,
                data_key=data_key, feedback_rng=feedback_rng)
        if getattr(self, "_async_epoch", None) is not None:
            self._async_epoch.invalidate()
        from tmu.clause_bank.tensor_regression import fit_regression

        return fit_regression(
            self, encoded_X, encoded_Y, weights, clause_active, literal_active,
            sample_order, T, weighted_clauses, batch_size,
            weight_owner=getattr(self, "_resident_weight_owner", None),
            feedback_rng=feedback_rng)

    def predict_regression(self, encoded_X, weights):
        from tmu.clause_bank.tensor_regression import validate_encoded

        validate_encoded(self, encoded_X)
        return self.predict_class_sums(
            [0], [self], [weights], encoded_X,
            weight_owner=getattr(self, "_resident_weight_owner", None))[:, 0]
