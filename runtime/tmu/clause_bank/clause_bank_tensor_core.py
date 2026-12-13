# Tensor-core clause bank.
# The include test uses packed binary Tensor Cores on SM80-SM90 and an INT8
# Tensor Core fallback elsewhere. Training keeps the mask fixed for a minibatch
# and applies the same Type I / Type II rule on CUDA cores. predict() uses the
# selected matcher over the encoded batch and rejects empty clauses.
# The match grid is one block per row tile, class, and 8-clause panel, so the
# streaming multiprocessors share the work. The model batch_size controls how
# long the include mask stays fixed.
#
# This bank stands on BaseClauseBank. The device state and the kernels live in
# this module and cuda/tensor_core.cu.

import atexit
import os
from pathlib import Path
from dataclasses import dataclass
from contextlib import contextmanager

import numpy as np
from scipy.sparse import issparse

import tmu.tools
from tmu.clause_bank.tensor_data import EncodedData, encoded_rows
from tmu.clause_bank.flat_epoch import try_flat_epoch, UpdateSums
from tmu.clause_bank.base_clause_bank import BaseClauseBank
from tmu.clause_bank.tensor_feedback import TensorTypeIIIMixin
from tmu.clause_bank import tensor_state
from tmu.clause_bank.tensor_shared import TensorSharedMixin
from tmu.clause_bank.clause_bank_cuda import load_cuda_kernel

try:
    import pycuda.driver as cuda
    _CUDA = True
except Exception:
    cuda = None
    _CUDA = False

_CTX = None
_OWNS_CONTEXT = False
_TC_MODULE = None
_TC_BINARY = None
_CLEANED = False
# Partial panel scores stay under this so a long test set does not allocate
# one buffer for every clause panel at once.
_PARTIAL_BYTES = 64 * 1024 * 1024
_MAX_FEEDBACK_BATCH = (48 * 1024) // 4


@dataclass(frozen=True)
class FeedbackLaunch:
    threads: int
    shared_bytes: int
    batch_limit: int

    def grid(self, clauses, slots):
        return int(clauses), int(slots), 1


@dataclass(frozen=True)
class TensorCoreRuntime:
    compute_capability: tuple
    matcher: str
    max_threads_per_block: int
    shared_memory_per_block: int
    multiprocessor_count: int
    max_grid_z: int
    total_memory: int
    partial_bytes: int

    def row_launch(self, rows):
        rows = max(1, int(rows))
        max_warps = max(1, min(8, self.max_threads_per_block // 32))
        wanted_warps = 1
        for candidate in (2, 4, 8):
            if rows >= candidate * 16 and candidate <= max_warps:
                wanted_warps = candidate
        threads = wanted_warps * 32
        return wanted_warps * 16, threads

    def match_launch(self, rows, panels, slots):
        """Size row tiles while keeping enough independent blocks for the GPU."""
        rows = max(1, int(rows))
        panels = max(1, int(panels))
        slots = max(1, int(slots))
        _tile_rows, threads = self.row_launch(rows)
        warps = threads // 32
        target_blocks = max(1, self.multiprocessor_count * 2)
        column_blocks = panels * slots
        while warps > 1:
            row_tiles = (rows + warps * 16 - 1) // (warps * 16)
            if row_tiles * column_blocks >= target_blocks:
                break
            warps //= 2
        return warps * 16, warps * 32

    def feedback_launch(self, samples, chunks):
        batch_limit = ((self.shared_memory_per_block - 4) // 4) * 4
        samples = min(max(1, int(samples)), batch_limit)
        chunk_warps = max(1, (max(1, int(chunks)) + 31) // 32)
        # Two warps are faster for the unrolled feedback kernel on Hopper.
        warp_limit = 2 if self.compute_capability == (9, 0) else 8
        max_warps = max(1, min(warp_limit, self.max_threads_per_block // 32))
        warps = min(chunk_warps, max_warps)
        shared_bytes = ((samples + 3) // 4) * 4 + 4
        return FeedbackLaunch(
            threads=warps * 32,
            shared_bytes=shared_bytes,
            batch_limit=batch_limit,
        )

    def prediction_batch_rows(self, rows, chunks, slots):
        rows = max(1, int(rows))
        bytes_per_row = max(4, int(chunks) * 4 + int(slots) * 4)
        budget = max(16 * 1024**2, self.total_memory // 16)
        return min(rows, max(16, budget // bytes_per_row))


def _runtime_attribute(attributes, name, default):
    if name in attributes:
        return int(attributes[name])
    for key, value in attributes.items():
        key_name = getattr(key, "name", str(key))
        if key_name == name or key_name.endswith(f".{name}"):
            return int(value)
    return int(default)


def build_tensor_core_runtime(
        compute_capability,
        attributes,
        total_memory,
        matcher=None,
):
    capability = tuple(int(part) for part in compute_capability)
    validate_compute_capability(capability)
    selected = (matcher or os.getenv("TMU_TENSOR_MATCHER", "auto")).strip().lower()
    if selected not in {"auto", "bmma", "imma"}:
        raise ValueError("Tensor matcher must be auto, bmma, or imma")
    binary_supported = (8, 0) <= capability <= (9, 0)
    if selected == "bmma" and not binary_supported:
        raise RuntimeError(
            f"BMMA is supported by this backend on SM80-SM90; found {capability[0]}.{capability[1]}"
        )
    if selected == "auto":
        selected = "bmma" if binary_supported else "imma"
    default_shared = _runtime_attribute(
        attributes, "MAX_SHARED_MEMORY_PER_BLOCK", 48 * 1024)
    optin_shared = _runtime_attribute(
        attributes, "MAX_SHARED_MEMORY_PER_BLOCK_OPTIN", default_shared)
    max_threads = _runtime_attribute(attributes, "MAX_THREADS_PER_BLOCK", 1024)
    multiprocessors = _runtime_attribute(attributes, "MULTIPROCESSOR_COUNT", 1)
    max_grid_z = _runtime_attribute(attributes, "MAX_GRID_DIM_Z", 65535)
    shared_memory = max(default_shared, optin_shared)
    if max_threads < 32:
        raise RuntimeError("TensorCore requires a device block limit of at least 32 threads")
    if shared_memory < 8:
        raise RuntimeError("TensorCore feedback requires at least 8 bytes of shared memory")
    if multiprocessors < 1:
        raise RuntimeError("TensorCore requires at least one GPU multiprocessor")
    if max_grid_z < 1:
        raise RuntimeError("TensorCore requires a positive grid Z limit")
    total_memory = max(1, int(total_memory))
    partial_bytes = min(256 * 1024**2, max(16 * 1024**2, total_memory // 64))
    return TensorCoreRuntime(
        compute_capability=capability,
        matcher=selected,
        max_threads_per_block=max_threads,
        shared_memory_per_block=shared_memory,
        multiprocessor_count=multiprocessors,
        max_grid_z=max_grid_z,
        total_memory=total_memory,
        partial_bytes=partial_bytes,
    )


def _runtime_for_device(device):
    attributes = {}
    for name in (
            "MAX_THREADS_PER_BLOCK",
            "MAX_SHARED_MEMORY_PER_BLOCK",
            "MAX_SHARED_MEMORY_PER_BLOCK_OPTIN",
            "MULTIPROCESSOR_COUNT",
            "MAX_GRID_DIM_Z",
    ):
        attribute = getattr(cuda.device_attribute, name, None)
        if attribute is not None:
            try:
                attributes[name] = device.get_attribute(attribute)
            except Exception:
                pass
    return build_tensor_core_runtime(
        compute_capability=device.compute_capability(),
        attributes=attributes,
        total_memory=device.total_memory(),
    )


def _commit_device_epoch(class_ids, banks, weights, packed_weights):
    for row, class_id in enumerate(class_ids):
        weights[row][:] = packed_weights[int(class_id)]
        banks[row]._host_valid = False
        banks[row]._prediction_generation = getattr(banks[row], "_prediction_generation", 0) + 1


def validate_tensor_core_configuration(
        number_of_patches,
        number_of_ta_chunks,
        number_of_state_bits_ta,
        batch_size,
        reuse_random_feedback,
        type_ia_ii_feedback_ratio,
):
    """Reject modes that the batched Tensor Core implementation cannot preserve."""
    if int(number_of_patches) < 1:
        raise ValueError("TensorCore requires at least one patch")
    if not 1 <= int(number_of_state_bits_ta) <= 16:
        raise ValueError("number_of_state_bits_ta must be between 1 and 16 for TensorCore")
    if int(batch_size) < 1:
        raise ValueError("batch_size must be at least 1 for TensorCore")
    if int(reuse_random_feedback):
        raise ValueError("reuse_random_feedback is not supported by TensorCore")
    if float(type_ia_ii_feedback_ratio) != 0.0:
        raise ValueError("type_ia_ii_feedback_ratio is not supported by TensorCore")


def validate_tensor_convolution_training(number_of_patches, mode):
    if int(number_of_patches) > 1 and mode not in ("frozen", "online"):
        raise ValueError("Tensor convolution supports frozen/online training; async is unsupported")


def validate_tensor_patch_geometry(X_shape, patch_dim):
    """Validate both axes before their product can conceal invalid geometry."""
    if patch_dim is None:
        return 1
    width = X_shape[1]
    height = X_shape[2] if len(X_shape) >= 3 else 1
    if (len(patch_dim) != 2
            or any(isinstance(value, (bool, np.bool_))
                   or not isinstance(value, (int, np.integer)) for value in patch_dim)
            or not 1 <= patch_dim[0] <= width
            or not 1 <= patch_dim[1] <= height):
        raise ValueError("patch_dim must have positive width and height within the input image")
    return (width - patch_dim[0] + 1) * (height - patch_dim[1] + 1)


def validate_compute_capability(compute_capability):
    """Require the first NVIDIA generation that implements INT8 m16n8k32."""
    capability = tuple(int(part) for part in compute_capability)
    if capability < (8, 0):
        raise RuntimeError(
            "TensorCore requires an NVIDIA GPU with compute capability 8.0 or newer; "
            f"found {capability[0]}.{capability[1]}"
        )


def _ensure_context():
    global _CTX, _OWNS_CONTEXT
    if not _CUDA:
        raise RuntimeError("PyCUDA is required for the TensorCore clause bank")
    try:
        cuda.init()
        if _CTX is None:
            current = cuda.Context.get_current()
            if current is None:
                _CTX = cuda.Device(0).make_context()
                _OWNS_CONTEXT = True
            else:
                _CTX = current
                _OWNS_CONTEXT = False
        validate_compute_capability(_CTX.get_device().compute_capability())
    except Exception as error:
        if isinstance(error, RuntimeError):
            raise
        raise RuntimeError(f"Unable to initialize the TensorCore CUDA context: {error}") from error
    return _CTX


def _cleanup_context():
    global _CTX, _CLEANED
    if _CLEANED or _CTX is None:
        return
    _CLEANED = True
    if _OWNS_CONTEXT:
        try:
            if cuda.Context.get_current() == _CTX:
                _CTX.pop()
            _CTX.detach()
        except Exception:
            pass
    _CTX = None


atexit.register(_cleanup_context)


def _tile_for(n, runtime=None):
    """Row tile and block size. One warp owns 16 rows of the m16n8 tile."""
    if runtime is not None:
        return runtime.row_launch(n)
    n = int(n)
    if n >= 128:
        return 128, 256
    if n >= 64:
        return 64, 128
    if n >= 32:
        return 32, 64
    return 16, 32


def _cuda_header(path):
    # PyCUDA writes generated source using the process locale. Universal C++
    # escapes preserve Unicode text while keeping that temporary source ASCII.
    return path.read_text(encoding="utf-8").encode("ascii", "backslashreplace").decode("ascii")


def _tc_module():
    global _TC_MODULE, _TC_BINARY
    _ensure_context()
    if _TC_MODULE is None:
        kernel_dir = Path(__file__).with_name("cuda")
        online_source = 'extern "C" {\n' + _cuda_header(kernel_dir / "flat_online.cuh") + "\n}"
        inspection_source = _cuda_header(kernel_dir / "tensor_inspection.cuh")
        mask_rng = os.getenv("TMU_TENSOR_MASK_RNG", "xorshift32")
        if mask_rng not in {"xorshift32", "mwc-prefix6"}:
            raise ValueError("TMU_TENSOR_MASK_RNG must be xorshift32 or mwc-prefix6")
        rng_source = []
        if mask_rng == "mwc-prefix6":
            rng_source = ["#define TMU_TENSOR_MASK_MWC_PREFIX6 1",
                          _cuda_header(kernel_dir / "tensor_prefix_rng.cuh")]
        _TC_MODULE, _TC_BINARY = load_cuda_kernel(
            [*rng_source, online_source, inspection_source,
             f"#define TMU_SHARD_OFFSET {int(os.getenv('_TMU_TENSOR_SHARD_OFFSET', '0'))}\n"
             f"#define TMU_SHARD_TOTAL {int(os.getenv('_TMU_TENSOR_SHARD_TOTAL', '0'))}"],
            "cuda/tensor_core.cu", return_binary=True,
            extra_source=(_cuda_header(kernel_dir / "flat_online_epoch.cuh") + "\n"
                          + _cuda_header(kernel_dir / "tensor_regression.cuh") + "\n"
                          + _cuda_header(kernel_dir / "tensor_regression_small.cuh") + "\n"
                          + _cuda_header(kernel_dir / "cpu_random.cuh") + "\n"
                          + _cuda_header(kernel_dir / "shared_cpu_compatible.cuh") + "\n"
                          + _cuda_header(kernel_dir / "tensor_autoencoder_cpu.cuh") + "\n"
                          + _cuda_header(kernel_dir / "tensor_autoencoder_cpu_block.cuh") + "\n"
                          + _cuda_header(kernel_dir / "tensor_autoencoder_cpu_precompute.cuh") + "\n"
                          + _cuda_header(kernel_dir / "tensor_autoencoder_cpu_direct.cuh") + "\n"
                          + _cuda_header(kernel_dir / "tensor_autoencoder_cpu_cooperative.cuh") + "\n"
                          + _cuda_header(kernel_dir / "tensor_flat_cpu_compatible.cuh") + "\n"
                          + _cuda_header(kernel_dir / "tensor_regression_cpu_compatible.cuh") + "\n"
                          + _cuda_header(kernel_dir / "tensor_shared.cuh") + "\n"
                          + _cuda_header(kernel_dir / "tensor_autoencoder_parallel.cuh") + "\n"
                          + _cuda_header(kernel_dir / "tensor_autoencoder_hidden_predict.cuh") + "\n"
                          + _cuda_header(kernel_dir / "tensor_autoencoder.cuh") + "\n"
                          + _cuda_header(kernel_dir / "tensor_sparse_encoding.cuh") + "\n"
                          + _cuda_header(kernel_dir / "tensor_fuzzy.cuh") + "\n"
                          + _cuda_header(kernel_dir / "tensor_fuzzy_feedback.cuh") + "\n"
                          + _cuda_header(kernel_dir / "coalesced_fptm.cuh") + "\n"
                          + _cuda_header(kernel_dir / "tensor_fuzzy_score_feedback.cuh") + "\n"
                          + _cuda_header(kernel_dir / "tensor_fuzzy_online.cuh") + "\n"
                          + _cuda_header(kernel_dir / "tensor_feedback.cuh") + "\n"
                          + _cuda_header(kernel_dir / "tensor_type_iii.cuh") + "\n"
                          + _cuda_header(kernel_dir / "tensor_multiscale.cuh") + "\n"
                          + _cuda_header(kernel_dir / "multigranular.cuh")))
    return _TC_MODULE


def _draw_feedback_seeds(rng, count):
    """Keep scalar RandomState draw order without one Python call per step."""
    return rng.randint(1, 2**31 - 1, size=int(count)).astype(np.uint32)


def _initialize_graph_device_planes(driver, pointer, clauses, chunks, bits):
    """Initialize bit-sliced graph automata directly in device memory."""
    rows = int(clauses) * int(chunks)
    driver.memset_d32(pointer, 0xffffffff, rows * int(bits))
    driver.memset_d2d32(int(pointer) + (int(bits) - 1) * 4, int(bits) * 4, 0, 1, rows)


class ClauseBankTensorCore(TensorSharedMixin, TensorTypeIIIMixin, BaseClauseBank):
    """TMU clause bank whose clause match runs on Tensor Cores."""

    def clause_bank_interface(self):
        """Return common storage operations and prepared Tensor matching."""
        from .tensor_contract import TensorClauseBankInterface
        return TensorClauseBankInterface(self)

    def __init__(
            self,
            seed: int,
            d: float,
            number_of_state_bits_ind: int,
            number_of_state_bits_ta: int,
            batch_size: int,
            incremental: bool,
            early_stop: bool = True,
            training_mode: str = "frozen",
            max_weight=None,
            graph_device_only: bool = False,
            tensor_matcher: str = "auto",
            **kwargs
    ):
        from tmu.clause_bank.tensor_multiscale import parse_patch_dims, patch_scales
        parsed_patches = parse_patch_dims(kwargs.get("patch_dim"))
        if parsed_patches:
            kwargs = dict(kwargs)
            kwargs["patch_dim"] = parsed_patches[0]
        if parsed_patches and len(parsed_patches) > 1:
            if training_mode != "frozen":
                raise ValueError("Multiple Tensor patch sizes require frozen training")
        requested_max = kwargs.get("max_included_literals")
        fuzzy_pattern = bool(kwargs.pop("fuzzy_pattern", False))
        literal_failures = kwargs.pop("literal_failures", None)
        fptm_vote = kwargs.pop("fptm_vote", "length_capped")
        fptm_include_threshold = kwargs.pop("fptm_include_threshold", None)
        fptm_reinforcement_cap = kwargs.pop("fptm_reinforcement_cap", "literal_count")
        train_batch = int(kwargs.pop("train_batch", 1))
        self.enable_type_iii = bool(kwargs.pop("enable_type_iii", False))
        if train_batch < 1:
            raise ValueError("train_batch must be at least 1")
        if fuzzy_pattern and (literal_failures is None or int(literal_failures) < 1):
            raise ValueError("fuzzy_pattern requires literal_failures >= 1")
        if fptm_vote not in ("length_capped", "julia"):
            raise ValueError("fptm_vote must be 'length_capped' or 'julia'")
        if fptm_vote == "julia" and (not fuzzy_pattern or int(literal_failures) > np.iinfo(np.int32).max):
            raise ValueError("fptm_vote='julia' requires fuzzy_pattern=True and an int32 LF")
        if fptm_include_threshold is not None or fptm_reinforcement_cap != "literal_count":
            from tmu.clause_bank.tensor_fuzzy import validate_live_fptm_options

            validate_live_fptm_options(
                fptm_include_threshold, fptm_reinforcement_cap, fuzzy_pattern, training_mode,
                number_of_state_bits_ta, kwargs["number_of_clauses"])
        if fptm_include_threshold is not None and graph_device_only:
            raise ValueError("fptm_include_threshold requires host-initialized automata")
        if fuzzy_pattern and kwargs.get("patch_dim") is not None:
            raise ValueError("fuzzy_pattern supports flat features only")
        if fuzzy_pattern and len(kwargs["X_shape"]) != 2:
            raise ValueError("fuzzy_pattern requires a 2D flat input array")
        if fuzzy_pattern and training_mode not in ("frozen", "online", "async"):
            raise ValueError("fuzzy_pattern requires frozen, online, or async training")
        if fuzzy_pattern and training_mode == "async" and (
                number_of_state_bits_ta != 8 or kwargs["number_of_clauses"] > 512 or max_weight is not None):
            raise ValueError("Async FPTM requires 8-bit automata, at most 512 clauses per class, and fixed weights")
        if fuzzy_pattern and float(kwargs.get("s", 0)) <= 0:
            raise ValueError("fuzzy_pattern requires s > 0")
        if training_mode not in ("frozen", "online", "async", "hybrid"):
            raise ValueError("training_mode must be frozen, online, async, or hybrid")
        if max_weight is not None:
            if (isinstance(max_weight, (bool, np.bool_)) or not isinstance(max_weight, (int, np.integer))
                    or not 1 <= max_weight <= np.iinfo(np.int32).max or training_mode not in ("async", "hybrid")):
                raise ValueError("max_weight requires async or hybrid mode and a positive int32 integer")
        self.max_weight = max_weight
        self._graph_device_only = bool(graph_device_only)
        self.training_mode = training_mode
        self.tensor_matcher = tensor_matcher
        self.fuzzy_pattern = fuzzy_pattern
        self.literal_failures = int(literal_failures) if fuzzy_pattern else 0
        self.fptm_vote = fptm_vote
        self.fptm_include_threshold = fptm_include_threshold
        self.fptm_reinforcement_cap = fptm_reinforcement_cap
        self.train_batch = train_batch
        validate_tensor_patch_geometry(kwargs["X_shape"], kwargs.get("patch_dim"))
        super().__init__(seed=seed, **kwargs)
        self.patch_scales = (patch_scales(kwargs["X_shape"], parsed_patches, requested_max)
                             if parsed_patches and len(parsed_patches) > 1 else ())
        self.d = float(d)
        self.number_of_state_bits_ta = int(number_of_state_bits_ta)
        self.number_of_state_bits_ind = int(number_of_state_bits_ind)
        self.batch_size = int(batch_size)
        self.incremental = bool(incremental)
        self.early_stop = bool(early_stop)
        validate_tensor_core_configuration(
            number_of_patches=self.number_of_patches,
            number_of_ta_chunks=self.number_of_ta_chunks,
            number_of_state_bits_ta=self.number_of_state_bits_ta,
            batch_size=self.batch_size,
            reuse_random_feedback=self.reuse_random_feedback,
            type_ia_ii_feedback_ratio=self.type_ia_ii_feedback_ratio,
        )
        validate_tensor_convolution_training(self.number_of_patches, self.training_mode)
        remainder = self.number_of_literals % 32
        self._filter = (1 << remainder) - 1 if remainder else 0xFFFFFFFF
        if self._graph_device_only:
            self.clause_bank = None
        else:
            self._init_host_state()
        self._scale_host_extra = [self._blank_scale_state(scale.chunks)
                                  for scale in self.patch_scales[1:]]
        self.fuzzy_updates = int(round(float(self.number_of_features) / float(self.s))) if fuzzy_pattern else 0
        self._initialize_device_state()

    def _training_mode(self):
        from tmu.models.base import validate_training_configuration
        mode = getattr(self, "training_mode", "frozen")
        validate_training_configuration("TENSOR", mode, getattr(self, "max_weight", None), allow_hybrid=True)
        return mode

    def _initialize_device_state(self):
        self._flat_epoch_graph = None
        self._regression_pcg_gpu = None
        self._prediction_cache = {}
        _ensure_context()
        self._runtime = _runtime_for_device(_CTX.get_device())
        self._profile_enabled = os.getenv("TMU_TENSOR_PROFILE", "").lower() not in {
            "", "0", "false", "no"
        }
        self._timings = {}
        if getattr(self, '_graph_device_only', False):
            words = self.number_of_clauses * self.number_of_ta_chunks * self.number_of_state_bits_ta
            self._ta_gpu = cuda.mem_alloc(max(4, words * 4))
            _initialize_graph_device_planes(cuda, self._ta_gpu, self.number_of_clauses,
                                            self.number_of_ta_chunks, self.number_of_state_bits_ta)
        else:
            self._ta_gpu = cuda.mem_alloc(self.clause_bank.nbytes)
            cuda.memcpy_htod(self._ta_gpu, self.clause_bank)
        self._scale_ta_extra = []
        for host in getattr(self, "_scale_host_extra", ()):
            allocation = cuda.mem_alloc(max(host.nbytes, 4))
            cuda.memcpy_htod(allocation, host)
            self._scale_ta_extra.append(allocation)
        self._host_newer = False
        self._host_valid = not getattr(self, '_graph_device_only', False)
        self._x_gpu = None
        self._x_bytes = 0
        self._tc_scratch = {}
        mod = _tc_module()
        self._ex_fn = mod.get_function("tc_extract")
        self._ex_fn.prepare("PPPPPiiiiIi")
        if getattr(self, "fptm_include_threshold", None) is not None:
            self._ex_threshold_fn = mod.get_function("tc_fp_extract_threshold")
            self._ex_threshold_fn.prepare("PPPPPiiiiIii")
        self._gather_fn = mod.get_function("tc_gather")
        self._gather_fn.prepare("PPPii")
        self._imma_fn = mod.get_function("tc_imma")
        self._imma_fn.prepare("PPPPPPiiiiiii")
        self._bmma_fn = mod.get_function("tc_bmma")
        self._bmma_fn.prepare("PPPPPPiiiiiii")
        self._panel_live_fn = mod.get_function("tc_build_panel_live")
        self._panel_live_fn.prepare("PPPiiii")
        self._bmma_live_fn = mod.get_function("tc_bmma_live")
        self._bmma_live_fn.prepare("PPPPPPPPiiiiiiii")
        self._encode_fn = mod.get_function("tc_encode_flat")
        self._encode_fn.prepare("PPii")
        self._encode_patch_fn = mod.get_function("tc_encode_patches")
        self._encode_patch_fn.prepare("PPiiiiiiii")
        self._conv_match_fn = mod.get_function("tc_conv_match")
        self._conv_match_fn.prepare("PPPPPPPiiiiiiiIiii")
        self._patchwise_fn = mod.get_function("tc_patchwise")
        self._patchwise_fn.prepare("PPPPiii")
        self._reduce_fn = mod.get_function("tc_reduce")
        self._reduce_fn.prepare("PPiiii")
        self._reduce_default_fn = self._reduce_fn
        self._reduce_tile16_fn = mod.get_function("tc_reduce_tile16")
        self._reduce_tile16_fn.prepare("PPiiii")
        self._reduce_tile16_feedback_fn = mod.get_function("tc_reduce_tile16_feedback")
        self._reduce_tile16_feedback_fn.prepare("PPiiiPPPPiii")
        self._fb_fn = mod.get_function("tc_feedback")
        self._fb_fn.prepare("PPPPPPPPPPiiiiiifiiiffiiiIIPPii")
        self._fb_conv_fn = mod.get_function("tc_feedback_conv")
        self._fb_conv_fn.prepare("PPPPPPPPPPiiiiiifiiiffiiiIIPPiiPi")
        self._fb_graph_fn = mod.get_function("tc_feedback_graph")
        self._fb_graph_fn.prepare("PPPPPPPPPPiiiiiifiiiffiiiIIPPiiPPi")
        self._fb_graph_prepared_fn = mod.get_function("tc_feedback_graph_prepared")
        self._fb_graph_prepared_fn.prepare("PPPPPPPPPPiiiiiifiiiffiiiIIPPiiPPi")
        self._initialize_shared_device_state()
        if self.enable_type_iii:
            self._initialize_type_iii_device_state()
        self._fp_score_fn = mod.get_function("tc_fp_score")
        self._fp_score_fn.prepare("PPPPPiiiii")
        self._fp_build_lists_fn = mod.get_function("tc_fp_build_lists")
        self._fp_build_lists_fn.prepare("PPPi")
        self._fp_score_lists_fn = mod.get_function("tc_fp_score_lists")
        self._fp_score_lists_fn.prepare("PPPPPPPiiiii")
        self._fp_score_train_lists_fn = mod.get_function("tc_fp_score_train_lists")
        self._fp_score_train_lists_fn.prepare("PPPPPPiiii")
        self._fp_feedback_fn = mod.get_function("tc_fp_feedback")
        self._fp_feedback_fn.prepare("P" * 9 + "i" * 10 + "ffiiIId")
        self._fp_online_fn = mod.get_function("tc_fp_online")
        self._fp_online_fn.prepare("P" * 9 + "i" * 11 + "ffiiIdi")
        self._fp_async_fn = mod.get_function("tc_fp_async")
        self._fp_async_fn.prepare("P" * 9 + "i" * 11 + "ffiiIdiP")
        self._fp_prepare_feedback_fn = mod.get_function("tc_fp_prepare_feedback")
        self._fp_prepare_feedback_fn.prepare("P" * 10 + "i" * 8 + "ffiiI")
        self._fp_apply_feedback8_fn = mod.get_function("tc_fp_apply_feedback8")
        self._fp_apply_feedback8_fn.prepare("P" * 7 + "iiiiiI")
        self._fp_index_feedback_fn = mod.get_function("tc_fp_index_random_feedback")
        self._fp_index_feedback_fn.prepare("PPPPPiiii")
        self._fp_apply_indexed_refresh_fn = mod.get_function("tc_fp_apply_indexed_refresh8")
        self._fp_apply_indexed_refresh_fn.prepare("P" * 8 + "iiiiiIPP")
        self._fp_score_prepare_fns = {
            group: mod.get_function(f"tc_fp_score_prepare{group}") for group in (8, 16)
        }
        for kernel in self._fp_score_prepare_fns.values():
            kernel.prepare("P" * 11 + "i" * 8 + "ffiiI")
        self._fp_score_grouped_fn = mod.get_function("tc_fp_score_grouped")
        self._fp_score_grouped_fn.prepare("PPPPPPiiiii")
        self._fp_score_bmma_fn = mod.get_function("tc_bmma_fuzzy")
        self._fp_score_bmma_fn.prepare("PPPPPiiiii")
        self._fp_bmma_train_match_fn = mod.get_function("tc_fp_bmma_train_match")
        self._fp_bmma_train_match_fn.prepare("PPPiiiiii")
        self._fp_bmma_train_route_fn = mod.get_function("tc_fp_bmma_train_route")
        self._fp_bmma_train_route_fn.prepare("P" * 10 + "i" * 8 + "ffiiIP")
        self._ms_add_fn = mod.get_function("tc_ms_add_sums")
        self._ms_add_fn.prepare("PPi")

    def _cffi_init(self):
        return None

    def __getstate__(self):
        if getattr(self, '_host_newer', False):
            epoch = getattr(self, '_async_epoch', None)
            if epoch is not None:
                epoch.invalidate()
        from tmu.clause_bank.tensor_autoencoder import snapshot_cpu_sampler
        snapshot_cpu_sampler(self)
        pcg_gpu = getattr(self, '_regression_pcg_gpu', None)
        if pcg_gpu is not None:
            state = np.empty(1, dtype=np.uint64)
            cuda.memcpy_dtoh(state, pcg_gpu)
            self._regression_pcg_state = int(state[0])
        if hasattr(self, "_host_valid") and not self._host_valid:
            self._pull()
        if getattr(self, "enable_type_iii", False):
            self.synchronize_type_iii_state()
        transient = {
            "_flat_epoch_graph", "_fb_graph_fn", "_fb_graph_prepared_fn", "_reduce_tile16_feedback_fn",
            "_ta_gpu", "_x_gpu", "_x_bytes", "_tc_scratch", "_argmax_fn", "_prediction_cache",
            "_ex_fn", "_ex_threshold_fn", "_gather_fn", "_imma_fn", "_bmma_fn", "_reduce_fn", "_reduce_default_fn", "_reduce_tile16_fn", "_fb_fn", "_encode_fn", "_panel_live_fn", "_bmma_live_fn",
            "_runtime", "_profile_enabled", "_timings", "_encode_patch_fn", "_conv_match_fn", "_patchwise_fn", "_fb_conv_fn",
            "_encode_u8_fn", "_encode_patch_u8_fn",
            "_resident_weight_owner",
            "_fp_score_fn", "_fp_build_lists_fn", "_fp_score_lists_fn", "_fp_score_train_lists_fn",
            "_fp_feedback_fn", "_fp_online_fn", "_fp_async_fn",
            "_fp_prepare_feedback_fn", "_fp_apply_feedback8_fn",
            "_fp_index_feedback_fn", "_fp_apply_indexed_refresh_fn",
            "_fp_score_prepare_fns", "_fp_score_grouped_fn", "_fp_score_bmma_fn",
            "_fp_bmma_train_match_fn", "_fp_bmma_train_route_fn",
            "_scale_ta_extra",
            "_ms_add_fn",
            "_masked_score_fn",
            "_ae_hidden_index_cache",
            "_autoencoder_cpu_rng_gpu",
            "_regression_pcg_gpu",
            "_calculated_launch",
            "_native_launch_binary",
            "_calculated_feedback_layouts",
            "_feature_major_matcher",
            "_feature_major_prediction_input",
        }
        transient.update(self._shared_transient_fields())
        transient.update(self._type_iii_transient_fields())
        return {key: value for key, value in self.__dict__.items() if key not in transient}

    def __setstate__(self, state):
        self.__dict__.update(state)
        if not hasattr(self, "patch_scales"):
            self.patch_scales = ()
        if not hasattr(self, "_scale_host_extra"):
            self._scale_host_extra = []
        self._initialize_device_state()

    def _init_host_state(self):
        bank = np.empty(
            (self.number_of_clauses, self.number_of_ta_chunks, self.number_of_state_bits_ta),
            dtype=np.uint32,
        )
        threshold = getattr(self, "fptm_include_threshold", None) or (1 << (self.number_of_state_bits_ta - 1))
        state = threshold - 1
        for plane in range(self.number_of_state_bits_ta):
            bank[:, :, plane] = np.uint32(0xFFFFFFFF if state & (1 << plane) else 0)
        self.clause_bank = np.ascontiguousarray(bank.reshape(-1))

    def _blank_scale_state(self, chunks):
        bits = int(self.number_of_state_bits_ta)
        bank = np.empty((self.number_of_clauses, int(chunks), bits), dtype=np.uint32)
        bank[:, :, :bits - 1] = np.uint32(0xffffffff)
        bank[:, :, bits - 1] = np.uint32(0)
        return np.ascontiguousarray(bank.reshape(-1))

    def _scale_device(self, scale_index):
        return self._ta_gpu if int(scale_index) == 0 else self._scale_ta_extra[int(scale_index) - 1]

    @contextmanager
    def _using_scale(self, scale_index):
        if not self.patch_scales:
            yield
            return
        scale = self.patch_scales[int(scale_index)]
        names = ("patch_dim", "number_of_patches", "number_of_ta_chunks",
                 "number_of_features", "number_of_literals", "_filter",
                 "max_included_literals")
        saved = {name: getattr(self, name) for name in names}
        self.patch_dim = (scale.width, scale.height)
        self.number_of_patches = scale.patches
        self.number_of_ta_chunks = scale.chunks
        self.number_of_features = scale.features
        self.number_of_literals = scale.literals
        self._filter = scale.mask_filter
        self.max_included_literals = scale.max_included
        try:
            yield
        finally:
            for name, value in saved.items():
                setattr(self, name, value)

    def _require_imma(self):
        if not self._tc_ok():
            raise RuntimeError("TensorCore matching currently requires exactly one patch")

    def _push(self):
        from tmu.clause_bank.tensor_lifetime import async_upload
        if self._host_newer or not self._host_valid:
            if not self._host_valid:
                return
            async_upload(self, self._ta_gpu, self.clause_bank, cuda=cuda)
            for host, device in zip(getattr(self, "_scale_host_extra", ()),
                                    getattr(self, "_scale_ta_extra", ())):
                async_upload(self, device, host, cuda=cuda)
            self._prediction_generation = getattr(self, "_prediction_generation", 0) + 1
            self._host_newer = False

    def _pull(self):
        cuda.memcpy_dtoh(self.clause_bank, self._ta_gpu)
        for host, device in zip(getattr(self, "_scale_host_extra", ()),
                                getattr(self, "_scale_ta_extra", ())):
            cuda.memcpy_dtoh(host, device)
        self._host_valid = True
        self._host_newer = False

    def _upload_x(self, encoded_X):
        from tmu.clause_bank.tensor_lifetime import async_upload
        if isinstance(encoded_X, EncodedData):
            return int(encoded_X)
        encoded = np.ascontiguousarray(encoded_X, dtype=np.uint32)
        if self._x_gpu is None or self._x_bytes < encoded.nbytes:
            replacement = cuda.mem_alloc(encoded.nbytes)
            if self._x_gpu is not None:
                from tmu.clause_bank.tensor_lifetime import retain_until_complete
                retain_until_complete(self, self._x_gpu, cuda=cuda)
            self._x_gpu = replacement
            self._x_bytes = encoded.nbytes
        async_upload(self, self._x_gpu, encoded, cuda=cuda)
        return self._x_gpu

    def set_ta_state(self, clause, ta, state, scale=0):
        if not self._host_valid:
            self._pull()
        scale = int(scale)
        if scale and (not self.patch_scales or scale >= len(self.patch_scales) or scale < 0):
            raise IndexError("patch scale is outside this clause bank")
        if scale:
            original = self.clause_bank
            try:
                with self._using_scale(scale):
                    self.clause_bank = self._scale_host_extra[scale - 1]
                    super().set_ta_state(clause, ta, state)
            finally:
                self.clause_bank = original
        else:
            super().set_ta_state(clause, ta, state)
        self._host_newer = True
        self._host_valid = True

    def get_ta_state(self, clause, ta, scale=0):
        return tensor_state.get_ta_state(self, clause, ta, scale=scale)

    def get_ta_action(self, clause, ta, scale=0):
        return tensor_state.get_ta_action(self, clause, ta, scale=scale)

    _inspection_default_action = get_ta_action

    def get_literals(self, independent=False, scale=0):
        if independent:
            if not self.enable_type_iii:
                raise ValueError("Independent literals require Type III feedback")
            return self.get_independent_literals()
        if scale:
            scale = int(scale)
            if not self.patch_scales or not 0 <= scale < len(self.patch_scales):
                raise IndexError("patch scale is outside this clause bank")
            if not self._host_valid:
                self._pull()
            geometry = self.patch_scales[scale]
            words = self._scale_host_extra[scale - 1].reshape(
                self.number_of_clauses, geometry.chunks, self.number_of_state_bits_ta)[:, :, -1]
            return np.unpackbits(np.ascontiguousarray(words, dtype="<u4").view(np.uint8),
                                 axis=1, bitorder="little")[:, :geometry.literals].astype(np.int8)
        if getattr(self.get_ta_action, "__func__", None) is not ClauseBankTensorCore._inspection_default_action:
            return super().get_literals()
        return tensor_state.get_literals(self)

    def synchronize_clause_bank(self):
        """Refresh the full host TA snapshot and retained array aliases in place.

        Compact inspection getters can leave raw ``clause_bank`` arrays stale.
        Call this before reading them directly; all patch-scale host arrays
        are refreshed. Valid host state, including pending edits, is preserved.
        """
        if not self._host_valid:
            self._pull()
        if getattr(self, "enable_type_iii", False):
            self.synchronize_type_iii_state()

    def number_of_include_actions(self, clause, scale=0):
        if scale:
            scale = int(scale)
            if not self.patch_scales or not 0 <= scale < len(self.patch_scales):
                raise IndexError("patch scale is outside this clause bank")
            return int(self.get_literals(scale=scale)[int(clause)].sum())
        return tensor_state.number_of_include_actions(self, clause)

    def calculate_literal_clause_frequency(self, clause_active, independent=False):
        if independent:
            if not self.enable_type_iii:
                raise ValueError("Independent literals require Type III feedback")
            return self.calculate_independent_literal_clause_frequency(clause_active)
        return tensor_state.calculate_literal_clause_frequency(self, clause_active)

    def calculate_clause_outputs_patchwise(self, encoded_X, e):
        if self.number_of_patches > 1:
            self._push()
            setup = self._prediction_setup([0], [self], [np.ones(self.number_of_clauses, np.int32)])
            row = encoded_rows(encoded_X)[e].reshape(1, -1)
            result = np.empty(self.number_of_clauses * self.number_of_patches, np.uint32)
            output = self._tc_buf("patchwise", result.nbytes)
            self._patchwise_fn.prepared_call(
                ((result.size + 255) // 256, 1, 1), (256, 1, 1),
                self._upload_x(row), setup["masks"], setup["counts"], output,
                int(self.number_of_ta_chunks), int(self.number_of_clauses), int(self.number_of_patches))
            cuda.memcpy_dtoh(result, output)
            return result
        return self.calculate_clause_outputs_predict(encoded_X, e)

    def _encode_X_device(self, X):
        """Pack flat inputs with bounded temporary staging and return NumPy words."""
        from tmu.clause_bank.tensor_lifetime import async_upload
        from tmu.clause_bank.tensor_encoding import raw_input, encoding_kernel
        if self.number_of_patches > 1:
            return self.prepare_X(X)
        rows = int(X.shape[0])
        features = int(np.prod(self.dim)) if self.number_of_patches > 1 else int(self.number_of_features)
        chunks = int(self.number_of_ta_chunks)
        raw = raw_input(X, rows, features)
        encoded = np.empty((rows, chunks), dtype=np.uint32)
        if rows == 0:
            return encoded
        _ensure_context()
        # One row is the minimum staging unit; avoid retaining raw GPU buffers.
        row_bytes = features * raw.dtype.itemsize
        batch = min(rows, 65535, max(1, (64 * 1024**2) // max(row_bytes, 1)))
        raw_gpu = cuda.mem_alloc(batch * row_bytes)
        encoded_gpu = cuda.mem_alloc(batch * chunks * 4)
        encode = encoding_kernel(self, raw)
        for start in range(0, rows, batch):
            stop = min(start + batch, rows)
            async_upload(self, raw_gpu, raw[start:stop], cuda=cuda)
            encode.prepared_call(
                ((chunks + 7) // 8, stop - start, 1), (256, 1, 1),
                raw_gpu, encoded_gpu, features, chunks)
            cuda.memcpy_dtoh(encoded[start:stop], encoded_gpu)
        return encoded

    def prepare_X_device(self, X):
        """Prefer resident encoding; preserve the host fallback under VRAM pressure."""
        if issparse(X):
            from tmu.clause_bank.tensor_sparse_encoding import prepare_sparse_X_device
            if self.patch_scales:
                raise ValueError("sparse Tensor encoding requires flat input")
            return prepare_sparse_X_device(self, X)
        if self.patch_scales:
            try:
                return self._stage_patch_scales(X)
            except cuda.MemoryError:
                return self.prepare_X(X)
        try:
            return self._prepare_X_device_resident(X)
        except cuda.MemoryError:
            return self.prepare_X(X)

    def _prepare_X_device_resident(self, X):
        """Keep normal training/prediction encoding on the device."""
        from tmu.clause_bank.tensor_lifetime import async_upload
        from tmu.clause_bank.tensor_encoding import raw_input, encoding_kernel
        self._require_imma()
        _ensure_context()
        rows = int(X.shape[0])
        features = int(np.prod(self.dim)) if self.number_of_patches > 1 else int(self.number_of_features)
        chunks = int(self.number_of_ta_chunks)
        raw = raw_input(X, rows, features)
        output = cuda.mem_alloc(max(rows * int(self.number_of_patches) * chunks * 4, 4))
        if rows:
            row_bytes = features * raw.dtype.itemsize
            batch = min(rows, 65535, max(1, (64 * 1024**2) // max(row_bytes, 1)))
            staging = cuda.mem_alloc(batch * row_bytes)
            encode = encoding_kernel(self, raw, self.number_of_patches > 1)
            for start in range(0, rows, batch):
                stop = min(rows, start + batch)
                async_upload(self, staging, raw[start:stop], cuda=cuda)
                if self.number_of_patches > 1:
                    patches = int(self.number_of_patches)
                    encode.prepared_call(
                        (((stop - start) * patches + 255) // 256, 1, 1), (256, 1, 1),
                        staging, int(output) + start * patches * chunks * 4,
                        stop - start, *map(int, self.dim), *map(int, self.patch_dim), 1, 0)
                else:
                    encode.prepared_call(
                        ((chunks + 7) // 8, stop - start, 1), (256, 1, 1),
                        staging, int(output) + start * chunks * 4, features, chunks)
        result = EncodedData(output, (rows, int(self.number_of_patches) * chunks),
                             cuda.memcpy_dtoh, self._gather_encoded)
        if rows:
            # Keep the final encoder input alive through queued device reads.
            # Default-stream ordering protects preceding staging batches.
            result._source = staging
        return result

    def _gather_encoded(self, encoded, rows):
        """Select packed examples on the device without a host round trip."""
        from tmu.clause_bank.tensor_lifetime import async_upload
        rows = np.ascontiguousarray(rows, dtype=np.int32)
        width = int(np.prod(encoded.shape[1:]))
        output = cuda.mem_alloc(max(rows.size * width * 4, 4))
        if rows.size:
            indices = self._tc_buf("encoded_indices", rows.nbytes)
            async_upload(self, indices, rows, cuda=cuda)
            self._gather_fn.prepared_call(
                ((rows.size * width + 255) // 256, 1, 1), (256, 1, 1),
                int(encoded), indices, output, int(rows.size), width)
        result = EncodedData(output, (rows.size, *encoded.shape[1:]),
                             cuda.memcpy_dtoh, self._gather_encoded)
        result._source = encoded
        return result

    def prepare_X(self, X):
        if issparse(X):
            from tmu.clause_bank.tensor_sparse_encoding import pack_csr_host
            if self.patch_scales or self.number_of_patches != 1:
                raise ValueError("sparse Tensor encoding requires flat input")
            if X.shape[1] != self.number_of_features:
                raise ValueError("sparse Tensor input has the wrong feature count")
            return pack_csr_host(X)
        if self.patch_scales:
            from tmu.clause_bank.tensor_multiscale import MultiScaleEncoded
            arrays = []
            for index in range(len(self.patch_scales)):
                with self._using_scale(index):
                    arrays.append(tmu.tools.encode(
                        np.ascontiguousarray(X), int(X.shape[0]),
                        int(self.number_of_patches), int(self.number_of_ta_chunks),
                        self.dim, self.patch_dim, 0))
            return MultiScaleEncoded(arrays)
        if X.nbytes >= 8 * 1024**2 and self.number_of_patches == 1:
            try:
                return self._encode_X_device(X)
            except cuda.MemoryError:
                # The public NumPy preparation remains usable without staging space.
                pass
        return tmu.tools.encode(
            np.ascontiguousarray(X),
            int(X.shape[0]),
            int(self.number_of_patches),
            int(self.number_of_ta_chunks),
            self.dim,
            self.patch_dim,
            0,
        )

    def _stage_patch_scales(self, X):
        from tmu.clause_bank.tensor_multiscale import MultiScaleEncoded
        arrays = []
        for index in range(len(self.patch_scales)):
            with self._using_scale(index):
                arrays.append(self._prepare_X_device_resident(X))
        return MultiScaleEncoded(arrays)

    def stage_images(self, X):
        return self.prepare_X_device(X)

    def _tc_buf(self, name, nbytes):
        current = self._tc_scratch.get(name)
        if current is None or current[1] < nbytes:
            replacement = (cuda.mem_alloc(max(int(nbytes), 4)), int(nbytes))
            if current is not None:
                from tmu.clause_bank.tensor_lifetime import retain_until_complete
                retain_until_complete(self, current[0], cuda=cuda)
            current = replacement
            self._tc_scratch[name] = current
        return current[0]

    def _time_call(self, name, operation, *args, **kwargs):
        recorder = getattr(self, '_graph_recorder', None)
        if recorder is not None:
            recorder.kernel(operation.__self__, args[0], args[1], args[2:])
            return None
        if not getattr(self, "_profile_enabled", False):
            return operation(*args, **kwargs)
        start = cuda.Event()
        end = cuda.Event()
        start.record()
        result = operation(*args, **kwargs)
        end.record()
        end.synchronize()
        entry = self._timings.setdefault(name, {"seconds": 0.0, "calls": 0})
        entry["seconds"] += float(start.time_till(end)) / 1000.0
        entry["calls"] += 1
        return result

    def get_timings(self, reset=False):
        snapshot = {
            name: {"seconds": float(values["seconds"]), "calls": int(values["calls"])}
            for name, values in getattr(self, "_timings", {}).items()
        }
        if reset:
            self._timings = {}
        return snapshot

    def benchmark_snapshot(self, reset=False):
        """Return the selected device policy and optional CUDA stage timings."""
        runtime = getattr(self, "_runtime", None)
        if runtime is None:
            return {"timings": self.get_timings(reset=reset)}
        return {
            "matcher": runtime.matcher,
            "batch_matcher": ("feature_major" if getattr(self, "tensor_matcher", "auto") == "feature_major"
                              else runtime.matcher),
            "matcher_k_chunks": 8 if runtime.matcher == "bmma" else 1,
            "compute_capability": runtime.compute_capability,
            "max_threads_per_block": runtime.max_threads_per_block,
            "shared_memory_per_block": runtime.shared_memory_per_block,
            "multiprocessor_count": runtime.multiprocessor_count,
            "max_grid_z": runtime.max_grid_z,
            "total_memory": runtime.total_memory,
            "partial_bytes": runtime.partial_bytes,
            "timings": self.get_timings(reset=reset),
            "launches": (self._calculated_launch[1].snapshot()
                         if getattr(self, "_calculated_launch", None) is not None else {}),
        }

    def _launch_policy(self):
        from tmu.clause_bank.tensor_launch import LaunchPolicy
        from tmu.clause_bank.tensor_graph import CooperativeKernel
        key = (id(_CTX), id(_TC_MODULE), id(_TC_BINARY), self._runtime)
        cached = getattr(self, "_calculated_launch", None)
        if cached is None or cached[0] != key:
            cached = self._calculated_launch = (key, LaunchPolicy(
                self._runtime, _TC_BINARY, kernel_factory=CooperativeKernel))
            native = getattr(self, "_native_launch_binary", None)
            if native is not None:
                cached[1].bind("native_match_flat", self._imma_fn, native)
                cached[1].bind("native_match_conv", self._conv_match_fn, native)
        return cached[1]

    def _linear_launch(self, name, function, items, preferred=256, unit=1,
                       per_unit=1, outer=1, allowed=None, reason=None):
        from tmu.clause_bank.tensor_launch import LaunchPlan
        if getattr(self, "_runtime", None) is None:
            coverage = (preferred // unit) * per_unit
            return LaunchPlan(preferred, max(1, (int(items) + coverage - 1) // coverage),
                              reason or "legacy metadata-only fallback")
        return self._launch_policy().independent(name, function, items, preferred,
            unit, per_unit, outer, allowed, reason=reason)

    def _feedback_launch(self, samples, chunks, function=None, name="tc_feedback"):
        runtime = self._runtime
        function = self._fb_fn if function is None else function
        key = (id(runtime), id(_CTX), id(_TC_BINARY), name, id(function),
               int(samples), int(chunks), int(self.number_of_clauses))
        cache = getattr(self, "_calculated_feedback_layouts", None)
        if cache is None:
            cache = self._calculated_feedback_layouts = {}
        if key in cache:
            return cache[key]
        launch = runtime.feedback_launch(samples, chunks)
        plan = self._launch_policy().clause_blocks(name, function, self.number_of_clauses,
            preferred=launch.threads, shared_bytes=launch.shared_bytes)
        result = FeedbackLaunch(plan.threads, launch.shared_bytes, launch.batch_limit)
        cache[key] = result
        return result

    def _match_launch(self, rows, panels, slots, function=None, name=None):
        tile, threads = self._runtime.match_launch(rows, panels, slots)
        name = name or ("native_match_flat" if self._runtime.matcher == "native_cuda" else
                        "tc_bmma" if self._runtime.matcher == "bmma" else "tc_imma")
        function = (self._bmma_fn if name == "tc_bmma" else self._imma_fn) if function is None else function
        plan = self._linear_launch(name, function, rows, threads, unit=32,
                                   per_unit=16, outer=int(panels) * int(slots))
        return plan.threads // 32 * 16, plan.threads

    def _literal_launch(self, name, function, chunks):
        preferred = self._runtime.feedback_launch(1, chunks).threads
        return self._launch_policy().clause_blocks(name, function,
            self.number_of_clauses, preferred=preferred)

    def _tc_ok(self):
        return int(self.number_of_patches) >= 1

    def _pack_slots(self, class_ids, banks, weights, clause_active, scale_index=0):
        n_slots = int(max(class_ids)) + 1
        n_clauses = int(self.number_of_clauses)
        ta_ptrs = np.zeros(n_slots, dtype=np.uint64)
        packed_w = np.zeros((n_slots, n_clauses), dtype=np.int32)
        packed_active = np.ones((n_slots, n_clauses), dtype=np.int32)
        active = np.asarray(clause_active)
        for row, class_id in enumerate(class_ids):
            ta_ptrs[int(class_id)] = np.uint64(int(banks[row]._scale_device(scale_index)))
            weight_row = np.asarray(weights[row], dtype=np.int32).reshape(-1)
            offset = (int(scale_index) * n_clauses
                      if self.patch_scales and weight_row.size > n_clauses else 0)
            packed_w[int(class_id)] = weight_row[offset:offset + n_clauses]
            if active.ndim == 2:
                packed_active[int(class_id)] = np.asarray(active[row], dtype=np.int32)
            elif active.size == n_clauses:
                packed_active[int(class_id)] = np.asarray(active, dtype=np.int32).reshape(-1)
        return n_slots, ta_ptrs, packed_w, packed_active

    def _mask_bytes(self, n_slots):
        # One bit per literal; both BMMA and the INT8 fallback consume this form.
        return int(n_slots) * int(self.number_of_clauses) * int(self.number_of_ta_chunks) * 4

    def _extract(
            self,
            ptrs_gpu,
            lit_gpu,
            masks_gpu,
            counts_gpu,
            included_counts_gpu,
            n_slots,
            apply_literal,
            chunks=None,
            mask_filter=None,
    ):
        total = int(n_slots) * int(self.number_of_clauses)
        threshold = getattr(self, "fptm_include_threshold", None)
        if threshold is None:
            kernel_name, kernel, extra_args = "tc_extract", self._ex_fn, ()
        else:
            kernel_name, kernel, extra_args = "tc_fp_extract_threshold", self._ex_threshold_fn, (int(threshold),)
        plan = self._linear_launch(kernel_name, kernel, total, preferred=128, unit=32)
        threads = plan.threads
        warps = threads // 32
        blocks = max(1, (total + warps - 1) // warps)
        self._time_call(
            "extract",
            kernel.prepared_call,
            (blocks, 1, 1),
            (threads, 1, 1),
            ptrs_gpu,
            lit_gpu,
            masks_gpu,
            counts_gpu,
            included_counts_gpu,
            int(self.number_of_clauses),
            int(n_slots),
            int(self.number_of_ta_chunks if chunks is None else chunks),
            int(self.number_of_state_bits_ta),
            int(self._filter if mask_filter is None else mask_filter) & 0xFFFFFFFF,
            int(apply_literal),
            *extra_args,
        )

    def _uses_panel_index(self, rows, chunks, minimum_rows=256):
        """Index wide, sparsely bounded BMMA banks when enough rows share it."""
        runtime = getattr(self, "_runtime", None)
        return (runtime is not None and runtime.matcher == "bmma" and self.number_of_patches == 1
                and int(rows) >= minimum_rows and int(chunks) >= 64
                and int(self.max_included_literals) <= int(chunks) // 4)

    def _panel_index(self, masks, n_slots, chunks, workspace=None):
        """Rebuild the index in call-owned storage; an empty list disables it."""
        clauses = int(self.number_of_clauses)
        panels = (clauses + 7) // 8
        items = int(n_slots) * panels
        if workspace is None:
            try:
                counts = cuda.mem_alloc(items * 4)
                indices = cuda.mem_alloc(items * int(chunks) * 4)
                workspace = [counts, indices]
            except cuda.MemoryError:
                return []  # Full matching needs no optional index.
        if workspace:
            self._time_call(
                "panel_index", self._panel_live_fn.prepared_call,
                ((items * 32 + 127) // 128, 1, 1), (128, 1, 1),
                masks, *workspace, clauses, int(n_slots), int(chunks), panels)
        return workspace

    def _prediction_panels(self, masks, rows, n_slots, chunks):
        if not self._uses_panel_index(rows, chunks):
            return None
        return self._panel_index(masks, n_slots, chunks) or None

    def _feature_matcher(self):
        matcher = getattr(self, "_feature_major_matcher", None)
        if matcher is None:
            from tmu.clause_bank.tensor_feature_major import FeatureMajorMatcher
            matcher = self._feature_major_matcher = FeatureMajorMatcher()
        return matcher

    def _match_feature_major(self, x, masks, counts, weights, fired, scores,
                             rows, slots, reject_empty, write_fired, cache_input=None):
        matcher = self._feature_matcher()
        workspace = matcher.workspace(self._tc_buf, rows, slots, self.number_of_clauses,
                                      self.number_of_ta_chunks)
        previous, allocation = getattr(self, "_feature_major_prediction_input", (None, None))
        reuse = cache_input is not None and previous is cache_input and allocation is workspace[0]
        if not reuse:
            self._feature_major_prediction_input = (None, None)
        matcher.launch(self, workspace, x, masks, counts, weights, fired, scores,
                       rows, slots, reject_empty, write_fired, pack_input=not reuse)
        if cache_input is not None:
            self._feature_major_prediction_input = (cache_input, workspace[0])

    def _imma(self, x_gpu, masks_gpu, counts_gpu, w_gpu, fired_gpu, sums_gpu, n, n_slots, reject_empty, write_fired, live=None, reduce_scores=True):
        n = int(n)
        n_slots = int(n_slots)
        n_clauses = int(self.number_of_clauses)
        chunks = int(self.number_of_ta_chunks)
        panels = (n_clauses + 7) // 8
        if n <= 0 or n_slots <= 0 or panels <= 0:
            return
        runtime = getattr(self, "_runtime", None)
        if runtime is None:
            tile_rows, threads = _tile_for(n)
        else:
            tile_rows, threads = self._match_launch(n, panels, n_slots,
                function=self._bmma_live_fn if live else None,
                name="tc_bmma_live" if live else None)
        row_tiles = (n + tile_rows - 1) // tile_rows
        bytes_per_panel = n * n_slots * 4
        partial_budget = runtime.partial_bytes if runtime is not None else _PARTIAL_BYTES
        max_grid_z = runtime.max_grid_z if runtime is not None else 65535
        group_cap = min(max_grid_z, max(1, partial_budget // max(bytes_per_panel, 1)))
        try:
            partial = self._tc_buf("partial", min(panels, group_cap) * bytes_per_panel)
        except cuda.MemoryError:
            if not live:
                raise
            # Optional indices must not crowd out the required score storage.
            _CTX.synchronize()
            live.clear()
            partial = self._tc_buf("partial", min(panels, group_cap) * bytes_per_panel)
        binary = runtime is not None and runtime.matcher == "bmma"
        match_fn = self._bmma_live_fn if live else (self._bmma_fn if binary else self._imma_fn)
        timing_name = "match_bmma_live" if live else ("match_bmma" if binary else "match_imma")
        done = 0
        while done < panels:
            group = min(group_cap, panels - done)
            parameters = (x_gpu, masks_gpu, counts_gpu, w_gpu, fired_gpu, partial)
            if live:
                parameters += tuple(live)
            parameters += (n, n_clauses, n_slots, chunks)
            if live:
                parameters += (panels,)
            parameters += (int(reject_empty), int(write_fired), int(done))
            self._time_call(
                timing_name, match_fn.prepared_call,
                (row_tiles, n_slots, group), (threads, 1, 1), *parameters)
            if reduce_scores:
                total = n * n_slots
                reduce_fn, outputs_per_block = self._reduce_fn, 256
                # Reuse graph replay's parallel reduction for small score spans.
                if (total <= 2048 and group >= 32
                        and self._reduce_fn is getattr(self, "_reduce_default_fn", None)):
                    reduce_fn, outputs_per_block = self._reduce_tile16_fn, 16
                self._time_call(
                    "reduce", reduce_fn.prepared_call,
                    ((total + outputs_per_block - 1) // outputs_per_block, 1, 1),
                    (256, 1, 1), partial, sums_gpu, n, n_slots, int(group), int(done > 0),
                )
            done += group

    def _conv_match(self, x_gpu, masks_gpu, counts_gpu, w_gpu, fired_gpu,
                    patch_gpu, sums_gpu, n, n_slots, reject_empty, write_fired,
                    seed=0, class0=-1, class1=-1, launch_slots=None):
        """Match all patches on device and retain one matching patch per clause."""
        if n == 0:
            return
        cuda.memset_d8(sums_gpu, 0, n * n_slots * 4)
        clauses = int(self.number_of_clauses)
        active_slots = int(n_slots if launch_slots is None else launch_slots)
        grid_limit = getattr(getattr(self, "_runtime", None), "max_grid_z", 65535)
        for image_base in range(0, n, grid_limit):
            self._conv_match_fn.prepared_call(
                ((clauses + 7) // 8, active_slots, min(grid_limit, n - image_base)),
                (256, 1, 1), x_gpu, masks_gpu, counts_gpu, w_gpu, fired_gpu,
                patch_gpu, sums_gpu, int(n), clauses, int(n_slots),
                int(self.number_of_ta_chunks), int(self.number_of_patches),
                int(reject_empty), int(write_fired), np.uint32(seed),
                int(class0), int(class1), int(image_base))

    def imma_match(self, encoded, weights, reject_empty=True, literal_active=None):
        """Clause outputs and weighted sums using the runtime-selected matcher."""
        from tmu.clause_bank.tensor_lifetime import async_upload
        self._require_imma()
        _ensure_context()
        self._push()
        encoded = encoded_rows(encoded)
        n = int(encoded.shape[0])
        n_clauses = int(self.number_of_clauses)
        chunks = int(self.number_of_ta_chunks)
        weights = np.ascontiguousarray(weights, dtype=np.int32).reshape(-1)
        if n == 0:
            return (
                np.empty((0, n_clauses), dtype=np.uint8),
                np.empty(0, dtype=np.int32),
            )
        ta_ptrs = np.zeros(1, dtype=np.uint64)
        ta_ptrs[0] = np.uint64(int(self._ta_gpu))
        if literal_active is None:
            literal = np.full(chunks, np.uint32(0xFFFFFFFF))
            apply_literal = 0
        else:
            literal = np.ascontiguousarray(literal_active, dtype=np.uint32).reshape(-1)
            apply_literal = 1
        ptrs_gpu = self._tc_buf("ptrs1", ta_ptrs.nbytes)
        async_upload(self, ptrs_gpu, ta_ptrs, cuda=cuda)
        lit_gpu = self._tc_buf("lit", literal.nbytes)
        async_upload(self, lit_gpu, np.ascontiguousarray(literal), cuda=cuda)
        masks_gpu = self._tc_buf("masks1", self._mask_bytes(1))
        counts_gpu = self._tc_buf("counts1", n_clauses * 4)
        included_counts_gpu = self._tc_buf("included_counts1", n_clauses * 4)
        self._extract(
            ptrs_gpu,
            lit_gpu,
            masks_gpu,
            counts_gpu,
            included_counts_gpu,
            1,
            apply_literal,
        )
        w_gpu = self._tc_buf("w1", weights.nbytes)
        async_upload(self, w_gpu, weights, cuda=cuda)
        x_gpu = self._upload_x(encoded)
        fired = np.empty((n_clauses, n), dtype=np.uint8)
        sums = np.empty(n, dtype=np.int32)
        fired_gpu = self._tc_buf("fired1", fired.nbytes)
        sums_gpu = self._tc_buf("sums1", max(sums.nbytes, 4))
        if self.number_of_patches > 1:
            patch_gpu = self._tc_buf("patch1", n_clauses * n * 4)
            self._conv_match(x_gpu, masks_gpu, counts_gpu, w_gpu, fired_gpu,
                             patch_gpu, sums_gpu, n, 1, int(reject_empty), 1)
        elif getattr(self, "tensor_matcher", "auto") == "feature_major":
            self._match_feature_major(x_gpu, masks_gpu, counts_gpu, w_gpu, fired_gpu,
                                      sums_gpu, n, 1, reject_empty, True)
        else:
            self._imma(x_gpu, masks_gpu, counts_gpu, w_gpu, fired_gpu, sums_gpu, n, 1, int(reject_empty), 1)
        cuda.memcpy_dtoh(fired, fired_gpu)
        cuda.memcpy_dtoh(sums, sums_gpu)
        return np.ascontiguousarray(fired.T), sums

    def calculate_clause_outputs_predict(self, encoded_X, e):
        if self.patch_scales:
            from tmu.clause_bank.tensor_multiscale import multiscale_clause_outputs
            return multiscale_clause_outputs(self, encoded_X, e)
        if self.number_of_patches > 1:
            row = encoded_rows(encoded_X)[e].reshape(1, -1)
            fired, _sums = self.imma_match(row, np.ones(self.number_of_clauses, np.int32))
            return np.ascontiguousarray(fired.reshape(-1), dtype=np.uint32)
        row = np.ascontiguousarray(encoded_X[e], dtype=np.uint32).reshape(1, -1)
        fired, _sums = self.imma_match(
            row, np.ones(self.number_of_clauses, dtype=np.int32), reject_empty=True)
        return np.ascontiguousarray(fired.reshape(-1), dtype=np.uint32)

    def calculate_clause_outputs_update(self, literal_active, encoded_X, e):
        if self.number_of_patches > 1:
            row = encoded_rows(encoded_X)[e].reshape(1, -1)
            fired, _sums = self.imma_match(row, np.ones(self.number_of_clauses, np.int32),
                                            reject_empty=False, literal_active=literal_active)
            return np.ascontiguousarray(fired.reshape(-1), dtype=np.uint32)
        row = np.ascontiguousarray(encoded_X[e], dtype=np.uint32).reshape(1, -1)
        fired, _sums = self.imma_match(
            row,
            np.ones(self.number_of_clauses, dtype=np.int32),
            reject_empty=False,
            literal_active=literal_active,
        )
        return np.ascontiguousarray(fired.reshape(-1), dtype=np.uint32)

    def _participating_launch(self, targets, not_targets, n_slots):
        """Keep original class IDs while shrinking single-example feedback."""
        n_slots = int(n_slots)
        if n_slots <= 2 or len(targets) != 1 or len(not_targets) != 1:
            return -1, -1, n_slots
        target, negative = int(targets[0]), int(not_targets[0])
        if target < 0 or target >= n_slots or negative == -2 or negative >= n_slots:
            return -1, -1, n_slots
        if negative < 0 or negative == target:
            return target, target, 1
        return (target, negative, 2) if target < negative else (negative, target, 2)

    def _stage_epoch_schedule(self, sample_index, targets, not_targets, batch_size, n_slots):
        """Upload immutable schedules once when staging leaves ample work space."""
        from tmu.clause_bank.tensor_lifetime import async_upload
        rows = len(sample_index)
        if rows < 4 * batch_size:
            return None
        chunks = int(self.number_of_ta_chunks)
        clauses = int(self.number_of_clauses)
        runtime = getattr(self, "_runtime", None)
        budget = getattr(runtime, "partial_bytes", _PARTIAL_BYTES)
        grid_limit = getattr(runtime, "max_grid_z", 65535)
        panels = (clauses + 7) // 8
        partial_bytes = 0
        for count in (batch_size, rows % batch_size):
            if count:
                span = count * n_slots * 4
                group = min(panels, grid_limit, max(1, budget // max(span, 1)))
                partial_bytes = max(partial_bytes, group * span)
        # Growing partial scores briefly owns old and new allocations together.
        # Leave room for that peak and all other required batch buffers.
        work_bytes = (2 * partial_bytes + batch_size * chunks * 4
                      + batch_size * n_slots * clauses
                      + batch_size * (n_slots + 3) * 4)
        schedule_bytes = rows * 3 * 4
        if schedule_bytes + work_bytes > int(cuda.mem_get_info()[0]):
            return None
        try:
            schedule = np.stack((sample_index, targets, not_targets))
            device = cuda.mem_alloc(schedule_bytes)
            async_upload(self, device, schedule, cuda=cuda)
        except (cuda.MemoryError, MemoryError):
            return None
        return device

    def run_epoch(
            self,
            class_ids,
            banks,
            weights,
            encoded,
            sample_index,
            targets,
            not_targets,
            clause_active,
            literal_active,
            T,
            type_i_p,
            type_ii_p,
            weighted,
            do_type_i,
            do_type_ii,
            confidence_driven=False,
            collect_update_p=False,
            reduce_scores=None,
            data_key=None,
            weight_owner=None,
            fptm_type_ib="fixed_draws",
    ):
        from tmu.clause_bank.tensor_lifetime import async_upload
        if getattr(self, "enable_type_iii", False):
            if reduce_scores is not None or self._training_mode() in ("async", "hybrid"):
                raise ValueError("Type III training uses ordered local feedback")
            from tmu.clause_bank.tensor_type_iii import run_type_iii_epoch
            return run_type_iii_epoch(
                self, class_ids, banks, weights, encoded, sample_index,
                targets, not_targets, clause_active, literal_active, T,
                type_i_p, type_ii_p, weighted, do_type_i, do_type_ii,
                confidence_driven=confidence_driven,
                collect_update_p=collect_update_p, weight_owner=weight_owner)
        if self.patch_scales:
            from tmu.clause_bank.tensor_multiscale import run_multiscale_epoch
            return run_multiscale_epoch(
                self, class_ids, banks, weights, encoded, sample_index,
                targets, not_targets, clause_active, literal_active, T,
                type_i_p, type_ii_p, weighted, do_type_i, do_type_ii,
                confidence_driven=confidence_driven,
                collect_update_p=collect_update_p, weight_owner=weight_owner)
        if self.fuzzy_pattern:
            if weighted or confidence_driven or reduce_scores is not None:
                raise ValueError("fuzzy_pattern uses fixed polarity and standard class sums")
            from tmu.clause_bank.tensor_fuzzy import run_fuzzy_epoch
            return run_fuzzy_epoch(
                self, class_ids, banks, weights, encoded, sample_index,
                targets, not_targets, clause_active, literal_active, T,
                type_i_p, type_ii_p, do_type_i, do_type_ii,
                collect_update_p=collect_update_p, fptm_type_ib=fptm_type_ib)
        mode = self._training_mode()
        if mode not in ("frozen", "online", "async", "hybrid") or weight_owner is None:
            resident = getattr(self, "_resident_weight_owner", None)
            if resident is not None:
                resident.detach()
                self._resident_weight_owner = None
        validate_tensor_convolution_training(self.number_of_patches, mode)
        if mode in ("async", "hybrid"):
            if reduce_scores is not None:
                raise ValueError("Async training does not support external score reduction")
            from tmu.clause_bank.tensor_async import train_async
            return train_async(
                self, class_ids, banks, weights, encoded, sample_index, targets,
                clause_active, literal_active, T, type_i_p=type_i_p,
                type_ii_p=type_ii_p, weighted=weighted, do_type_i=do_type_i,
                do_type_ii=do_type_ii, confidence_driven=confidence_driven,
                collect_update_p=collect_update_p, data_key=data_key, grouped=mode == "hybrid",
                weight_owner=weight_owner)
        if getattr(self, "_async_epoch", None) is not None:
            self._async_epoch.invalidate()
        self._require_imma()
        _ensure_context()
        if int(T) <= 0:
            raise ValueError("T must be greater than zero for TensorCore training")
        for bank in banks:
            bank._push()
        n_clauses = int(self.number_of_clauses)
        chunks = int(self.number_of_ta_chunks)
        n_slots, ta_ptrs, packed_w, packed_active = self._pack_slots(class_ids, banks, weights, clause_active)
        # Absent class-ID slots already have zero weights. Only dropout in
        # populated rows requires a separately masked scoring-weight buffer.
        mask_scoring_weights = bool(np.any(packed_active[np.asarray(class_ids, dtype=np.intp)] == 0))
        literal = np.ascontiguousarray(literal_active, dtype=np.uint32).reshape(-1)
        ptrs_gpu = self._tc_buf("ptrs", ta_ptrs.nbytes)
        async_upload(self, ptrs_gpu, ta_ptrs, cuda=cuda)
        if weight_owner is None:
            w_gpu = self._tc_buf("weights", packed_w.nbytes)
            async_upload(self, w_gpu, packed_w, cuda=cuda)
        else:
            w_gpu = weight_owner.prepare()
        act_gpu = self._tc_buf("active", packed_active.nbytes)
        async_upload(self, act_gpu, np.ascontiguousarray(packed_active), cuda=cuda)
        lit_gpu = self._tc_buf("lit", literal.nbytes)
        async_upload(self, lit_gpu, literal, cuda=cuda)
        x_gpu = self._upload_x(encoded_rows(encoded))
        masks_gpu = self._tc_buf("masks", self._mask_bytes(n_slots))
        counts_gpu = self._tc_buf("counts", n_slots * n_clauses * 4)
        included_counts_gpu = self._tc_buf("included_counts", n_slots * n_clauses * 4)
        sample_index = np.ascontiguousarray(sample_index, dtype=np.int32)
        targets = np.ascontiguousarray(targets, dtype=np.int32)
        not_targets = np.ascontiguousarray(not_targets, dtype=np.int32)
        target_update_p = None
        not_target_update_p = None
        inv_s = 1.0 if float(self.s) <= 0 else 1.0 / float(self.s)
        runtime = getattr(self, "_runtime", None)
        if runtime is None:
            feedback_batch_size = min(self.batch_size, _MAX_FEEDBACK_BATCH)
        else:
            feedback_batch_size = min(
                self.batch_size,
                runtime.feedback_launch(1, chunks).batch_limit,
            )
        if getattr(self, "training_mode", "frozen") == "online":
            feedback_batch_size = 1
        steps = (len(sample_index) + feedback_batch_size - 1) // feedback_batch_size
        feedback_seeds = _draw_feedback_seeds(
            self.rng, steps * (2 if self.number_of_patches > 1 else 1))
        feature_major = (mode == "frozen" and feedback_batch_size > 1
                         and getattr(self, "tensor_matcher", "auto") == "feature_major")
        use_panel_index = (not feature_major and self.number_of_patches == 1
                           and self._uses_panel_index(feedback_batch_size, chunks, 32))
        training_index = None
        # Feedback publishes each batch's final masks for the next frozen batch.
        self._extract(ptrs_gpu, lit_gpu, masks_gpu, counts_gpu, included_counts_gpu, n_slots, 1)
        state = dict(x=x_gpu, ptrs=ptrs_gpu, weights=w_gpu, active=act_gpu,
                     literal=lit_gpu, masks=masks_gpu, counts=counts_gpu,
                     included=included_counts_gpu)
        if feedback_batch_size == 1:
            live_ptrs = ta_ptrs[ta_ptrs != 0]
            state["distinct_class_storage"] = len(np.unique(live_ptrs)) == len(live_ptrs)
        feedback = (
            int(self.number_of_state_bits_ta), int(T), float(inv_s),
            int(self.boost_true_positive_feedback), int(self.max_included_literals),
            int(bool(weighted)), float(type_i_p), float(type_ii_p),
            int(bool(do_type_i)), int(bool(do_type_ii)), int(bool(confidence_driven)),
            int(self._filter) & 0xFFFFFFFF, 0,
        )
        packed_online = mode == "online" and getattr(self, "tensor_matcher", "auto") == "clause_packed"
        history = None if ((mask_scoring_weights and not packed_online) or reduce_scores is not None or self.number_of_patches > 1
                           or getattr(self, "_variable_specificity", False)
                           or getattr(self, "_native_cuda_resident", False)) else try_flat_epoch(
            self, _tc_module(), _CTX, cuda, state, feedback, sample_index, targets,
            not_targets, feedback_seeds, feedback_batch_size, n_slots,
            collect_update_p, T, confidence_driven, indexed=use_panel_index, binary=_TC_BINARY)
        if history is not None:
            if hasattr(encoded, '_allocation'):
                from tmu.clause_bank.tensor_lifetime import retain_until_complete
                retain_until_complete(self, encoded, cuda=cuda)
            if weight_owner is None:
                cuda.memcpy_dtoh(packed_w, w_gpu)
                _commit_device_epoch(class_ids, banks, weights, packed_w)
            else:
                weight_owner.trained()
                for bank in banks:
                    bank._host_valid = False
                    bank._prediction_generation = getattr(bank, "_prediction_generation", 0) + 1
            return history
        schedule = self._stage_epoch_schedule(
            sample_index, targets, not_targets, feedback_batch_size, n_slots)
        diagnostics = UpdateSums(self, _tc_module(), cuda, len(sample_index)) if collect_update_p else None
        if mask_scoring_weights:
            mask_kernel = getattr(self, "_masked_score_fn", None)
            if mask_kernel is None:
                mask_kernel = _tc_module().get_function("tc_ms_mask_weights")
                mask_kernel.prepare("PPPi")
                self._masked_score_fn = mask_kernel
        for start in range(0, len(sample_index), feedback_batch_size):
            stop = min(start + feedback_batch_size, len(sample_index))
            n = stop - start
            tgt = np.ascontiguousarray(targets[start:stop])
            neg = np.ascontiguousarray(not_targets[start:stop])
            class0, class1, launch_slots = self._participating_launch(tgt, neg, n_slots)
            if schedule is None:
                idx = np.ascontiguousarray(sample_index[start:stop])
                idx_gpu = self._tc_buf("idx", idx.nbytes)
                tgt_gpu = self._tc_buf("tgt", tgt.nbytes)
                neg_gpu = self._tc_buf("neg", neg.nbytes)
                async_upload(self, idx_gpu, idx, cuda=cuda)
                async_upload(self, tgt_gpu, tgt, cuda=cuda)
                async_upload(self, neg_gpu, neg, cuda=cuda)
            else:
                idx_gpu = int(schedule) + start * 4
                tgt_gpu = int(schedule) + (len(sample_index) + start) * 4
                neg_gpu = int(schedule) + (2 * len(sample_index) + start) * 4
            if n == 1:
                # Encoded input is contiguous; one row needs no gather copy.
                batch_x = int(x_gpu) + int(sample_index[start]) * int(self.number_of_patches) * chunks * 4
            else:
                batch_x = self._tc_buf("batch_x", n * int(self.number_of_patches) * chunks * 4)
                self._time_call(
                    "gather",
                    self._gather_fn.prepared_call,
                    ((n * int(self.number_of_patches) * chunks + 255) // 256, 1, 1),
                    (256, 1, 1),
                    x_gpu, idx_gpu, batch_x, int(n), int(self.number_of_patches) * chunks,
                )
            fired_gpu = self._tc_buf("fired", n_slots * n_clauses * n)
            sums_gpu = self._tc_buf("sums", n * n_slots * 4)
            live = None
            if use_panel_index and n >= 32:
                training_index = self._panel_index(masks_gpu, n_slots, chunks, training_index)
                live = training_index
            patch_gpu = None
            scoring_weights = w_gpu
            if mask_scoring_weights:
                from tmu.clause_bank.tensor_multiscale import mask_training_weights
                scoring_weights = mask_training_weights(
                    self, w_gpu, act_gpu, "epoch_scoring_weights", n_slots * n_clauses,
                    kernel=mask_kernel)
            if self.number_of_patches > 1:
                patch_gpu = self._tc_buf("patch_index", n_slots * n_clauses * n * 4)
                self._conv_match(batch_x, masks_gpu, counts_gpu, scoring_weights, fired_gpu,
                                 patch_gpu, sums_gpu, n, n_slots, 0, 1,
                                 seed=feedback_seeds[2 * (start // feedback_batch_size)],
                                 class0=class0, class1=class1, launch_slots=launch_slots)
            elif feature_major:
                self._match_feature_major(batch_x, masks_gpu, counts_gpu, scoring_weights,
                                          fired_gpu, sums_gpu, n, n_slots, False, True)
            else:
                try:
                    self._imma(batch_x, masks_gpu, counts_gpu, scoring_weights, fired_gpu, sums_gpu,
                               n, n_slots, 0, 1, live=live)
                except cuda.MemoryError:
                    if live is not None or not training_index:
                        raise
                    # A short tail does not use the previous batches' index.
                    # Reclaim it only under pressure, after prior launches finish;
                    # ordinary tails must keep their asynchronous host contract.
                    _CTX.synchronize()
                    training_index.clear()
                    self._imma(batch_x, masks_gpu, counts_gpu, scoring_weights, fired_gpu, sums_gpu,
                               n, n_slots, 0, 1, live=None)
            if reduce_scores is not None:
                reduce_scores(sums_gpu, n * n_slots)
            if diagnostics is not None:
                diagnostics.record(sums_gpu, tgt_gpu, neg_gpu, n, n_slots, start)
            if runtime is None:
                launch = FeedbackLaunch(
                    threads=min(256, max(32, ((chunks + 31) // 32) * 32)),
                    shared_bytes=((int(n) + 3) // 4) * 4 + 4,
                    batch_limit=_MAX_FEEDBACK_BATCH,
                )
            else:
                launch = self._feedback_launch(n, chunks,
                    self._fb_conv_fn if patch_gpu is not None else self._fb_fn,
                    "tc_feedback_conv" if patch_gpu is not None else "tc_feedback")
            if launch.shared_bytes > 48 * 1024:
                attribute = getattr(
                    getattr(cuda, "function_attribute", object()),
                    "MAX_DYNAMIC_SHARED_SIZE_BYTES",
                    None,
                )
                if attribute is not None:
                    self._fb_fn.set_attribute(attribute, launch.shared_bytes)
            self._time_call(
                "feedback",
                (self._fb_conv_fn if patch_gpu is not None else self._fb_fn).prepared_call,
                launch.grid(n_clauses, launch_slots),
                (launch.threads, 1, 1),
                ptrs_gpu,
                w_gpu,
                batch_x,
                fired_gpu,
                sums_gpu,
                tgt_gpu,
                neg_gpu,
                act_gpu,
                lit_gpu,
                included_counts_gpu,
                int(n),
                n_clauses,
                int(n_slots),
                chunks,
                int(self.number_of_state_bits_ta),
                int(T),
                float(inv_s),
                int(self.boost_true_positive_feedback),
                int(self.max_included_literals),
                int(bool(weighted)),
                float(type_i_p),
                float(type_ii_p),
                int(bool(do_type_i)),
                int(bool(do_type_ii)),
                int(bool(confidence_driven)),
                int(self._filter) & 0xFFFFFFFF,
                feedback_seeds[(2 * (start // feedback_batch_size) + 1)
                               if patch_gpu is not None else start // feedback_batch_size],
                masks_gpu,
                counts_gpu,
                class0,
                class1,
                *((patch_gpu, int(self.number_of_patches)) if patch_gpu is not None else ()),
                shared_size=launch.shared_bytes,
            )
        if training_index or schedule is not None or hasattr(encoded, '_allocation'):
            from tmu.clause_bank.tensor_lifetime import retain_until_complete
            retain_until_complete(self, encoded, training_index, schedule, cuda=cuda)
        if weight_owner is None:
            cuda.memcpy_dtoh(packed_w, w_gpu)
            _commit_device_epoch(class_ids, banks, weights, packed_w)
        else:
            weight_owner.trained()
            for bank in banks:
                bank._host_valid = False
                bank._prediction_generation = getattr(bank, "_prediction_generation", 0) + 1
        if diagnostics is not None:
            return diagnostics.finish(not_targets, T, confidence_driven)
        return {
            "update_p_target": target_update_p,
            "update_p_not_target": not_target_update_p,
        }

    def _download_prediction_labels(self, scores_gpu, rows, slots, columns=None,
                                    clip_class_sum=False, T=None):
        """Reduce signed device scores; transfer one uint32 label per row.

        Columns select the same ordering as NumPy score[:, columns]. Ties
        select the first position, including ties introduced by clipping.
        """
        from tmu.clause_bank.tensor_lifetime import async_upload
        rows, slots = int(rows), int(slots)
        classes = slots if columns is None else len(columns)
        if classes == 0:
            raise ValueError("attempt to get argmax of an empty sequence")
        labels = np.empty(rows, dtype=np.uint32)
        if rows == 0:
            return labels
        column_gpu = 0
        if columns is not None:
            selected = np.ascontiguousarray(columns, dtype=np.int32)
            if selected.ndim != 1 or np.any(selected < 0) or np.any(selected >= slots):
                raise ValueError("prediction columns are outside the score matrix")
            if not np.array_equal(selected, np.arange(slots, dtype=np.int32)):
                column_gpu = self._tc_buf("prediction_columns", selected.nbytes)
                async_upload(self, column_gpu, selected, cuda=cuda)
        fn = getattr(self, "_argmax_fn", None)
        if fn is None:
            fn = _tc_module().get_function("tc_argmax_labels")
            fn.prepare("PPPiiiid")
            self._argmax_fn = fn
        output = self._tc_buf("prediction_labels", labels.nbytes)
        args = (((rows + 127) // 128, 1, 1), (128, 1, 1), scores_gpu,
                column_gpu, output, rows, slots, classes, int(clip_class_sum),
                float(T) if clip_class_sum else 0.0)
        if getattr(self, "_profile_enabled", False):
            self._time_call("argmax", fn.prepared_call, *args)
        else:
            fn.prepared_call(*args)
        # Blocking DtoH already waits for the default-stream argmax.
        cuda.memcpy_dtoh(labels, output)
        return labels

    @staticmethod
    def _host_prediction_labels(scores, columns=None, clip_class_sum=False, T=None):
        """Preserve the specialized folded-fuzzy scorer's existing host merge."""
        ordered = scores if columns is None else scores[:, columns]
        if clip_class_sum:
            ordered = np.clip(ordered, -T, T)
        return np.argmax(ordered, axis=1).astype(np.uint32)

    def fit_regression(self, encoded_X, encoded_Y, weights, clause_active,
                       literal_active, sample_order, T, weighted_clauses,
                       batch_size=1, data_key=None, feedback_rng='parallel'):
        """Train a resident regression epoch using the configured schedule."""
        mode = self._training_mode()
        if mode == "hybrid":
            raise ValueError("hybrid training requires classification")
        if feedback_rng not in ('parallel', 'cpu'):
            raise ValueError('feedback_rng must be parallel or cpu')
        if mode == "async":
            if feedback_rng == 'cpu':
                raise ValueError('CPU-compatible feedback RNG is unavailable in async mode')
            from tmu.clause_bank.tensor_async import train_async
            return train_async(self, [0], [self], [weights], encoded_X,
                               sample_order, np.asarray(encoded_Y)[sample_order],
                               clause_active, literal_active, T, regression=True,
                               weighted=weighted_clauses, data_key=data_key,
                               batch_size=batch_size,
                               weight_owner=getattr(self, '_resident_weight_owner', None))
        if getattr(self, "_async_epoch", None) is not None:
            self._async_epoch.invalidate()
        if getattr(self, "training_mode", "frozen") == "online":
            batch_size = 1
        from tmu.clause_bank.tensor_regression import fit_regression
        return fit_regression(self, encoded_X, encoded_Y, weights, clause_active,
                              literal_active, sample_order, T, weighted_clauses,
                              batch_size,
                              weight_owner=getattr(self, '_resident_weight_owner', None),
                              feedback_rng=feedback_rng)

    def predict_regression(self, encoded_X, weights):
        """Return raw int32 regression sums, rejecting empty clauses."""
        from tmu.clause_bank.tensor_regression import validate_encoded
        validate_encoded(self, encoded_X)
        return self.predict_class_sums(
            [0], [self], [weights], encoded_X,
            weight_owner=getattr(self, '_resident_weight_owner', None))[:, 0]

    def predict_labels(self, class_ids, banks, weights, encoded,
                       clip_class_sum=False, T=None, class_order=None, **kwargs):
        """Classify on-device; explicit predict_class_sums retains full scores.

        """
        return self.predict_class_sums(
            class_ids, banks, weights, encoded, _return_labels=True,
            _class_order=class_order, _clip_class_sum=clip_class_sum, _T=T,
            **kwargs)

    def _prediction_setup(self, class_ids, banks, weights, scale_index=0, weight_owner=None):
        from tmu.clause_bank.tensor_prediction import prediction_setup
        return prediction_setup(self, class_ids, banks, weights, scale_index, weight_owner)

    def predict_class_sums(self, class_ids, banks, weights, encoded, _return_labels=False, _class_order=None, _clip_class_sum=False, _T=None, weight_owner=None):
        if self.patch_scales:
            from tmu.clause_bank.tensor_multiscale import predict_multiscale_sums
            return predict_multiscale_sums(
                self, class_ids, banks, weights, encoded, _return_labels,
                _class_order, _clip_class_sum, _T, weight_owner=weight_owner)
        if self.fuzzy_pattern:
            from tmu.clause_bank.tensor_fuzzy import predict_fuzzy_sums
            return predict_fuzzy_sums(
                self, class_ids, banks, weights, encoded, _return_labels,
                _class_order, _clip_class_sum, _T, weight_owner)
        self._require_imma()
        _ensure_context()
        for bank in banks:
            bank._push()
        encoded = encoded_rows(encoded)
        n = int(encoded.shape[0])
        n_clauses = int(self.number_of_clauses)
        chunks = int(self.number_of_ta_chunks)
        setup = self._prediction_setup(class_ids, banks, weights, weight_owner=weight_owner)
        n_slots = setup["slots"]
        w_gpu, masks_gpu, counts_gpu = setup["weights"], setup["masks"], setup["counts"]
        fired_gpu = self._tc_buf("fired_dummy", 4)
        sums = np.empty((n,) if _return_labels else (n, n_slots),
                        dtype=np.uint32 if _return_labels else np.int32)
        if n == 0:
            return sums
        runtime = getattr(self, "_runtime", None)
        row_limit = n if runtime is None else runtime.prediction_batch_rows(
            n, chunks, n_slots)
        feature_major = getattr(self, "tensor_matcher", "auto") == "feature_major"
        cache_input = encoded if feature_major and isinstance(encoded, EncodedData) and n <= row_limit else None
        live = None
        for start in range(0, n, row_limit):
            stop = min(start + row_limit, n)
            batch = encoded_rows(encoded[start:stop])
            x_gpu = self._upload_x(batch)
            batch_sums = None if _return_labels else np.empty((stop - start, n_slots), dtype=np.int32)
            sums_gpu = self._tc_buf("sums", (stop - start) * n_slots * 4)
            if start == 0 and not feature_major:
                live = self._prediction_panels(masks_gpu, stop - start, n_slots, chunks)
            if self.number_of_patches > 1:
                self._conv_match(
                    x_gpu, masks_gpu, counts_gpu, w_gpu, fired_gpu,
                    self._tc_buf("patch_dummy", 4), sums_gpu,
                    stop - start, n_slots, 1, 0)
            elif feature_major:
                self._match_feature_major(x_gpu, masks_gpu, counts_gpu, w_gpu, fired_gpu,
                                          sums_gpu, stop - start, n_slots, True, False,
                                          cache_input=cache_input)
            else:
                self._imma(
                    x_gpu, masks_gpu, counts_gpu, w_gpu, fired_gpu,
                    sums_gpu, stop - start, n_slots, 1, 0, live=live)
            if _return_labels:
                sums[start:stop] = self._download_prediction_labels(
                    sums_gpu, stop - start, n_slots, _class_order, _clip_class_sum, _T)
            else:
                cuda.memcpy_dtoh(batch_sums, sums_gpu)
                sums[start:stop] = batch_sums
        return sums
