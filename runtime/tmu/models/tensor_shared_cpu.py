"""Ordered, resident CUDA training for shared-output CPU feedback semantics."""

import os
import numpy as np

from tmu.clause_bank.tensor_data import encoded_rows
from tmu.clause_bank.tensor_lifetime import async_upload


def select_feedback_rng(model):
    """Return the CUDA feedback path selected for this initialized model."""
    choice = getattr(model, "feedback_rng", "parallel")
    bank = model.clause_bank
    s_value = bank.s[0] if isinstance(bank.s, (tuple, list, np.ndarray)) else bank.s
    reason = None
    if int(bank.number_of_patches) != 1 or getattr(bank, "fuzzy_pattern", False) or int(model.T) <= 0:
        reason = "single-patch, non-fuzzy Tensor training with T > 0"
    elif getattr(model, "seed", None) == 0:
        reason = "a nonzero seed; native PCG with seed=0 cannot sample distinct feedback literals"
    elif float(s_value) <= 1.0 and int(bank.boost_true_positive_feedback) != 1:
        reason = "boost_true_positive_feedback with s <= 1; native feedback mask is undefined otherwise"
    compatible = reason is None
    if choice == "cpu" and not compatible:
        raise ValueError(f"feedback_rng='cpu' requires {reason}")
    return "cpu" if compatible and choice != "parallel" else "parallel"


def select_autoencoder_cpu_kernel(chunks, shared_bytes):
    """Choose an exact AE kernel from measured geometry and device memory."""
    choice = os.getenv("TMU_AUTOENCODER_CPU_KERNEL", "auto").lower()
    if choice not in {"auto", "reference", "shared", "warp", "block"}:
        raise ValueError("TMU_AUTOENCODER_CPU_KERNEL must be 'auto', 'reference', 'shared', 'warp', or 'block'")
    if choice == "reference" or not 0 < int(chunks) <= 2048:
        return "reference"
    if choice == "auto":
        if int(chunks) <= 16 or int(chunks) * 4 + 17408 > int(shared_bytes):
            return "warp" if int(chunks) * 4 + 256 <= int(shared_bytes) else "reference"
        return "block"
    static_reserve = 17408 if choice == "block" else 256
    if int(chunks) * 4 + static_reserve > int(shared_bytes):
        return "reference"
    return choice if choice in {"warp", "block"} else "optimized"


def select_autoencoder_cpu_threads(max_threads, registers, register_budget, default=256):
    """Bound an experimental CTA by hardware and compiled kernel resources."""
    value = os.getenv("TMU_AUTOENCODER_CPU_THREADS", str(default))
    try:
        requested = int(value)
    except ValueError as exc:
        raise ValueError("TMU_AUTOENCODER_CPU_THREADS must be 128, 256, 512, or 1024") from exc
    if requested not in (128, 256, 512, 1024):
        raise ValueError("TMU_AUTOENCODER_CPU_THREADS must be 128, 256, 512, or 1024")
    rounded_registers = ((int(registers) + 7) // 8) * 8
    limit = min(int(max_threads), 1024)
    if rounded_registers:
        limit = min(limit, int(register_budget) // rounded_registers)
    return max((size for size in (128, 256, 512, 1024)
                if size <= requested and size <= limit), default=0)


def select_autoencoder_cpu_precompute(default="off"):
    """Keep clause match planning opt in until device timing selects it."""
    choice = os.getenv("TMU_AUTOENCODER_CPU_PRECOMPUTE", default).lower()
    if choice not in {"off", "on"}:
        raise ValueError("TMU_AUTOENCODER_CPU_PRECOMPUTE must be 'off' or 'on'")
    return choice == "on"


def select_autoencoder_cpu_dedup(default="hash"):
    """Choose the experimental exact literal subset implementation."""
    choice = os.getenv("TMU_AUTOENCODER_CPU_DEDUP", default).lower()
    if choice not in {"hash", "direct"}:
        raise ValueError("TMU_AUTOENCODER_CPU_DEDUP must be 'hash' or 'direct'")
    return choice


def select_autoencoder_cpu_cooperative(kernel_choice, clauses):
    """Use the cooperative path by default for wide automatic AE fits."""
    choice = os.getenv("TMU_AUTOENCODER_CPU_COOPERATIVE", "auto").lower()
    if choice not in {"auto", "off", "on"}:
        raise ValueError("TMU_AUTOENCODER_CPU_COOPERATIVE must be 'auto', 'off', or 'on'")
    if choice == "auto":
        return kernel_choice == "auto" and int(clauses) >= 128
    return choice == "on"


def select_autoencoder_cpu_runscan():
    """Choose the Type I gate run-scan variant within cooperative mode."""
    choice = os.getenv("TMU_AUTOENCODER_CPU_RUNSCAN", "on").lower()
    if choice not in {"off", "on"}:
        raise ValueError("TMU_AUTOENCODER_CPU_RUNSCAN must be 'off' or 'on'")
    return choice == "on"


def autoencoder_cooperative_blocks(clauses, threads, multiprocessors, resident):
    """Cover each clause with a warp while keeping every CTA resident."""
    if resident < 1 or threads < 32 or multiprocessors < 1:
        return 0
    warps = threads // 32
    return min((int(clauses) + warps - 1) // warps,
               int(multiprocessors) * int(resident))


def autoencoder_direct_shared_bytes(literals, chunks):
    """Direct first-index table followed by one feedback mask."""
    return (int(literals) + int(chunks)) * 4


def autoencoder_shared_optin_needed(requested_dynamic, function_limit):
    """Use the kernel's active dynamic limit, not the device opt-in maximum."""
    return int(requested_dynamic) > int(function_limit)


def validate_autoencoder_target_layout(literal_active, targets, labels,
                                       samples, classes, chunks):
    """Check the resident head-indexed mask layout before batched feedback."""
    def shape(value):
        result = getattr(value, "shape", None)
        return tuple(result) if result is not None else np.shape(value)

    if shape(literal_active) != (classes, chunks):
        raise ValueError("literal_active must have shape (number_of_classes, chunks)")
    if shape(targets) != (samples,):
        raise ValueError("targets must contain one head index per encoded row")
    if shape(labels) != (samples,):
        raise ValueError("labels must contain one value per encoded row")
    if not (hasattr(targets, "copy_to_host") and hasattr(targets, "__int__")):
        host_targets = np.asarray(targets)
        if np.any(host_targets < 0) or np.any(host_targets >= classes):
            raise ValueError("targets contain a head index outside the literal mask table")


def _ordered_batch_size(bank, groups):
    """Bound input staging while amortizing ordered kernel launches."""
    bytes_per_sample = max(4, int(groups) * int(bank.number_of_ta_chunks) * 4)
    return max(1, min(64, (8 * 1024 * 1024) // bytes_per_sample))


class SharedCPUCompatibleEpoch:
    """Own device PCG/MT streams, optionally mirroring explicit CPU RNG mode."""

    def __init__(self, model, groups=1, use_mt=False):
        from tmu.clause_bank import clause_bank_tensor_core as core

        self.model = model
        self.bank = model.clause_bank
        self.core = core
        self.use_mt = bool(use_mt)
        # Automatic training owns its feedback stream on the GPU. Exact host
        # RandomState coherence is an explicit compatibility request.
        self.mirror_mt = self.use_mt and getattr(model, "feedback_rng", "auto") == "cpu"
        core._ensure_context()
        self.bank._push()
        cuda = core.cuda
        self.fn = core._tc_module().get_function("tc_shared_cpu_train")
        self.fn.prepare("P" * 20 + "i" * 14 + "I" + "f" + "d" * 3)
        self.ae_fn = None
        self.ae_warp_fn = None
        self.ae_block_fn = None
        self.ae_precompute_fn = None
        self.ae_precompute_1024_fn = None
        self.ae_direct_fn = None
        self.ae_cooperative_fn = None
        self.ae_cooperative_scan_fn = None
        self._ae_block_resources = None
        self._ae_precompute_resources = None
        self._ae_precompute_1024_resources = None
        self._ae_direct_resources = None
        self._ae_direct_dynamic_ready = False
        self._ae_cooperative_resources = None
        self._ae_cooperative_dynamic_ready = False
        self._ae_cooperative_scan_resources = None
        self._ae_cooperative_scan_dynamic_ready = False
        self.ae_kernel_name = "reference"
        self.ae_block_threads = 0
        self.ae_cooperative_grid = 0
        state = getattr(model, "_shared_cpu_pcg_state", None)
        if state is None:
            state = 0xCAFEF00DD15EA5E5 if model.seed is None else int(model.seed)
        self.pcg_host = np.array([state], dtype=np.uint64)
        self.pcg_gpu = self._upload(self.pcg_host)
        self.zero_gpu = self._upload(np.zeros(1, dtype=np.int32))
        self.mt_keys_gpu = self.mt_position_gpu = 0
        if self.use_mt:
            mt = (getattr(model, "_shared_device_mt_state", None)
                  if not self.mirror_mt else None)
            if mt is None:
                mt = model.rng.get_state()
            self.mt_prefix = (mt[0], mt[3], mt[4])
            self.mt_keys = np.array(mt[1], dtype=np.uint32, copy=True)
            self.mt_position = np.array([mt[2]], dtype=np.int32)
            self.mt_keys_gpu = self._upload(self.mt_keys)
            self.mt_position_gpu = self._upload(self.mt_position)
        clauses = int(model.number_of_clauses)
        chunks = int(self.bank.number_of_ta_chunks)
        groups = max(1, int(groups))
        classes = max(1, int(model.number_of_classes))
        self.votes = cuda.mem_alloc(groups * clauses)
        self.local_sums = cuda.mem_alloc(groups * 4)
        self.negative_order = cuda.mem_alloc(classes * 4)
        self.draws = cuda.mem_alloc(classes * 8)
        self.decisions = cuda.mem_alloc(clauses)
        # The cooperative path uses the extra tail for per-clause included
        # counts. Existing kernels only address the original mask prefix.
        self.feedback_masks = cuda.mem_alloc(clauses * (chunks + 1) * 4)
        self.reuse_mask = cuda.mem_alloc(chunks * 4)
        self.groups = groups
        self.in_fit = True
        self._pending = []

    @classmethod
    def for_model(cls, model, groups=1, use_mt=False):
        epoch = getattr(model, "_shared_cpu_epoch", None)
        if (epoch is None or epoch.bank is not model.clause_bank
                or epoch.groups != groups or epoch.use_mt != bool(use_mt)
                or epoch.mirror_mt != (bool(use_mt) and getattr(model, "feedback_rng", "auto") == "cpu")):
            if epoch is not None:
                epoch.snapshot()
            epoch = cls(model, groups=groups, use_mt=use_mt)
            model._shared_cpu_epoch = epoch
        else:
            epoch.begin_fit()
        return epoch

    def begin_fit(self):
        if self.in_fit:
            raise RuntimeError("ordered training epoch is already active")
        self.bank._push()
        if self.use_mt and self.mirror_mt:
            mt = self.model.rng.get_state()
            self.mt_prefix = (mt[0], mt[3], mt[4])
            self.mt_keys[:] = mt[1]
            self.mt_position[0] = mt[2]
            async_upload(self.bank, self.mt_keys_gpu, self.mt_keys, cuda=self.core.cuda)
            async_upload(self.bank, self.mt_position_gpu, self.mt_position, cuda=self.core.cuda)
        self.in_fit = True

    def _upload(self, array):
        allocation = self.core.cuda.mem_alloc(max(int(array.nbytes), 4))
        if array.nbytes:
            async_upload(self.bank, allocation, array, cuda=self.core.cuda)
        return allocation

    def _prepare_autoencoder_cooperative(self, clauses, chunks, default_threads,
                                         runscan=False):
        """Check resources before any cooperative training work is launched."""
        from tmu.clause_bank.tensor_graph import (CooperativeKernel, DriverError,
                                                  GraphUnavailable)

        cuda = self.core.cuda
        bank = self.bank
        function_name = ("tc_autoencoder_cpu_cooperative_runscan_train" if runscan
                         else "tc_autoencoder_cpu_cooperative_train")
        kernel_attr = "ae_cooperative_scan_fn" if runscan else "ae_cooperative_fn"
        resource_attr = ("_ae_cooperative_scan_resources" if runscan
                         else "_ae_cooperative_resources")
        dynamic_attr = ("_ae_cooperative_scan_dynamic_ready" if runscan
                        else "_ae_cooperative_dynamic_ready")
        try:
            if getattr(self, kernel_attr) is None:
                setattr(self, kernel_attr, CooperativeKernel(
                    self.core._TC_BINARY, function_name,
                    "P" * 20 + "i" * 14 + "I" + "f" + "d" * 3))
            cooperative = getattr(self, kernel_attr)
            if not cooperative.supported():
                return None
            if getattr(self, resource_attr) is None:
                function = self.core._tc_module().get_function(function_name)
                setattr(self, resource_attr, (
                    function.get_attribute(cuda.function_attribute.MAX_THREADS_PER_BLOCK),
                    function.get_attribute(cuda.function_attribute.NUM_REGS),
                    function.get_attribute(cuda.function_attribute.SHARED_SIZE_BYTES)))
            max_threads, registers, static_shared = getattr(self, resource_attr)
            device = self.core._CTX.get_device()
            register_budget = device.get_attribute(
                cuda.device_attribute.MAX_REGISTERS_PER_BLOCK)
            threads = select_autoencoder_cpu_threads(
                min(bank._runtime.max_threads_per_block, max_threads),
                registers, register_budget, default_threads)
            if threads < 128:
                return None
            shared_bytes = autoencoder_direct_shared_bytes(
                bank.number_of_literals, chunks)
            try:
                optin_shared = device.get_attribute(
                    cuda.device_attribute.MAX_SHARED_MEMORY_PER_BLOCK_OPTIN)
            except (AttributeError, cuda.Error):
                optin_shared = bank._runtime.shared_memory_per_block
            if static_shared + shared_bytes > optin_shared:
                return None
            if not getattr(self, dynamic_attr):
                cooperative.set_max_dynamic_shared_bytes(shared_bytes)
                setattr(self, dynamic_attr, True)
            resident = cooperative.active_blocks(threads, shared_bytes)
            blocks = autoencoder_cooperative_blocks(
                clauses, threads, bank._runtime.multiprocessor_count, resident)
            if blocks < 1:
                return None
            return cooperative, blocks, threads, shared_bytes
        except (GraphUnavailable, DriverError, AttributeError, cuda.Error):
            # This path is optional; the selected exact direct kernel remains
            # available when the device cannot reserve a cooperative grid.
            return None

    def train(self, encoded, weights_gpu, clause_active, literal_active, mode,
              targets=None, aux=None, labels=None, bounds=None, Y=None,
              max_positive=None, squared=False, focused=False, q=1.0,
              per_target_literals=False):
        """Train one ordered batch without a per-sample device transfer."""
        if not self.in_fit:
            raise RuntimeError("ordered training epoch is inactive")
        bank = self.bank
        encoded = encoded_rows(encoded)
        groups = self.groups if mode == 5 else 1
        chunks = int(bank.number_of_ta_chunks)
        if encoded.ndim != 2 or encoded.shape[1] != chunks or len(encoded) % groups:
            raise ValueError("encoded batch has the wrong shared-output shape")
        samples = len(encoded) // groups
        if samples == 0:
            return
        clauses = int(bank.number_of_clauses)
        classes = int(self.model.number_of_classes) if mode != 6 or per_target_literals else 1
        if per_target_literals:
            if mode != 6:
                raise ValueError("per_target_literals requires autoencoder mode 6")
            validate_autoencoder_target_layout(literal_active, targets, labels,
                                               samples, classes, chunks)
        device_views = []
        def vector(value, dtype, minimum=1):
            if hasattr(value, "copy_to_host") and hasattr(value, "__int__"):
                device_views.append(value)
                return int(value)
            if value is None:
                if minimum == 1:
                    return self.zero_gpu
                value = np.zeros(minimum, dtype=dtype)
            return self._upload(np.ascontiguousarray(value, dtype=dtype).reshape(-1))
        active = vector(clause_active, np.int32)
        literal = vector(literal_active, np.uint32)
        target = vector(targets, np.int32)
        other = vector(aux, np.int32)
        label = vector(labels, np.int32)
        bound = vector(bounds, np.int32)
        output = vector(Y, np.int32)
        x_gpu = bank._upload_x(encoded)
        s_value = bank.s[0] if isinstance(bank.s, (tuple, list, np.ndarray)) else bank.s
        kernel = self.fn
        shared_size = 0
        threads = 128
        cooperative = None
        self.ae_cooperative_grid = 0
        if mode == 6:
            self.ae_kernel_name = select_autoencoder_cpu_kernel(
                chunks, bank._runtime.shared_memory_per_block)
            if self.ae_kernel_name == "optimized":
                if self.ae_fn is None:
                    self.ae_fn = self.core._tc_module().get_function("tc_autoencoder_cpu_train")
                    self.ae_fn.prepare("P" * 20 + "i" * 14 + "I" + "f" + "d" * 3)
                kernel = self.ae_fn
                shared_size = chunks * 4
            elif self.ae_kernel_name == "warp":
                if self.ae_warp_fn is None:
                    self.ae_warp_fn = self.core._tc_module().get_function("tc_autoencoder_cpu_warp_train")
                    self.ae_warp_fn.prepare("P" * 20 + "i" * 14 + "I" + "f" + "d" * 3)
                kernel = self.ae_warp_fn
                shared_size = chunks * 4
                threads = 32
            elif self.ae_kernel_name == "block":
                auto_mode = os.getenv("TMU_AUTOENCODER_CPU_KERNEL", "auto").lower() == "auto"
                default_threads = (1024 if chunks > 64 else 512) if auto_mode else 256
                precompute = select_autoencoder_cpu_precompute("on" if auto_mode else "off")
                bounded = precompute and os.getenv(
                    "TMU_AUTOENCODER_CPU_THREADS", str(default_threads)) == "1024"
                if precompute:
                    if bounded:
                        if self.ae_precompute_1024_fn is None:
                            self.ae_precompute_1024_fn = self.core._tc_module().get_function(
                                "tc_autoencoder_cpu_block_precompute_1024_train")
                            self.ae_precompute_1024_fn.prepare("P" * 20 + "i" * 14 + "I" + "f" + "d" * 3)
                        block_fn = self.ae_precompute_1024_fn
                        resources = self._ae_precompute_1024_resources
                    else:
                        if self.ae_precompute_fn is None:
                            self.ae_precompute_fn = self.core._tc_module().get_function(
                                "tc_autoencoder_cpu_block_precompute_train")
                            self.ae_precompute_fn.prepare("P" * 20 + "i" * 14 + "I" + "f" + "d" * 3)
                        block_fn = self.ae_precompute_fn
                        resources = self._ae_precompute_resources
                else:
                    if self.ae_block_fn is None:
                        self.ae_block_fn = self.core._tc_module().get_function("tc_autoencoder_cpu_block_train")
                        self.ae_block_fn.prepare("P" * 20 + "i" * 14 + "I" + "f" + "d" * 3)
                    block_fn = self.ae_block_fn
                    resources = self._ae_block_resources
                if resources is None:
                    cuda = self.core.cuda
                    function_limit = block_fn.get_attribute(
                        cuda.function_attribute.MAX_THREADS_PER_BLOCK)
                    registers = block_fn.get_attribute(cuda.function_attribute.NUM_REGS)
                    register_budget = self.core._CTX.get_device().get_attribute(
                        cuda.device_attribute.MAX_REGISTERS_PER_BLOCK)
                    resources = (function_limit, registers, register_budget)
                    if bounded:
                        self._ae_precompute_1024_resources = resources
                    elif precompute:
                        self._ae_precompute_resources = resources
                    else:
                        self._ae_block_resources = resources
                function_limit, registers, register_budget = resources
                self.ae_block_threads = select_autoencoder_cpu_threads(
                    min(bank._runtime.max_threads_per_block, function_limit),
                    registers, register_budget, default_threads)
                if bounded and self.ae_block_threads != 1024:
                    if self.ae_precompute_fn is None:
                        self.ae_precompute_fn = self.core._tc_module().get_function(
                            "tc_autoencoder_cpu_block_precompute_train")
                        self.ae_precompute_fn.prepare("P" * 20 + "i" * 14 + "I" + "f" + "d" * 3)
                    block_fn = self.ae_precompute_fn
                    if self._ae_precompute_resources is None:
                        cuda = self.core.cuda
                        self._ae_precompute_resources = (
                            block_fn.get_attribute(cuda.function_attribute.MAX_THREADS_PER_BLOCK),
                            block_fn.get_attribute(cuda.function_attribute.NUM_REGS),
                            register_budget)
                    function_limit, registers, register_budget = self._ae_precompute_resources
                    self.ae_block_threads = select_autoencoder_cpu_threads(
                        min(bank._runtime.max_threads_per_block, function_limit),
                        registers, register_budget, default_threads)
                if self.ae_block_threads:
                    kernel = block_fn
                    shared_size = chunks * 4
                    threads = self.ae_block_threads
                    if precompute:
                        self.ae_kernel_name = "block_precompute"
                    if precompute and select_autoencoder_cpu_dedup(
                            "direct" if auto_mode and chunks > 64 else "hash") == "direct":
                        cuda = self.core.cuda
                        if self.ae_direct_fn is None:
                            self.ae_direct_fn = self.core._tc_module().get_function(
                                "tc_autoencoder_cpu_block_direct_train")
                            self.ae_direct_fn.prepare("P" * 20 + "i" * 14 + "I" + "f" + "d" * 3)
                        if self._ae_direct_resources is None:
                            direct_fn = self.ae_direct_fn
                            self._ae_direct_resources = (
                                direct_fn.get_attribute(cuda.function_attribute.MAX_THREADS_PER_BLOCK),
                                direct_fn.get_attribute(cuda.function_attribute.NUM_REGS),
                                direct_fn.get_attribute(cuda.function_attribute.SHARED_SIZE_BYTES))
                        direct_limit, direct_regs, direct_static = self._ae_direct_resources
                        direct_threads = select_autoencoder_cpu_threads(
                            min(bank._runtime.max_threads_per_block, direct_limit),
                            direct_regs, register_budget, default_threads)
                        direct_bytes = autoencoder_direct_shared_bytes(
                            bank.number_of_literals, chunks)
                        try:
                            optin_attribute = cuda.device_attribute.MAX_SHARED_MEMORY_PER_BLOCK_OPTIN
                            optin_shared = self.core._CTX.get_device().get_attribute(optin_attribute)
                        except (AttributeError, cuda.Error):
                            optin_shared = bank._runtime.shared_memory_per_block
                        direct_ready = (direct_threads >= 128 and
                                        direct_static + direct_bytes <= optin_shared)
                        if direct_ready and not self._ae_direct_dynamic_ready:
                            try:
                                attribute = cuda.function_attribute.MAX_DYNAMIC_SHARED_SIZE_BYTES
                                current_limit = self.ae_direct_fn.get_attribute(attribute)
                                if autoencoder_shared_optin_needed(direct_bytes, current_limit):
                                    self.ae_direct_fn.set_attribute(attribute, direct_bytes)
                            except (AttributeError, cuda.Error):
                                direct_ready = False
                            if direct_ready:
                                self._ae_direct_dynamic_ready = True
                        if direct_ready:
                            kernel = self.ae_direct_fn
                            shared_size = direct_bytes
                            threads = direct_threads
                            self.ae_block_threads = direct_threads
                            self.ae_kernel_name = "block_direct"
                else:
                    if auto_mode and bank._runtime.max_threads_per_block >= 32:
                        if self.ae_warp_fn is None:
                            self.ae_warp_fn = self.core._tc_module().get_function(
                                "tc_autoencoder_cpu_warp_train")
                            self.ae_warp_fn.prepare("P" * 20 + "i" * 14 + "I" + "f" + "d" * 3)
                        kernel = self.ae_warp_fn
                        shared_size = chunks * 4
                        threads = 32
                        self.ae_kernel_name = "warp"
                    else:
                        self.ae_kernel_name = "reference"
        if (mode == 6 and self.ae_kernel_name == "block_direct"
                and select_autoencoder_cpu_cooperative(
                    os.getenv("TMU_AUTOENCODER_CPU_KERNEL", "auto").lower(), clauses)):
            runscan = select_autoencoder_cpu_runscan()
            cooperative = self._prepare_autoencoder_cooperative(
                clauses, chunks, threads, runscan=runscan)
            if cooperative is not None:
                _, self.ae_cooperative_grid, threads, shared_size = cooperative
                self.ae_block_threads = threads
                self.ae_kernel_name = "cooperative_runscan" if runscan else "cooperative"
        arguments = (
            bank._ta_gpu, x_gpu, weights_gpu, active, literal,
            target, other, label, bound, output,
            self.votes, self.local_sums, self.negative_order, self.draws,
            self.decisions, self.feedback_masks, self.reuse_mask,
            self.pcg_gpu, self.mt_keys_gpu, self.mt_position_gpu,
            int(samples), clauses, chunks, int(bank.number_of_literals),
            classes, groups, int(self.model.T),
            int(clauses if max_positive is None else max_positive),
            int(bank.number_of_state_bits_ta),
            int(bank.boost_true_positive_feedback),
            int(bank.max_included_literals), int(bank.reuse_random_feedback),
            int(mode), int(bool(squared if mode == 6 else focused)),
            int(bank._filter) & 0xffffffff,
            float(s_value), float(self.model.type_i_p), float(self.model.type_ii_p),
            float(q),
        )
        if cooperative is None:
            kernel.prepared_call((1, 1, 1), (threads, 1, 1),
                                 *arguments, shared_size=shared_size)
        else:
            cooperative[0].launch(
                (self.ae_cooperative_grid, 1, 1), (threads, 1, 1),
                arguments, shared_bytes=shared_size)
        # PyCUDA allocations passed to an asynchronous launch must remain
        # alive until the device has consumed them.
        from tmu.clause_bank.tensor_lifetime import retain_until_complete
        retain_until_complete(bank, encoded, active, literal, target, other,
                              label, bound, output, device_views, cuda=self.core.cuda)
        bank._host_valid = False
        bank._host_newer = False
        bank._prediction_generation = getattr(bank, "_prediction_generation", 0) + 1

    def close(self):
        if not self.in_fit:
            return
        if self.use_mt and self.mirror_mt:
            cuda = self.core.cuda
            cuda.memcpy_dtoh(self.mt_keys, self.mt_keys_gpu)
            cuda.memcpy_dtoh(self.mt_position, self.mt_position_gpu)
            name, has_gauss, cached_gaussian = self.mt_prefix
            self.model.rng.set_state((name, self.mt_keys, int(self.mt_position[0]),
                                      has_gauss, cached_gaussian))
            self._pending.clear()
        self.in_fit = False

    def snapshot(self):
        """Materialize only the small PCG state for serialization or bank swap."""
        self.core.cuda.memcpy_dtoh(self.pcg_host, self.pcg_gpu)
        self.model._shared_cpu_pcg_state = int(self.pcg_host[0])
        if self.use_mt and not self.mirror_mt:
            self.core.cuda.memcpy_dtoh(self.mt_keys, self.mt_keys_gpu)
            self.core.cuda.memcpy_dtoh(self.mt_position, self.mt_position_gpu)
            name, has_gauss, cached_gaussian = self.mt_prefix
            self.model._shared_device_mt_state = (
                name, self.mt_keys.copy(), int(self.mt_position[0]),
                has_gauss, cached_gaussian)
        if self.in_fit:
            self.close()


def train_multichannel_compatible(model, X, order, labels, clause_active, channels):
    from tmu.models.tensor_shared import _prepare_X, _resident_weights

    if channels < 1:
        raise ValueError("multichannel training requires at least one channel")
    classes = int(model.number_of_classes)
    if classes < 2:
        raise ValueError("multichannel negative sampling requires at least two classes")
    bank = model.clause_bank
    banks = [model.weight_banks[cls] for cls in range(classes)]
    owner = _resident_weights(model, range(classes))
    gpu = owner.prepare()
    bounds = np.ascontiguousarray(model.global_T, dtype=np.int32).reshape(-1)
    order = np.asarray(order, dtype=np.int64)
    targets = np.ascontiguousarray(labels[order], dtype=np.int32)
    others = np.empty(len(order), dtype=np.int32)
    for local, target in enumerate(targets):
        other = int(model.rng.randint(classes))
        while other == target:
            other = int(model.rng.randint(classes))
        others[local] = other
    trainer = SharedCPUCompatibleEpoch.for_model(model, groups=channels)
    try:
        batch = _ordered_batch_size(bank, channels)
        for start in range(0, len(order), batch):
            stop = min(start + batch, len(order))
            chunk = order[start:stop]
            stacked = np.stack([X[channel][chunk] for channel in range(channels)], axis=1)
            encoded = _prepare_X(bank, np.ascontiguousarray(
                stacked.reshape((stop - start) * channels, *stacked.shape[2:])))
            trainer.train(encoded, gpu, clause_active, model.literal_active, 5,
                          targets=targets[start:stop], aux=others[start:stop], bounds=bounds)
    finally:
        trainer.close()
        owner.trained()


def train_multioutput_compatible(model, encoded_all, order, Y):
    from tmu.models.tensor_shared import _encoded_rows, _resident_weights

    classes = int(model.number_of_classes)
    bank = model.clause_bank
    owner = _resident_weights(model, range(classes))
    gpu = owner.prepare()
    trainer = SharedCPUCompatibleEpoch.for_model(model, use_mt=True)
    try:
        batch = _ordered_batch_size(bank, 1)
        for start in range(0, len(order), batch):
            stop = min(start + batch, len(order))
            chunk = order[start:stop]
            encoded = _encoded_rows(encoded_all, chunk)
            trainer.train(encoded, gpu, model.clause_active, model.literal_active, 3,
                          Y=np.ascontiguousarray(Y[chunk], dtype=np.int32),
                          max_positive=int(model.max_positive_clauses), q=float(model.q))
    finally:
        trainer.close()
        owner.trained()


def train_coalesced_compatible(model, X, schedule):
    from tmu.models.tensor_shared import _prepare_X, _resident_weights

    bank = model.clause_bank
    classes = int(model.number_of_classes)
    owner = _resident_weights(model, range(classes))
    gpu = owner.prepare()
    trainer = SharedCPUCompatibleEpoch.for_model(model, use_mt=True)
    try:
        batch = _ordered_batch_size(bank, 1)
        for start in range(0, len(schedule), batch):
            chunk = schedule[start:start + batch]
            encoded = _prepare_X(bank, X[chunk[:, 0]])
            trainer.train(encoded, gpu, model.clause_active, model.literal_active, 1,
                          targets=np.ascontiguousarray(chunk[:, 1], dtype=np.int32),
                          max_positive=int(model.max_positive_clauses),
                          focused=bool(model.focused_negative_sampling))
        # Diagnostics are observed through read_update_ps(), not during fit.
        model._tensor_cpu_update_ps = (trainer.draws, classes)
        model._tensor_update_p_available = False
    finally:
        trainer.close()
        owner.trained()
