"""Resident shared-output extension for the Tensor clause bank."""
import numpy as np
from tmu.clause_bank.tensor_data import EncodedData, encoded_rows
from tmu.clause_bank.tensor_graph import CooperativeKernel, DriverError, GraphUnavailable
from tmu.clause_bank.tensor_lifetime import async_upload, retain_until_complete


class DeviceClauseMatches:
    """Batch-local GPU hits. Scratch storage remains valid through the next match."""
    ndim = 2

    def __init__(self, sample_major, clause_major, counts, shape, patch=None,
                 included_counts=None):
        self.sample_major = sample_major
        self.clause_major = clause_major
        self.counts = counts
        self.included_counts = included_counts
        self.shape = tuple(shape)
        self.patch = patch


class TensorSharedMixin:
    """Shared weights, decisions, and feedback on CUDA; host transfers at API edges."""

    @staticmethod
    def _shared_transient_fields():
        return {"_shared_fn", "_masked_fn", "_transpose_fn", "_score_shared_fn",
                "_shared_kernel", "_shared_limits", "_shared_thread_limit",
                "_last_shared_update", "_threshold_shared_fn", "_shared_match_cache",
                "_sparse_encoded_cache", "_sparse_metadata_cache", "_shared_match_ones",
                "_shared_grouped_labels_fn", "_shared_clipped_binary_fn",
                "_shared_channel_prediction_fns"}

    def _initialize_shared_device_state(self):
        from tmu.clause_bank.clause_bank_tensor_core import _tc_module
        mod = _tc_module()
        self._shared_fn = mod.get_function("tc_shared_decide")
        self._shared_fn.prepare("P" * 25 + "i" * 12 + "I")
        self._masked_fn = mod.get_function("tc_masked_feedback")
        self._masked_fn.prepare("PPPPPPPPiiiiiiifffIIPiP")
        self._transpose_fn = mod.get_function("tc_transpose_u8")
        self._transpose_fn.prepare("PPii")
        self._score_shared_fn = mod.get_function("tc_score_shared")
        self._score_shared_fn.prepare("PPPiii")
        self._threshold_shared_fn = mod.get_function("tc_shared_threshold")
        self._threshold_shared_fn.prepare("Pi")
        self._shared_kernel = None
        self._shared_limits = {}
        self._shared_thread_limit = None
        self._last_shared_update = None
        self._shared_match_cache = None
        self._sparse_encoded_cache = None
        self._sparse_metadata_cache = None
        self._shared_match_ones = None

    def _single_masks(self, literal_active=None, cache=True):
        from tmu.clause_bank.clause_bank_tensor_core import cuda
        clauses = int(self.number_of_clauses)
        chunks = int(self.number_of_ta_chunks)
        if literal_active is None and cache:
            key = (int(self._ta_gpu), getattr(self, "_prediction_generation", 0),
                   clauses, chunks, int(self.number_of_state_bits_ta), int(self._filter))
            previous = getattr(self, "_shared_match_cache", None)
            if previous is not None and previous[0] == key:
                return previous[1]
            # Own cached masks; explicit-mask training can overwrite scratch.
            if previous is not None:
                retain_until_complete(self, previous, cuda=cuda)
            self._shared_match_cache = None
            del previous
            try:
                return self._owned_single_masks(key, clauses, chunks)
            except cuda.MemoryError:
                # Reuse existing training scratch when an optional cache
                # cannot be allocated. Drop the exception before fallback so
                # its traceback does not retain partially allocated buffers.
                pass
        ptrs = self._upload_array("shared_ptrs", np.array([int(self._ta_gpu)], np.uint64), np.uint64)
        literal = (np.full(chunks, 0xffffffff, np.uint32) if literal_active is None
                   else np.ascontiguousarray(literal_active, dtype=np.uint32).reshape(-1))
        if literal.size != chunks:
            raise ValueError("Literal mask width must match the Tensor bank")
        lit = self._upload_array("shared_literal", literal, np.uint32)
        masks = self._tc_buf("shared_masks", self._mask_bytes(1))
        counts = self._tc_buf("shared_counts", clauses * 4)
        included = self._tc_buf("shared_included", clauses * 4)
        self._extract(ptrs, lit, masks, counts, included, 1, int(literal_active is not None))
        return masks, counts, included

    def _owned_single_masks(self, key, clauses, chunks):
        from tmu.clause_bank.clause_bank_tensor_core import cuda

        ptrs_host = np.array([int(self._ta_gpu)], np.uint64)
        literal_host = np.full(chunks, 0xffffffff, np.uint32)
        ptrs = cuda.mem_alloc(ptrs_host.nbytes)
        lit = cuda.mem_alloc(max(literal_host.nbytes, 4))
        async_upload(self, ptrs, ptrs_host)
        async_upload(self, lit, literal_host)
        masks = cuda.mem_alloc(max(self._mask_bytes(1), 4))
        counts = cuda.mem_alloc(max(clauses * 4, 4))
        included = cuda.mem_alloc(max(clauses * 4, 4))
        self._extract(ptrs, lit, masks, counts, included, 1, 0)
        result = (masks, counts, included)
        # The extract launch is asynchronous; retain its input allocations.
        self._shared_match_cache = (key, result, (ptrs, lit), {})
        return result

    def _single_live_panels(self, masks, rows):
        """Reuse a sparse inference index while the unmasked TA snapshot is live."""
        cache = getattr(self, "_shared_match_cache", None)
        uses_index = getattr(self, "_uses_panel_index", None)
        if (cache is None or cache[1][0] is not masks or uses_index is None
                or not uses_index(rows, self.number_of_ta_chunks)):
            return None
        metadata = cache[3]
        if "panels" not in metadata:
            metadata["panels"] = self._panel_index(masks, 1, self.number_of_ta_chunks)
        return metadata["panels"]

    def match_batch_device(self, encoded, literal_active=None, reject_empty=False):
        from tmu.clause_bank.clause_bank_tensor_core import cuda, _ensure_context
        encoded = encoded_rows(encoded)
        rows = int(encoded.shape[0])
        clauses = int(self.number_of_clauses)
        if rows == 0:
            raise ValueError("Device matching needs at least one example")
        if rows > 4096:
            raise ValueError("Device matching supports up to 4096 examples per batch")
        self._require_imma()
        _ensure_context()
        self._push()
        masks, counts, included = self._single_masks(literal_active, cache=bool(reject_empty))
        ones = getattr(self, "_shared_match_ones", None)
        if ones is None or ones[0] != clauses:
            weights = self._upload_array("shared_match_ones", np.ones(clauses, np.int32), np.int32)
            self._shared_match_ones = (clauses, weights)
        else:
            weights = ones[1]
        x = self._upload_x(encoded)
        patches = int(self.number_of_patches)
        if patches > 1:
            hits = self._tc_buf("shared_clause_major", rows * clauses)
            patch = self._tc_buf("shared_patch_index", rows * clauses * 4)
            sums = self._tc_buf("shared_match_sums", rows * 4)
            self._conv_match(x, masks, counts, weights, hits, patch, sums,
                             rows, 1, int(reject_empty), 1,
                             int(self.rng.randint(1, 2**31 - 1)))
        else:
            hits = self._tc_buf("shared_clause_major", rows * clauses)
            patch = None
            sums = self._tc_buf("shared_match_sums", rows * 4)
            live = self._single_live_panels(masks, rows) if literal_active is None else None
            if live:
                self._imma(x, masks, counts, weights, hits, sums, rows, 1,
                           int(reject_empty), 1, live=live)
            else:
                self._imma(x, masks, counts, weights, hits, sums, rows, 1, int(reject_empty), 1)
        sample_major = self._tc_buf("shared_sample_major", rows * clauses)
        self._transpose_fn.prepared_call(((rows * clauses + 255) // 256, 1, 1),
                                         (256, 1, 1), hits, sample_major, rows, clauses)
        result = DeviceClauseMatches(sample_major, hits, counts, (rows, clauses), patch,
                                     included)
        retain_until_complete(self, encoded, cuda=cuda)
        return result, counts

    def match_batch(self, encoded, literal_active=None, reject_empty=False):
        from tmu.clause_bank.clause_bank_tensor_core import cuda
        encoded = encoded_rows(encoded)
        rows = int(encoded.shape[0])
        clauses = int(self.number_of_clauses)
        if rows == 0:
            return np.empty((0, clauses), np.uint8), np.zeros(clauses, np.int32)
        fired = np.empty((rows, clauses), np.uint8)
        counts = np.empty(clauses, np.int32)
        for start in range(0, rows, 4096):
            stop = min(start + 4096, rows)
            result, _ = self.match_batch_device(encoded[start:stop], literal_active, reject_empty)
            cuda.memcpy_dtoh(fired[start:stop], result.sample_major)
            cuda.memcpy_dtoh(counts, result.included_counts)
        return fired, counts

    def predict_weight_labels(self, encoded, weight_rows=None, clip_class_sum=False, T=None, weight_owner=None):
        return self.score_weights(encoded, weight_rows, True, _return_labels=True,
                                  _clip_class_sum=clip_class_sum, _T=T, weight_owner=weight_owner)

    def predict_grouped_weight_labels(self, encoded, weight_rows, group_size, T):
        """Download labels after clipping and summing each output group on CUDA."""
        import operator
        try:
            group_size, threshold = operator.index(group_size), operator.index(T)
        except TypeError as error:
            raise ValueError("Grouped prediction requires integer group size and threshold") from error
        if group_size < 1 or not 0 <= threshold <= np.iinfo(np.int32).max:
            raise ValueError("Grouped prediction needs positive groups and a nonnegative int32 threshold")
        return self.score_weights(encoded, weight_rows, True, _return_labels=True,
                                  _T=threshold, _group_size=group_size)

    def predict_weight_binary(self, encoded, weight_rows, clip_class_sum=False, T=None, head=None):
        """Threshold resident scores, optionally computing only one weight row."""
        import operator
        threshold = 0
        if clip_class_sum:
            try:
                threshold = operator.index(T)
            except TypeError:
                threshold = None
            if (threshold is None or np.asarray(T).dtype.kind == "u"
                    or not -2147483647 <= threshold <= 2147483647):
                scores = self.score_weights(encoded, weight_rows, _head=head)
                return (np.clip(scores, -T, T) >= 0).astype(np.uint32)
        return self.score_weights(encoded, weight_rows, _return_binary=True,
                                  _clip_class_sum=clip_class_sum, _T=threshold, _head=head)

    def predict_multichannel_labels(self, encoded_channels, weight_rows, T, bounds, n_samples):
        """Reduce channel conjunctions and class ties before downloading labels.

        Return None for unusual numeric bounds so the public wrapper can use
        its historical NumPy arithmetic without narrowing user values.
        """
        import operator
        try:
            threshold = operator.index(T)
        except TypeError:
            return None
        bounds = np.asarray(bounds)
        if (np.asarray(T).dtype.kind == "u" or not -2147483647 <= threshold <= 2147483647 or bounds.ndim != 2
                or bounds.shape[1] != 2 or bounds.dtype.kind != "i"
                or np.any(bounds < -2147483647) or np.any(bounds > 2147483647)
                or np.any(bounds[:, 0] == np.iinfo(bounds.dtype).min)):
            return None
        from tmu.clause_bank.clause_bank_tensor_core import cuda, _tc_module
        channels = [encoded_rows(value) for value in encoded_channels]
        if any(int(value.shape[0]) != n_samples for value in channels):
            raise ValueError("All channels must contain the same number of samples")
        if hasattr(weight_rows, "prepare") and hasattr(weight_rows, "packed"):
            weights_gpu = weight_rows.prepare()
            outputs = int(weight_rows.packed.shape[0])
            if int(weight_rows.clauses) != int(self.number_of_clauses):
                raise ValueError("Resident weight width must match the Tensor bank")
        else:
            weights = np.ascontiguousarray(weight_rows, dtype=np.int32)
            if weights.ndim != 2 or weights.shape[1] != int(self.number_of_clauses):
                raise ValueError("Shared score weights must have shape (outputs, clauses)")
            outputs = weights.shape[0]
            weights_gpu = self._upload_array("shared_score_weights", weights, np.int32)
        if bounds.shape[0] != outputs:
            return None
        prediction = np.zeros(n_samples, np.uint32)
        if not n_samples or not outputs:
            return prediction
        functions = getattr(self, "_shared_channel_prediction_fns", None)
        if functions is None:
            mod = _tc_module()
            update = mod.get_function("tc_shared_channel_alive")
            update.prepare("PPii")
            finish = mod.get_function("tc_shared_channel_labels")
            finish.prepare("PPPii")
            functions = self._shared_channel_prediction_fns = update, finish
        update, finish = functions
        limits = self._upload_array("shared_channel_bounds", bounds, np.int32)
        for start in range(0, n_samples, 4096):
            stop = min(start + 4096, n_samples)
            rows = stop - start
            result = self._tc_buf("shared_scores", rows * outputs * 4)
            alive = self._tc_buf("shared_channel_alive", rows * outputs * 4)
            cuda.memset_d32(alive, 1, rows * outputs)
            for encoded in channels:
                match, _ = self.match_batch_device(encoded[start:stop], reject_empty=True)
                self._score_shared_fn.prepared_call(((rows * outputs + 7) // 8, 1, 1),
                    (256, 1, 1), match.clause_major, weights_gpu, result,
                    rows, int(self.number_of_clauses), outputs)
                update.prepared_call(((rows * outputs + 255) // 256, 1, 1), (256, 1, 1),
                                     result, alive, rows * outputs, threshold)
            labels = self._tc_buf("shared_channel_labels", rows * 4)
            finish.prepared_call(((rows + 127) // 128, 1, 1), (128, 1, 1),
                                 alive, limits, labels, rows, outputs)
            cuda.memcpy_dtoh(prediction[start:stop], labels)
        return prediction

    def score_weights(self, encoded, weight_rows=None, reject_empty=True,
                      _return_labels=False, _clip_class_sum=False, _T=None, weight_owner=None,
                      _return_binary=False, _group_size=None, _head=None):
        from tmu.clause_bank.clause_bank_tensor_core import cuda, _CTX
        encoded = encoded_rows(encoded)
        n = int(encoded.shape[0])
        clauses = int(self.number_of_clauses)
        if weight_owner is None and hasattr(weight_rows, "prepare") and hasattr(weight_rows, "packed"):
            weight_owner, weight_rows = weight_rows, None
        if weight_owner is not None:
            weights_gpu = weight_owner.prepare()
            outputs = int(weight_owner.packed.shape[0])
            if int(weight_owner.clauses) != clauses:
                raise ValueError("Resident weight width must match the Tensor bank")
        else:
            weights = np.ascontiguousarray(weight_rows, dtype=np.int32)
            if weights.ndim != 2 or weights.shape[1] != clauses:
                raise ValueError("Shared score weights must have shape (outputs, clauses)")
            outputs = int(weights.shape[0])
            weights_gpu = self._upload_array("shared_score_weights", weights, np.int32) if outputs else None
        if _head is not None:
            if not 0 <= _head < outputs:
                raise ValueError("Prediction head is outside the weight matrix")
            weights_gpu = int(weights_gpu) + int(_head) * clauses * 4
            outputs = 1
        if outputs == 0:
            return np.zeros((n, 0), np.uint32 if _return_binary else np.int32)
        if _return_labels and _return_binary:
            raise ValueError("Choose label or binary-output prediction")
        if _group_size is not None and (not _return_labels or _group_size < 1 or outputs % _group_size):
            raise ValueError("Grouped labels need an equal positive number of heads per group")
        scores = np.empty((n,) if _return_labels else (n, outputs),
                          np.uint32 if _return_labels or _return_binary else np.int32)
        if n == 0:
            return scores
        for start in range(0, n, 4096):
            stop = min(start + 4096, n)
            match, _ = self.match_batch_device(encoded[start:stop], reject_empty=reject_empty)
            rows = stop - start
            result = self._tc_buf("shared_scores", rows * outputs * 4)
            self._score_shared_fn.prepared_call(((rows * outputs + 7) // 8, 1, 1),
                                                (256, 1, 1), match.clause_major,
                                                weights_gpu, result, rows, clauses, outputs)
            if _return_labels:
                if _group_size is None:
                    scores[start:stop] = self._download_prediction_labels(
                        result, rows, outputs, None, _clip_class_sum, _T)
                else:
                    function = getattr(self, "_shared_grouped_labels_fn", None)
                    if function is None:
                        from tmu.clause_bank.clause_bank_tensor_core import _tc_module
                        function = self._shared_grouped_labels_fn = _tc_module().get_function("tc_shared_grouped_labels")
                        function.prepare("PPiiii")
                    labels = self._tc_buf("shared_grouped_labels", rows * 4)
                    function.prepared_call(((rows + 127) // 128, 1, 1), (128, 1, 1),
                                           result, labels, rows, outputs, _group_size, _T)
                    cuda.memcpy_dtoh(scores[start:stop], labels)
            else:
                if _return_binary:
                    if _clip_class_sum:
                        binary_function = getattr(self, "_shared_clipped_binary_fn", None)
                        if binary_function is None:
                            from tmu.clause_bank.clause_bank_tensor_core import _tc_module
                            binary_function = self._shared_clipped_binary_fn = _tc_module().get_function("tc_shared_clipped_binary")
                            binary_function.prepare("Pii")
                        binary_function.prepared_call(((rows * outputs + 255) // 256, 1, 1),
                                               (256, 1, 1), result, rows * outputs, _T)
                    else:
                        self._threshold_shared_fn.prepared_call(
                            ((rows * outputs + 255) // 256, 1, 1), (256, 1, 1),
                            result, rows * outputs)
                cuda.memcpy_dtoh(scores[start:stop], result)
        return scores

    @staticmethod
    def _validate_shared(n_classes, n_groups, T):
        if not 1 <= int(n_classes) <= 64:
            raise ValueError("Shared Tensor training supports 1 to 64 classes")
        if not 1 <= int(n_groups) <= 8:
            raise ValueError("Shared Tensor training supports 1 to 8 groups")
        if int(T) <= 0:
            raise ValueError("T must be greater than zero for Tensor training")


    def stage_shared_weights(self, matrix):
        """Keep one packed weight matrix on the device for a whole epoch."""
        from tmu.clause_bank.clause_bank_tensor_core import cuda, _CTX
        host = np.ascontiguousarray(matrix, dtype=np.int32)
        gpu = self._tc_buf("shared_weights", max(host.nbytes, 4))
        async_upload(self, gpu, host)
        return gpu, host

    def pull_shared_weights(self, gpu, host):
        from tmu.clause_bank.clause_bank_tensor_core import cuda, _CTX
        cuda.memcpy_dtoh(host, gpu)
        return host

    def _upload_array(self, name, array, dtype):
        from tmu.clause_bank.clause_bank_tensor_core import cuda, _CTX
        if isinstance(array, EncodedData):
            if np.dtype(dtype).kind not in "iu" or np.dtype(dtype).itemsize != 4:
                raise TypeError("Resident control vectors must contain 32-bit integers")
            return int(array)
        host = np.ascontiguousarray(array, dtype=dtype)
        gpu = self._tc_buf(name, max(int(host.nbytes), 4))
        async_upload(self, gpu, host)
        return gpu

    def _shared_launch_config(self, clauses):
        from tmu.clause_bank.clause_bank_tensor_core import _TC_BINARY
        from tmu.clause_bank.tensor_graph import CooperativeKernel
        if not hasattr(self, "_shared_fn"):
            # Host-only contract objects do not own a compiled CUDA function.
            return 1, min(128, self._runtime.max_threads_per_block)
        plan = self._launch_policy().shared("tc_shared_decide", self._shared_fn, clauses,
            threads=getattr(self, "_decide_threads", None) or None,
            blocks=getattr(self, "_decide_blocks", None) or None)
        if plan.cooperative and self._shared_kernel is None:
            self._shared_kernel = CooperativeKernel(
                _TC_BINARY, "tc_shared_decide", "P" * 25 + "i" * 12 + "I")
        self._shared_status = ("cooperative: " if plan.cooperative else "single block: ") + plan.reason
        return plan.blocks, plan.threads

    def _launch_shared(self, grid, block, *arguments):
        if grid[0] == 1:
            return self._shared_fn.prepared_call(grid, block, *arguments)
        # A launch failure must propagate: training may already have started.
        return self._shared_kernel.launch(grid, block, arguments)

    def read_shared_update_p(self):
        """Materialize the final shared-training diagnostics when consumed."""
        from tmu.clause_bank.clause_bank_tensor_core import cuda, _CTX
        pointer, classes = self._last_shared_update
        values = np.empty(64, dtype=np.float32)
        cuda.memcpy_dtoh(values, pointer)
        return values[:classes].copy()

    def shared_coalesced_epoch(
            self, encoded, sample_index, targets, weights_gpu, clause_active, literal_active,
            n_classes, T, max_positive, focused, type_i_p, type_ii_p, batch, collect_update_p=True):
        from tmu.clause_bank.clause_bank_tensor_core import cuda, _CTX, _ensure_context
        """Train one coalesced epoch without copying clause outputs back to the host.

        Returns the last class probabilities, or None when this layout cannot stay on device.
        """
        if int(self.number_of_patches) != 1 or getattr(self, "fuzzy_pattern", False):
            return None
        encoded = encoded_rows(encoded)
        chunks = int(self.number_of_ta_chunks)
        if encoded.ndim != 2 or int(encoded.shape[1]) != chunks:
            return None
        sample_index = np.ascontiguousarray(sample_index, dtype=np.int32).reshape(-1)
        targets = np.ascontiguousarray(targets, dtype=np.int32).reshape(-1)
        if sample_index.shape[0] != targets.shape[0]:
            raise ValueError("Coalesced epoch targets must align with the sample index")
        n_total = int(sample_index.shape[0])
        if n_total == 0:
            return np.zeros(int(n_classes), dtype=np.float32)
        batch = max(1, int(batch))
        n_clauses = int(self.number_of_clauses)
        n_classes = int(n_classes)
        self._validate_shared(n_classes, 1, T)
        self._push()
        _ensure_context()
        x_gpu = self._upload_x(encoded)
        literal = np.ascontiguousarray(literal_active, dtype=np.uint32).reshape(-1)
        lit_gpu = self._tc_buf("coal_lit", max(literal.nbytes, 4))
        async_upload(self, lit_gpu, literal)
        active = np.ascontiguousarray(clause_active, dtype=np.int32).reshape(-1)
        active_gpu = self._tc_buf("coal_active", max(active.nbytes, 4))
        async_upload(self, active_gpu, active)
        index_gpu = self._tc_buf("coal_index", max(sample_index.nbytes, 4))
        async_upload(self, index_gpu, sample_index)
        target_gpu = self._tc_buf("coal_targets", max(targets.nbytes, 4))
        async_upload(self, target_gpu, targets)
        ones = np.ones(n_clauses, dtype=np.int32)
        match_w = self._tc_buf("coal_match_w", ones.nbytes)
        async_upload(self, match_w, ones)
        ta_ptrs = np.zeros(1, dtype=np.uint64)
        ta_ptrs[0] = np.uint64(int(self._ta_gpu))
        ptrs_gpu = self._tc_buf("coal_ptrs", ta_ptrs.nbytes)
        async_upload(self, ptrs_gpu, ta_ptrs)
        masks_gpu = self._tc_buf("coal_masks", self._mask_bytes(1))
        counts_gpu = self._tc_buf("coal_counts", n_clauses * 4)
        included_gpu = self._tc_buf("coal_included", n_clauses * 4)
        batch_x = self._tc_buf("coal_batch_x", batch * chunks * 4)
        fired_cm = self._tc_buf("coal_fired_cm", batch * n_clauses)
        fired_sm = self._tc_buf("coal_fired_sm", batch * n_clauses)
        match_sums = self._tc_buf("coal_match_sums", max(batch, 1) * 4)
        max_steps = batch * 2
        mask_gpu = self._tc_buf("coal_mask", max_steps * n_clauses)
        rows_gpu = self._tc_buf("coal_rows", max_steps * 4)
        update_gpu = self._tc_buf("coal_update", max_steps * 4)
        steps_gpu = self._tc_buf("coal_steps", max_steps * 32)
        sums_gpu = self._tc_buf("coal_sums", 64 * 4)
        pos_gpu = self._tc_buf("coal_pos", 64 * 4)
        gate_gpu = self._tc_buf("coal_gate", max(n_clauses, 1))
        last_gpu = self._tc_buf("coal_last", 64 * 4)
        ctrl_gpu = self._tc_buf("coal_ctrl", 20)
        patch_gpu = self._tc_buf("coal_patch", 4)
        s_value = self.s[0] if isinstance(self.s, (tuple, list, np.ndarray)) else self.s
        inv_s = 1.0 if float(s_value) <= 0 else 1.0 / float(s_value)
        runtime = getattr(self, "_runtime", None)
        feedback_threads = (128 if runtime is None else
            self._literal_launch("tc_masked_feedback", self._masked_fn, chunks).threads)
        blocks, decide_threads = self._shared_launch_config(n_clauses)
        for start in range(0, n_total, batch):
            n = min(batch, n_total - start)
            self._time_call(
                "gather",
                self._gather_fn.prepared_call,
                ((n * chunks + 255) // 256, 1, 1),
                (256, 1, 1),
                x_gpu,
                int(index_gpu) + start * 4,
                batch_x,
                int(n),
                int(chunks),
            )
            self._extract(ptrs_gpu, lit_gpu, masks_gpu, counts_gpu, included_gpu, 1, 1)
            self._imma(
                batch_x, masks_gpu, counts_gpu, match_w, fired_cm, match_sums,
                n, 1, 0, 1,
            )
            self._time_call(
                "transpose",
                self._transpose_fn.prepared_call,
                ((n * n_clauses + 255) // 256, 1, 1),
                (256, 1, 1),
                fired_cm,
                fired_sm,
                int(n),
                int(n_clauses),
            )
            cuda.memset_d8(mask_gpu, 0, n * 2 * n_clauses)
            cuda.memset_d8(ctrl_gpu, 0, 20)
            self._time_call(
                "shared_decide",
                self._launch_shared,
                (blocks, 1, 1),
                (decide_threads, 1, 1),
                fired_sm,
                weights_gpu,
                active_gpu,
                int(target_gpu) + start * 4,
                int(target_gpu) + start * 4,
                counts_gpu,
                counts_gpu,
                counts_gpu,
                counts_gpu,
                counts_gpu,
                counts_gpu,
                counts_gpu,
                mask_gpu,
                rows_gpu,
                update_gpu,
                int(ctrl_gpu),
                sums_gpu,
                pos_gpu,
                int(ctrl_gpu) + 4,
                int(ctrl_gpu) + 8,
                gate_gpu,
                last_gpu,
                steps_gpu,
                int(ctrl_gpu) + 12,
                int(ctrl_gpu) + 16,
                int(n * 2),
                int(n),
                int(n_clauses),
                int(n_classes),
                1,
                int(n),
                int(T),
                int(max_positive),
                int(bool(focused)),
                1,
                1,
                0,
                int(self.rng.randint(1, 2**31 - 1)) & 0xFFFFFFFF,
            )
            self._time_call(
                "masked_feedback",
                self._masked_fn.prepared_call,
                (n_clauses, 1, 1),
                (int(feedback_threads), 1, 1),
                self._ta_gpu,
                batch_x,
                fired_sm,
                mask_gpu,
                rows_gpu,
                update_gpu,
                included_gpu,
                lit_gpu,
                int(n * 2),
                n_clauses,
                int(n),
                int(chunks),
                int(self.number_of_state_bits_ta),
                int(self.boost_true_positive_feedback),
                int(self.max_included_literals),
                float(type_i_p),
                float(type_ii_p),
                float(inv_s),
                int(self._filter) & 0xFFFFFFFF,
                int(self.rng.randint(1, 2**31 - 1)),
                patch_gpu,
                1,
                0,
            )
        self._host_valid = False
        self._prediction_generation = getattr(self, "_prediction_generation", 0) + 1
        self._host_newer = False
        retain_until_complete(self, encoded, cuda=cuda)
        self._last_shared_update = (last_gpu, n_classes)
        return self.read_shared_update_p() if collect_update_p else True

    def shared_train_batch(
            self, encoded, fired, counts, literal_active, weights_gpu, clause_active, mode, targets,
            aux=None, plan_class=None, plan_kind=None, is_positive=None, bounds=None,
            labels=None, draws=None, order=None, n_classes=1, n_groups=1, T=1,
            max_positive=1, focused=0, weighted=1, confidence=0, type_i_p=1.0,
            type_ii_p=1.0, max_steps=1, collect_update_p=True):
        from tmu.clause_bank.clause_bank_tensor_core import cuda, _CTX, _ensure_context
        """Decide feedback for one frozen minibatch and apply it on the device.

        ``weights_gpu`` is the packed ``(rows, clauses)`` matrix from ``stage_shared_weights``.
        Samples stay in the order given by ``targets``.
        """
        if getattr(self, "fuzzy_pattern", False):
            raise RuntimeError("Shared-bank TensorCore feedback does not implement fuzzy patterns")
        device_matches = fired if isinstance(fired, DeviceClauseMatches) else None
        if device_matches is None:
            fired = np.ascontiguousarray(fired, dtype=np.uint8)
        targets = np.ascontiguousarray(targets, dtype=np.int32).reshape(-1)
        n_samples = int(targets.shape[0])
        n_clauses = int(self.number_of_clauses)
        n_classes = int(n_classes)
        n_groups = int(n_groups)
        self._validate_shared(n_classes, n_groups, T)
        if n_samples == 0:
            return np.zeros(n_classes, dtype=np.float32)
        if (device_matches.shape if device_matches is not None else fired.shape)[1] != n_clauses:
            raise ValueError("Fired clause outputs must have one row per encoded example")
        max_steps = int(max_steps)
        max_total = n_samples * max_steps
        if max_total < 1:
            raise ValueError("Shared training needs room for at least one feedback step")

        def ints(name, value, length):
            if value is None:
                value = np.zeros(length, dtype=np.int32)
            return self._upload_array(name, value, np.int32)

        def floats(name, value, length):
            if value is None:
                value = np.zeros(length, dtype=np.float32)
            return self._upload_array(name, value, np.float32)

        self._push()
        _ensure_context()
        fired_gpu = device_matches.sample_major if device_matches else self._upload_array("shared_fired", fired, np.uint8)
        active_gpu = self._upload_array("shared_active", clause_active, np.int32)
        targets_gpu = ints("shared_targets", targets, n_samples)
        aux_gpu = ints("shared_aux", aux, n_samples)
        width = max(n_classes, 1)
        group = max(n_groups, 1)
        plan_gpu = ints("shared_plan", plan_class, n_samples * width)
        kind_gpu = ints("shared_kind", plan_kind, n_samples * width)
        positive_gpu = ints("shared_positive", is_positive, n_samples * width)
        bounds_gpu = ints("shared_bounds", bounds, width * 2)
        labels_gpu = ints("shared_labels", labels, n_samples * group)
        order_gpu = ints("shared_order", order, n_samples * group)
        draws_gpu = floats("shared_draws", draws, max(n_samples * n_clauses, 1))
        mask_gpu = self._tc_buf("shared_mask", max_total * n_clauses)
        rows_gpu = self._tc_buf("shared_rows", max_total * 4)
        update_gpu = self._tc_buf("shared_update", max_total * 4)
        steps_gpu = self._tc_buf("shared_steps", max_total * 32)
        sums_gpu = self._tc_buf("shared_sums", 64 * 4)
        pos_gpu = self._tc_buf("shared_pos", 64 * 4)
        gate_gpu = self._tc_buf("shared_gate", max(n_clauses, 1))
        last_gpu = self._tc_buf("shared_last_ps", 64 * 4)
        ctrl = np.zeros(5, dtype=np.int32)
        ctrl_gpu = self._upload_array("shared_ctrl", ctrl, np.int32)
        step_count_gpu = int(ctrl_gpu)
        barrier_gpu = int(ctrl_gpu) + 4
        generation_gpu = int(ctrl_gpu) + 8
        step_base_gpu = int(ctrl_gpu) + 12
        sample_steps_gpu = int(ctrl_gpu) + 16
        blocks, threads = self._shared_launch_config(n_clauses)
        self._time_call(
            "shared_decide",
            self._launch_shared,
            (blocks, 1, 1),
            (threads, 1, 1),
            fired_gpu,
            weights_gpu,
            active_gpu,
            targets_gpu,
            aux_gpu,
            plan_gpu,
            kind_gpu,
            positive_gpu,
            bounds_gpu,
            labels_gpu,
            draws_gpu,
            order_gpu,
            mask_gpu,
            rows_gpu,
            update_gpu,
            step_count_gpu,
            sums_gpu,
            pos_gpu,
            barrier_gpu,
            generation_gpu,
            gate_gpu,
            last_gpu,
            steps_gpu,
            step_base_gpu,
            sample_steps_gpu,
            int(max_total),
            int(n_samples),
            int(n_clauses),
            int(n_classes),
            int(n_groups),
            int(device_matches.shape[0] if device_matches is not None else fired.shape[0]),
            int(T),
            int(max_positive),
            int(bool(focused)),
            int(bool(weighted)),
            int(mode),
            int(bool(confidence)),
            int(self.rng.randint(1, 2**31 - 1)) & 0xFFFFFFFF,
        )
        n_steps = max_total
        if n_steps > 0:
            encoded = encoded_rows(encoded)
            if device_matches is None:
                counts = np.ascontiguousarray(counts, dtype=np.int32).reshape(-1)
            literal = np.ascontiguousarray(literal_active, dtype=np.uint32).reshape(-1)
            x_gpu = self._upload_x(encoded)
            lit_gpu = self._tc_buf("lit", literal.nbytes)
            async_upload(self, lit_gpu, literal)
            if device_matches is None:
                counts_gpu = self._tc_buf("counts_mask", counts.nbytes)
                async_upload(self, counts_gpu, counts)
            else:
                counts_gpu = device_matches.included_counts
            s_value = self.s[0] if isinstance(self.s, (tuple, list, np.ndarray)) else self.s
            inv_s = 1.0 if float(s_value) <= 0 else 1.0 / float(s_value)
            runtime = getattr(self, "_runtime", None)
            threads = (128 if runtime is None else self._literal_launch(
                "tc_masked_feedback", self._masked_fn, self.number_of_ta_chunks).threads)
            patches = int(self.number_of_patches)
            if patches <= 1:
                patch_gpu = self._tc_buf("patch_index", 4)
            elif device_matches is not None:
                patch_gpu = device_matches.patch
            else:
                training_patch = getattr(self, "_training_patch", None)
                if training_patch is None or int(training_patch.shape[0]) != int(device_matches.shape[0] if device_matches is not None else fired.shape[0]):
                    raise RuntimeError("Convolutional feedback needs the patch chosen by the frozen match")
                packed_patch = np.ascontiguousarray(training_patch.T, dtype=np.int32)
                patch_gpu = self._tc_buf("patch_index", packed_patch.nbytes)
                async_upload(self, patch_gpu, packed_patch)
            self._time_call(
                "masked_feedback",
                self._masked_fn.prepared_call,
                (n_clauses, 1, 1),
                (int(threads), 1, 1),
                self._ta_gpu,
                x_gpu,
                fired_gpu,
                mask_gpu,
                rows_gpu,
                update_gpu,
                counts_gpu,
                lit_gpu,
                int(n_steps),
                n_clauses,
                int(device_matches.shape[0] if device_matches is not None else fired.shape[0]),
                int(self.number_of_ta_chunks),
                int(self.number_of_state_bits_ta),
                int(self.boost_true_positive_feedback),
                int(self.max_included_literals),
                float(type_i_p),
                float(type_ii_p),
                float(inv_s),
                int(self._filter) & 0xFFFFFFFF,
                int(self.rng.randint(1, 2**31 - 1)),
                patch_gpu,
                int(patches),
                ctrl_gpu,
            )
            self._host_valid = False
            self._prediction_generation = getattr(self, "_prediction_generation", 0) + 1
            self._host_newer = False
        retain_until_complete(self, encoded, device_matches, cuda=cuda)
        self._last_shared_update = (last_gpu, n_classes)
        return self.read_shared_update_p() if collect_update_p else True

    def apply_masked_feedback(
            self, encoded, fired, rows, update_p, mask, literal_active, counts,
            type_i_p=1.0, type_ii_p=1.0):
        from tmu.clause_bank.clause_bank_tensor_core import cuda, _CTX, _ensure_context
        """Apply host-built Type I/II masks. Mask entries are 0 (skip), 1 (Type I), or 2 (Type II)."""
        if getattr(self, "fuzzy_pattern", False):
            raise RuntimeError("Shared-bank TensorCore feedback does not implement fuzzy patterns")
        rows = np.ascontiguousarray(rows, dtype=np.int32).reshape(-1)
        n_steps = int(rows.shape[0])
        if n_steps == 0:
            return
        update_p = np.ascontiguousarray(update_p, dtype=np.float32).reshape(-1)
        mask = np.ascontiguousarray(mask, dtype=np.uint8)
        if mask.shape != (n_steps, self.number_of_clauses):
            raise ValueError("Feedback mask must have shape (steps, clauses)")
        if update_p.shape[0] != n_steps:
            raise ValueError("update_p must contain one value per feedback step")
        fired = np.ascontiguousarray(fired, dtype=np.uint8)
        encoded = encoded_rows(encoded)
        counts = np.ascontiguousarray(counts, dtype=np.int32).reshape(-1)
        literal = np.ascontiguousarray(literal_active, dtype=np.uint32).reshape(-1)
        self._push()
        _ensure_context()
        x_gpu = self._upload_x(encoded)
        fired_gpu = self._tc_buf("fired_mask", fired.nbytes)
        async_upload(self, fired_gpu, fired)
        lit_gpu = self._tc_buf("lit", literal.nbytes)
        async_upload(self, lit_gpu, literal)
        counts_gpu = self._tc_buf("counts_mask", counts.nbytes)
        async_upload(self, counts_gpu, counts)
        s_value = self.s[0] if isinstance(self.s, (tuple, list, np.ndarray)) else self.s
        inv_s = 1.0 if float(s_value) <= 0 else 1.0 / float(s_value)
        runtime = getattr(self, "_runtime", None)
        threads = (128 if runtime is None else self._literal_launch(
            "tc_masked_feedback", self._masked_fn, self.number_of_ta_chunks).threads)
        patches = int(self.number_of_patches)
        if patches <= 1:
            patch_gpu = self._tc_buf("patch_index", 4)
        else:
            training_patch = getattr(self, "_training_patch", None)
            if training_patch is None or tuple(training_patch.shape) != tuple(fired.shape):
                raise RuntimeError("Convolutional feedback needs the patch chosen by the frozen match")
            packed_patch = np.ascontiguousarray(training_patch.T, dtype=np.int32)
            patch_gpu = self._tc_buf("patch_index", packed_patch.nbytes)
            async_upload(self, patch_gpu, packed_patch)
        step_limit = 256
        for start in range(0, n_steps, step_limit):
            stop = min(start + step_limit, n_steps)
            step_rows = np.ascontiguousarray(rows[start:stop])
            step_update = np.ascontiguousarray(update_p[start:stop])
            step_mask = np.ascontiguousarray(mask[start:stop])
            rows_gpu = self._tc_buf("step_rows", step_rows.nbytes)
            update_gpu = self._tc_buf("step_update", step_update.nbytes)
            mask_gpu = self._tc_buf("step_mask", step_mask.nbytes)
            async_upload(self, rows_gpu, step_rows)
            async_upload(self, update_gpu, step_update)
            async_upload(self, mask_gpu, step_mask)
            _ensure_context()
            self._time_call(
                "masked_feedback",
                self._masked_fn.prepared_call,
                (int(self.number_of_clauses), 1, 1),
                (int(threads), 1, 1),
                self._ta_gpu,
                x_gpu,
                fired_gpu,
                mask_gpu,
                rows_gpu,
                update_gpu,
                counts_gpu,
                lit_gpu,
                int(stop - start),
                int(self.number_of_clauses),
                int(fired.shape[0]),
                int(self.number_of_ta_chunks),
                int(self.number_of_state_bits_ta),
                int(self.boost_true_positive_feedback),
                int(self.max_included_literals),
                float(type_i_p),
                float(type_ii_p),
                float(inv_s),
                int(self._filter) & 0xFFFFFFFF,
                int(self.rng.randint(1, 2**31 - 1)),
                patch_gpu,
                int(patches),
                0,
            )
        retain_until_complete(self, encoded, cuda=cuda)
        self._host_valid = False
        self._prediction_generation = getattr(self, "_prediction_generation", 0) + 1
        self._host_newer = False
