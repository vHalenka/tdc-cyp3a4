# Copyright (c) 2023 Ole-Christoffer Granmo
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.

# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
import typing


from tmu.models.base import MultiClauseBankMixin, MultiWeightBankMixin, TMBaseModel
from tmu.util.encoded_data_cache import DataEncoderCache
from tmu.util.statistics import MetricRecorder
from tmu.weight_bank import WeightBank
from tmu.weight_bank.weight_bank_cuda import WeightBankCUDA, ResidentWeights
import numpy as np
import logging

_LOGGER = logging.getLogger(__name__)


class TMClassifier(TMBaseModel, MultiClauseBankMixin, MultiWeightBankMixin):
    supports_tensor_convolution = True
    supports_tensor_core = True

    def __init__(
            self,
            number_of_clauses: int,
            T: int,
            s: float,
            confidence_driven_updating: bool = False,
            type_i_ii_ratio: float = 1.0,
            type_i_feedback: bool = True,
            type_ii_feedback: bool = True,
            type_iii_feedback: bool = False,
            d: float = 200.0,
            platform: str = 'CPU',
            patch_dim=None,
            feature_negation=True,
            boost_true_positive_feedback=1,
            reuse_random_feedback=0,
            max_included_literals=None,
            number_of_state_bits_ta=8,
            number_of_state_bits_ind=8,
            weighted_clauses=False,
            clause_drop_p=0.0,
            literal_drop_p=0.0,
            batch_size=100,
            incremental=True,
            type_ia_ii_feedback_ratio=0,
            absorbing=-1,
            absorbing_include=None,
            absorbing_exclude=None,
            literal_sampling=1.0,
            feedback_rate_excluded_literals=1,
            literal_insertion_state=-1,
            seed=None,
            training_mode="frozen",
            max_weight=None,
            fuzzy_pattern=False,
            literal_failures=None,
            train_batch=1,
            feedback_rng="auto",
            loss_guided=False,
            loss="ce",
            learning_rate=1.0,
            feedback_rate=1.0,
            sce_alpha=1.0,
            sce_beta=1.0,
            sce_clip=1e-4,
            tensor_matcher="auto",
            fptm_negative_classes="sampled",
            fptm_type_ib="fixed_draws",
            fptm_vote="length_capped",
            fptm_include_threshold=None,
            fptm_reinforcement_cap="literal_count",
    ):
        from tmu.models.loss_guided import validate_loss_guided

        validate_loss_guided(loss_guided, loss, learning_rate, feedback_rate)
        if tensor_matcher not in ("auto", "feature_major", "clause_packed", "included_literals"):
            raise ValueError("tensor_matcher must be 'auto', 'feature_major', 'clause_packed', or 'included_literals'")
        if tensor_matcher != "auto":
            if platform.upper().replace("_", "") not in (
                    "TENSOR", "TENSORCORE", "CUDARESIDENT", "GPURESIDENT"):
                raise ValueError("An explicit tensor_matcher requires the Tensor backend")
            if patch_dim is not None or loss_guided or type_iii_feedback:
                raise ValueError("An explicit tensor_matcher requires flat Type I/II clauses")
            if tensor_matcher == "included_literals":
                if not fuzzy_pattern:
                    raise ValueError("tensor_matcher='included_literals' requires fuzzy_pattern=True")
            elif fuzzy_pattern:
                raise ValueError("Fuzzy clauses support tensor_matcher='auto' or 'included_literals'")
        if tensor_matcher == "clause_packed":
            if (platform.upper().replace("_", "") not in ("TENSOR", "TENSORCORE")
                    or training_mode != "online" or feedback_rng != "parallel"):
                raise ValueError("tensor_matcher='clause_packed' requires platform='Tensor', "
                                 "training_mode='online' and feedback_rng='parallel'")
        self.tensor_matcher = tensor_matcher
        if fptm_negative_classes not in ("sampled", "all"):
            raise ValueError("fptm_negative_classes must be 'sampled' or 'all'")
        if fptm_type_ib not in ("fixed_draws", "bernoulli"):
            raise ValueError("fptm_type_ib must be 'fixed_draws' or 'bernoulli'")
        if not fuzzy_pattern and (fptm_negative_classes != "sampled" or fptm_type_ib != "fixed_draws"):
            raise ValueError("Non-default FPTM feedback options require fuzzy_pattern=True")
        if fptm_type_ib == "bernoulli" and not float(s) >= 1:
            raise ValueError("Bernoulli Type Ib feedback requires s >= 1")
        self.fptm_negative_classes = fptm_negative_classes
        self.fptm_type_ib = fptm_type_ib
        if fptm_vote not in ("length_capped", "julia"):
            raise ValueError("fptm_vote must be 'length_capped' or 'julia'")
        if fptm_vote == "julia" and not fuzzy_pattern:
            raise ValueError("fptm_vote='julia' requires fuzzy_pattern=True")
        self.fptm_vote = fptm_vote
        if fptm_include_threshold is not None or fptm_reinforcement_cap != "literal_count":
            from tmu.clause_bank.tensor_fuzzy import validate_live_fptm_options

            validate_live_fptm_options(
                fptm_include_threshold, fptm_reinforcement_cap, fuzzy_pattern, training_mode,
                number_of_state_bits_ta, number_of_clauses)
        self.fptm_include_threshold = fptm_include_threshold
        self.fptm_reinforcement_cap = fptm_reinforcement_cap
        if loss_guided:
            from tmu.clause_bank.tensor_multiscale import parse_patch_dims

            scales = parse_patch_dims(patch_dim)
            if loss not in ("ce", "sce") or type_iii_feedback or fuzzy_pattern or training_mode == "async":
                raise ValueError("Loss-guided private banks require ordered CE or SCE with Type I/II clauses")
            if scales is not None and len(scales) > 1:
                raise ValueError("Loss-guided private banks require a single patch geometry")
            if scales:
                patch_dim = scales[0]
        self.loss_guided = loss_guided
        self._loss_options = dict(loss=loss, learning_rate=learning_rate, feedback_rate=feedback_rate,
                                  sce_alpha=sce_alpha, sce_beta=sce_beta, sce_clip=sce_clip)
        super().__init__(
            number_of_clauses,
            T,
            s,
            confidence_driven_updating=confidence_driven_updating,
            type_i_ii_ratio=type_i_ii_ratio,
            type_i_feedback=type_i_feedback,
            type_ii_feedback=type_ii_feedback,
            type_iii_feedback=type_iii_feedback,
            d=d,
            platform=platform,
            patch_dim=patch_dim,
            feature_negation=feature_negation,
            boost_true_positive_feedback=boost_true_positive_feedback,
            reuse_random_feedback=reuse_random_feedback,
            max_included_literals=max_included_literals,
            number_of_state_bits_ta=number_of_state_bits_ta,
            number_of_state_bits_ind=number_of_state_bits_ind,
            weighted_clauses=weighted_clauses,
            clause_drop_p=clause_drop_p,
            literal_drop_p=literal_drop_p,
            batch_size=batch_size,
            incremental=incremental,
            type_ia_ii_feedback_ratio=type_ia_ii_feedback_ratio,
            absorbing=absorbing,
            absorbing_include=absorbing_include,
            absorbing_exclude=absorbing_exclude,
            literal_sampling=literal_sampling,
            feedback_rate_excluded_literals=feedback_rate_excluded_literals,
            literal_insertion_state=literal_insertion_state,
            seed=seed,
            training_mode=training_mode,
            max_weight=max_weight,
            fuzzy_pattern=fuzzy_pattern,
            literal_failures=literal_failures,
            train_batch=train_batch,
        )
        MultiClauseBankMixin.__init__(self, seed=seed)
        MultiWeightBankMixin.__init__(self, seed=seed)
        if feedback_rng not in ("auto", "cpu", "parallel"):
            raise ValueError("feedback_rng must be 'auto', 'cpu', or 'parallel'")
        self.feedback_rng = feedback_rng
        self._validate_hybrid_training()
        self._set_pcg_state = (0xcafef00dd15ea5e5 if seed is None else
                               int(seed) & 0xffffffffffffffff)

        # These data structures cache the encoded data for the training and test sets. It also makes a fast-check if
        # training data has changed, and only re-encodes if it has.
        self.test_encoder_cache = DataEncoderCache(seed=self.seed)
        self.train_encoder_cache = DataEncoderCache(seed=self.seed)

        self.metrics = MetricRecorder()

    @property
    def _supports_hybrid_training(self):
        return type(self) is TMClassifier

    def _validate_hybrid_training(self):
        if getattr(self, "training_mode", "frozen") == "hybrid" and (
                self.patch_dim is not None or self.type_iii_feedback or self.fuzzy_pattern
                or getattr(self, "loss_guided", False) or getattr(self, "feedback_rng", "auto") == "cpu"):
            raise ValueError("hybrid training requires flat clauses, standard Type I/II feedback and device RNG")

    def _validate_training_configuration(self):
        super()._validate_training_configuration()
        self._validate_hybrid_training()

    def _build_gpu_sparse_bank(self, X):
        bank_type, args = super()._build_gpu_sparse_bank(X)
        mode = getattr(self, "feedback_rng", "parallel")
        args["feedback_rng"] = "cpu" if mode == "auto" else mode
        return bank_type, args

    def init_clause_bank(self, X: np.ndarray, Y: np.ndarray):
        clause_bank_type, clause_bank_args = self.build_clause_bank(X=X)
        self.clause_banks.set_clause_init(clause_bank_type, clause_bank_args)
        self.clause_banks.populate(list(range(self.number_of_classes)))

    def init_weight_bank(self, X: np.ndarray, Y: np.ndarray):
        if getattr(self, "loss_guided", False):
            from tmu.models.loss_guided import init_weight_rows

            init_weight_rows(self)
            return
        resident = (self.platform.upper().replace("_", "") in (
                    "TENSOR", "TENSORCORE", "CUDARESIDENT", "GPURESIDENT",
                    "CUDASPARSE", "GPUSPARSE", "CUDASETS")
                    and getattr(self, "training_mode", "frozen") in ("frozen", "online", "async", "hybrid"))
        scales = len(getattr(self.clause_banks[0], "patch_scales", ()) or ())
        column = np.concatenate((
            np.ones(self.number_of_clauses // 2, dtype=np.int32),
            -1 * np.ones(self.number_of_clauses // 2, dtype=np.int32)))
        if scales > 1:
            column = np.tile(column, scales)
        self.weight_banks.set_clause_init(
            WeightBankCUDA if resident else WeightBank,
            dict(weights=column)
        )
        self.weight_banks.populate(list(range(self.number_of_classes)))

    def init_after(self, X: np.ndarray, Y: np.ndarray):
        self.positive_clauses = np.concatenate((np.ones(self.number_of_clauses // 2, dtype=np.int32),
                                                np.zeros(self.number_of_clauses // 2, dtype=np.int32)))

        self.negative_clauses = np.concatenate((np.zeros(self.number_of_clauses // 2, dtype=np.int32),
                                                np.ones(self.number_of_clauses // 2, dtype=np.int32)))

    def init_num_classes(self, X: np.ndarray, Y: np.ndarray):
        return int(np.max(Y) + 1)

    def mechanism_feedback(
            self,
            is_target: bool,
            target: int,
            clause_outputs: np.ndarray,
            update_p: float,
            clause_active: np.ndarray,
            literal_active: np.ndarray,
            encoded_X_train: np.ndarray,
            sample_idx: int,
    ):
        clause_a = self.positive_clauses if is_target else self.negative_clauses
        clause_b = self.negative_clauses if is_target else self.positive_clauses

        if self.weighted_clauses:
            if is_target:

                self.weight_banks[target].increment(
                    clause_output=clause_outputs,
                    update_p=update_p,
                    clause_active=clause_active[target],
                    positive_weights=False
                )
            else:
                self.weight_banks[target].decrement(
                    clause_output=clause_outputs,
                    update_p=update_p,
                    clause_active=clause_active[target],
                    negative_weights=False
                )

        if self.type_i_feedback:
            self.clause_banks[target].type_i_feedback(
                update_p=update_p * self.type_i_p,
                clause_active=clause_active[target] * clause_a,
                literal_active=literal_active,
                encoded_X=encoded_X_train,
                e=sample_idx
            )

        if self.type_ii_feedback:
            self.clause_banks[target].type_ii_feedback(
                update_p=update_p * self.type_ii_p,
                clause_active=clause_active[target] * clause_b,
                literal_active=literal_active,
                encoded_X=encoded_X_train,
                e=sample_idx
            )

        if self.type_iii_feedback:
            self.clause_banks[target].type_iii_feedback(
                update_p=update_p,
                clause_active=clause_active[target] * clause_a,
                literal_active=literal_active,
                encoded_X=encoded_X_train,
                e=sample_idx,
                target=1
            )

            self.clause_banks[target].type_iii_feedback(
                update_p=update_p,
                clause_active=clause_active[target] * clause_b,
                literal_active=literal_active,
                encoded_X=encoded_X_train,
                e=sample_idx,
                target=0
            )

    def mechanism_clause_sum(
            self,
            target: int,
            clause_active: np.ndarray,
            literal_active: np.ndarray,
            encoded_X_train: np.ndarray,
            sample_idx: int
    ) -> typing.Tuple[int, np.ndarray]:

        clause_outputs: np.ndarray = self.clause_banks[target].calculate_clause_outputs_update(
            literal_active=literal_active,
            encoded_X=encoded_X_train,
            e=sample_idx
        )

        class_sum: np.ndarray = np.dot(
            clause_active[target] * self.weight_banks[target].get_weights(),
            clause_outputs
        ).astype(np.int32)

        class_sum: int = np.clip(class_sum, -self.T, self.T).item()

        return class_sum, clause_outputs

    def mechanism_compute_update_probabilities(
            self,
            is_target: bool,
            class_sum: int
    ) -> float:
        # Confidence-driven updating method
        if self.confidence_driven_updating:
            return (self.T - abs(class_sum)) / self.T

        # Compute based on whether the class is the target or not
        if is_target:
            return (self.T - class_sum) / (2 * self.T)
        return (self.T + class_sum) / (2 * self.T)

    def mechanism_literal_active(self) -> np.ndarray:
        bank = self.clause_banks[0]
        scales = getattr(bank, "patch_scales", ()) or ()
        if scales:
            from tmu.models.tensor_shared import make_literal_active
            return [make_literal_active(
                self.rng, scale.literals, scale.chunks,
                self.literal_drop_p, self.feature_negation) for scale in scales]
        keep = self.rng.rand(bank.number_of_literals) >= self.literal_drop_p
        if not self.feature_negation and not getattr(bank, "literals_are_concepts", False):
            keep[bank.number_of_literals // 2:] = False
        # Literal zero occupies the low bit, independent of host byte order.
        literal_active = np.zeros(bank.number_of_ta_chunks, dtype="<u4")
        packed = np.packbits(keep, bitorder="little")
        literal_active.view(np.uint8)[:packed.size] = packed
        return literal_active.astype(np.uint32, copy=False)

    def mechanism_clause_active(self) -> np.ndarray:
        # Drops clauses randomly based on clause drop probability
        return (self.rng.rand(len(self.weight_banks), self.number_of_clauses) >= self.clause_drop_p).astype(np.int32)

    def _fit_sample_target(
            self,
            class_sum: int,
            clause_outputs: np.ndarray,
            is_target_class: bool,
            class_value: int,
            sample_idx: int,
            clause_active: np.ndarray,
            literal_active: np.ndarray,
            encoded_X_train: np.ndarray
    ) -> float:
        """
        Handle operations for a given class type (target or not target).

        :param is_target_class: Boolean indicating if the class is a target.
        :param class_value: Value of the class.
        :param sample_idx: Index of the current sample.
        :param clause_active: Clause active status.
        :param literal_active: Literal active status.
        :param encoded_X_train: Encoded training data.
        :return: Computed update probability for the class.
        """


        update_p: float = self.mechanism_compute_update_probabilities(
            is_target=is_target_class,
            class_sum=class_sum
        )


        self.mechanism_feedback(
            is_target=is_target_class,
            target=class_value,
            clause_outputs=clause_outputs,
            update_p=update_p,
            clause_active=clause_active,
            literal_active=literal_active,
            encoded_X_train=encoded_X_train,
            sample_idx=sample_idx
        )

        return update_p

    def _fit_sample(
            self,
            target: int,
            not_target: int | None,
            sample_idx: int,
            clause_active: np.ndarray,
            literal_active: np.ndarray,
            encoded_X_train
    ) -> dict:

        class_sum, clause_outputs = self.mechanism_clause_sum(
            target=target,
            clause_active=clause_active,
            literal_active=literal_active,
            encoded_X_train=encoded_X_train,
            sample_idx=sample_idx
        )

        update_p_target: float = self._fit_sample_target(
            class_sum=class_sum,
            clause_outputs=clause_outputs,
            is_target_class=True,
            class_value=target,
            sample_idx=sample_idx,
            clause_active=clause_active,
            literal_active=literal_active,
            encoded_X_train=encoded_X_train
        )

        # for incremental, and when we only have 1 sample, there is no other targets
        if not_target is None:
            return dict(
                update_p_target=update_p_target,
                update_p_not_target=None
            )

        class_sum_not, clause_outputs_not = self.mechanism_clause_sum(
            target=not_target,
            clause_active=clause_active,
            literal_active=literal_active,
            encoded_X_train=encoded_X_train,
            sample_idx=sample_idx
        )

        update_p_not_target: float = self._fit_sample_target(
            class_sum=class_sum_not,
            clause_outputs=clause_outputs_not,
            is_target_class=False,
            class_value=not_target,
            sample_idx=sample_idx,
            clause_active=clause_active,
            literal_active=literal_active,
            encoded_X_train=encoded_X_train
        )

        return dict(
            update_p_not_target=update_p_not_target,
            update_p_target=update_p_target
        )

    def _has_cuda_list_bank(self):
        return self.platform.upper().replace("_", "") in (
            "CUDASPARSE", "GPUSPARSE", "CUDASETS")

    def _has_batched_tensor_core_bank(self) -> bool:
        if len(self.clause_banks) == 0:
            return False
        bank = self.clause_banks[self.clause_banks.classes()[0]]
        return callable(getattr(bank, "run_epoch", None)) and callable(
            getattr(bank, "predict_class_sums", None)
        )

    def _fit_batched_tensor_core(
            self,
            encoded_X_train,
            sample_indices,
            targets,
            clause_active,
            literal_active,
            metrics,
    ):
        class_ids = list(self.weight_banks.classes())
        banks = [self.clause_banks[class_id] for class_id in class_ids]
        mode = getattr(self, "training_mode", "frozen")
        rows = [self.weight_banks[class_id] for class_id in class_ids]
        owner = (self._tensor_weight_owner(class_ids, rows, banks)
                 if mode in ("frozen", "online", "async", "hybrid")
                 and all(hasattr(row, "_staging_weights") for row in rows) else None)
        if owner is None and hasattr(self, "_detach_tensor_weights"):
            self._detach_tensor_weights()
        weights = [row._staging_weights() if owner is not None else row.get_weights() for row in rows]
        for bank in banks:
            bank.training_mode = mode
            bank.max_weight = getattr(self, "max_weight", None)
            if mode not in ("async", "hybrid"):
                epoch = getattr(bank, "_async_epoch", None)
                if epoch is not None:
                    epoch.invalidate()
        from tmu.models.tensor_flat_cpu import select_feedback_rng
        if getattr(owner, "remote", False):
            if getattr(self, "feedback_rng", "auto") == "cpu":
                raise ValueError("feedback_rng='cpu' requires local resident weight banks")
            flat_feedback_rng = "parallel"
        else:
            flat_feedback_rng = select_feedback_rng(self, banks[0])
        if flat_feedback_rng == "cpu" and owner is None:
            if self.feedback_rng == "cpu":
                raise ValueError("feedback_rng='cpu' requires resident weight banks")
            flat_feedback_rng = "parallel"
        sample_array = getattr(self.weight_banks, "sample_excluding_array", None)
        if getattr(self, "fptm_negative_classes", "sampled") == "all":
            from tmu.clause_bank.tensor_fuzzy import ALL_NEGATIVE_CLASSES
            not_targets = np.full(len(targets), ALL_NEGATIVE_CLASSES, dtype=np.int32)
        elif mode in ("async", "hybrid") and not self.fuzzy_pattern:
            not_targets = np.full(len(targets), -1, dtype=np.int32)
        elif callable(sample_array):
            not_targets = sample_array(targets)
        else:
            not_targets = np.array([
                -1 if other is None else other
                for other in self.weight_banks.sample_excluding(targets)
            ], dtype=np.int32)
        try:
            if flat_feedback_rng == "cpu":
                from tmu.models.tensor_flat_cpu import run_flat_cpu_epoch
                history = run_flat_cpu_epoch(
                    self, class_ids, banks, owner, encoded_X_train,
                    sample_indices, targets, not_targets, clause_active,
                    literal_active, "update_p" in metrics)
            else:
                history = banks[0].run_epoch(
                    class_ids=class_ids,
                    banks=banks,
                    weights=weights,
                    encoded=encoded_X_train,
                    sample_index=np.ascontiguousarray(sample_indices, dtype=np.int32),
                    targets=np.ascontiguousarray(targets, dtype=np.int32),
                    not_targets=not_targets,
                    clause_active=clause_active,
                    literal_active=literal_active,
                    T=self.T,
                    type_i_p=self.type_i_p,
                    type_ii_p=self.type_ii_p,
                    weighted=self.weighted_clauses,
                    do_type_i=self.type_i_feedback,
                    do_type_ii=self.type_ii_feedback,
                    confidence_driven=self.confidence_driven_updating,
                    collect_update_p="update_p" in metrics,
                    **({"weight_owner": owner} if owner is not None else {}),
                    **({"data_key": self.train_encoder_cache.array_hash}
                       if mode in ("async", "hybrid") else {}),
                    **({"fptm_type_ib": "bernoulli"}
                       if getattr(self, "fptm_type_ib", "fixed_draws") == "bernoulli" else {}),
                )
        except BaseException:
            # A failed launch may follow completed device updates. Preserve
            # checkpoint and live-array coherence before propagating the error.
            for bank in banks:
                bank._host_valid = False
                bank._prediction_generation = getattr(bank, "_prediction_generation", 0) + 1
            if owner is not None:
                owner.trained()
            raise
        if "update_p" in metrics:
            target_p = history["update_p_target"]
            negative_p = history["update_p_not_target"]
            add_scalars = getattr(self.metrics, "add_scalars", None)
            if (getattr(add_scalars, "__func__", None) is MetricRecorder._add_scalars_default
                    and getattr(self.metrics.add_scalar, "__func__", None) is MetricRecorder._add_scalar_default
                    and type(target_p) is np.ndarray
                    and type(negative_p) is np.ndarray
                    and target_p.shape == negative_p.shape == (len(targets),)
                    and target_p.dtype == negative_p.dtype and target_p.dtype.kind == "f"):
                values = np.column_stack((target_p, negative_p)).reshape(-1)
                keys = np.repeat(targets, 2)
                keep = np.ones((len(targets), 2), dtype=bool)
                keep[:, 1] = ~np.isnan(negative_p)
                self.metrics.add_scalars(keys[keep.reshape(-1)], values[keep.reshape(-1)], group="update_p")
                return
            for position, target in enumerate(targets):
                self.metrics.add_scalar(
                    group="update_p",
                    key=int(target),
                    value=history["update_p_target"][position],
                )
                not_target_probability = history["update_p_not_target"][position]
                if not np.isnan(not_target_probability):
                    self.metrics.add_scalar(
                        group="update_p",
                        key=int(target),
                        value=not_target_probability,
                    )

    def fit(
            self,
            X: np.ndarray[np.uint32],
            Y: np.ndarray[np.uint32],
            shuffle: bool = True,
            metrics: typing.Optional[list] = None,
            *args,
            **kwargs
    ):
        self._validate_training_configuration()
        metrics = metrics or []
        assert X.shape[0] == len(Y), "X and Y must have the same number of samples"
        assert len(X.shape) >= 2, "X must be a 2D array"
        assert len(Y.shape) == 1, "Y must be a 1D array"
        tensor_input = self.platform.upper().replace("_", "") in (
            "TENSOR", "TENSORCORE", "CUDARESIDENT", "GPURESIDENT")
        assert X.dtype == np.uint32 or (tensor_input and X.dtype == np.uint8), (
            "X must be of type uint32 (or uint8 for the Tensor backend)")
        assert Y.dtype == np.uint32, "Y must be of type uint32"

        self.init(X, Y)
        self.metrics.clear()
        if getattr(self, "loss_guided", False):
            if np.any(Y >= self.number_of_classes):
                raise ValueError("Y contains a class absent at model initialization")
            self._fit_loss_guided(X, Y, shuffle)
            return self.metrics.export(mean=True, std=True)

        encoded_X_train: np.ndarray = self.train_encoder_cache.get_encoded_data(
            data=X,
            encoder_func=lambda x: (getattr(self.clause_banks[0], "prepare_X_device", self.clause_banks[0].prepare_X)(x)
                                    if self._has_batched_tensor_core_bank() else self.clause_banks[0].prepare_X(x))
        )


        clause_active: np.ndarray = self.mechanism_clause_active()
        literal_active: np.ndarray = self.mechanism_literal_active()

        sample_indices: np.ndarray = np.arange(X.shape[0])
        if shuffle:
            self.rng.shuffle(sample_indices)

        if self._has_cuda_list_bank():
            from tmu.models.tensor_lists import fit_cuda_lists
            targets = Y[sample_indices]
            not_targets = self.weight_banks.sample_excluding_array(targets)
            history = fit_cuda_lists(
                self, encoded_X_train, sample_indices, targets, not_targets,
                clause_active, literal_active, collect_update_p="update_p" in metrics)
            if "update_p" in metrics:
                for target, positive, negative in zip(
                        targets, history["update_p_target"], history["update_p_not_target"]):
                    self.metrics.add_scalar(group="update_p", key=int(target), value=positive)
                    if not np.isnan(negative):
                        self.metrics.add_scalar(group="update_p", key=int(target), value=negative)
            return self.metrics.export(mean=True, std=True)

        if self._has_batched_tensor_core_bank():
            self._fit_batched_tensor_core(
                encoded_X_train=encoded_X_train,
                sample_indices=sample_indices,
                targets=Y[sample_indices],
                clause_active=clause_active,
                literal_active=literal_active,
                metrics=metrics,
            )
            return self.metrics.export(mean=True, std=True)

        for sample_idx in sample_indices:
            target: int = Y[sample_idx]
            not_target: int | None = self.weight_banks.sample(exclude=[target])

            history: dict = self._fit_sample(
                target=target,
                not_target=not_target,
                sample_idx=sample_idx,
                clause_active=clause_active,
                literal_active=literal_active,
                encoded_X_train=encoded_X_train
            )

            if "update_p" in metrics:
                self.metrics.add_scalar(group="update_p", key=target, value=history["update_p_target"])
                self.metrics.add_scalar(group="update_p", key=target, value=history["update_p_not_target"])

        return self.metrics.export(
            mean=True,
            std=True
        )

    def _fit_loss_guided(self, X, Y, shuffle):
        from tmu.models.loss_guided import fit_private_banks

        fit_private_banks(self, X, Y, shuffle)

    def _loss_guided_votes(self, X):
        from tmu.models.loss_guided import private_bank_votes

        return private_bank_votes(self, X)

    def predict(
            self,
            X: np.ndarray,
            clip_class_sum: bool = False,
            return_class_sums: bool = False,
            **kwargs
    ):
        if getattr(self, "loss_guided", False):
            sums = self._loss_guided_votes(X)
            if clip_class_sum:
                sums = np.clip(sums, -self.T, self.T)
            labels = sums.argmax(axis=1)
            return (labels, sums) if return_class_sums else labels

        encoded_X_test = self.test_encoder_cache.get_encoded_data(
            data=X,
            encoder_func=lambda x: (getattr(self.clause_banks[0], "prepare_X_device", self.clause_banks[0].prepare_X)(x)
                                    if self._has_batched_tensor_core_bank() else self.clause_banks[0].prepare_X(x))
        )

        if self._has_cuda_list_bank():
            from tmu.models.tensor_lists import predict_cuda_lists
            return predict_cuda_lists(self, encoded_X_test, clip_class_sum, return_class_sums)

        if self._has_batched_tensor_core_bank():
            class_ids = list(self.weight_banks.classes())
            banks = [self.clause_banks[class_id] for class_id in class_ids]
            rows = [self.weight_banks[class_id] for class_id in class_ids]
            owner = (self._tensor_weight_owner(class_ids, rows, banks)
                     if getattr(self, "training_mode", "frozen") in ("frozen", "online", "async", "hybrid")
                     and all(hasattr(row, "_staging_weights") for row in rows) else None)
            if owner is None and hasattr(self, "_detach_tensor_weights"):
                self._detach_tensor_weights()
            weights = [row._staging_weights() if owner is not None else row.get_weights() for row in rows]
            if not return_class_sums and hasattr(banks[0], "predict_labels"):
                return banks[0].predict_labels(
                    class_ids=class_ids, banks=banks, weights=weights,
                    encoded=encoded_X_test,
                    clip_class_sum=clip_class_sum, T=self.T,
                    **({"weight_owner": owner} if owner is not None else {}),
                ).astype(np.int64)
            class_sums = banks[0].predict_class_sums(
                class_ids=class_ids,
                banks=banks,
                weights=weights,
                encoded=encoded_X_test,
                **({"weight_owner": owner} if owner is not None else {}),
            )
            if clip_class_sum:
                class_sums = np.clip(class_sums, -self.T, self.T)
        else:
            class_sums = np.array([
                self.predict_compute_class_sums(
                    encoded_X_test=encoded_X_test,
                    ith_sample=i,
                    clip_class_sum=clip_class_sum
                ) for i in range(X.shape[0])
            ])

        max_classes = np.argmax(class_sums, axis=1)

        if return_class_sums:
            return max_classes, class_sums
        else:
            return max_classes

    def predict_proba(self, X):
        if not getattr(self, "loss_guided", False):
            raise ValueError("predict_proba requires loss_guided=True")
        _, votes = self.predict(X, return_class_sums=True)
        return self._loss_guided_state.probabilities(votes)

    def predict_compute_class_sums(
            self,
            encoded_X_test: np.array,
            ith_sample: int,
            clip_class_sum: bool
    ) -> typing.List[int]:
        """The following function evaluates the resulting class sum votes.

        Args:
            ith_sample (int): The index of the sample
            clip_class_sum (bool): Wether to clip class sums

        Returns:
            list[int]: list of all class sums
        """
        class_sums = []
        for ith_class in self.weight_banks.classes():

            weights = self.weight_banks[ith_class].get_weights()
            outputs = self.clause_banks[ith_class].calculate_clause_outputs_predict(encoded_X_test, ith_sample)
            if getattr(self, "loss_guided", False):
                class_sum = np.dot(weights, outputs.astype(np.float32))
            else:
                class_sum = np.dot(weights, outputs).astype(np.int32)

            if clip_class_sum:
                class_sum = np.clip(class_sum, -self.T, self.T)
            class_sums.append(class_sum)
        return class_sums

    def transform(self, X):
        encoded_X = self.clause_banks[0].prepare_X(X)
        transformed_X = np.empty((X.shape[0], len(self.weight_banks), self.number_of_clauses), dtype=np.uint32)
        for e in range(X.shape[0]):
            for i in self.weight_banks.classes():
                transformed_X[e, i, :] = self.clause_banks[i].calculate_clause_outputs_predict(encoded_X, e)
        return transformed_X.reshape((X.shape[0], len(self.weight_banks) * self.number_of_clauses))

    def transform_patchwise(self, X):
        encoded_X = self.clause_banks[0].prepare_X(X)

        transformed_X = np.empty(
            (X.shape[0], len(self.weight_banks), self.number_of_clauses * self.clause_banks[0].number_of_patches),
            dtype=np.uint32)
        for e in range(X.shape[0]):
            for i in self.weight_banks.classes():
                transformed_X[e, i, :] = self.clause_banks[i].calculate_clause_outputs_patchwise(encoded_X, e)
        return transformed_X.reshape(
            (X.shape[0], len(self.weight_banks) * self.number_of_clauses, self.clause_banks[0].number_of_patches))

    def literal_clause_frequency(self):
        clause_active = np.ones(self.number_of_clauses, dtype=np.uint32)
        literal_frequency = np.zeros(self.clause_banks[0].number_of_literals, dtype=np.uint32)
        for i in self.weight_banks.classes():
            literal_frequency += self.clause_banks[i].calculate_literal_clause_frequency(clause_active)
        return literal_frequency

    def literal_importance(self, the_class, negated_features=False, negative_polarity=False):
        literal_frequency = np.zeros(self.clause_banks[0].number_of_literals, dtype=np.uint32)
        if negated_features:
            if negative_polarity:
                literal_frequency[self.clause_banks[the_class].number_of_literals // 2:] += self.clause_banks[
                                                                                                the_class].calculate_literal_clause_frequency(
                    self.negative_clauses)[self.clause_banks[the_class].number_of_literals // 2:]
            else:
                literal_frequency[self.clause_banks[the_class].number_of_literals // 2:] += self.clause_banks[
                                                                                                the_class].calculate_literal_clause_frequency(
                    self.positive_clauses)[self.clause_banks[the_class].number_of_literals // 2:]
        else:
            if negative_polarity:
                literal_frequency[:self.clause_banks[the_class].number_of_literals // 2] += self.clause_banks[
                                                                                                the_class].calculate_literal_clause_frequency(
                    self.negative_clauses)[:self.clause_banks[the_class].number_of_literals // 2]
            else:
                literal_frequency[:self.clause_banks[the_class].number_of_literals // 2] += self.clause_banks[
                                                                                                the_class].calculate_literal_clause_frequency(
                    self.positive_clauses)[:self.clause_banks[the_class].number_of_literals // 2]

        return literal_frequency

    def clause_precision(self, the_class, polarity, X, Y):
        clause_outputs = self.transform(X).reshape(
            X.shape[0],
            len(self.weight_banks),
            2,
            self.number_of_clauses // 2
        )[:, the_class, polarity, :]

        if polarity == 0:
            true_positive_clause_outputs = clause_outputs[Y == the_class].sum(axis=0)
            false_positive_clause_outputs = clause_outputs[Y != the_class].sum(axis=0)
        else:
            true_positive_clause_outputs = clause_outputs[Y != the_class].sum(axis=0)
            false_positive_clause_outputs = clause_outputs[Y == the_class].sum(axis=0)
        return np.where(
            true_positive_clause_outputs + false_positive_clause_outputs == 0,
            0,
            true_positive_clause_outputs / (true_positive_clause_outputs + false_positive_clause_outputs)
        )

    def clause_recall(self, the_class, polarity, X, Y):
        clause_outputs = self.transform(X).reshape(
            X.shape[0],
            len(self.weight_banks),
            2,
            self.number_of_clauses // 2
        )[:, the_class, polarity, :]

        if polarity == 0:
            return clause_outputs[Y == the_class].sum(axis=0) / Y[Y == the_class].shape[0]
        else:
            return clause_outputs[Y != the_class].sum(axis=0) / Y[Y != the_class].shape[0]

    def _weight_scale_offset(self, the_class, scale):
        count = len(getattr(self.clause_banks[the_class], "patch_scales", ()) or ()) or 1
        if not 0 <= int(scale) < count:
            raise IndexError("patch scale is outside this classifier")
        return int(scale) * self.number_of_clauses

    def get_weight(self, the_class, polarity, clause, scale=0):
        polarized_clause = (self._get_polarized_clause_index(clause, polarity)
                            + self._weight_scale_offset(the_class, scale))
        return self.weight_banks[the_class].get_weights()[polarized_clause]

    def set_weight(self, the_class, polarity, clause, weight, scale=0):
        polarized_clause = (self._get_polarized_clause_index(clause, polarity)
                            + self._weight_scale_offset(the_class, scale))
        self.weight_banks[the_class].get_weights()[polarized_clause] = weight

    def get_ta_action(self, clause, ta, the_class=0, polarity=0, scale=0):
        bank = self.clause_banks[the_class]
        kwargs = {"scale": scale} if hasattr(bank, "patch_scales") else {}
        return bank.get_ta_action(
            self._get_polarized_clause_index(clause, polarity), ta, **kwargs)

    def get_ta_state(self, clause, ta, the_class=0, polarity=0, scale=0):
        bank = self.clause_banks[the_class]
        kwargs = {"scale": scale} if hasattr(bank, "patch_scales") else {}
        return bank.get_ta_state(
            self._get_polarized_clause_index(clause, polarity), ta, **kwargs)

    def set_ta_state(self, clause, ta, state, the_class=0, polarity=0, scale=0):
        bank = self.clause_banks[the_class]
        kwargs = {"scale": scale} if hasattr(bank, "patch_scales") else {}
        bank.set_ta_state(
            self._get_polarized_clause_index(clause, polarity), ta, state, **kwargs)

    def number_of_include_actions(self, the_class, clause, scale=0):
        bank = self.clause_banks[the_class]
        kwargs = {"scale": scale} if hasattr(bank, "patch_scales") else {}
        return bank.number_of_include_actions(clause, **kwargs)

    def number_of_exclude_actions(self, the_class, clause):
        return self.clause_banks[the_class].number_of_exclude_actions(clause)

    def number_of_unallocated_literals(self, the_class, clause):
        return self.clause_banks[the_class].number_of_unallocated_literals(clause)

    def _get_polarized_clause_index(self, clause, polarity):
        return clause if polarity == 0 else self.number_of_clauses // 2 + clause

    def number_of_absorbed_include_actions(self, the_class, clause):
        return self.clause_banks[the_class].number_of_absorbed_include_actions(clause)

    def __getstate__(self):
        # A pending edit in any class invalidates the shared async vote cache
        # before pickle visits the first bank and snapshots that cache.
        banks = [bank for _, bank in self.clause_banks.items()] if hasattr(self, 'clause_banks') else []
        if any(getattr(bank, '_host_newer', False) for bank in banks):
            for bank in banks:
                epoch = getattr(bank, '_async_epoch', None)
                if epoch is not None:
                    epoch.invalidate()
        state = self.__dict__.copy()
        owner = getattr(self, "_resident_weight_owner", None)
        if owner is not None:
            owner.snapshot()
        state.pop("_resident_weight_owner", None)
        pointer = state.pop("_set_pcg_gpu", None)
        if pointer is not None:
            value = np.empty(1, np.uint64)
            from tmu.clause_bank import clause_bank_tensor_core as core
            core.cuda.memcpy_dtoh(value, pointer)
            state["_set_pcg_state"] = int(value[0])
        # Ensure all clause banks are synchronized before pickling
        if hasattr(self, 'clause_banks'):
            for _, bank in self.clause_banks.items():
                if hasattr(bank, 'device') and bank.device is not None:
                    bank.device.synchronize_clause_bank()
        return state

    def _detach_tensor_weights(self):
        owner = getattr(self, "_resident_weight_owner", None)
        if owner is not None:
            owner.detach()
            self._resident_weight_owner = None
            for _, bank in self.clause_banks.items():
                if getattr(bank, "_resident_weight_owner", None) is owner:
                    bank._resident_weight_owner = None

    def _tensor_weight_owner(self, class_ids, rows, banks):
        if not all(isinstance(row, WeightBankCUDA) for row in rows):
            return None
        scales = len(getattr(banks[0], "patch_scales", ()) or ())
        owner = getattr(self, "_resident_weight_owner", None)
        if owner is not None and not owner.matches(class_ids, rows):
            self._detach_tensor_weights()
            owner = None
        if owner is None:
            from tmu.clause_bank.clause_bank_tensor_core import cuda
            if scales > 1:
                from tmu.weight_bank.multiscale_resident import MultiScaleResidentWeights
                owner = MultiScaleResidentWeights(class_ids, rows, cuda, scales, self.number_of_clauses)
            else:
                owner = ResidentWeights(class_ids, rows, cuda)
            self._resident_weight_owner = owner
        for bank in banks:
            bank._resident_weight_owner = owner
        return owner
