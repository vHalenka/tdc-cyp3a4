# Copyright (c) 2023 Ole-Christoffer Granmo
from tmu.models.base import SingleClauseBankMixin, SingleWeightBankMixin, TMBaseModel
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
from tmu.weight_bank import WeightBank
from tmu.weight_bank.weight_bank_cuda import WeightBankCUDA, ResidentWeights
from tmu.util.encoded_data_cache import DataEncoderCache
import numpy as np
import logging

_LOGGER = logging.getLogger(__name__)


class TMRegressor(TMBaseModel, SingleClauseBankMixin, SingleWeightBankMixin):
    """Regression with online learning or opt-in frozen minibatches.

    ``batch_size=1`` preserves sequential learning. Larger batches calculate
    clause outputs and predictions once at the beginning of each batch, then
    apply feedback and weight updates in sample order. This trades a changed
    learning trajectory for parallel clause evaluation, especially on the GPU.
    """

    supports_tensor_core = True
    supports_tensor_core_odd_clauses = True

    max_y: float
    min_y: float

    def __init__(
            self,
            number_of_clauses,
            T,
            s,
            platform='CPU',
            patch_dim=None,
            feature_negation=True,
            boost_true_positive_feedback=1,
            reuse_random_feedback=0,
            max_included_literals=None,
            number_of_state_bits_ta=8,
            weighted_clauses=False,
            clause_drop_p=0.0,
            literal_drop_p=0.0,
            seed=None,
            batch_size=1,
            training_mode="frozen",
            max_weight=None,
            feedback_rng="auto",
            loss_guided=False,
            loss="mse",
            learning_rate=0.1,
            feedback_rate=1.0,
    ):
        from tmu.models.loss_guided import validate_loss_guided

        validate_loss_guided(loss_guided, loss, learning_rate, feedback_rate)
        if loss_guided and (loss != "mse" or training_mode == "async"):
            raise ValueError("Loss-guided regression uses MSE with ordered samples")
        self.loss_guided = loss_guided
        self._loss_options = dict(loss=loss, learning_rate=learning_rate, feedback_rate=feedback_rate)
        super().__init__(
            number_of_clauses=number_of_clauses,
            T=T,
            s=s,
            platform=platform,
            patch_dim=patch_dim,
            feature_negation=feature_negation,
            boost_true_positive_feedback=boost_true_positive_feedback,
            reuse_random_feedback=reuse_random_feedback,
            max_included_literals=max_included_literals,
            number_of_state_bits_ta=number_of_state_bits_ta,
            weighted_clauses=weighted_clauses,
            clause_drop_p=clause_drop_p,
            literal_drop_p=literal_drop_p,
            seed=seed,
            batch_size=self._validate_batch_size(batch_size),
            training_mode=training_mode,
            max_weight=max_weight
        )
        SingleClauseBankMixin.__init__(self)
        SingleWeightBankMixin.__init__(self)
        if self.T <= 0:
            raise ValueError("T must be positive")
        if self.number_of_clauses < 1:
            raise ValueError("number_of_clauses must be positive")
        if feedback_rng not in ("auto", "cpu", "parallel"):
            raise ValueError("feedback_rng must be auto, cpu, or parallel")
        self.feedback_rng = feedback_rng
        self.train_encoder_cache = DataEncoderCache(seed=self.seed)
        self.test_encoder_cache = DataEncoderCache(seed=self.seed)
        self._regression_api_version = 1

    @staticmethod
    def _validate_batch_size(batch_size):
        if (isinstance(batch_size, (bool, np.bool_)) or
                not isinstance(batch_size, (int, np.integer)) or batch_size < 1):
            raise ValueError("batch_size must be a positive integer")
        return int(batch_size)

    def init_clause_bank(self, X: np.ndarray, Y: np.ndarray):
        clause_bank_type, clause_bank_args = self.build_clause_bank(X=X)
        self.clause_bank = clause_bank_type(**clause_bank_args)

        if self.max_included_literals is None:
            self.max_included_literals = self.clause_bank.number_of_literals

    def init_weight_bank(self, X: np.ndarray, Y: np.ndarray):
        if getattr(self, "loss_guided", False):
            from tmu.models.loss_guided import LossGuided, LossGuidedWeightRow

            self._loss_guided_state = LossGuided(1, self.number_of_clauses, self.rng, **self._loss_options)
            self.weight_bank = LossGuidedWeightRow(self._loss_guided_state, 0)
            return
        tensor_backend = self.platform.upper().replace("_", "") in (
            "TENSOR", "TENSORCORE", "CUDARESIDENT", "GPURESIDENT")
        weight_type = WeightBankCUDA if tensor_backend else WeightBank
        self.weight_bank = weight_type(
            np.ones(self.number_of_clauses).astype(np.int32)
        )

    def _regression_weight_owner(self):
        if not (self.platform.upper().replace("_", "") in (
                    "TENSOR", "TENSORCORE", "CUDARESIDENT", "GPURESIDENT")
                and getattr(self, "training_mode", "frozen") in ("frozen", "online", "async")
                and isinstance(self.weight_bank, WeightBankCUDA)):
            owner = getattr(self, "_resident_weight_owner", None)
            if owner is not None:
                owner.detach()
                self._resident_weight_owner = None
                self.clause_bank._resident_weight_owner = None
            return None
        owner = getattr(self, "_resident_weight_owner", None)
        if owner is not None and not owner.matches([0], [self.weight_bank]):
            owner.detach()
            owner = None
        if owner is None:
            from tmu.clause_bank.clause_bank_tensor_core import cuda

            owner = ResidentWeights([0], [self.weight_bank], cuda)
            self._resident_weight_owner = owner
        self.clause_bank._resident_weight_owner = owner
        return owner

    def init_after(self, X: np.ndarray, Y: np.ndarray):
        self.max_y = np.max(Y)
        self.min_y = np.min(Y)
        self._regression_input_shape = X.shape[1:]

    def mechanism_literal_active(self):
        bank = self.clause_bank
        keep = self.rng.rand(bank.number_of_literals) >= self.literal_drop_p
        if not self.feature_negation:
            keep[bank.number_of_literals // 2:] = False
        literal_active = np.zeros(bank.number_of_ta_chunks, dtype="<u4")
        packed = np.packbits(keep, bitorder="little")
        literal_active.view(np.uint8)[:packed.size] = packed
        return literal_active.astype(np.uint32, copy=False)

    def _validate_X(self, X):
        X = np.asarray(X)
        if X.ndim < 2 or X.ndim > 4:
            raise ValueError("X must have two, three, or four dimensions")
        if any(size == 0 for size in X.shape[1:]):
            raise ValueError("X feature shape must have positive dimensions")
        shape = getattr(self, "_regression_input_shape", None)
        if self.initialized:
            if shape is not None:
                compatible = X.shape[1:] == shape
            else:
                # Legacy pickles store the encoder dimensions in the bank.
                dimensions = tuple(X.shape[1:]) + (1,) * (4 - X.ndim)
                compatible = dimensions == tuple(self.clause_bank.dim)
            if not compatible:
                raise ValueError("X shape must match the fitted feature shape")
        return X

    def _encoded_input(self, X, training):
        name = "train_encoder_cache" if training else "test_encoder_cache"
        cache = getattr(self, name, None)
        if cache is None:  # Models serialized before the content cache existed.
            cache = DataEncoderCache(seed=self.seed)
            setattr(self, name, cache)
        key = (X.shape, X.dtype.str)
        if getattr(cache, "_regression_input_key", None) != key:
            cache.array_hash = None
            cache._regression_input_key = key
        encoder = getattr(self.clause_bank, "prepare_X_device", self.clause_bank.prepare_X)
        encoded = cache.get_encoded_data(X, encoder)
        # Retain the established encoded attributes without full input copies.
        setattr(self, "encoded_X_train" if training else "encoded_X_test", encoded)
        return encoded

    def fit(self, X, Y, shuffle=True, *args, batch_size=None, **kwargs):
        """Train one epoch; an optional batch size overrides this call only."""
        self._validate_training_configuration()
        batch_size = self._validate_batch_size(self.batch_size if batch_size is None else batch_size)
        X = self._validate_X(X)
        Y = np.asarray(Y)
        if Y.ndim != 1 or len(Y) != len(X):
            raise ValueError("Y must be a vector with the same number of samples as X")
        if not len(Y):
            raise ValueError("Training requires at least one sample")
        if not np.all(np.isfinite(Y)):
            raise ValueError("Y must contain finite numeric targets")
        self.init(X, Y)
        if getattr(self, "loss_guided", False):
            from tmu.models.loss_guided import fit_shared_bank

            width = float(self.max_y) - float(self.min_y)
            target = (2 * (Y.astype(np.float64) - self.min_y) / width - 1
                      if width else np.zeros(len(Y)))
            return fit_shared_bank(self, X, target, shuffle)
        encoded_X = self._encoded_input(X, training=True)
        if self.max_y - self.min_y == 0:
            encoded_Y = np.zeros(len(Y), dtype=np.int32)
        else:
            encoded_Y = np.ascontiguousarray(
                ((Y - self.min_y) / (self.max_y - self.min_y) * self.T).astype(np.int32))
        clause_active = (self.rng.rand(self.number_of_clauses) >= self.clause_drop_p).astype(np.int32)
        literal_active = self.mechanism_literal_active()
        sample_order = np.arange(len(X), dtype=np.int32)
        if shuffle:
            self.rng.shuffle(sample_order)
        native_fit = getattr(self.clause_bank, "fit_regression", None)
        if callable(native_fit):
            mode = getattr(self, "training_mode", "frozen")
            if mode not in ("frozen", "online", "async"):
                raise ValueError("training_mode must be frozen, online, or async")
            self.clause_bank.training_mode = mode
            self.clause_bank.max_weight = getattr(self, "max_weight", None)
            owner = self._regression_weight_owner()
            weights = (self.weight_bank._staging_weights() if owner is not None
                       else self.weight_bank.get_weights())
            tensor_backend = self.platform.upper().replace("_", "") in (
                "TENSOR", "TENSORCORE", "CUDARESIDENT", "GPURESIDENT")
            feedback_rng = getattr(self, "feedback_rng", "auto")
            if tensor_backend:
                if feedback_rng == "auto":
                    feedback_rng = ("parallel" if mode == "async" or
                                    (self.seed == 0 and self.s > 1.0) or
                                    (self.s <= 1.0 and self.boost_true_positive_feedback != 1)
                                    else "cpu")
                if feedback_rng == "cpu" and self.seed == 0 and self.s > 1.0:
                    raise ValueError("CPU-compatible feedback RNG cannot use seed 0 with s > 1")
                if feedback_rng == "cpu" and self.s <= 1.0 and self.boost_true_positive_feedback != 1:
                    raise ValueError("CPU-compatible feedback RNG requires boost with s <= 1")
            native_fit(encoded_X, encoded_Y, weights,
                       clause_active, literal_active, sample_order, self.T,
                       self.weighted_clauses, batch_size=batch_size,
                       **({"data_key": self.train_encoder_cache.array_hash} if mode == "async" else {}),
                       **({"feedback_rng": feedback_rng} if tensor_backend else {}))
        else:
            self._fit_python(encoded_X, encoded_Y, clause_active, literal_active,
                             sample_order, batch_size)
        return None

    def _fit_python(self, encoded_X, encoded_Y, clause_active, literal_active,
                    sample_order, batch_size):
        """Compatibility path for clause banks without a native regression epoch."""
        weights = self.weight_bank.get_weights()
        for start in range(0, len(sample_order), batch_size):
            indices = sample_order[start:start + batch_size]
            outputs = [self.clause_bank.calculate_clause_outputs_update(
                literal_active, encoded_X, int(e)).copy() for e in indices]
            predictions = [np.clip(np.dot(clause_active * weights, output).astype(np.int32),
                                   0, self.T) for output in outputs]
            for e, output, prediction in zip(indices, outputs, predictions):
                error = prediction - encoded_Y[e]
                update_p = (1.0 * error / self.T) ** 2
                if error < 0:
                    self.clause_bank.type_i_feedback(
                        update_p, clause_active, literal_active, encoded_X, int(e))
                    if self.weighted_clauses:
                        self.weight_bank.increment(output, update_p, clause_active, False)
                elif error > 0:
                    self.clause_bank.type_ii_feedback(
                        update_p, clause_active, literal_active, encoded_X, int(e))
                    if self.weighted_clauses:
                        self.weight_bank.decrement(output, update_p, clause_active, False)

    def predict(self, X, **kwargs):
        if not self.initialized:
            raise ValueError("TMRegressor must be fitted before prediction")
        X = self._validate_X(X)
        if not len(X):
            return np.empty(0, dtype=np.float64)
        if getattr(self, "loss_guided", False):
            from tmu.models.loss_guided import shared_bank_votes

            scores = shared_bank_votes(self, X)[:, 0].astype(np.float64)
            return (scores / self.number_of_clauses + 0.5) * (float(self.max_y) - float(self.min_y)) + self.min_y
        encoded_X = self._encoded_input(X, training=False)
        owner = self._regression_weight_owner()
        weights = (self.weight_bank._staging_weights() if owner is not None
                   else self.weight_bank.get_weights())
        native_predict = getattr(self.clause_bank, "predict_regression", None)
        if callable(native_predict):
            sums = native_predict(encoded_X, weights)
        else:
            sums = np.empty(len(X), dtype=np.int32)
            for e in range(len(X)):
                outputs = self.clause_bank.calculate_clause_outputs_predict(encoded_X, e)
                sums[e] = np.dot(weights, outputs).astype(np.int32)
        # Prediction deliberately preserves the original unbounded sum behavior.
        return sums.astype(np.float64) * (self.max_y - self.min_y) / self.T + self.min_y

    def __getstate__(self):
        state = self.__dict__.copy()
        owner = getattr(self, "_resident_weight_owner", None)
        if owner is not None:
            owner.snapshot()
        state.pop("_resident_weight_owner", None)
        state.pop("encoded_X_train", None)
        state.pop("encoded_X_test", None)
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        if not hasattr(self, "feedback_rng"):
            # Checkpoints created before this setting used the parallel path.
            self.feedback_rng = "parallel"
        if "_regression_api_version" not in state:
            # Older models inherited a prediction buffer size of 100, but
            # trained online. Do not reinterpret that as a learning batch.
            self.batch_size = 1
            self._regression_api_version = 1
        self.X_train = np.zeros(0, dtype=np.uint32)
        self.X_test = np.zeros(0, dtype=np.uint32)
