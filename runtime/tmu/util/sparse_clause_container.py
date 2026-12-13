import numpy as np

from tmu.tmulib import ffi, lib


# Keep working with extensions built before the optional native scan existed.
_sample_excluding_native = getattr(lib, "tmu_sample_excluding", None)
_plain_integer_types = frozenset((
    int, np.int8, np.int16, np.int32, np.int64,
    np.uint8, np.uint16, np.uint32, np.uint64, np.longlong, np.ulonglong,
))


class SparseClauseContainer:

    def __init__(
            self,
            random_seed
    ):
        super().__init__()

        self._rng_np = np.random.RandomState(seed=random_seed)
        self._clause_type = None
        self._clause_args = None
        self._classes = []
        self._d = dict()

    def items(self):
        return self._d.items()

    @property
    def n_classes(self):
        return len(self._classes)

    def classes(self):
        return self._classes

    def __len__(self):
        return len(self._classes)


    def sample(self, n=1, exclude=None) -> int | None:
        if self.n_classes == 1:
            return None

        if exclude is None:
            exclude = set()
        else:
            exclude = set(exclude)

        results = []
        for _ in range(n):
            while True:
                idx = self._rng_np.randint(0, self.n_classes)
                sampled_class = self._classes[idx]
                if sampled_class not in exclude:
                    results.append(sampled_class)
                    break

        return results[0] if n == 1 else results

    def sample_excluding(self, excluded_classes):
        """Sample one other class per target, preserving scalar sample() draws."""
        return self._sample_excluding(excluded_classes)

    # Capture the original function so class-level hooks remain effective.
    _sample_excluding_default = sample_excluding

    def sample_excluding_array(self, excluded_classes):
        """Return int32 classification IDs, with -1 when no other class exists."""
        sampler = self.sample_excluding
        if getattr(sampler, "__func__", None) is SparseClauseContainer._sample_excluding_default:
            values = self._sample_excluding(excluded_classes, integer_output=True)
        else:
            # Keep subclass and instance sampling overrides effective.
            values = sampler(excluded_classes)
        if type(values) is np.ndarray and values.dtype == np.int32:
            return np.ascontiguousarray(values)
        return np.array([-1 if value is None else value for value in values], dtype=np.int32)

    def _sample_excluding(self, excluded_classes, integer_output=False):
        if not isinstance(excluded_classes, np.ndarray):
            excluded_classes = list(excluded_classes)
        if self.n_classes == 1:
            if integer_output:
                return np.full(len(excluded_classes), -1, dtype=np.int32)
            return [None] * len(excluded_classes)
        # Converting subclasses to integers can erase custom comparisons.
        # Plain ndarrays are checked by dtype below without scanning in Python.
        if (_sample_excluding_native is not None and len(excluded_classes) >= 256
                and all(type(label) in _plain_integer_types for label in self._classes)
                and (type(excluded_classes) is np.ndarray
                     or (not isinstance(excluded_classes, np.ndarray)
                         and all(type(label) in _plain_integer_types for label in excluded_classes)))):
            classes = np.asarray(self._classes)
            try:
                excluded = np.asarray(excluded_classes)
            except (TypeError, ValueError, OverflowError):
                excluded = None
            # uint64 may contain values outside the signed native range. Keep
            # those and arbitrary label types on the scalar-compatible path.
            if (excluded is not None and classes.ndim == excluded.ndim == 1
                    and classes.dtype.kind in "iu" and excluded.dtype.kind in "iu"
                    and not (classes.dtype.kind == "u" and classes.dtype.itemsize == 8)
                    and not (excluded.dtype.kind == "u" and excluded.dtype.itemsize == 8)):
                classes = np.require(classes, dtype=np.longlong, requirements=["C", "A"])
                excluded = np.require(excluded, dtype=np.longlong, requirements=["C", "A"])
                indices = np.empty(excluded.size, dtype=np.longlong)
                accepted = 0
                while accepted < excluded.size:
                    # A bounded draw cannot pass the final accepted target,
                    # so NumPy retains exactly the scalar RandomState cursor.
                    draws = self._rng_np.randint(0, self.n_classes, size=excluded.size - accepted)
                    draws = np.require(draws, dtype=np.longlong, requirements=["C", "A"])
                    accepted += _sample_excluding_native(
                        ffi.from_buffer("long long[]", classes),
                        ffi.from_buffer("long long[]", excluded[accepted:]),
                        ffi.from_buffer("long long[]", draws),
                        draws.size,
                        ffi.from_buffer("long long[]", indices[accepted:]),
                    )
                if (integer_output and classes.min() >= np.iinfo(np.int32).min
                        and classes.max() <= np.iinfo(np.int32).max):
                    return classes.astype(np.int32)[indices]
                # Object indexing retains the original label objects/types.
                return np.asarray(self._classes, dtype=object)[indices].tolist()
        # Native integer comparisons avoid a NumPy scalar operation per draw.
        if (isinstance(excluded_classes, np.ndarray) and excluded_classes.ndim == 1
                and excluded_classes.dtype.kind in "iu"):
            excluded_classes = excluded_classes.tolist()
        elif isinstance(excluded_classes, np.ndarray):
            excluded_classes = list(excluded_classes)
        results = []
        while len(results) < len(excluded_classes):
            # At least one draw is needed per remaining target. Drawing only
            # that many never consumes beyond the scalar rejection sequence.
            remaining = len(excluded_classes) - len(results)
            draws = self._rng_np.randint(0, self.n_classes, size=remaining)
            for index in draws.tolist():
                candidate = self._classes[index]
                if candidate != excluded_classes[len(results)]:
                    results.append(candidate)
        return results

    def __iter__(self):
        return self._d.__iter__()

    def __getitem__(self, item):
        try:
            return self._d[item]
        except KeyError:

            if self._clause_type is None:
                raise RuntimeError("You must call set_clause_init before running fit()")

            self._d[item] = self._clause_type(**self._clause_args)

            return self._d[item]

    def insert(self, key, value):
        if key not in self._d:
            self._classes.append(key)

        self._d[key] = value

    def set_clause_init(self, clause_type, clause_args):
        self._clause_type = clause_type
        self._clause_args = clause_args

    def populate(self, keys):
        for key in keys:
            self.insert(key, value=self._clause_type(**self._clause_args))

    def clear(self):
        self._d.clear()
        self._classes.clear()
