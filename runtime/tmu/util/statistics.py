from collections import defaultdict

import numpy as np


class MetricRecorder:

    @staticmethod
    def _default_dict():
        """Method to produce the default value for defaultdict."""
        return defaultdict(list)

    def __init__(self):
        # Initialize records with a defaultdict of defaultdict of lists
        self.records = defaultdict(self._default_dict)

    def add_scalar(self, key, value, group=None):
        """Add a scalar value to the recorder under the given key and group."""
        if group is None:
            group = "default"
        self.records[group][key].append(value)

    # Keep class-level replacements observable on the compatibility path.
    _add_scalar_default = add_scalar

    def add_scalars(self, keys, values, group=None):
        """Append ordered metric arrays while retaining scalar export semantics."""
        if len(keys) != len(values):
            raise ValueError("keys and values must contain the same number of entries")
        if not len(keys):
            return
        scalar = self.add_scalar
        numeric = (type(keys) is np.ndarray and keys.ndim == 1
                   and keys.dtype.kind in "iu" and type(values) is np.ndarray
                   and values.ndim == 1)
        if (not numeric or getattr(scalar, "__func__", None) is not MetricRecorder._add_scalar_default):
            for key, value in zip(keys, values):
                scalar(key, value, group=group)
            return
        if group is None:
            group = "default"
        order = np.argsort(keys, kind="stable")
        ordered_keys, ordered_values = keys[order], values[order]
        starts = np.concatenate(([0], np.flatnonzero(ordered_keys[1:] != ordered_keys[:-1]) + 1))
        ends = np.append(starts[1:], len(keys))
        # Stable sorting preserves each class's sample order. Visit groups by
        # first occurrence to preserve dictionary order and float32 exports.
        # Reuse one sort rather than scanning all rows once for every class.
        records = self.records[group]
        for index in np.argsort(order[starts]):
            start, end = starts[index], ends[index]
            records[int(ordered_keys[start])].extend(ordered_values[start:end])

    _add_scalars_default = add_scalars

    def export(self, mean=True, std=True, **kwargs):
        """Export the statistics for the recorded values.

        Args:
            mean (bool): Whether to compute the mean of the values.
            std (bool): Whether to compute the standard deviation of the values.
            **kwargs: Other potential statistics to be implemented in the future.

        Returns:
            dict: A dictionary with the statistics for each group and key.
        """
        result = {}
        for group, group_records in self.records.items():
            group_result = {}
            group_values = []  # To store all values in a group for group-level stats

            for key, values in group_records.items():
                values_array = np.array(values)
                stats = {}
                if mean:
                    stats["mean"] = np.mean(values_array)
                if std:
                    stats["std"] = np.std(values_array)
                group_result[key] = stats
                group_values.extend(values)

            if len(group_values) > 0:
                group_array = np.array(group_values)
                if mean:
                    group_result["group_mean"] = np.mean(group_array)
                if std:
                    group_result["group_std"] = np.std(group_array)

            result[group] = group_result
        return result

    def clear(self):
        """Clear all recorded values."""
        self.records.clear()

