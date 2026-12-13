"""Export label-safe features for CUDA training on an offline host."""

import argparse
from pathlib import Path

import numpy as np
from tdc.benchmark_group import admet_group

from run import (SEEDS, descriptor_matrices, feature_matrix,
                 feature_variants, maccs_matrix)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", required=True)
    parser.add_argument("--data", type=Path, default=Path("admet_benchmark/data"))
    parser.add_argument("--output", type=Path, default=Path("admet_benchmark/gpu_input"))
    parser.add_argument("--include-maccs", action="store_true",
                        help="export two additional MACCS-augmented variants")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    group = admet_group(path=str(args.data))
    for dataset in args.datasets:
        if dataset not in group.dataset_names:
            raise ValueError(dataset)
        test = group.get(dataset)["test"]
        for seed in SEEDS:
            train, valid = group.get_train_valid_split(
                benchmark=dataset, split_type="default", seed=seed)
            descriptors, descriptor_names, descriptor_cuts = descriptor_matrices(train, valid, test)
            variable_columns = np.flatnonzero(np.any(descriptors[0] != descriptors[0][0], axis=0))
            filtered = tuple(matrix[:, variable_columns] for matrix in descriptors)
            maccs = (tuple(maccs_matrix(frame) for frame in (train, valid, test))
                     if args.include_maccs else None)
            payload = dict(y_train=train["Y"].to_numpy(), y_valid=valid["Y"].to_numpy(),
                           descriptor_names=np.asarray(descriptor_names, dtype=str),
                           descriptor_cuts=descriptor_cuts,
                           descriptor_filtered_indices=variable_columns)
            for radius in (2, 3):
                for bits in (1024, 2048):
                    fps = tuple(feature_matrix(frame, radius, bits)
                                for frame in (train, valid, test))
                    for variant, matrices in feature_variants(
                            fps, descriptors, filtered, maccs).items():
                        for split, matrix in zip(("train", "valid", "test"), matrices):
                            payload[f"x_{split}_{radius}_{bits}_{variant}"] = matrix
            path = args.output / f"{dataset}_{seed}.npz"
            np.savez_compressed(path, **payload)
            print(path, path.stat().st_size, flush=True)


if __name__ == "__main__":
    main()
