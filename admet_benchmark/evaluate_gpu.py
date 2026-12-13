"""Evaluate predictions returned by the CUDA host with TDC evaluate_many."""

import argparse
import json
from pathlib import Path

import numpy as np
from tdc.benchmark_group import admet_group


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", required=True)
    parser.add_argument("--predictions", type=Path, default=Path("admet_benchmark/gpu_output"))
    parser.add_argument("--data", type=Path, default=Path("admet_benchmark/data"))
    args = parser.parse_args()
    group = admet_group(path=str(args.data))
    for dataset in args.datasets:
        benchmark = group.get(dataset)
        name = benchmark["name"]
        predictions = []
        for seed in (1, 2, 3, 4, 5):
            path = args.predictions / f"{dataset}_{seed}_tm.npz"
            values = np.load(path)["prediction"]
            if len(values) != len(benchmark["test"]):
                raise ValueError(f"Wrong prediction length: {path}")
            predictions.append({name: values})
        result = group.evaluate_many(predictions)
        output = args.predictions / f"{dataset}_tm_tdc.json"
        output.write_text(json.dumps(result, indent=2) + "\n")
        print(dataset, result, flush=True)


if __name__ == "__main__":
    main()
