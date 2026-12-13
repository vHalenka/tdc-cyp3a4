"""Select TMU GPU settings on validation and emit held-out test predictions."""

import argparse
import json
import pickle
import platform
import time
from pathlib import Path

import numpy as np

from run import METRICS, better, candidates, fit_predict, make_model, predict, score, clause_samples

VARIANTS = ("ecfp", "ecfp_rdkit2d", "ecfp_rdkit2d_filtered",
            "ecfp_maccs", "ecfp_rdkit2d_filtered_maccs")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--backend", choices=("TENSOR", "CPU"), default="TENSOR")
    parser.add_argument("--seeds", type=int, choices=range(1, 6), default=5)
    parser.add_argument("--variants", nargs="+", choices=VARIANTS, default=VARIANTS)
    parser.add_argument("--refit-train-valid", action="store_true",
                        help="after validation selection, train final model on train plus valid")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    metric = METRICS[args.dataset]
    classification = metric in ("auroc", "auprc")
    rows = []
    for seed in range(1, args.seeds + 1):
        arrays = np.load(args.input / f"{args.dataset}_{seed}.npz")
        search_started = time.perf_counter()
        best = None
        for radius in ((2,) if args.quick else (2, 3)):
            for bits in ((2048,) if args.quick else (1024, 2048)):
                for variant in args.variants:
                    suffix = f"{radius}_{bits}_{variant}"
                    if f"x_train_{suffix}" not in arrays:
                        continue
                    x_train = arrays[f"x_train_{suffix}"]
                    x_valid = arrays[f"x_valid_{suffix}"]
                    for params in candidates("tm", args.quick):
                        model = make_model("tm", classification, params, seed, args.backend)
                        started = time.perf_counter()
                        prediction = fit_predict(model, "tm", classification, x_train,
                                                 arrays["y_train"], x_valid, params["epochs"])
                        seconds = time.perf_counter() - started
                        value = score(metric, arrays["y_valid"], prediction)
                        if np.isfinite(value) and (best is None or
                                better(metric, value, best["validation"])):
                            best = dict(radius=radius, bits=bits, variant=variant,
                                        params=params, validation=value,
                                        validation_fit_seconds=seconds)
        if best is None:
            raise RuntimeError(f"No valid candidate for seed {seed}")
        search_seconds = time.perf_counter() - search_started
        suffix = f"{best['radius']}_{best['bits']}_{best['variant']}"
        x_train = arrays[f"x_train_{suffix}"]
        x_valid = arrays[f"x_valid_{suffix}"]
        x_test = arrays[f"x_test_{suffix}"]
        x_final = (np.concatenate((x_train, x_valid), axis=0)
                   if args.refit_train_valid else x_train)
        y_final = (np.concatenate((arrays["y_train"], arrays["y_valid"]))
                   if args.refit_train_valid else arrays["y_train"])
        model = make_model("tm", classification, best["params"], seed, args.backend)
        started = time.perf_counter()
        fit_predict(model, "tm", classification, x_final, y_final,
                    x_final[:1], best["params"]["epochs"])
        train_seconds = time.perf_counter() - started
        started = time.perf_counter()
        prediction = predict(model, "tm", classification, x_test)
        infer_seconds = time.perf_counter() - started
        output = args.output / f"{args.dataset}_{seed}_tm.npz"
        np.savez_compressed(output, prediction=prediction)
        try:
            size = len(pickle.dumps(model))
        except Exception:
            size = None
        row = dict(dataset=args.dataset, seed=seed, metric=metric, model="tm",
                   validation=best["validation"], radius=best["radius"],
                   bits=best["bits"], variant=best["variant"],
                   input_features=x_train.shape[1], parameters=best["params"],
                   search_seconds=search_seconds,
                   final_train_rows=len(x_final),
                   refit_train_valid=args.refit_train_valid,
                   parameter_count_estimate=(2 * x_train.shape[1] *
                                             best["params"]["clauses"] *
                                             (2 if classification else 1)),
                   train_seconds=train_seconds, infer_seconds=infer_seconds,
                   infer_rows=len(x_test), pickle_bytes=size,
                   hardware=platform.platform())
        rows.append(row)
        if classification and seed == 1:
            try:
                clauses = clause_samples(model, x_train.shape[1])
                has_maccs = best["variant"].endswith("_maccs")
                has_descriptors = "rdkit2d" in best["variant"]
                descriptor_end = x_train.shape[1] - (167 if has_maccs else 0)
                names = arrays["descriptor_names"].tolist() if has_descriptors else []
                cuts = arrays["descriptor_cuts"] if has_descriptors else None

                def describe(bit, present):
                    if bit < best["bits"]:
                        return f"ECFP bit {bit} {'present' if present else 'absent'}"
                    if has_maccs and bit >= descriptor_end:
                        return (f"MACCS key {bit - descriptor_end} " +
                                ("present" if present else "absent"))
                    column = bit - best["bits"]
                    if "filtered" in best["variant"]:
                        column = int(arrays["descriptor_filtered_indices"][column])
                    index, threshold = divmod(column, 10)
                    sign = ">=" if present else "<"
                    return f"{names[index]} {sign} {cuts[threshold, index]:.5g}"

                for clause in clauses:
                    clause["readable_literals"] = (
                        [describe(bit, True) for bit in clause["present_bits"]] +
                        [describe(bit, False) for bit in clause["absent_bits"]])
                (args.output / f"{args.dataset}_clauses.json").write_text(
                    json.dumps(clauses, indent=2))
            except Exception as exc:
                row["clause_error"] = str(exc)
        (args.output / f"{args.dataset}_tm_runs.json").write_text(
            json.dumps(rows, indent=2) + "\n")
        print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
