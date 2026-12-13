"""TDC ADMET group benchmark; validation selects settings, test stays held out."""

from __future__ import annotations

import argparse
import json
import pickle
import platform
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, mean_absolute_error, roc_auc_score
from scipy.stats import spearmanr


# TDC's published task/metric assignments, not inferred from test labels.
METRICS = {
    "caco2_wang": "mae", "bioavailability_ma": "auroc",
    "lipophilicity_astrazeneca": "mae", "solubility_aqsoldb": "mae",
    "hia_hou": "auroc", "pgp_broccatelli": "auroc",
    "bbb_martins": "auroc", "ppbr_az": "mae", "vdss_lombardo": "spearman",
    "cyp2c9_veith": "auprc", "cyp2d6_veith": "auprc",
    "cyp3a4_veith": "auprc",
    "cyp2c9_substrate_carbonmangels": "auprc",
    "cyp2d6_substrate_carbonmangels": "auprc",
    "cyp3a4_substrate_carbonmangels": "auroc",
    "half_life_obach": "spearman", "clearance_hepatocyte_az": "spearman",
    "clearance_microsome_az": "spearman", "ld50_zhu": "mae",
    "herg": "auroc", "ames": "auroc", "dili": "auroc",
}
SEEDS = (1, 2, 3, 4, 5)


def feature_matrix(frame, radius: int, bits: int) -> np.ndarray:
    """Replicate TM-QSAR's RDKit Morgan bit-vector protocol, without label fitting."""
    from rdkit import Chem, DataStructs
    from rdkit.Chem import rdFingerprintGenerator

    generator = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=bits)
    output = np.empty((len(frame), bits), dtype=np.uint32)
    for i, smiles in enumerate(frame["Drug"]):
        molecule = Chem.MolFromSmiles(str(smiles))
        if molecule is None:
            raise ValueError(f"Invalid SMILES at input row {i}: {smiles!r}")
        DataStructs.ConvertToNumpyArray(generator.GetFingerprint(molecule), output[i])
    return output


def maccs_matrix(frame) -> np.ndarray:
    """RDKit's 167-bit MACCS keys, including its unused zero-index bit."""
    from rdkit import Chem, DataStructs
    from rdkit.Chem import MACCSkeys

    output = np.empty((len(frame), 167), dtype=np.uint32)
    for i, smiles in enumerate(frame["Drug"]):
        molecule = Chem.MolFromSmiles(str(smiles))
        if molecule is None:
            raise ValueError(f"Invalid SMILES at input row {i}: {smiles!r}")
        DataStructs.ConvertToNumpyArray(MACCSkeys.GenMACCSKeys(molecule), output[i])
    return output


def feature_variants(fingerprints, descriptors, filtered, maccs=None):
    """Keep feature blocks in a fixed order for reproducible clause decoding."""
    def join(left, right):
        return tuple(np.concatenate((a, b), axis=1) for a, b in zip(left, right))

    variants = {
        "ecfp": fingerprints,
        "ecfp_rdkit2d": join(fingerprints, descriptors),
        "ecfp_rdkit2d_filtered": join(fingerprints, filtered),
    }
    if maccs is not None:
        variants["ecfp_maccs"] = join(fingerprints, maccs)
        variants["ecfp_rdkit2d_filtered_maccs"] = join(
            variants["ecfp_rdkit2d_filtered"], maccs)
    return variants


def descriptor_matrices(train, valid, test):
    """RDKit2D -> binary quantile thresholds fitted on train only (TM-QSAR style)."""
    from rdkit import Chem
    from rdkit.Chem import Descriptors

    frames = (train, valid, test)
    values = []
    names = None
    for frame in frames:
        rows = []
        for smiles in frame["Drug"]:
            molecule = Chem.MolFromSmiles(str(smiles))
            if molecule is None:
                raise ValueError(f"Invalid SMILES: {smiles!r}")
            descriptors = Descriptors.CalcMolDescriptors(molecule)
            if names is None:
                names = list(descriptors)
            rows.append([descriptors[name] for name in names])
        values.append(np.asarray(rows, dtype=float))
    train_values = values[0]
    train_values[~np.isfinite(train_values)] = np.nan
    medians = np.nanmedian(train_values, axis=0)
    medians[~np.isfinite(medians)] = 0
    cuts = np.nanquantile(train_values, np.linspace(0, 1, 12)[1:-1], axis=0)
    cuts = np.where(np.isfinite(cuts), cuts, medians)
    encoded = []
    for array in values:
        array = np.where(np.isfinite(array), array, medians)
        encoded.append(np.ascontiguousarray(
            (array[:, :, None] >= cuts.T[None, :, :]).reshape(len(array), -1),
            dtype=np.uint32))
    return encoded, names, cuts


def score(metric: str, truth, prediction) -> float:
    if metric == "mae":
        return float(mean_absolute_error(truth, prediction))
    if metric == "spearman":
        return float(spearmanr(truth, prediction).statistic)
    if metric == "auprc":
        return float(average_precision_score(truth, prediction))
    return float(roc_auc_score(truth, prediction))


def better(metric: str, candidate: float, incumbent: float) -> bool:
    return candidate < incumbent if metric == "mae" else candidate > incumbent


def make_model(kind: str, classification: bool, parameters: dict, seed: int, backend: str):
    if kind == "tm":
        from tmu.models.classification.vanilla_classifier import TMClassifier
        from tmu.models.regression.vanilla_regressor import TMRegressor

        shared = dict(number_of_clauses=parameters["clauses"], T=parameters["T"],
                      s=parameters["s"], platform=backend, seed=seed,
                      max_included_literals=parameters.get("max_literals", 32))
        if classification:
            return TMClassifier(**shared, fuzzy_pattern=(backend != "CPU"),
                                literal_failures=parameters.get("literal_failures", 2),
                                train_batch=32)
        return TMRegressor(**shared, batch_size=32, loss_guided=True,
                           loss="mse", learning_rate=0.05, feedback_rate=4.0)
    if kind == "rf":
        from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
        cls = RandomForestClassifier if classification else RandomForestRegressor
        return cls(n_estimators=parameters["trees"], max_features="sqrt",
                   min_samples_leaf=parameters["leaf"], n_jobs=1, random_state=seed)
    if kind == "xgb":
        from xgboost import XGBClassifier, XGBRegressor
        cls = XGBClassifier if classification else XGBRegressor
        return cls(n_estimators=parameters["trees"], max_depth=parameters["depth"],
                   learning_rate=0.05, tree_method="hist", n_jobs=1, random_state=seed)
    if kind == "lgbm":
        from lightgbm import LGBMClassifier, LGBMRegressor
        cls = LGBMClassifier if classification else LGBMRegressor
        return cls(n_estimators=parameters["trees"], num_leaves=parameters["leaves"],
                   learning_rate=0.05, verbosity=-1, n_jobs=1, random_state=seed)
    raise ValueError(kind)


def candidates(kind: str, quick: bool):
    if kind == "tm":
        configs = [dict(clauses=c, T=t, s=s, epochs=15, max_literals=32,
                        literal_failures=2)
                   for c in (100, 400) for t in (50, 200) for s in (3.0, 10.0)]
    elif kind == "rf":
        configs = [dict(trees=300, leaf=leaf) for leaf in (1, 3)]
    elif kind == "xgb":
        configs = [dict(trees=300, depth=depth) for depth in (3, 6)]
    else:
        configs = [dict(trees=300, leaves=leaves) for leaves in (15, 31)]
    return configs[:1] if quick else configs


def fit_predict(model, kind, classification, x_train, y_train, x_predict, epochs):
    if kind == "tm":
        if classification:
            y_train = np.ascontiguousarray(y_train, dtype=np.uint32)
        for _ in range(epochs):
            model.fit(x_train, y_train)
        if classification:
            _, votes = model.predict(x_predict, return_class_sums=True)
            return np.asarray(votes[:, 1] - votes[:, 0], dtype=float)
        return np.asarray(model.predict(x_predict), dtype=float).reshape(-1)
    model.fit(x_train, y_train)
    if classification:
        return np.asarray(model.predict_proba(x_predict)[:, 1], dtype=float)
    return np.asarray(model.predict(x_predict), dtype=float).reshape(-1)


def predict(model, kind, classification, features):
    if kind == "tm" and classification:
        _, votes = model.predict(features, return_class_sums=True)
        return np.asarray(votes[:, 1] - votes[:, 0], dtype=float)
    if classification:
        return np.asarray(model.predict_proba(features)[:, 1], dtype=float)
    return np.asarray(model.predict(features), dtype=float).reshape(-1)


def clause_samples(model, bits: int, limit: int = 4):
    """Export literal bit indices; bits are hashes, so no unique motif is claimed."""
    rows = []
    for clause in range(min(limit, model.number_of_clauses)):
        for polarity in (0, 1):
            positive, negative = [], []
            for bit in range(bits):
                if model.get_ta_action(clause, bit, the_class=1, polarity=polarity):
                    positive.append(bit)
                if model.get_ta_action(clause, bits + bit, the_class=1, polarity=polarity):
                    negative.append(bit)
            if positive or negative:
                rows.append(dict(clause=clause, polarity=polarity,
                                 present_bits=positive, absent_bits=negative))
    return rows


def run(args):
    from rdkit import rdBase
    from tdc.benchmark_group import admet_group

    args.output.mkdir(parents=True, exist_ok=True)
    group = admet_group(path=str(args.data))
    names = list(group.dataset_names) if args.datasets == ["all"] else args.datasets
    unknown = set(names) - set(group.dataset_names)
    if unknown:
        raise ValueError(f"Unknown TDC datasets: {sorted(unknown)}")
    rows = []
    for name in names:
        metric = METRICS[name.lower()]
        classification = metric in ("auroc", "auprc")
        benchmark = group.get(name)
        canonical = benchmark["name"]
        test = benchmark["test"]
        for kind in args.models:
            predictions = []
            model_rows = []
            for seed in SEEDS[:args.seeds]:
                train, valid = group.get_train_valid_split(
                    benchmark=canonical, split_type="default", seed=seed)
                best = None
                best_arrays = None
                supplements, descriptor_names, descriptor_cuts = descriptor_matrices(train, valid, test)
                variable_columns = np.flatnonzero(np.any(supplements[0] != supplements[0][0], axis=0))
                filtered = tuple(matrix[:, variable_columns] for matrix in supplements)
                maccs = (tuple(maccs_matrix(frame) for frame in (train, valid, test))
                         if args.include_maccs else None)
                for radius in (2, 3) if not args.quick else (2,):
                    for bits in (1024, 2048) if not args.quick else (2048,):
                        fingerprint = (feature_matrix(train, radius, bits),
                                       feature_matrix(valid, radius, bits),
                                       feature_matrix(test, radius, bits))
                        for variant, matrices in feature_variants(
                                fingerprint, supplements, filtered, maccs).items():
                            x_train, x_valid, x_test = matrices
                            for params in candidates(kind, args.quick):
                                model = make_model(kind, classification, params, seed, args.backend)
                                started = time.perf_counter()
                                valid_pred = fit_predict(model, kind, classification,
                                                         x_train, train["Y"].to_numpy(),
                                                         x_valid, params.get("epochs", 1))
                                fit_seconds = time.perf_counter() - started
                                value = score(metric, valid["Y"].to_numpy(), valid_pred)
                                if not np.isfinite(value):
                                    continue
                                if best is None or better(metric, value, best["validation"]):
                                    best = dict(validation=value, radius=radius, bits=bits,
                                                variant=variant, params=params,
                                                fit_seconds=fit_seconds)
                                    best_arrays = (x_train, x_valid, x_test)
                if best is None:
                    raise RuntimeError(f"No valid candidate for {canonical} {kind} seed {seed}")
                x_train, x_valid, x_test = best_arrays
                x_final = (np.concatenate((x_train, x_valid), axis=0)
                           if args.refit_train_valid else x_train)
                y_final = (np.concatenate((train["Y"].to_numpy(),
                                           valid["Y"].to_numpy()))
                           if args.refit_train_valid else train["Y"].to_numpy())
                model = make_model(kind, classification, best["params"], seed, args.backend)
                started = time.perf_counter()
                fit_predict(model, kind, classification, x_final, y_final,
                            x_final[:1], best["params"].get("epochs", 1))
                train_seconds = time.perf_counter() - started
                started = time.perf_counter()
                test_pred = predict(model, kind, classification, x_test)
                infer_seconds = time.perf_counter() - started
                predictions.append({canonical: test_pred})
                try:
                    model_bytes = len(pickle.dumps(model))
                except Exception:
                    model_bytes = None
                entry = dict(dataset=canonical, metric=metric, model=kind, seed=seed,
                             validation=best["validation"], radius=best["radius"],
                             bits=best["bits"], variant=best["variant"],
                             input_features=x_train.shape[1], parameters=best["params"],
                             final_train_rows=len(x_final),
                             refit_train_valid=args.refit_train_valid,
                             train_seconds=train_seconds, infer_seconds=infer_seconds,
                             infer_rows=len(test), pickle_bytes=model_bytes,
                             hardware=platform.platform(), rdkit=rdBase.rdkitVersion)
                rows.append(entry)
                model_rows.append(entry)
                if kind == "tm" and classification and seed == 1:
                    try:
                        (args.output / f"{canonical}_clauses.json").write_text(
                            json.dumps(clause_samples(model, x_train.shape[1]), indent=2))
                    except Exception as exc:
                        entry["clause_error"] = str(exc)
                (args.output / f"{canonical}_{kind}_runs.json").write_text(
                    json.dumps(model_rows, indent=2) + "\n")
                print(json.dumps(entry), flush=True)
            result = (group.evaluate_many(predictions) if len(predictions) >= 5 else
                      {"diagnostic_per_seed": [group.evaluate(pred)
                                               for pred in predictions]})
            (args.output / f"{canonical}_{kind}_tdc.json").write_text(
                json.dumps(result, indent=2) + "\n")
            print("TDC", canonical, kind, result, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", default=["all"])
    parser.add_argument("--models", nargs="+", choices=("tm", "xgb", "rf", "lgbm"),
                        default=["tm", "xgb", "rf", "lgbm"])
    parser.add_argument("--seeds", type=int, choices=range(1, 6), default=5)
    parser.add_argument("--backend", choices=("TENSOR", "CPU"), default="TENSOR")
    parser.add_argument("--quick", action="store_true", help="one validation setting; diagnostic only")
    parser.add_argument("--include-maccs", action="store_true",
                        help="also search two MACCS-augmented feature variants")
    parser.add_argument("--refit-train-valid", action="store_true",
                        help="after validation selection, train final model on train plus valid")
    parser.add_argument("--data", type=Path, default=Path("admet_benchmark/data"))
    parser.add_argument("--output", type=Path, default=Path("admet_benchmark/results"))
    run(parser.parse_args())
