"""Reproduce the model sensitivity analyses for Supplementary Tables S3–S5."""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from offline_xgboost import predict_boosting_prefixes


ROOT = Path(__file__).resolve().parent
ANALYSES = {
    "stimuli": ("stimulus_based_prediction", range(4, 9)),
    "participants": ("subject_based_prediction", range(4, 16)),
}
LASSO_ALPHAS = (0.001, 0.005, 0.01, 0.02, 0.1)
FOREST_COUNTS = (100, 200, 300, 500)
BOOSTING_GRID = (
    (0.025, 3, (100, 200, 400)),
    (0.05, 3, (100, 200, 400)),
    (0.10, 3, (100, 200, 400)),
    (0.05, 2, (200,)),
    (0.05, 4, (200,)),
)
BOOSTING_SPLIT_INTERVAL = 10
REFERENCE = "Ordered logit"


def model_predictions(model, trial, seed, xgboost_backend):
    X_train = trial["X_train"]
    y_train = trial["y_train"]
    X_test = trial["X_test"]
    for alpha in LASSO_ALPHAS:
        prediction = model.fit_lasso(X_train, y_train, alpha=alpha).predict(X_test)
        yield "Lasso", f"alpha={alpha:g}", alpha == 0.01, prediction

    # Earlier trees of the fitted forest have the same seeds as separate,
    # smaller forests fitted with the same repetition seed.
    forest = model.fit_randomforest(X_train, y_train, seed, n_estimators=FOREST_COUNTS[-1])
    X_forest = np.ascontiguousarray(X_test, dtype=np.float32)
    summed = np.zeros(len(X_forest))
    for i, tree in enumerate(forest.estimators_, start=1):
        summed += tree.predict(X_forest, check_input=False)
        if i in FOREST_COUNTS:
            yield "Random forest", f"trees={i}", i == 200, summed / i

    if seed % BOOSTING_SPLIT_INTERVAL != 0:
        return

    logit = model.fit_ordered_model(X_train, y_train)
    prediction = logit.model.predict(logit.params, X_test) @ trial["categories"]
    yield REFERENCE, "matched_splits", False, prediction

    for rate, depth, checkpoints in BOOSTING_GRID:
        if xgboost_backend == "offline":
            predictions = predict_boosting_prefixes(X_train, y_train, X_test, checkpoints, rate, depth)
        else:
            booster = model.fit_xgboost(
                X_train, y_train, seed, n_estimators=checkpoints[-1], learning_rate=rate, max_depth=depth
            )
            predictions = ((n, booster.predict(X_test, iteration_range=(0, n))) for n in checkpoints)
        for n, prediction in predictions:
            setting = f"rounds={n}; rate={rate:g}; depth={depth}"
            yield "XGBoost", setting, (n, rate, depth) == (200, 0.05, 3), prediction


def evaluate(model, split_data, pram, analysis, train_sizes, repeats, xgboost_backend):
    rows = []
    for size in train_sizes:
        print(f"{analysis}: training size {size}", flush=True)
        for seed in range(repeats):
            trial = model.prepare_trial(split_data, pram, size, seed)
            if trial is None or trial["X_test"].empty:
                raise ValueError(f"Invalid {analysis} split at training size {size}, repetition {seed}.")
            for method, setting, is_main, prediction in model_predictions(model, trial, seed, xgboost_backend):
                error = np.asarray(prediction) - np.asarray(trial["y_true"], dtype=float)
                if not np.isfinite(error).all():
                    raise ValueError(f"Non-finite prediction for {method}, training size {size}, repetition {seed}.")
                backend = xgboost_backend if method == "XGBoost" else "package"
                rows.append((analysis, size, seed, method, setting, is_main, backend,
                             np.sqrt(np.mean(error ** 2)), np.mean(np.abs(error))))
            if (seed + 1) % 50 == 0 or seed + 1 == repeats:
                print(f"  {seed + 1}/{repeats} repetitions", flush=True)
    return pd.DataFrame(rows, columns=[
        "analysis", "training_size", "trial", "model", "configuration",
        "main_configuration", "backend", "rmse", "mae",
    ])


def summarize(trials):
    group = ["analysis", "training_size", "model"]
    summary = trials.groupby(
        group + ["configuration", "main_configuration", "backend"], as_index=False, sort=False
    ).agg(
        n_trials=("trial", "size"),
        rmse_mean=("rmse", "mean"),
        rmse_sd=("rmse", "std"),
        mae_mean=("mae", "mean"),
        mae_sd=("mae", "std"),
    )
    main = summary.loc[summary.main_configuration, group + ["rmse_mean", "mae_mean"]]
    main = main.rename(columns={"rmse_mean": "main_rmse", "mae_mean": "main_mae"})
    summary = summary.merge(main, on=group, how="left", validate="many_to_one")
    summary["rmse_change_from_main"] = summary.rmse_mean - summary.pop("main_rmse")
    summary["mae_change_from_main"] = summary.mae_mean - summary.pop("main_mae")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("analysis", choices=ANALYSES)
    parser.add_argument("--pram-dir", type=Path, help="Folder containing the original PRaM CSVs.")
    parser.add_argument("--spam-dir", type=Path, help="Folder containing the original SpAM CSVs.")
    parser.add_argument("--output-dir", type=Path, help="Directory for both sensitivity CSVs.")
    parser.add_argument("--train-sizes", nargs="+", type=int, help="Override the paper's training sizes.")
    parser.add_argument("--trials", type=int, default=500, help="Number of original repetition indices to process (default: 500).")
    parser.add_argument("--xgboost-backend", choices=("offline", "native"), default="offline",
                        help="Use the study's single-predictor implementation or fit the XGBoost package directly.")
    args = parser.parse_args()
    if args.trials < 1:
        parser.error("--trials must be positive.")
    folder, defaults = ANALYSES[args.analysis]
    train_sizes = args.train_sizes or defaults
    if len(set(train_sizes)) != len(train_sizes) or min(train_sizes) < 2:
        parser.error("Training sizes must be distinct integers of at least 2.")
    project = ROOT / folder
    pram_dir = args.pram_dir or project / "PRaM_data"
    spam_dir = args.spam_dir or project / "SpAM_data"
    for directory in (pram_dir, spam_dir):
        if not directory.is_dir() or not any(directory.glob("*.csv")):
            parser.error(f"No CSV inputs found in {directory}. Use --pram-dir and --spam-dir to point to the data.")

    # The original workflows use local imports such as model and pipeline.
    # This CLI selects one workflow per process.
    sys.path.insert(0, str(project))
    import model
    from pipeline import load_dataset

    pram, spam = load_dataset(pram_dir, spam_dir)
    trials = evaluate(model, spam, pram, args.analysis, train_sizes, args.trials, args.xgboost_backend)
    output = args.output_dir or project / "results"
    output.mkdir(parents=True, exist_ok=True)
    trials.to_csv(output / f"{args.analysis}_sensitivity_trials.csv", index=False, encoding="utf-8-sig")
    summarize(trials).to_csv(output / f"{args.analysis}_sensitivity_summary.csv", index=False, encoding="utf-8-sig")
    print(f"Sensitivity results saved to {output}")


if __name__ == "__main__":
    main()
