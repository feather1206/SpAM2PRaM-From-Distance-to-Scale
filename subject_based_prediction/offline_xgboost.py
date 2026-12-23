"""Single-predictor squared-error boosting used in the XGBoost sensitivity analysis."""

import numpy as np


def predict_boosting_prefixes(X_train, y_train, X_test, rounds, learning_rate, max_depth):
    """Return predictions at the requested rounds of the same boosting fit.

    This implements the one-feature histogram case with no missing values,
    fewer than 256 distinct training distances, L2 leaf regularization of 1,
    and no row or column subsampling. It is specific to the settings used in
    this study. Feature values and predictions use float32 as in XGBoost.
    """
    train = np.asarray(X_train, dtype=np.float32)
    test = np.asarray(X_test, dtype=np.float32)
    target = np.asarray(y_train, dtype=np.float32)
    if train.ndim != 2 or test.ndim != 2 or train.shape[1] != 1 or test.shape[1] != 1:
        raise ValueError("The offline XGBoost analysis requires one SpAM predictor.")
    if not all(np.isfinite(a).all() for a in (train, test, target)):
        raise ValueError("The offline XGBoost analysis requires finite distances and ratings.")

    levels, train_codes = np.unique(train[:, 0], return_inverse=True)
    if len(levels) >= 256:
        raise ValueError("Use --xgboost-backend native for 256 or more distinct training distances.")
    categories, target_codes = np.unique(target, return_inverse=True)
    frequencies = np.zeros((len(levels), len(categories)), dtype=np.float64)
    np.add.at(frequencies, (train_codes, target_codes), 1)
    n_train = len(levels)
    n_test = len(test)
    test_order = np.argsort(test[:, 0], kind="stable")
    test_boundaries = np.searchsorted(test[test_order, 0], levels, side="left")

    base_score = np.float32(target.mean(dtype=np.float64))
    train_predictions = np.full(n_train, base_score, dtype=np.float32)
    test_predictions = np.full(n_test, base_score, dtype=np.float32)
    hessians = np.r_[0.0, np.cumsum(frequencies.sum(axis=1))]
    gradients = np.zeros(n_train + 1, dtype=np.float64)
    rate = np.float32(learning_rate)

    def grow_tree(first, last, test_first, test_last, depth):
        g = gradients[last] - gradients[first]
        h = hessians[last] - hessians[first]
        split = None
        if depth < max_depth and last - first > 1:
            left_grad = gradients[first + 1:last] - gradients[first]
            left_hess = hessians[first + 1:last] - hessians[first]
            gains = (
                left_grad ** 2 / (left_hess + 1)
                + (g - left_grad) ** 2 / (h - left_hess + 1)
                - g ** 2 / (h + 1)
            ).astype(np.float32)
            best = np.argmax(gains)
            if gains[best] > 1e-6:
                split = first + 1 + best

        if split is None:
            weight = np.float32(-g / (h + 1)) * rate
            train_predictions[first:last] += weight
            test_predictions[test_first:test_last] += weight
        else:
            boundary = test_boundaries[split]
            grow_tree(first, split, test_first, boundary, depth + 1)
            grow_tree(split, last, boundary, test_last, depth + 1)

    requested = set(rounds)
    for round_number in range(1, max(requested) + 1):
        residuals = train_predictions[:, None] - categories
        np.cumsum((residuals * frequencies).sum(axis=1), out=gradients[1:])
        grow_tree(0, n_train, 0, n_test, 0)
        if round_number in requested:
            predictions = np.empty(n_test, dtype=np.float32)
            predictions[test_order] = test_predictions
            yield round_number, predictions
