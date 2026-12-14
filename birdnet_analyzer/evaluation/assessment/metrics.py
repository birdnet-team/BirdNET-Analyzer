"""Performance metrics (accuracy, precision, recall, F1, AP, AUROC) via scikit-learn.

Supports binary and multilabel classification with various averaging methods and
thresholds.
"""

from typing import Literal

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

# The 0/1 copies of scores and labels have a value per window and class, so they take
# one byte each instead of eight.
INDICATOR_DTYPE = np.int8


def _check_inputs(
    predictions: np.ndarray,
    labels: np.ndarray,
    threshold: float | None = None,
) -> None:
    """Validate the shared preconditions of every metric function.

    Args:
        predictions (np.ndarray): Model predictions as probabilities.
        labels (np.ndarray): True labels.
        threshold (Optional[float]): If given, must lie in [0, 1]. Pass None for
            threshold-independent metrics (AP, AUROC).

    Raises:
        ValueError: If the arrays are empty, mismatched in shape, or the threshold is
            out of range.
    """
    if predictions.size == 0 or labels.size == 0:
        raise ValueError("Predictions and labels must not be empty.")
    if predictions.shape != labels.shape:
        raise ValueError("Predictions and labels must have the same shape.")
    if threshold is not None and not 0 <= threshold <= 1:
        raise ValueError(f"Invalid threshold: {threshold}. Must be between 0 and 1.")


def calculate_accuracy(
    predictions: np.ndarray,
    labels: np.ndarray,
    task: Literal["binary", "multilabel"],
    num_classes: int,
    threshold: float,
    averaging_method: Literal["micro", "macro", "weighted", "none"] | None = "macro",
) -> np.ndarray:
    """
    Calculate accuracy for the given predictions and labels.

    Args:
        predictions (np.ndarray): Model predictions as probabilities.
        labels (np.ndarray): True labels.
        task (Literal["binary", "multilabel"]): Type of classification task.
        num_classes (int): Number of classes (only for multilabel tasks).
        threshold (float): Threshold to binarize probabilities.
        averaging_method (Optional[Literal["micro", "macro", "weighted", "none"]],
        optional):
            Averaging method to compute accuracy for multilabel tasks. Defaults to
            "macro".

    Returns:
        np.ndarray: Accuracy metric(s) based on the task and averaging method.

    Raises:
        ValueError: If inputs are invalid or unsupported task/averaging method is
            specified.
    """
    _check_inputs(predictions, labels, threshold)

    if task == "binary":
        y_pred = (predictions >= threshold).astype(INDICATOR_DTYPE)
        y_true = labels.astype(INDICATOR_DTYPE)
        acc = accuracy_score(y_true, y_pred)
        acc = np.array([acc])

    elif task == "multilabel":
        y_pred = (predictions >= threshold).astype(INDICATOR_DTYPE)
        y_true = labels.astype(INDICATOR_DTYPE)

        if averaging_method == "micro":
            correct = (y_pred == y_true).sum()
            total = y_true.size
            acc = correct / total if total > 0 else np.nan
            acc = np.array([acc])

        elif averaging_method == "macro":
            accuracies = [
                accuracy_score(y_true[:, i], y_pred[:, i]) for i in range(num_classes)
            ]
            acc = np.mean(accuracies)
            acc = np.array([acc])

        elif averaging_method == "weighted":
            accuracies, weights = [], []
            for i in range(num_classes):
                accuracies.append(accuracy_score(y_true[:, i], y_pred[:, i]))
                weights.append(np.sum(y_true[:, i]))
            acc = (
                np.average(accuracies, weights=weights)
                if sum(weights) > 0
                else np.array([0.0])
            )
            acc = np.array([acc])

        elif averaging_method in [None, "none"]:
            acc = np.array(
                [accuracy_score(y_true[:, i], y_pred[:, i]) for i in range(num_classes)]
            )

        else:
            raise ValueError(f"Invalid averaging method: {averaging_method}")
    else:
        raise ValueError(f"Unsupported task type: {task}")

    return acc


def calculate_recall(
    predictions: np.ndarray,
    labels: np.ndarray,
    task: Literal["binary", "multilabel"],
    threshold: float,
    averaging_method: Literal["binary", "micro", "macro", "weighted", "samples", "none"]
    | None = None,
) -> np.ndarray:
    """
    Calculate recall for the given predictions and labels.

    Args:
        predictions (np.ndarray): Model predictions as probabilities.
        labels (np.ndarray): True labels.
        task (Literal["binary", "multilabel"]): Type of classification task.
        threshold (float): Threshold to binarize probabilities.
        averaging_method (Optional[Literal["binary", "micro", "macro", "weighted",
        "samples", "none"]], optional):
            Averaging method for multilabel recall. Defaults to None.

    Returns:
        np.ndarray: Recall metric(s).

    Raises:
        ValueError: If inputs are invalid or unsupported task type is specified.
    """
    _check_inputs(predictions, labels, threshold)

    averaging = None if averaging_method == "none" else averaging_method

    if task == "binary":
        averaging = averaging or "binary"
        y_pred = (predictions >= threshold).astype(INDICATOR_DTYPE)
        y_true = labels.astype(INDICATOR_DTYPE)
        recall = recall_score(y_true, y_pred, average=averaging, zero_division=0)

    elif task == "multilabel":
        y_pred = (predictions >= threshold).astype(INDICATOR_DTYPE)
        y_true = labels.astype(INDICATOR_DTYPE)
        recall = recall_score(y_true, y_pred, average=averaging, zero_division=0)

    else:
        raise ValueError(f"Unsupported task type: {task}")

    if isinstance(recall, np.ndarray):
        return recall
    return np.array([recall])


def calculate_precision(
    predictions: np.ndarray,
    labels: np.ndarray,
    task: Literal["binary", "multilabel"],
    threshold: float,
    averaging_method: Literal["binary", "micro", "macro", "weighted", "samples", "none"]
    | None = None,
) -> np.ndarray:
    """
    Calculate precision for the given predictions and labels.

    Args:
        predictions (np.ndarray): Model predictions as probabilities.
        labels (np.ndarray): True labels.
        task (Literal["binary", "multilabel"]): Type of classification task.
        threshold (float): Threshold to binarize probabilities.
        averaging_method (Optional[Literal["binary", "micro", "macro", "weighted",
        "samples", "none"]], optional):
            Averaging method for multilabel precision. Defaults to None.

    Returns:
        np.ndarray: Precision metric(s).

    Raises:
        ValueError: If inputs are invalid or unsupported task type is specified.
    """
    _check_inputs(predictions, labels, threshold)

    averaging = None if averaging_method == "none" else averaging_method

    if task == "binary":
        averaging = averaging or "binary"
        y_pred = (predictions >= threshold).astype(INDICATOR_DTYPE)
        y_true = labels.astype(INDICATOR_DTYPE)
        precision = precision_score(y_true, y_pred, average=averaging, zero_division=0)

    elif task == "multilabel":
        y_pred = (predictions >= threshold).astype(INDICATOR_DTYPE)
        y_true = labels.astype(INDICATOR_DTYPE)
        precision = precision_score(y_true, y_pred, average=averaging, zero_division=0)

    else:
        raise ValueError(f"Unsupported task type: {task}")

    if isinstance(precision, np.ndarray):
        return precision
    return np.array([precision])


def calculate_f1_score(
    predictions: np.ndarray,
    labels: np.ndarray,
    task: Literal["binary", "multilabel"],
    threshold: float,
    averaging_method: Literal["binary", "micro", "macro", "weighted", "samples", "none"]
    | None = None,
) -> np.ndarray:
    """
    Calculate the F1 score for the given predictions and labels.

    Args:
        predictions (np.ndarray): Model predictions as probabilities.
        labels (np.ndarray): True labels.
        task (Literal["binary", "multilabel"]): Type of classification task.
        threshold (float): Threshold to binarize probabilities.
        averaging_method (Optional[Literal["binary", "micro", "macro", "weighted",
        "samples", "none"]], optional):
            Averaging method for multilabel F1 score. Defaults to None.

    Returns:
        np.ndarray: F1 score metric(s).

    Raises:
        ValueError: If inputs are invalid or unsupported task type is specified.
    """
    _check_inputs(predictions, labels, threshold)

    averaging = None if averaging_method == "none" else averaging_method

    if task == "binary":
        averaging = averaging or "binary"
        y_pred = (predictions >= threshold).astype(INDICATOR_DTYPE)
        y_true = labels.astype(INDICATOR_DTYPE)
        f1 = f1_score(y_true, y_pred, average=averaging, zero_division=0)

    elif task == "multilabel":
        y_pred = (predictions >= threshold).astype(INDICATOR_DTYPE)
        y_true = labels.astype(INDICATOR_DTYPE)
        f1 = f1_score(y_true, y_pred, average=averaging, zero_division=0)

    else:
        raise ValueError(f"Unsupported task type: {task}")

    if isinstance(f1, np.ndarray):
        return f1
    return np.array([f1])


def calculate_average_precision(
    predictions: np.ndarray,
    labels: np.ndarray,
    task: Literal["binary", "multilabel"],
    averaging_method: Literal["micro", "macro", "weighted", "samples", "none"]
    | None = None,
) -> np.ndarray:
    """
    Calculate the average precision (AP) for the given predictions and labels.

    Args:
        predictions (np.ndarray): Model predictions as probabilities.
        labels (np.ndarray): True labels.
        task (Literal["binary", "multilabel"]): Type of classification task.
        averaging_method (Optional[Literal["micro", "macro", "weighted", "samples",
        "none"]], optional):
            Averaging method for AP. Defaults to None.

    Returns:
        np.ndarray: Average precision metric(s).

    Raises:
        ValueError: If inputs are invalid or unsupported task type is specified.
    """
    _check_inputs(predictions, labels)

    averaging = None if averaging_method == "none" else averaging_method

    if task in ("binary", "multilabel"):
        y_true = labels.astype(INDICATOR_DTYPE)
        y_scores = predictions
        ap = average_precision_score(y_true, y_scores, average=averaging)

    else:
        raise ValueError(f"Unsupported task type for average precision: {task}")

    if isinstance(ap, np.ndarray):
        return ap
    return np.array([ap])


def calculate_auroc(
    predictions: np.ndarray,
    labels: np.ndarray,
    task: Literal["binary", "multilabel"],
    averaging_method: Literal["macro", "weighted", "samples", "none"] | None = "macro",
) -> np.ndarray:
    """
    Calculate the Area Under the Receiver Operating Characteristic curve (AUROC).

    Args:
        predictions (np.ndarray): Model predictions as probabilities.
        labels (np.ndarray): True labels.
        task (Literal["binary", "multilabel"]): Type of classification task.
        averaging_method (Optional[Literal["macro", "weighted", "samples", "none"]],
        optional):
            Averaging method for multilabel AUROC. Defaults to "macro".

    Returns:
        np.ndarray: AUROC metric(s).

    Raises:
        ValueError: If inputs are invalid or unsupported task type is specified.
    """
    _check_inputs(predictions, labels)

    if task not in ("binary", "multilabel"):
        raise ValueError(f"Unsupported task type: {task}")

    averaging = None if averaging_method == "none" else averaging_method
    y_true = labels.astype(INDICATOR_DTYPE)
    # Undefined for a class whose labels are all the same; scikit-learn warns there.
    undefined = y_true.min(axis=0) == y_true.max(axis=0)

    if task == "binary":
        auroc = np.nan if undefined.any() else roc_auc_score(y_true, predictions)
    elif averaging is None:
        auroc = np.array(
            [
                np.nan
                if undefined[i]
                else roc_auc_score(y_true[:, i], predictions[:, i])
                for i in range(y_true.shape[1])
            ]
        )
    else:
        auroc = (
            np.nan
            if undefined.any()
            else roc_auc_score(y_true, predictions, average=averaging)
        )

    return np.atleast_1d(auroc)


def _divided(numerator, denominator) -> np.ndarray:
    """``numerator / denominator``, 0 where the denominator is 0 (zero_division=0)."""
    numerator = np.asarray(numerator, dtype=float)
    denominator = np.asarray(denominator, dtype=float)

    return np.divide(
        numerator,
        denominator,
        out=np.zeros_like(numerator),
        where=denominator != 0,
    )


def _from_counts(metric_id: str, correct, detected, support, rows: int) -> np.ndarray:
    if metric_id == "precision":
        return _divided(correct, detected)
    if metric_id == "recall":
        return _divided(correct, support)
    if metric_id == "f1":
        return _divided(2.0 * np.asarray(correct), np.asarray(support + detected))
    if metric_id == "accuracy":
        return (rows - support - detected + 2 * correct) / rows

    raise ValueError(f"{metric_id!r} does not depend on a threshold.")


def threshold_metrics(
    predictions: np.ndarray,
    labels: np.ndarray,
    thresholds: np.ndarray,
    metric_ids: tuple[str, ...] | list[str],
    averaging: Literal["macro", "micro", "weighted"] | None,
) -> np.ndarray:
    """Accuracy, recall, precision and F1 at each of many thresholds.

    The values equal those of the ``calculate_*`` functions at each threshold with
    ``averaging_method=averaging``, but come from four counts per class instead of
    one scikit-learn call per threshold and metric.

    Args:
        predictions (np.ndarray): Model predictions as probabilities, one column per
            class.
        labels (np.ndarray): True labels.
        thresholds (np.ndarray): The thresholds to binarize the probabilities at.
        metric_ids: Any of ``"accuracy"``, ``"recall"``, ``"precision"``, ``"f1"``.
        averaging: How to combine the classes; None for one value per class.

    Returns:
        np.ndarray: The values by threshold, metric and class (one column if
            averaged).
    """
    _check_inputs(predictions, labels)

    positives = labels.astype(bool)
    rows, columns = positives.shape
    support = positives.sum(axis=0)
    values = []

    for threshold in thresholds:
        hits = predictions >= threshold
        detected = hits.sum(axis=0)
        correct = (hits & positives).sum(axis=0)
        row = []

        for metric_id in metric_ids:
            if averaging is None:
                row.append(_from_counts(metric_id, correct, detected, support, rows))
            elif averaging == "micro" and metric_id == "accuracy":
                cells = rows * columns
                matches = cells - support.sum() - detected.sum() + 2 * correct.sum()
                row.append(np.array([matches / cells]))
            elif averaging == "micro":
                totals = (correct.sum(), detected.sum(), support.sum())
                row.append(_from_counts(metric_id, *np.atleast_1d(*totals), rows))
            elif averaging in ("macro", "weighted"):
                per_class = _from_counts(metric_id, correct, detected, support, rows)
                weights = support if averaging == "weighted" else None
                row.append(np.array([np.average(per_class, weights=weights)]))
            else:
                raise ValueError(f"Invalid averaging method: {averaging}")

        values.append(row)

    return np.array(values, dtype=float)
