"""Evaluation metrics of the released code (``main_test.mainqmf``), with explicit class labels 1..K.

Released formulas (main_test.py lines 123-129), on ground-truth labels ``y`` and predictions ``p`` (both 1..K):
  OA        = accuracy_score(y, p)
  cm        = confusion_matrix(y, p)                    -> here: labels=1..K explicitly (Phase 4A decision 3)
  per-class = diag(cm) / cm.sum(axis=1)                 (recall / producer's accuracy; "user_accuracy" in the code)
  AA        = mean(per-class)
  Kappa     = cohen_kappa_score(y, p)                   (reported x100 when compared with the paper)

With every class present in ``y`` (true for all fixed test sets), explicit labels give exactly the released values;
an absent expected class raises ``ValueError`` instead of producing an invalid (NaN) metric. Predictions outside 1..K
also raise. ``numpy_metrics`` is an independent implementation used only to cross-check.
"""
import numpy as np
from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix


def _check(y_true, y_pred, num_classes):
    y_true = np.asarray(y_true).astype(np.int64).ravel()
    y_pred = np.asarray(y_pred).astype(np.int64).ravel()
    if y_true.shape != y_pred.shape or y_true.size == 0:
        raise ValueError("y_true and y_pred must be non-empty and of equal length")
    labels = np.arange(1, num_classes + 1)
    present = np.isin(labels, y_true)
    if not present.all():
        raise ValueError(f"expected classes absent from y_true: {labels[~present].tolist()}")
    if y_true.min() < 1 or y_true.max() > num_classes or y_pred.min() < 1 or y_pred.max() > num_classes:
        raise ValueError(f"labels/predictions must lie in 1..{num_classes}")
    return y_true, y_pred, labels


def classification_metrics(y_true, y_pred, num_classes):
    y_true, y_pred, labels = _check(y_true, y_pred, num_classes)
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    per_class = np.diag(cm) / np.sum(cm, axis=1)
    return {
        "OA": float(accuracy_score(y_true, y_pred)),
        "AA": float(np.mean(per_class)),
        "Kappa": float(cohen_kappa_score(y_true, y_pred)),
        "per_class_accuracy": [float(x) for x in per_class],
        "confusion_matrix": cm.astype(int).tolist(),
        "n": int(y_true.size),
        "labels": labels.tolist(),
    }


def numpy_metrics(y_true, y_pred, num_classes):
    """Independent implementation (cross-check only)."""
    y_true, y_pred, labels = _check(y_true, y_pred, num_classes)
    K = num_classes
    cm = np.zeros((K, K), dtype=np.int64)
    np.add.at(cm, (y_true - 1, y_pred - 1), 1)
    n = cm.sum()
    po = np.trace(cm) / n
    pe = float((cm.sum(1) * cm.sum(0)).sum()) / float(n * n)
    per_class = np.diag(cm) / cm.sum(1)
    return {"OA": float(po), "AA": float(per_class.mean()), "Kappa": float((po - pe) / (1 - pe)),
            "per_class_accuracy": [float(x) for x in per_class], "confusion_matrix": cm.tolist(), "n": int(n),
            "labels": labels.tolist()}


def to_paper_units(m):
    """Percentages (OA, AA, per-class) and Kappa x100, as reported in the paper's tables."""
    return {"OA": 100 * m["OA"], "AA": 100 * m["AA"], "Kappa_x100": 100 * m["Kappa"],
            "per_class_accuracy": [100 * x for x in m["per_class_accuracy"]]}
