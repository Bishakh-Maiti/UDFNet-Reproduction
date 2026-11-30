"""Metric tests (Phase 4A Sec. 4 / Sec. 8 item 5)."""
import numpy as np
import pytest
from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix

from utils.metrics import classification_metrics, numpy_metrics, to_paper_units


def mainqmf_metrics(actual_flat, predicted_flat):
    """Transcription of UDFNet-Original/main_test.py lines 123-129 (implicit label set)."""
    cm = confusion_matrix(actual_flat, predicted_flat)
    oa = accuracy_score(actual_flat, predicted_flat)
    user_accuracy = np.diag(cm) / np.sum(cm, axis=1)
    aa = np.mean(user_accuracy)
    kappa = cohen_kappa_score(actual_flat, predicted_flat)
    return oa, aa, kappa, user_accuracy


@pytest.mark.parametrize("K", [6, 7, 8])
@pytest.mark.parametrize("acc", [0.3, 0.85, 0.99])
def test_sklearn_numpy_and_released_formulas_agree(K, acc):
    g = np.random.default_rng(K * 100 + int(acc * 100))
    y = g.integers(1, K + 1, 5000)
    y[:K] = np.arange(1, K + 1)                                   # every class present
    p = np.where(g.random(5000) < acc, y, g.integers(1, K + 1, 5000))
    a, b = classification_metrics(y, p, K), numpy_metrics(y, p, K)
    oa, aa, kappa, ua = mainqmf_metrics(y, p)
    for m in (a, b):
        assert np.isclose(m["OA"], oa, rtol=0, atol=1e-12) and np.isclose(m["AA"], aa, rtol=0, atol=1e-12)
        assert np.isclose(m["Kappa"], kappa, rtol=0, atol=1e-12)
        assert np.allclose(m["per_class_accuracy"], ua, rtol=0, atol=1e-12)
    assert a["confusion_matrix"] == b["confusion_matrix"]
    assert a["OA"] == oa and a["AA"] == aa and a["Kappa"] == kappa    # sklearn path: identical to released


def test_explicit_labels_keep_KxK_order_when_a_class_is_never_predicted():
    y = np.array([1, 2, 3, 3, 2, 1]); p = np.array([1, 1, 3, 3, 1, 1])  # class 2 never predicted
    m = classification_metrics(y, p, 3)
    assert np.array(m["confusion_matrix"]).shape == (3, 3)
    assert m["per_class_accuracy"] == [1.0, 0.0, 1.0]
    oa, aa, kappa, ua = mainqmf_metrics(y, p)
    assert np.isclose(m["AA"], aa) and np.allclose(m["per_class_accuracy"], ua)


def test_absent_class_and_out_of_range_raise():
    with pytest.raises(ValueError, match="absent"):
        classification_metrics([1, 1, 2], [1, 2, 2], 3)             # class 3 absent from y_true
    with pytest.raises(ValueError):
        classification_metrics([1, 2, 3], [1, 2, 4], 3)             # prediction outside 1..K
    with pytest.raises(ValueError):
        classification_metrics([0, 1, 2, 3], [1, 1, 2, 3], 3)       # background label must never be evaluated


def test_paper_units():
    m = classification_metrics([1, 2, 2, 1], [1, 2, 1, 1], 2)
    u = to_paper_units(m)
    assert u["OA"] == 75.0 and np.isclose(u["Kappa_x100"], 100 * m["Kappa"])
    assert u["per_class_accuracy"] == [100.0, 50.0]
