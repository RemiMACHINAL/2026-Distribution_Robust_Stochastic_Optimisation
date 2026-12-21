"""Tests des estimateurs contextuels kNN et Nadaraya-Watson (definition des poids, standardisation)."""

import numpy as np
import pandas as pd
import pytest

from quantlab.allocation.cvar_dro import CVaRDRO
from quantlab.data.views import MarketData
from quantlab.models.contextual import KNNEstimator, kernel_weights, knn_weights, standardize
from quantlab.models.empirical import EmpiricalEstimator


def test_knn_weights_hand_case():
    """Les 2 plus proches (distances 0.1 et 0.3) recoivent 1/2 ; avec k = n, poids uniformes."""
    d = np.array([0.5, 0.1, 0.9, 0.3, 0.7])
    np.testing.assert_allclose(knn_weights(d, 2), [0, 0.5, 0, 0.5, 0])
    np.testing.assert_allclose(knn_weights(d, 5), 0.2)


def test_knn_weights_ties_follow_report_definition():
    """Avec un ex aequo en 2e position et k = 2, il y a 3 voisins de poids 1/3."""
    w = knn_weights(np.array([0.1, 0.4, 0.4, 0.9]), 2)
    np.testing.assert_allclose(w, [1 / 3, 1 / 3, 1 / 3, 0])


def test_kernel_weights_hand_case():
    """Poids de Nadaraya-Watson proportionnels a exp(-d^2 / 2) pour h = 1."""
    d = np.array([0.0, 0.5, 2.0])
    K = np.exp(-0.5 * d**2)
    np.testing.assert_allclose(kernel_weights(d, h=1.0), K / K.sum())


def test_standardize_uses_window_only():
    """Moyenne et ecart-type viennent des gammas seuls ; variable constante : ecart-type 1."""
    g = np.array([[1.0, 10.0], [3.0, 10.0]])
    z, zb = standardize(g, np.array([5.0, 11.0]))
    np.testing.assert_allclose(z[:, 0], [-1, 1])
    np.testing.assert_allclose(zb, [3.0, 1.0])


def _view(T=120):
    """Vue de 52 semaines avec rendements (3 actifs) et contextes (2 variables) simules."""
    rng = np.random.default_rng(0)
    idx = pd.date_range("2015-01-02", periods=T, freq="W-FRI")
    R = pd.DataFrame(rng.normal(0.001, 0.02, (T, 3)), index=idx, columns=list("ABC"))
    F = pd.DataFrame(rng.normal(size=(T, 2)), index=idx, columns=["f1", "f2"])
    return MarketData(R, F).view(until=pd.Timestamp("2016-12-30"), window=52)


def test_knn_full_neighbourhood_equals_empirical():
    """kNN avec k = n redonne la loi empirique, et donc la meme solution DRO."""
    view = _view()
    b_knn = KNNEstimator(k_frac=1.0).predict(view)
    b_emp = EmpiricalEstimator().predict(view)
    np.testing.assert_allclose(b_knn.xi, b_emp.xi)
    np.testing.assert_allclose(b_knn.w, b_emp.w)
    assert CVaRDRO(1e-3).solve(b_knn).objective == pytest.approx(CVaRDRO(1e-3).solve(b_emp).objective, abs=1e-12)
