"""Tests de l'estimateur des moments avec shrinkage (Ledoit-Wolf et moyenne retrecie)."""

import numpy as np
import pytest

from quantlab.data.views import MarketData
from quantlab.models.shrinkage import ShrinkageMomentsEstimator, ledoit_wolf_cov


def test_ledoit_wolf_is_convex_combination_and_pd():
    """La covariance est un melange de S et de la cible m * I, et elle est definie positive.

    Ici T = 30 observations seulement pour d = 10 actifs : la covariance empirique seule est peu fiable.
    """
    rng = np.random.default_rng(0)
    X = rng.normal(size=(30, 10)) * 0.02
    cov, delta = ledoit_wolf_cov(X)
    Xc = X - X.mean(0)
    S = Xc.T @ Xc / 30
    m = np.trace(S) / 10
    assert 0 <= delta <= 1
    np.testing.assert_allclose(cov, delta * m * np.eye(10) + (1 - delta) * S)
    assert np.linalg.eigvalsh(cov).min() > 0  # toutes les valeurs propres sont positives


def test_shrinkage_estimator_moments(weekly_returns):
    """mu_shrinkage = 1 : tous les actifs ont la moyenne commune ; = 0 : moyennes empiriques."""
    view = MarketData(weekly_returns).view(until=weekly_returns.index[100], window=52)
    b = ShrinkageMomentsEstimator(mu_shrinkage=1.0).predict(view)
    np.testing.assert_allclose(b.mu, view.returns_array().mean())
    b0 = ShrinkageMomentsEstimator(mu_shrinkage=0.0).predict(view)
    np.testing.assert_allclose(b0.mu, view.returns_array().mean(0))
    with pytest.raises(ValueError):
        ShrinkageMomentsEstimator(1.5)
