"""Tests de l'allocateur de Markowitz.

Markowitz est compare a un optimiseur generique de scipy (SLSQP) et au cas limite d'une
aversion au risque tres grande (portefeuille de variance minimale).
"""

import numpy as np
import pytest
from scipy.optimize import minimize

from quantlab.allocation.markowitz import Markowitz
from quantlab.models.base import Belief


def _slsqp_reference(f, d):
    """Minimise f sur le simplexe avec scipy (SLSQP), pour comparaison."""
    return minimize(f, np.ones(d) / d, method="SLSQP", bounds=[(0, None)] * d,
                    constraints=[{"type": "eq", "fun": lambda z: z.sum() - 1}], options={"ftol": 1e-15})


def test_markowitz_matches_slsqp():
    """La solution de HiGHS est au moins aussi bonne que celle de SLSQP."""
    rng = np.random.default_rng(1)
    X = rng.normal(0.002, 0.03, size=(100, 5))
    mu, cov = X.mean(0), np.cov(X.T)
    b = Belief.empirical(X, mu=mu, cov=cov)
    for nu in (5.0, 50.0):
        x = Markowitz(nu).allocate(b)
        f = lambda z: -mu @ z + nu / 2 * z @ cov @ z  # objectif de Markowitz
        assert f(x) <= _slsqp_reference(f, 5).fun + 1e-10
        assert x.min() >= 0 and x.sum() == pytest.approx(1.0)


def test_markowitz_huge_risk_aversion_is_min_variance():
    """Avec nu tres grand, on obtient le portefeuille de variance minimale (poids prop. a 1/variance)."""
    cov = np.diag([0.01, 0.04])  # 1/variance = (100, 25), donc x = (0.8, 0.2)
    b = Belief.empirical(np.zeros((3, 2)), mu=np.array([0.0, 0.05]), cov=cov)
    np.testing.assert_allclose(Markowitz(1e6).allocate(b), [0.8, 0.2], atol=1e-4)
