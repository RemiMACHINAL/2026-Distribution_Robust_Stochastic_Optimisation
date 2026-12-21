"""Tests des metriques de performance, sur des exemples calcules a la main."""

import numpy as np
import pandas as pd
import pytest

from quantlab.backtest.metrics.core import (annualized_mean, annualized_vol, empirical_cvar, max_drawdown,
                                            sharpe_ratio, summarize)


def test_mean_vol_sharpe_hand_computed():
    """Moyenne, volatilite et Sharpe annualises sur 4 rendements (moyenne 0.005)."""
    r = np.array([0.01, -0.01, 0.02, 0.00])
    assert annualized_mean(r, 52) == pytest.approx(0.005 * 52)
    sd = np.sqrt(((0.005) ** 2 + (0.015) ** 2 + (0.015) ** 2 + (0.005) ** 2) / 3)  # ecart-type, ddof = 1
    assert annualized_vol(r, 52) == pytest.approx(sd * np.sqrt(52))
    assert sharpe_ratio(r, 52) == pytest.approx(0.005 / sd * np.sqrt(52))
    assert sharpe_ratio(np.zeros(5)) == 0.0  # volatilite nulle : Sharpe fixe a 0


def test_empirical_cvar_hand_computed():
    """CVaR des pertes 1 a 5 a differents niveaux, y compris avec une fraction d'observation."""
    L = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    assert empirical_cvar(L, 0.2) == pytest.approx(5.0)  # pire 20 % = une seule perte
    assert empirical_cvar(L, 0.4) == pytest.approx(4.5)
    assert empirical_cvar(L, 0.3) == pytest.approx((5 * 0.2 + 4 * 0.1) / 0.3)  # la moitie de la perte 4
    assert empirical_cvar(L, 1.0) == pytest.approx(3.0)  # alpha = 1 : la moyenne


def test_max_drawdown_hand_computed():
    """Drawdown maximal sur trois petites series."""
    # valeur : 1.1, 0.55, 0.605 ; plus haut 1.1, creux 0.55 -> drawdown de 50 %
    assert max_drawdown(np.array([0.1, -0.5, 0.1])) == pytest.approx(0.5)
    assert max_drawdown(np.array([0.1, 0.1])) == pytest.approx(0.0)
    assert max_drawdown(np.array([-0.2])) == pytest.approx(0.2)  # perte des la 1re semaine


def test_summarize_turnover_excludes_initial_purchase():
    """Le turnover moyen ignore le premier rebalancement (achat initial depuis le cash)."""
    idx = pd.date_range("2020-01-03", periods=4, freq="W-FRI")
    ret = pd.DataFrame({"gross": [0.01, 0.0, 0.01, 0.0], "net": [0.01, 0.0, 0.01, 0.0],
                        "turnover": [1.0, 0.0, 0.4, 0.0], "cost": 0.0,
                        "rebalance": [True, False, True, False]}, index=idx)
    w = pd.DataFrame([[0.5, 0.5], [0.7, 0.3]], index=idx[[0, 2]], columns=["A", "B"])
    m = summarize(ret, w)
    assert m["avg_turnover"] == pytest.approx(0.4)
    assert m["avg_max_weight"] == pytest.approx(0.6)  # moyenne de 0.5 et 0.7
