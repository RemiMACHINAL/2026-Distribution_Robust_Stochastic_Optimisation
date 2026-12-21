"""Tests du backtest walk-forward : derive buy-and-hold, dates de decision et couts."""

import numpy as np
import pandas as pd
import pytest

from quantlab.allocation.equal_weight import EqualWeight
from quantlab.backtest.engine import decision_dates, run_backtest
from quantlab.data.views import MarketData
from quantlab.models.empirical import EmpiricalEstimator
from quantlab.portfolio.drift import buy_and_hold
from quantlab.strategies.composed import ComposedStrategy


def test_buy_and_hold_hand_computed():
    """Derive des poids sur deux semaines, calculee a la main."""
    # w = (0.5, 0.5) ; semaine 1 : xi = (0.10, -0.10) donc r = 0 et w devient (0.55, 0.45)
    # semaine 2 : xi = (0, 0.10) donc r = 0.045
    r, w_end = buy_and_hold(np.array([0.5, 0.5]), np.array([[0.10, -0.10], [0.0, 0.10]]))
    np.testing.assert_allclose(r, [0.0, 0.045])
    np.testing.assert_allclose(w_end, np.array([0.55, 0.495]) / 1.045)


def _data(T=40, d=3):
    """MarketData simule de T semaines pour d actifs."""
    rng = np.random.default_rng(0)
    idx = pd.date_range("2020-01-03", periods=T, freq="W-FRI")
    return MarketData(pd.DataFrame(rng.normal(0.001, 0.02, (T, d)), index=idx, columns=list("ABC")[:d]))


def _ew():
    """Strategie equipondere."""
    return ComposedStrategy(EmpiricalEstimator(), EqualWeight())


def test_backtest_equal_weight_matches_manual_computation():
    """Le backtest de l'equipondere redonne le calcul fait a la main avec buy_and_hold."""
    data = _data()
    res = run_backtest(_ew(), data, window=10, rebalance_every=8)
    R = data.returns.to_numpy()
    # decisions aux positions 9, 17, 25, 33 ; semaines de test de la position 10 a 39
    expected = np.concatenate([buy_and_hold(np.full(3, 1 / 3), R[a + 1:b + 1])[0]
                               for a, b in [(9, 17), (17, 25), (25, 33), (33, 39)]])
    np.testing.assert_allclose(res.returns["gross"].to_numpy(), expected)
    assert list(res.weights.index) == list(data.dates[[9, 17, 25, 33]])
    assert res.returns.index[0] == data.dates[10] and res.returns.index[-1] == data.dates[-1]
    # turnover de 1 au depart (achat depuis le cash)
    assert res.returns["turnover"].iloc[0] == pytest.approx(1.0)
    assert (res.returns["net"] == res.returns["gross"]).all()  # couts nuls par defaut


def test_decision_dates():
    """Une decision toutes les 8 semaines ; la derniere date n'est jamais une decision."""
    dates = pd.date_range("2020-01-03", periods=30, freq="W-FRI")
    assert list(decision_dates(dates, window=5, rebalance_every=8)) == [dates[4], dates[12], dates[20], dates[28]]
    d = decision_dates(dates, window=1, rebalance_every=1)
    assert dates[-1] not in d and len(d) == 29


def test_first_decision_aligns_test_period_across_windows():
    """Avec first_decision, toutes les fenetres ont les memes dates de decision."""
    dates = _data(T=60).dates
    t0 = dates[30]
    dd = {N: decision_dates(dates, N, 8, first_decision=t0) for N in (10, 20, 31)}
    assert dd[10].equals(dd[20]) and dd[20].equals(dd[31])
    assert dd[10][0] == t0
    with pytest.raises(ValueError):  # pas assez d'historique avant t0 pour N = 40
        decision_dates(dates, 40, 8, first_decision=t0)
