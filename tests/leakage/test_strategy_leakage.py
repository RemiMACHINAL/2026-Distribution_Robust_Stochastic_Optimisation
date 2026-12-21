"""Tests anti-fuite des strategies sans contexte : les decisions a la date t_d ne dependent
pas des donnees posterieures a t_d (on coupe ou on perturbe le futur et rien ne doit changer)."""

import numpy as np
import pandas as pd
import pytest

from quantlab.allocation.cvar_dro import CVaRDRO, CVaRSAA
from quantlab.allocation.equal_weight import EqualWeight
from quantlab.allocation.markowitz import Markowitz
from quantlab.backtest.engine import run_backtest
from quantlab.data.views import MarketData
from quantlab.experiments.calibration import CalibratedStrategy
from quantlab.models.empirical import EmpiricalEstimator
from quantlab.models.shrinkage import ShrinkageMomentsEstimator
from quantlab.strategies.composed import ComposedStrategy

WINDOW = 80  # fenetre d'estimation (semaines)
emp = EmpiricalEstimator
# Strategies testees (fonctions qui creent une strategie neuve)
STRATS = {
    "EW": lambda: ComposedStrategy(emp(), EqualWeight()),
    "Markowitz": lambda: CalibratedStrategy(
        "Markowitz", lambda nu: ComposedStrategy(ShrinkageMomentsEstimator(), Markowitz(nu)),
        [1.0, 10.0, 100.0], "nu", n_folds=3),
    "SAA": lambda: ComposedStrategy(emp(), CVaRSAA()),
    "DRO": lambda: ComposedStrategy(emp(), CVaRDRO(1e-3)),
    "DRO calibree": lambda: CalibratedStrategy(
        "DRO", lambda e: ComposedStrategy(emp(), CVaRDRO(e)), [0.0, 1e-3, 1e-2], "epsilon", n_folds=3),
}


def _decide(make, returns, t_d):
    """Cree une strategie, decide a la date t_d et renvoie (poids, hyperparametres)."""
    s = make()
    w = s.decide(MarketData(returns).view(until=t_d, window=WINDOW))
    return w, s.describe()


@pytest.mark.parametrize("name", list(STRATS))
def test_truncation_and_future_perturbation(name, weekly_returns):
    """Couper ou perturber les rendements futurs ne change ni les poids ni les hyperparametres."""
    make = STRATS[name]
    rng = np.random.default_rng(11)
    for k in (90, 130, 170):
        t_d = weekly_returns.index[k]
        w_full, h_full = _decide(make, weekly_returns, t_d)
        # donnees coupees en t_d : memes poids
        w_cut, _ = _decide(make, weekly_returns.loc[:t_d], t_d)
        np.testing.assert_allclose(w_full, w_cut, atol=1e-12)
        # futur remplace par du bruit (y compris extreme) : memes poids et hyperparametres
        pert = weekly_returns.copy()
        fut = pert.index > t_d
        pert.loc[fut] = rng.normal(0, 0.5, size=(fut.sum(), pert.shape[1]))
        w_pert, h_pert = _decide(make, pert, t_d)
        np.testing.assert_allclose(w_full, w_pert, atol=1e-12)
        assert h_full == h_pert


def test_backtest_decisions_unchanged_when_future_perturbed(weekly_returns):
    """Dans le backtest complet, les poids decides avant t_star ne dependent pas des donnees apres t_star."""
    t_star = weekly_returns.index[150]
    pert = weekly_returns.copy()
    pert.loc[pert.index > t_star] = np.random.default_rng(5).normal(0, 0.3, ((pert.index > t_star).sum(), 4))
    make = STRATS["DRO calibree"]
    a = run_backtest(make(), MarketData(weekly_returns), window=WINDOW, rebalance_every=8)
    b = run_backtest(make(), MarketData(pert), window=WINDOW, rebalance_every=8)
    before = a.weights.index <= t_star
    pd.testing.assert_frame_equal(a.weights[before], b.weights[before])
