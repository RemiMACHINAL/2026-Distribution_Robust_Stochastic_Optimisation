"""Tests anti-fuite de la partie contextuelle : contextes, standardisation et strategies kNN / NW.

Idee commune : une decision prise a la date t_d ne doit dependre d'aucune donnee (rendement
ou contexte) posterieure a t_d. On coupe ou on perturbe le futur et on verifie que les poids
et les hyperparametres choisis ne changent pas.
"""

import numpy as np
import pandas as pd
import pytest

from quantlab.allocation.cvar_dro import CVaRDRO
from quantlab.data.contexts import build_features
from quantlab.data.views import MarketData
from quantlab.experiments.calibration import CalibratedStrategy
from quantlab.models.contextual import KernelEstimator, KNNEstimator
from quantlab.strategies.composed import ComposedStrategy

T, WINDOW = 200, 80  # 200 semaines simulees, fenetre d'estimation de 80 semaines


@pytest.fixture
def market():
    """Rendements (4 actifs) et contextes (3 variables) simules sur 200 semaines."""
    rng = np.random.default_rng(0)
    idx = pd.date_range("2015-01-02", periods=T, freq="W-FRI")
    R = pd.DataFrame(rng.normal(0.001, 0.02, (T, 4)), index=idx, columns=list("ABCD"))
    F = pd.DataFrame(rng.normal(size=(T, 3)), index=idx, columns=["f1", "f2", "f3"])
    return R, F


# Strategies testees (fonctions qui creent une strategie neuve)
STRATS = {
    "kNN-SAA": lambda: ComposedStrategy(KNNEstimator(0.3), CVaRDRO(0.0)),
    "kNN-DRO": lambda: ComposedStrategy(KNNEstimator(0.3), CVaRDRO(1e-3)),
    "NW-DRO": lambda: ComposedStrategy(KernelEstimator(1.0), CVaRDRO(1e-3)),
    "kNN-DRO calibree": lambda: CalibratedStrategy(
        "kNN-DRO", lambda p: ComposedStrategy(KNNEstimator(p[0]), CVaRDRO(p[1])),
        [(0.2, 0.0), (0.2, 1e-3), (0.5, 0.0), (0.5, 1e-3)], "k_frac,epsilon", n_folds=3),
    "NW-DRO calibree": lambda: CalibratedStrategy(
        "NW-DRO", lambda p: ComposedStrategy(KernelEstimator(p[0]), CVaRDRO(p[1])),
        [(0.5, 0.0), (1.0, 1e-3), (3.0, 1e-3)], "h,epsilon", n_folds=3),
}


def _decide(make, R, F, t_d):
    """Cree une strategie, decide a la date t_d et renvoie (poids, hyperparametres)."""
    s = make()
    w = s.decide(MarketData(R, F).view(until=t_d, window=WINDOW))
    return w, s.describe()


@pytest.mark.parametrize("name", list(STRATS))
def test_truncation_and_future_perturbation(name, market):
    """Couper ou perturber les rendements ET les contextes futurs ne change pas la decision."""
    R, F = market
    rng = np.random.default_rng(1)
    for k in (100, 150, 190):
        t_d = R.index[k]
        w, h = _decide(STRATS[name], R, F, t_d)
        # donnees coupees en t_d : memes poids
        w_cut, _ = _decide(STRATS[name], R.loc[:t_d], F.loc[:t_d], t_d)
        np.testing.assert_allclose(w, w_cut, atol=1e-12)
        # rendements et contextes futurs remplaces par du bruit : memes poids et hyperparametres
        Rp, Fp = R.copy(), F.copy()
        fut = R.index > t_d
        Rp.loc[fut] = rng.normal(0, 0.5, (fut.sum(), R.shape[1]))
        Fp.loc[fut] = rng.normal(0, 50, (fut.sum(), F.shape[1]))
        w_p, h_p = _decide(STRATS[name], Rp, Fp, t_d)
        np.testing.assert_allclose(w, w_p, atol=1e-12)
        assert str(h) == str(h_p)


def test_context_of_xi_t_uses_only_information_before_t(market):
    """Perturber F a la ligne t (et apres) ne change pas gamma_t (= F_(t-1))."""
    R, F = market
    t = 120
    v = MarketData(R, F).view(until=R.index[t], window=WINDOW)
    g, xi, gb = v.context_pairs()
    Fp = F.copy()
    Fp.iloc[t:] += 100.0
    g2, _, gb2 = MarketData(R, Fp).view(until=R.index[t], window=WINDOW).context_pairs()
    np.testing.assert_allclose(xi[-1], R.iloc[t].to_numpy())  # dernier rendement de la fenetre = xi_t
    np.testing.assert_allclose(g[-1], g2[-1])  # contexte associe a xi_t inchange
    np.testing.assert_allclose(g, g2)  # tous les gamma_t de la fenetre inchanges
    assert not np.allclose(gb, gb2)  # gamma_bar = F_t, lui, change (c'est l'information courante)


def test_standardization_depends_only_on_window(market):
    """Changer les contextes AVANT la fenetre (sauf la ligne qui la precede) ne change rien."""
    R, F = market
    t_d = R.index[150]
    b1 = KNNEstimator(0.3).predict(MarketData(R, F).view(until=t_d, window=WINDOW))
    Fp = F.copy()
    Fp.iloc[: 150 - WINDOW] *= 1000.0  # lignes strictement avant la ligne qui precede la fenetre
    b2 = KNNEstimator(0.3).predict(MarketData(R, Fp).view(until=t_d, window=WINDOW))
    np.testing.assert_allclose(b1.w, b2.w)


def test_features_are_causal():
    """build_features : perturber les donnees quotidiennes apres t ne change pas F_t."""
    days = pd.bdate_range("2014-01-01", "2016-12-31")
    rng = np.random.default_rng(2)
    idx_close = pd.DataFrame({"^GSPC": 100 * np.exp(np.cumsum(rng.normal(0, 0.01, len(days)))),
                              "^GDAXI": 100 * np.exp(np.cumsum(rng.normal(0, 0.01, len(days)))),
                              "^VIX": 15 + rng.uniform(0, 5, len(days))}, index=days)
    fred = pd.DataFrame({"DGS2": rng.uniform(1, 2, len(days)), "DGS10": rng.uniform(2, 3, len(days))}, index=days)
    dates = pd.date_range("2015-01-02", "2016-12-30", freq="W-FRI")
    F = build_features(idx_close, fred, dates)
    t = pd.Timestamp("2016-01-08")
    ic2, fr2 = idx_close.copy(), fred.copy()
    ic2.loc[ic2.index > t] *= 3.0
    fr2.loc[fr2.index > t] += 5.0
    F2 = build_features(ic2, fr2, dates)
    pd.testing.assert_frame_equal(F.loc[:t], F2.loc[:t])
    # FRED decale d'une semaine : la valeur de la semaine t n'entre dans F qu'une semaine plus tard
    fr3 = fred.copy()
    fr3.loc["2016-01-04":"2016-01-08"] += 5.0
    F3 = build_features(idx_close, fr3, dates)
    pd.testing.assert_series_equal(F.loc[:t, "dgs10"], F3.loc[:t, "dgs10"])
    assert F3.loc["2016-01-15", "dgs10"] != F.loc["2016-01-15", "dgs10"]
