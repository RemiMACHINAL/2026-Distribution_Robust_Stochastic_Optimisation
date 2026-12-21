"""Tests des vues de donnees : fenetre glissante tronquee a la date de decision et decalage des contextes."""

import numpy as np
import pandas as pd

from quantlab.data.views import MarketData


def _ctx(weekly_returns):
    """Contexte d'une seule variable valant 0, 1, 2, ... (sa valeur donne sa position)."""
    return pd.DataFrame({"f": np.arange(len(weekly_returns), dtype=float)}, index=weekly_returns.index)


def test_view_is_truncated_and_windowed(weekly_returns):
    """La vue contient exactement les 52 dernieres semaines jusqu'a la date de decision."""
    t_d = weekly_returns.index[99]
    v = MarketData(weekly_returns).view(until=t_d, window=52)
    assert len(v) == 52
    assert v.returns.index[-1] == t_d and v.asof == t_d
    pd.testing.assert_frame_equal(v.returns, weekly_returns.iloc[48:100])


def test_context_pairs_shift_by_one_period(weekly_returns):
    """Le contexte associe au rendement xi_t est celui de la semaine precedente."""
    v = MarketData(weekly_returns, _ctx(weekly_returns)).view(until=weekly_returns.index[50], window=10)
    gammas, xi, gamma_bar = v.context_pairs()
    # xi aux positions 41 a 50 ; gamma_t = F_(t-1) donc valeurs 40 a 49 ; gamma_bar = F_50
    np.testing.assert_allclose(gammas[:, 0], np.arange(40, 50))
    np.testing.assert_allclose(xi, weekly_returns.iloc[41:51].to_numpy())
    assert gamma_bar[0] == 50.0 and gamma_bar[0] not in gammas[:, 0]
