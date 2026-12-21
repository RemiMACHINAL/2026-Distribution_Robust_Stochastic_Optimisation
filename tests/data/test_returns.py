"""Tests de la conversion en USD (taux du meme jour) et de l'echantillonnage hebdomadaire."""

import numpy as np
import pandas as pd
import pytest

from quantlab.data.returns import to_usd, weekly_prices


def test_to_usd_converts_with_same_day_rate_and_pence():
    """Conversion avec le taux du meme jour ; pence divises par 100 ; taux manquant reporte."""
    d = pd.to_datetime(["2020-01-06", "2020-01-07", "2020-01-08"])
    prices = pd.DataFrame({"AAPL": [100.0, 101.0, 102.0], "AZN.L": [1000.0, 1010.0, np.nan],
                           "SAP.DE": [50.0, 51.0, 52.0]}, index=d)
    fx = pd.DataFrame({"GBPUSD=X": [1.3, 1.2, 1.1], "EURUSD=X": [1.1, np.nan, 1.2]}, index=d)
    usd = to_usd(prices, fx)
    assert usd.loc["2020-01-06", "AAPL"] == 100.0  # deja en USD
    assert usd.loc["2020-01-07", "AZN.L"] == pytest.approx(10.10 * 1.2)  # pence -> GBP -> USD, meme jour
    assert usd.loc["2020-01-07", "SAP.DE"] == pytest.approx(51.0 * 1.1)  # taux manquant : dernier connu
    assert usd.loc["2020-01-08", "SAP.DE"] == pytest.approx(52.0 * 1.2)


def test_weekly_last_price_and_forward_fill():
    """Dernier prix de chaque semaine ; une semaine sans cotation reprend le prix precedent."""
    d = pd.to_datetime(["2020-01-06", "2020-01-09", "2020-01-14", "2020-01-27"])  # semaine du 20 vide
    p = pd.DataFrame({"A": [1.0, 2.0, 3.0, 4.0], "B": [10.0, 11.0, 12.0, 13.0]}, index=d)
    w = weekly_prices(p)
    assert list(w.index) == list(pd.to_datetime(["2020-01-10", "2020-01-17", "2020-01-24", "2020-01-31"]))
    assert w["A"].tolist() == [2.0, 3.0, 3.0, 4.0]
