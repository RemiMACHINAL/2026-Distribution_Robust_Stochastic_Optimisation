"""Point d'entree des donnees : prix (cache) -> USD -> hebdomadaire -> rendements simples.

Les prix de TOUT l'univers (50 titres) et les taux de change sont telecharges une fois et
mis en cache ; un portefeuille n'est qu'une selection de colonnes. Les experiences appellent
seulement load_market_data.
"""

from quantlab.data.contexts import FRED_SERIES, INDEX_TICKERS, build_features
from quantlab.data.loaders import load_close, load_fred
from quantlab.data.returns import simple_returns, to_usd, weekly_prices
from quantlab.data.universe import FX_TICKERS, UNIVERSE
from quantlab.data.views import MarketData


def load_returns(tickers, start, end, freq="W-FRI", refresh=False):
    """Rendements simples hebdomadaires en USD (une ligne par semaine, une colonne par actif)."""
    prices = load_close(list(UNIVERSE), start, end, "universe_close", refresh)
    fx = load_close(list(FX_TICKERS.values()), start, end, "fx_close", refresh)
    usd = to_usd(prices[list(tickers)], fx)
    return simple_returns(weekly_prices(usd, freq))


def load_contexts(dates, end, freq="W-FRI", context_start="2006-01-01", refresh=False):
    """Variables de contexte F_t aux ``dates``.

    Les indices sont telecharges des ``context_start`` (un an avant les rendements) pour que
    les fenetres glissantes (4 semaines, 20 seances) soient remplies des le debut.
    """
    idx = load_close(list(INDEX_TICKERS.values()), context_start, end, "index_close", refresh)
    fred = load_fred(list(FRED_SERIES), "fred", refresh)
    return build_features(idx, fred.loc[:end], dates, freq)


def load_market_data(tickers, start, end, freq="W-FRI", with_contexts=False, refresh=False):
    """MarketData (rendements et, si demande, contextes) pret pour le backtest."""
    returns = load_returns(tickers, start, end, freq, refresh)
    contexts = load_contexts(returns.index, end, freq, refresh=refresh) if with_contexts else None
    return MarketData(returns, contexts)
