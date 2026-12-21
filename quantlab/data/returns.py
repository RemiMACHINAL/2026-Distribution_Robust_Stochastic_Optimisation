"""Conversion des prix en USD, echantillonnage hebdomadaire et calcul des rendements simples.

Regles d'alignement (a reprendre dans le rapport) :
1. Conversion de change quotidienne : prix_USD(t) = prix_local(t) * FX(t), ou FX(t) est le
   prix d'une unite de devise locale en USD le MEME jour. Si le taux manque ce jour-la, on
   prend le dernier taux connu (report vers l'avant seulement, jamais vers l'arriere, au plus
   fx_ffill_limit jours). Constate : Yahoo n'a pas de taux EURUSD ni JPYUSD du 9 au 25 aout
   2008 (18 jours), le taux est donc reporte sur cette periode (imperfection des donnees,
   sans fuite). Les cotations en pence (GBp) sont divisees par 100.
2. Hebdomadaire : pour chaque actif, dernier prix USD disponible de la semaine (semaines se
   terminant le vendredi, "W-FRI"). Les places boursieres ont des jours feries differents :
   chaque actif utilise sa derniere cloture de la semaine.
3. Semaine sans aucune cotation pour un actif (rare) : le prix de la semaine precedente est
   reporte ; le rendement de cette semaine est donc nul et celui de la semaine suivante
   couvre les deux semaines.
4. Rendements simples xi_t = P_t / P_(t-1) - 1 (en decimales). On ne garde que les semaines
   ou tous les actifs ont un prix (debut = premier prix commun).

Limite : les clotures ne sont pas synchrones (Tokyo ferme avant Londres, Londres avant New York).
"""

import pandas as pd

from quantlab.data.universe import FX_TICKERS, UNIVERSE


def to_usd(prices, fx, fx_ffill_limit=20):
    """Convertit des prix quotidiens (une colonne par ticker, devise de cotation) en USD.

    fx contient les taux de change quotidiens (colonnes de FX_TICKERS).
    """
    out = {}
    fx = fx.sort_index()
    for ticker in prices.columns:
        ccy = UNIVERSE[ticker]  # devise de cotation
        p = prices[ticker].dropna()
        if ccy == "USD":
            out[ticker] = p
            continue
        scale = 1.0
        if ccy == "GBp":  # pence -> livres
            ccy, scale = "GBP", 0.01
        rate = fx[FX_TICKERS[ccy]]
        # Taux aligne sur les dates de cotation de l'actif, report vers l'avant uniquement.
        aligned = rate.reindex(rate.index.union(p.index)).ffill(limit=fx_ffill_limit).reindex(p.index)
        if aligned.isna().any():
            bad = aligned[aligned.isna()].index[:3].tolist()
            raise ValueError(f"{ticker} : taux {ccy} manquant (ex. {bad}).")
        out[ticker] = p * scale * aligned
    return pd.DataFrame(out)[list(prices.columns)]


def weekly_prices(daily_usd, freq="W-FRI"):
    """Dernier prix disponible de chaque semaine ; les semaines vides reprennent le prix precedent.

    Le tableau commence a la premiere semaine ou tous les actifs ont un prix.
    """
    weekly = daily_usd.resample(freq).last()
    first_common = weekly.apply(lambda s: s.first_valid_index()).max()  # 1re date commune
    weekly = weekly.loc[first_common:].ffill()
    weekly.index.name = "date"
    return weekly


def simple_returns(prices):
    """Rendements simples xi_t = P_t / P_(t-1) - 1 ; la premiere ligne (sans rendement) est retiree."""
    r = prices / prices.shift(1) - 1.0
    return r.iloc[1:]
