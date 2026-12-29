"""Construction des variables de contexte F_t (information connue a la cloture de la semaine t).

Le decalage d'une semaine (le contexte associe au rendement xi_t est F_(t-1)) est fait dans
DataView.context_pairs ; ce fichier ne construit que F_t, de facon CAUSALE : chaque valeur
datee t n'utilise que des donnees datees au plus t (fenetres glissantes tournees vers le
passe, report vers l'avant uniquement).

Les six variables (rapport final, section 5.1) :
- spx_ret_4w  : rendement du S&P 500 (^GSPC) sur les 4 dernieres semaines ;
- dax_ret_4w  : rendement du DAX (^GDAXI) sur 4 semaines (marche europeen ; l'Euro Stoxx 50
  n'est disponible sur Yahoo qu'a partir de mars 2007, trop tard pour la fenetre N = 260) ;
- spx_vol_20d : volatilite realisee annualisee du S&P 500 sur les 20 dernieres seances ;
- vix         : niveau du VIX (^VIX sur Yahoo ; meme indice CBOE que VIXCLS sur FRED) ;
- dgs10       : taux du Tresor americain a 10 ans (FRED DGS10) ;
- slope_10y2y : pente des taux DGS10 - DGS2 (FRED), soit la definition de la serie T10Y2Y.
  DGS2 n'est pas ajoute seul : il se deduit des deux variables precedentes.

Disponibilite des donnees FRED : une observation datee t est publiee apres t. Par prudence,
les series FRED sont decalees d'une semaine de plus : F_t contient la derniere valeur FRED
de la semaine t-1. Les cotations Yahoo (indices, VIX) sont connues a la cloture : pas de
decalage supplementaire (la decision est prise apres la cloture de la date de decision).
"""

import numpy as np
import pandas as pd

INDEX_TICKERS = {"spx": "^GSPC", "dax": "^GDAXI", "vix": "^VIX"}  # indices Yahoo
FRED_SERIES = ("DGS2", "DGS10")  # taux a 2 et 10 ans (FRED)
FEATURES = ("spx_ret_4w", "dax_ret_4w", "spx_vol_20d", "vix", "dgs10", "slope_10y2y")


def _weekly_last(daily, freq):
    """Derniere valeur connue de chaque semaine (semaine vide : valeur precedente reportee)."""
    return daily.dropna().resample(freq).last().ffill()


def build_features(index_close, fred, dates, freq="W-FRI", fred_lag=1):
    """Construit F_t pour chaque date de ``dates`` (fins de semaine), colonnes FEATURES.

    index_close : clotures quotidiennes de ^GSPC, ^GDAXI et ^VIX.
    fred        : series quotidiennes DGS2 et DGS10.
    fred_lag    : decalage supplementaire (en semaines) des series FRED.
    """
    spx = index_close[INDEX_TICKERS["spx"]]
    dax = index_close[INDEX_TICKERS["dax"]]
    vix = index_close[INDEX_TICKERS["vix"]]

    spx_w = _weekly_last(spx, freq)
    dax_w = _weekly_last(dax, freq)
    daily_ret = spx.dropna().pct_change()
    # volatilite sur les 20 seances passees (fenetre non centree), annualisee avec 252 seances
    vol_d = daily_ret.rolling(20, min_periods=20).std() * np.sqrt(252)

    fred_w = fred.resample(freq).last().ffill()
    F = pd.DataFrame(
        {
            "spx_ret_4w": spx_w / spx_w.shift(4) - 1.0,  # prix de la semaine / prix 4 semaines avant - 1
            "dax_ret_4w": dax_w / dax_w.shift(4) - 1.0,
            "spx_vol_20d": _weekly_last(vol_d, freq),
            "vix": _weekly_last(vix, freq),
            "dgs10": fred_w["DGS10"].shift(fred_lag),  # decalage de publication FRED
            "slope_10y2y": (fred_w["DGS10"] - fred_w["DGS2"]).shift(fred_lag),
        }
    )
    # Alignement sur les dates des rendements : derniere valeur connue (report vers l'avant).
    F = F.reindex(F.index.union(dates)).ffill().reindex(dates)
    F.index.name = "date"
    return F[list(FEATURES)]
