"""Backtest walk-forward : c'est le SEUL endroit du code qui fait avancer le temps.

Boucle (la decision a la date t_d est prise apres la cloture de t_d) :

    pour chaque date de decision t_d (calendrier commun a toutes les strategies) :
        view = donnees des N dernieres semaines jusqu'a t_d   (information disponible en t_d)
        w_cible = strategy.decide(view)
        cout = c * turnover(w_avant, w_cible)   (w_avant = poids ayant derive depuis la decision precedente)
        pour chaque semaine entre t_d et la decision suivante :   (rendements jamais vus par la strategie)
            r_t = w^T xi_t, puis les poids derivent (buy-and-hold)

Le cout est preleve au rebalancement : la premiere semaine apres t_d a un rendement net
(1 - cout)(1 + r_t) - 1.
"""

import numpy as np
import pandas as pd

from quantlab.backtest.costs.proportional import transaction_cost
from quantlab.backtest.result import Result
from quantlab.portfolio.drift import buy_and_hold, turnover


def decision_dates(dates, window, rebalance_every, first_decision=None):
    """Dates de decision : une toutes les ``rebalance_every`` semaines.

    Sans first_decision : premiere decision des qu'on dispose de ``window`` observations.
    Avec first_decision : premiere decision a la premiere date >= first_decision ; cela permet
    de tester toutes les tailles de fenetre sur la MEME periode (memes dates de decision).
    La derniere date n'est jamais une decision : on ne pourrait pas evaluer la semaine suivante.
    """
    first = window - 1  # position de la 1re date ou la fenetre est pleine
    if first_decision is not None:
        k = int(dates.searchsorted(pd.Timestamp(first_decision)))  # position de first_decision
        if k < first:
            raise ValueError(f"first_decision={first_decision} : seulement {k + 1} observations, window={window}.")
        first = k
    return dates[first: len(dates) - 1: rebalance_every]


def run_backtest(strategy, data, window, rebalance_every=8, first_decision=None, c_bps=0.0):
    """Backtest walk-forward a fenetre glissante de ``window`` observations.

    strategy : objet avec name, decide(view) et describe().
    data     : MarketData complet.
    Renvoie un Result (poids decides, rendements semaine par semaine, hyperparametres).
    """
    dates = data.dates
    R = data.returns.to_numpy(dtype=float)
    decisions = decision_dates(dates, window, rebalance_every, first_decision)
    pos = dates.get_indexer(decisions)  # position de chaque date de decision dans ``dates``

    w_prev = np.zeros(R.shape[1])  # avant la 1re decision : tout en cash (turnover initial = 1)
    rows, weights, hyper = [], {}, {}
    for k, (t_d, i) in enumerate(zip(decisions, pos)):
        view = data.view(until=t_d, window=window)  # la strategie ne voit rien apres t_d
        w = np.asarray(strategy.decide(view), dtype=float)
        weights[t_d] = w
        hyper[t_d.isoformat()] = strategy.describe()

        to = turnover(w_prev, w)
        cost = transaction_cost(w_prev, w, c_bps)
        end = pos[k + 1] if k + 1 < len(pos) else len(dates) - 1  # jusqu'a la decision suivante
        r_period, w_prev = buy_and_hold(w, R[i + 1: end + 1])  # semaines apres t_d
        for j, r in enumerate(r_period):
            rebalance = j == 0  # 1re semaine apres la decision
            net = r - cost * (1.0 + r) if rebalance else r  # = (1 - cout)(1 + r) - 1
            rows.append((dates[i + 1 + j], r, net, to if rebalance else 0.0, cost if rebalance else 0.0, rebalance))

    returns = pd.DataFrame(rows, columns=["date", "gross", "net", "turnover", "cost", "rebalance"]).set_index("date")
    w_df = pd.DataFrame.from_dict(weights, orient="index", columns=data.assets)
    w_df.index.name = "decision_date"
    return Result(strategy=strategy.name, weights=w_df, returns=returns, hyperparams=hyper)
