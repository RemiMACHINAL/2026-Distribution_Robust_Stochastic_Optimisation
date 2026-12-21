"""Evolution du portefeuille entre deux rebalancements, et turnover.

Le portefeuille est pleinement investi (pas de cash). Entre deux dates de decision, il n'est
pas rebalance : les poids derivent avec les prix (buy-and-hold). Un actif qui monte voit son
poids augmenter, un actif qui baisse voit son poids diminuer.
"""

import numpy as np


def buy_and_hold(weights, returns):
    """Rendements d'un portefeuille non rebalance, et poids finaux apres derive.

    weights : (d,) poids au debut de la periode (somme = 1).
    returns : (T, d) rendements simples des actifs sur les T semaines suivantes.
    Renvoie (r, w_end) : r (T,) rendements du portefeuille semaine par semaine et w_end (d,)
    les poids apres la derniere semaine.
    """
    w = np.asarray(weights, dtype=float).copy()
    R = np.atleast_2d(np.asarray(returns, dtype=float))
    r = np.empty(R.shape[0])
    for t, xi in enumerate(R):
        r[t] = float(w @ xi)  # rendement du portefeuille cette semaine
        # chaque poids grossit comme son actif, puis on divise par la croissance du total
        w = w * (1.0 + xi) / (1.0 + r[t])
    return r, w


def turnover(w_old, w_new):
    """Turnover = somme des |w_new,i - w_old,i| (un aller-retour complet vaut 2)."""
    return float(np.abs(np.asarray(w_new, dtype=float) - np.asarray(w_old, dtype=float)).sum())
