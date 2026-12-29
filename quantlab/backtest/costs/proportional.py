"""Couts de transaction proportionnels au turnover.

Ils sont appliques par le backtest au moment du rebalancement, jamais dans le modele
d'optimisation (rapport final, section 7). Les experiences utilisent des couts nuls
(c_bps = 0) ; des couts non nuls sont appliques apres coup dans experiments/robustness.py.
"""

from quantlab.portfolio.drift import turnover


def transaction_cost(w_old, w_new, c_bps=0.0):
    """Cout, en fraction de la valeur du portefeuille, pour passer des poids w_old a w_new.

    Cout = c * turnover avec c = c_bps / 10000 (c_bps est exprime en points de base).
    """
    if c_bps < 0:
        raise ValueError("c_bps doit etre >= 0.")
    return c_bps / 1e4 * turnover(w_old, w_new)
