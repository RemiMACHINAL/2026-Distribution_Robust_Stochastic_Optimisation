"""Calibration avec un critere coherent avec l'objectif (rapport final, section 6.7).

Dans les experiences 1 et 2, epsilon, k_frac (et h) sont choisis en maximisant le ratio de
Sharpe des 32 semaines de validation. Ce critere n'est pas celui que les modeles optimisent.
Ici on refait les memes backtests pour DRO, kNN-SAA et kNN-DRO, mais le candidat retenu est
celui qui MINIMISE le cout mean-CVaR des rendements de validation :

    cout(r) = moyenne(perte) + rho * CVaR_alpha(perte),   perte = -r,

avec les memes alpha et rho que dans l'optimisation. Tout le reste (grilles, blocs de
validation, dates, donnees) est identique aux experiences 1 et 2.

Usage :

    python -m quantlab.experiments.run_meancvar_calibration --windows 104 156 260 --portfolio global12
"""

import argparse
import itertools

from quantlab.allocation.cvar_dro import CVaRSAA
from quantlab.backtest.metrics.core import empirical_cvar
from quantlab.data.universe import PORTFOLIOS
from quantlab.experiments.calibration import CalibratedStrategy
from quantlab.experiments.run_contextual import K_FRAC_GRID
from quantlab.experiments.run_dro import ALPHA, EPS_GRID, RHO, dro
from quantlab.experiments.runner import run_experiment
from quantlab.models.contextual import KNNEstimator
from quantlab.models.empirical import EmpiricalEstimator
from quantlab.strategies.composed import ComposedStrategy


def mean_cvar_score(r):
    """Score de validation = - (moyenne des pertes + rho * CVaR_alpha des pertes).

    Le signe moins vient de ce que la calibration garde le score le plus GRAND.
    """
    losses = -r
    return -(losses.mean() + RHO * empirical_cvar(losses, ALPHA))


def make_strategies():
    """SAA (reference, sans calibration) et les trois strategies calibrees sur le cout mean-CVaR."""
    knn_eps = list(itertools.product(K_FRAC_GRID, EPS_GRID))  # 32 couples (k_frac, epsilon)
    return [
        ComposedStrategy(EmpiricalEstimator(), CVaRSAA(ALPHA, RHO), name="SAA"),
        CalibratedStrategy("DRO", lambda e: dro(EmpiricalEstimator(), e), EPS_GRID, "epsilon",
                           score=mean_cvar_score),
        CalibratedStrategy("kNN-SAA", lambda k: dro(KNNEstimator(k), 0.0), K_FRAC_GRID, "k_frac",
                           score=mean_cvar_score),
        # p est un couple (k_frac, epsilon)
        CalibratedStrategy("kNN-DRO", lambda p: dro(KNNEstimator(p[0]), p[1]), knn_eps, "k_frac,epsilon",
                           score=mean_cvar_score),
    ]


CONFIG = {"alpha": ALPHA, "rho": RHO, "eps_grid": EPS_GRID, "k_frac_grid": K_FRAC_GRID,
          "validation": {"n_folds": 4, "block": 8, "criterion": "mean_cvar"}}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--windows", type=int, nargs="+", default=[104, 156, 260])
    ap.add_argument("--portfolio", choices=sorted(PORTFOLIOS), default="global12")
    args = ap.parse_args()
    # dossier de resultats : meancvar_calib_<portefeuille>
    run_experiment(f"meancvar_calib_{args.portfolio}", make_strategies, args.windows, CONFIG,
                   with_contexts=True, tickers=PORTFOLIOS[args.portfolio])
