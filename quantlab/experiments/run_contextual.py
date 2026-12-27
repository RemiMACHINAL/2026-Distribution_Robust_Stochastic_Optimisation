"""Experience 2 : methodes contextuelles (SAA et DRO ponderees par kNN ou Nadaraya-Watson).

Mesure l'apport de l'information contextuelle, seule (epsilon = 0) ou combinee a la
robustesse (DRO). Memes donnees, fenetres et dates de decision que l'experience 1.
Strategies :
- references : EW, SAA, DRO (epsilon calibre) ;
- kNN-SAA (epsilon = 0, k_frac calibre) et NW-SAA (epsilon = 0, h calibre) : contexte seul ;
- kNN-DRO et NW-DRO : (k_frac, epsilon) ou (h, epsilon) calibres ensemble.
Noyau de Nadaraya-Watson : gaussien. Contexte : data/contexts.py (6 variables standardisees).

Usage :

    python -m quantlab.experiments.run_contextual --windows 104 156 260
"""

import argparse
import itertools

from quantlab.allocation.cvar_dro import CVaRSAA
from quantlab.allocation.equal_weight import EqualWeight
from quantlab.data.universe import PORTFOLIOS
from quantlab.experiments.calibration import CalibratedStrategy
from quantlab.experiments.run_dro import ALPHA, EPS_GRID, RHO, dro
from quantlab.experiments.runner import run_experiment
from quantlab.models.contextual import KernelEstimator, KNNEstimator
from quantlab.models.empirical import EmpiricalEstimator
from quantlab.strategies.composed import ComposedStrategy

K_FRAC_GRID = (0.1, 0.2, 0.3, 0.5)  # part des observations gardees comme voisins : k = round(k_frac * n)
H_GRID = (0.5, 1.0, 1.5, 2.0, 3.0)  # largeurs de bande, en unites de contexte standardise


def make_strategies():
    """Liste des strategies de l'experience 2 (neuves a chaque appel)."""
    knn_eps = list(itertools.product(K_FRAC_GRID, EPS_GRID))  # 4 * 8 = 32 couples (k_frac, epsilon)
    h_eps = list(itertools.product(H_GRID, EPS_GRID))  # 5 * 8 = 40 couples (h, epsilon)
    return [
        ComposedStrategy(EmpiricalEstimator(), EqualWeight(), name="EW"),
        ComposedStrategy(EmpiricalEstimator(), CVaRSAA(ALPHA, RHO), name="SAA"),
        CalibratedStrategy("DRO", lambda e: dro(EmpiricalEstimator(), e), EPS_GRID, "epsilon"),
        CalibratedStrategy("kNN-SAA", lambda k: dro(KNNEstimator(k), 0.0), K_FRAC_GRID, "k_frac"),
        # p est un couple (k_frac, epsilon) : p[0] = k_frac, p[1] = epsilon
        CalibratedStrategy("kNN-DRO", lambda p: dro(KNNEstimator(p[0]), p[1]), knn_eps, "k_frac,epsilon"),
        CalibratedStrategy("NW-SAA", lambda h: dro(KernelEstimator(h), 0.0), H_GRID, "h"),
        CalibratedStrategy("NW-DRO", lambda p: dro(KernelEstimator(p[0]), p[1]), h_eps, "h,epsilon"),
    ]


# Parametres enregistres avec les resultats
CONFIG = {"alpha": ALPHA, "rho": RHO, "eps_grid": EPS_GRID, "k_frac_grid": K_FRAC_GRID, "h_grid": H_GRID,
          "kernel": "gaussian", "validation": {"n_folds": 4, "block": 8}}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--windows", type=int, nargs="+", default=[156])
    ap.add_argument("--portfolio", choices=sorted(PORTFOLIOS), default="global12")
    args = ap.parse_args()
    # dossier de resultats : contextual_<portefeuille> (contextual_global12 par defaut)
    run_experiment(f"contextual_{args.portfolio}", make_strategies, args.windows, CONFIG, with_contexts=True,
                   tickers=PORTFOLIOS[args.portfolio])
