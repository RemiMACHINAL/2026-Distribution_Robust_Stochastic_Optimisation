"""Experience 1 : methodes sans contexte (equipondere, Markowitz, SAA, DRO Wasserstein).

Compare les references (equipondere, Markowitz) a la SAA et a la DRO Wasserstein, pour les
fenetres d'estimation N = 104, 156 et 260 semaines, avec alpha = 0.2 et rho = 10.
Ce fichier definit aussi les constantes reutilisees par les experiences 2 et 3.

Usage :

    python -m quantlab.experiments.run_dro --windows 104 156 260
"""

import argparse

from quantlab.allocation.cvar_dro import CVaRDRO, CVaRSAA
from quantlab.allocation.equal_weight import EqualWeight
from quantlab.allocation.markowitz import Markowitz
from quantlab.data.universe import PORTFOLIOS
from quantlab.experiments.calibration import CalibratedStrategy
from quantlab.experiments.runner import run_experiment
from quantlab.models.empirical import EmpiricalEstimator
from quantlab.models.shrinkage import ShrinkageMomentsEstimator
from quantlab.strategies.composed import ComposedStrategy

ALPHA, RHO = 0.2, 10.0  # niveau de CVaR et poids de la CVaR, comme dans [1] (rapport final, section 5.2)
EPS_GRID = (0.0, 1e-4, 2.5e-4, 5e-4, 1e-3, 2.5e-3, 5e-3, 1e-2)  # rayons epsilon candidats
NU_GRID = (1.0, 2.5, 5.0, 10.0, 25.0, 50.0, 100.0, 250.0)  # aversions au risque nu candidates
EPS_FIXED = (1e-4, 1e-3, 2.5e-3, 1e-2)  # DRO a epsilon fixe : courbe de sensibilite (sans calibration)
MU_SHRINKAGE = 0.5  # Markowitz : rendements moyens retrecis de 50 % vers leur moyenne commune


def dro(estimator, eps, alpha=ALPHA, rho=RHO):
    """Strategie mean-CVaR DRO de rayon ``eps`` sur la loi donnee par ``estimator``."""
    return ComposedStrategy(estimator, CVaRDRO(eps, alpha, rho))


def make_strategies():
    """Liste des strategies de l'experience 1 (neuves a chaque appel)."""
    strategies = [
        ComposedStrategy(EmpiricalEstimator(), EqualWeight(), name="EW"),
        CalibratedStrategy(
            "Markowitz", lambda nu: ComposedStrategy(ShrinkageMomentsEstimator(MU_SHRINKAGE), Markowitz(nu)),
            NU_GRID, "nu",
        ),
        ComposedStrategy(EmpiricalEstimator(), CVaRSAA(ALPHA, RHO), name="SAA"),
        CalibratedStrategy("DRO", lambda e: dro(EmpiricalEstimator(), e), EPS_GRID, "epsilon"),
    ]
    for e in EPS_FIXED:
        strategies.append(ComposedStrategy(EmpiricalEstimator(), CVaRDRO(e, ALPHA, RHO), name=f"DRO eps={e:g}"))
    return strategies


# Parametres enregistres avec les resultats
CONFIG = {"alpha": ALPHA, "rho": RHO, "eps_grid": EPS_GRID, "nu_grid": NU_GRID, "eps_fixed": EPS_FIXED,
          "mu_shrinkage": MU_SHRINKAGE, "validation": {"n_folds": 4, "block": 8}}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--windows", type=int, nargs="+", default=[156])
    ap.add_argument("--portfolio", choices=sorted(PORTFOLIOS), default="global12")
    args = ap.parse_args()
    # dossier de resultats : nocontext_<portefeuille> (nocontext_global12 par defaut)
    run_experiment(f"nocontext_{args.portfolio}", make_strategies, args.windows, CONFIG,
                   tickers=PORTFOLIOS[args.portfolio])
