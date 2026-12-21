"""Experience 3 : sensibilite a alpha et rho (un parametre a la fois), fenetre N = 156.

Verifie si les conclusions changent avec le niveau de la CVaR (alpha) et le poids de la
CVaR dans le critere (rho).
- alpha dans {0.05, 0.1, 0.2, 0.3} avec rho = 10 ; rho dans {1, 5, 10, 20} avec alpha = 0.2.
  Le point de reference (0.2, 10) est commun aux deux series : 7 combinaisons au total.
- Strategies qui dependent de (alpha, rho) : SAA, DRO (epsilon calibre), kNN-SAA, kNN-DRO.
  EW et Markowitz n'en dependent pas (voir experience 1) ; Nadaraya-Watson est laisse de
  cote (plus lent et moins bon dans l'experience 2).
- Grilles de calibration (epsilon, k_frac) identiques a celles des experiences 1 et 2.
- La CVaR hors echantillon est toujours mesuree a 20 % et 5 % (memes niveaux pour toutes
  les combinaisons, pour rester comparables), en plus de la CVaR au niveau alpha optimise.

Usage :

    python -m quantlab.experiments.run_sensitivity
"""

import itertools

import numpy as np
import pandas as pd

from quantlab.allocation.cvar_dro import CVaRDRO
from quantlab.backtest.metrics.core import empirical_cvar
from quantlab.backtest.result import Result
from quantlab.experiments.calibration import CalibratedStrategy
from quantlab.experiments.run_contextual import K_FRAC_GRID
from quantlab.experiments.run_dro import EPS_GRID, dro
from quantlab.experiments.runner import RESULTS_DIR, run_experiment
from quantlab.models.contextual import KNNEstimator
from quantlab.models.empirical import EmpiricalEstimator
from quantlab.strategies.composed import ComposedStrategy

WINDOW = 156  # une seule fenetre d'estimation pour cette experience
REF_ALPHA, REF_RHO = 0.2, 10.0  # valeurs de reference (celles des experiences 1 et 2)
ALPHAS = (0.05, 0.1, 0.2, 0.3)  # avec rho = REF_RHO
RHOS = (1.0, 5.0, 10.0, 20.0)  # avec alpha = REF_ALPHA
# 7 combinaisons (alpha, rho) : le point de reference (0.2, 10) n'est compte qu'une fois
COMBOS = [(a, REF_RHO) for a in ALPHAS] + [(REF_ALPHA, r) for r in RHOS if r != REF_RHO]


def make_strategies_for(alpha, rho):
    """Renvoie la fonction qui cree les strategies de l'experience 3 pour un couple (alpha, rho)."""

    def make_strategies():
        """Liste des strategies de l'experience 3 pour ce couple (alpha, rho), neuves a chaque appel."""
        knn_eps = list(itertools.product(K_FRAC_GRID, EPS_GRID))  # 32 couples (k_frac, epsilon)
        return [
            # SAA resolue comme une DRO de rayon 0 (LP avec lambda) ; meme solution theorique que CVaRSAA
            ComposedStrategy(EmpiricalEstimator(), CVaRDRO(0.0, alpha, rho), name="SAA"),
            CalibratedStrategy("DRO", lambda e: dro(EmpiricalEstimator(), e, alpha, rho), EPS_GRID, "epsilon"),
            CalibratedStrategy("kNN-SAA", lambda k: dro(KNNEstimator(k), 0.0, alpha, rho), K_FRAC_GRID, "k_frac"),
            CalibratedStrategy("kNN-DRO", lambda p: dro(KNNEstimator(p[0]), p[1], alpha, rho), knn_eps,
                               "k_frac,epsilon"),
        ]

    return make_strategies


def median_epsilon(result):
    """Mediane, sur toutes les dates de decision, du rayon epsilon choisi par la calibration."""
    return float(np.median([h["epsilon"] for h in result.hyperparams.values()]))


def main():
    """Lance les 7 combinaisons puis ecrit la synthese results/sensitivity_N156_summary.csv."""
    rows = []
    for alpha, rho in COMBOS:
        print(f"=== alpha = {alpha}, rho = {rho}", flush=True)
        config = {"alpha": alpha, "rho": rho, "eps_grid": EPS_GRID, "k_frac_grid": K_FRAC_GRID,
                  "validation": {"n_folds": 4, "block": 8}}
        name = f"sensitivity_a{alpha:g}_r{rho:g}"
        summary = run_experiment(name, make_strategies_for(alpha, rho), [WINDOW], config, with_contexts=True)
        for _, r in summary.iterrows():
            res = Result.load(RESULTS_DIR / name / f"N{WINDOW}" / r["strategy"])
            net = res.returns["net"].to_numpy()
            rows.append({
                "alpha": alpha, "rho": rho, "strategy": r["strategy"], "sharpe": r["sharpe"],
                "ann_return": r["ann_return"], "ann_vol": r["ann_vol"], "cvar_20": r["cvar_20"],
                "cvar_5": r["cvar_5"], "cvar_alpha": empirical_cvar(-net, alpha),  # CVaR au niveau optimise
                "max_drawdown": r["max_drawdown"], "avg_max_weight": r["avg_max_weight"],
                "avg_turnover": r["avg_turnover"],
                "median_eps": median_epsilon(res) if "DRO" in r["strategy"] else None,
            })
    df = pd.DataFrame(rows)
    path = RESULTS_DIR / f"sensitivity_N{WINDOW}_summary.csv"
    df.to_csv(path, index=False)
    print(f"Synthese : {path}")
    return df


if __name__ == "__main__":
    main()
