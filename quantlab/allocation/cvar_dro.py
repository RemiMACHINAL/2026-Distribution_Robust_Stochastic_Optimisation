"""Allocateurs mean-CVaR : SAA et DRO Wasserstein, et leur version contextuelle.

Le critere optimise est  E[perte] + rho * CVaR_alpha(perte), avec perte = - rendement du
portefeuille. La version contextuelle utilise exactement le meme code : seuls les poids w_t
du Belief changent (rapport final, section 4). Les scenarios de poids nul sont retires avant la
resolution (cas du kNN) ; cela ne change ni la valeur optimale ni la solution.
"""

from dataclasses import dataclass

import numpy as np

from quantlab.allocation.base import clean_weights
from quantlab.allocation.problems.mean_cvar import build_mean_cvar_lp
from quantlab.allocation.solvers.highs import solve_lp


@dataclass
class MeanCVaRSolution:
    """Solution complete du LP mean-CVaR (utile pour les tests et l'analyse)."""

    x: np.ndarray  # poids nettoyes (dans le simplexe)
    x_raw: np.ndarray  # poids bruts renvoyes par le solveur
    eta: float  # seuil de Rockafellar-Uryasev (proche de la VaR)
    lam: float | None  # lambda du DRO-LP ; None pour SAA
    objective: float  # valeur optimale du LP


class CVaRDRO:
    """Allocateur mean-CVaR Wasserstein-DRO (DRO-LP, rapport final, section 3) de rayon epsilon.

    Par la proposition 1 du rapport, il equivaut a SAA + epsilon * (1 + rho/alpha) * max_i x_i :
    la robustesse penalise la concentration sur un seul actif.
    Avec epsilon=None, on resout le LP SAA, sans variable lambda (voir CVaRSAA).
    """

    def __init__(self, epsilon=0.0, alpha=0.2, rho=10.0):
        if epsilon is not None and epsilon < 0:
            raise ValueError("epsilon doit etre >= 0.")
        self.epsilon = None if epsilon is None else float(epsilon)
        self.alpha = alpha
        self.rho = rho

    def solve(self, belief):
        """Construit et resout le LP, puis renvoie la solution complete (MeanCVaRSolution)."""
        b = belief.drop_zero_weights()  # retire les scenarios de poids nul (kNN)
        lp = build_mean_cvar_lp(b.xi, b.w, self.alpha, self.rho, self.epsilon)
        z, objective = solve_lp(lp["c"], lp["A_ub"], lp["b_ub"], lp["A_eq"], lp["b_eq"], lp["lb"], lp["ub"])
        x_raw = z[:b.n_assets]  # les d premieres variables sont les poids
        return MeanCVaRSolution(
            x=clean_weights(x_raw),
            x_raw=x_raw,
            eta=float(z[lp["i_eta"]]),
            lam=None if lp["i_lam"] is None else float(z[lp["i_lam"]]),
            objective=objective,
        )

    def allocate(self, belief):
        """Renvoie seulement les poids optimaux."""
        return self.solve(belief).x

    def describe(self):
        """Parametres enregistres dans les resultats (epsilon seulement pour la DRO)."""
        out = {"alpha": self.alpha, "rho": self.rho}
        if self.epsilon is not None:
            out["epsilon"] = self.epsilon
        return out


class CVaRSAA(CVaRDRO):
    """Allocateur mean-CVaR SAA : minimise la moyenne ponderee de l(x, eta, xi_t).

    C'est le benchmark du rapport final (section 2.3) : meme LP que la DRO, mais sans lambda.
    """

    def __init__(self, alpha=0.2, rho=10.0):
        super().__init__(epsilon=None, alpha=alpha, rho=rho)
