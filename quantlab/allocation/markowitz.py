"""Allocateur de Markowitz [3] : compromis moyenne-variance.

Il resout le QP  minimiser  -mu^T x + (nu/2) x^T Sigma x  sur le simplexe (x >= 0,
somme des x = 1), ou nu est l'aversion au risque. La moyenne mu et la covariance Sigma
sont lues dans le Belief (belief.mu, belief.cov) ; elles sont calculees par
models.shrinkage.ShrinkageMomentsEstimator.
"""

import numpy as np

from quantlab.allocation.base import clean_weights
from quantlab.allocation.solvers.highs import solve_qp


class Markowitz:
    """Allocateur moyenne-variance d'aversion au risque nu (nu > 0)."""

    def __init__(self, nu=10.0):
        if nu <= 0:
            raise ValueError("nu doit etre > 0.")
        self.nu = float(nu)

    def allocate(self, belief):
        """Resout le QP de Markowitz et renvoie les poids nettoyes."""
        d = len(belief.mu)
        x = solve_qp(
            c=-np.asarray(belief.mu),  # partie lineaire : -mu^T x
            Q=self.nu * np.asarray(belief.cov),  # partie quadratique : 1/2 x^T (nu Sigma) x
            A_eq=np.ones((1, d)), b_eq=np.array([1.0]),  # somme des x = 1
            lb=np.zeros(d), ub=np.full(d, np.inf),  # x >= 0
        )
        return clean_weights(x, tol=1e-8)

    def describe(self):
        """Parametre enregistre dans les resultats."""
        return {"nu": self.nu}
