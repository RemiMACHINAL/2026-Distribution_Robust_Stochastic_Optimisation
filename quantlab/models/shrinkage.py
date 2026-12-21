"""Estimation de la moyenne et de la covariance avec shrinkage, pour Markowitz [3].

- Covariance : shrinkage de Ledoit-Wolf (2004, "A well-conditioned estimator for
  large-dimensional covariance matrices") vers la cible m * I, ou m est la variance moyenne
  des actifs ; l'intensite du shrinkage est estimee par leur formule.
- Moyenne : moyenne empirique de chaque actif, retrecie vers la moyenne commune a tous les
  actifs, avec une intensite fixee mu_shrinkage (0.5 dans les experiences).

Le shrinkage rend les estimations plus stables (moins sensibles au bruit de l'echantillon).
Tout est calcule sur la fenetre d'estimation recue.
"""

import numpy as np

from quantlab.models.base import Belief


def ledoit_wolf_cov(X):
    """Covariance de Ledoit-Wolf des rendements X (T dates, d actifs).

    Renvoie (Sigma, delta) avec Sigma = delta * m * I + (1 - delta) * S, ou S est la
    covariance empirique (division par T) et delta dans [0, 1] l'intensite du shrinkage.
    """
    T, d = X.shape
    Xc = X - X.mean(axis=0)  # rendements centres
    S = Xc.T @ Xc / T  # covariance empirique
    m = np.trace(S) / d  # variance moyenne : la cible est m * I
    d2 = np.sum((S - m * np.eye(d)) ** 2) / d  # distance entre S et la cible
    if d2 <= 0:
        return S, 0.0
    # b_bar2 : estimation de l'erreur d'estimation de S (formule de Ledoit-Wolf)
    b_bar2 = sum(np.sum((np.outer(x, x) - S) ** 2) for x in Xc) / (T**2 * d)
    delta = min(b_bar2, d2) / d2
    return delta * m * np.eye(d) + (1.0 - delta) * S, float(delta)


class ShrinkageMomentsEstimator:
    """Estimateur des moments (moyenne et covariance) avec shrinkage.

    Le Belief renvoye est la loi empirique de la fenetre, completee par mu et cov.
    """

    def __init__(self, mu_shrinkage=0.5):
        if not 0 <= mu_shrinkage <= 1:
            raise ValueError("mu_shrinkage doit etre dans [0, 1].")
        self.mu_shrinkage = mu_shrinkage
        self.lw_delta = None  # intensite de Ledoit-Wolf de la derniere estimation

    def predict(self, view):
        """Calcule mu et cov sur la fenetre et les renvoie dans un Belief."""
        X = view.returns_array()
        mean = X.mean(axis=0)
        # moyenne de chaque actif retrecie vers la moyenne commune mean.mean()
        mu = (1.0 - self.mu_shrinkage) * mean + self.mu_shrinkage * mean.mean()
        cov, self.lw_delta = ledoit_wolf_cov(X)
        return Belief.empirical(X, mu=mu, cov=cov)

    def describe(self):
        """Parametres enregistres dans les resultats."""
        return {"mu_shrinkage": self.mu_shrinkage, "lw_delta": self.lw_delta}
