"""Belief : l'objet qui relie les estimateurs aux allocateurs.

Un Belief est une loi discrete sur les rendements : N scenarios de rendements xi_t (un
vecteur de taille d par scenario) avec un poids de probabilite w_t par scenario
(w_t >= 0 et somme des w_t = 1).

- poids uniformes 1/N         -> loi empirique (SAA, DRO Wasserstein [1]) ;
- poids kNN / Nadaraya-Watson -> loi conditionnelle au contexte [4] (partie contextuelle) ;
- mu et cov                   -> moments estimes, utilises seulement par Markowitz.

Un estimateur est une classe avec deux methodes :
- predict(view) : renvoie un Belief calcule avec les seules donnees de la DataView
  (fenetre d'estimation, tronquee a la date de decision) ;
- describe() : dictionnaire de ses parametres, enregistre dans les resultats.
Un estimateur ne calcule jamais de poids de portefeuille.

References : [1] Mohajerin Esfahani et Kuhn (2018) ; [4] Bertsimas, McCord et Sturt (2023).
"""

from dataclasses import dataclass

import numpy as np


@dataclass
class Belief:
    """Loi discrete ponderee sur les rendements (voir l'en-tete du fichier)."""

    xi: np.ndarray  # (N, d) scenarios de rendements simples (en decimales, pas en %)
    w: np.ndarray  # (N,) poids de probabilite, positifs et de somme 1
    mu: np.ndarray | None = None  # (d,) rendement espere estime (Markowitz seulement)
    cov: np.ndarray | None = None  # (d, d) covariance estimee (Markowitz seulement)

    def __post_init__(self):
        """Verifie que les poids forment bien une loi de probabilite."""
        if abs(self.w.sum() - 1.0) > 1e-9 or np.any(self.w < 0):
            raise ValueError("Les poids w doivent etre >= 0 et sommer a 1.")

    @property
    def n_assets(self):
        """Nombre d'actifs d."""
        return self.xi.shape[1]

    @classmethod
    def empirical(cls, xi, mu=None, cov=None):
        """Loi empirique : chaque scenario recoit le poids 1/N."""
        n = xi.shape[0]
        return cls(xi=xi, w=np.full(n, 1.0 / n), mu=mu, cov=cov)

    def drop_zero_weights(self):
        """Renvoie le meme Belief sans les scenarios de poids nul (cas du kNN).

        La loi ne change pas, mais le LP a resoudre devient plus petit.
        """
        keep = self.w > 0
        return Belief(xi=self.xi[keep], w=self.w[keep], mu=self.mu, cov=self.cov)
