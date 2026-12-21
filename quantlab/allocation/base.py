"""Fonctions communes a tous les allocateurs : nettoyage et verification des poids.

Un allocateur est une classe avec deux methodes :
- allocate(belief) : transforme une croyance sur les rendements (models.base.Belief) en
  poids de portefeuille (vecteur de taille d) ;
- describe() : dictionnaire de ses parametres, enregistre dans les resultats.
Un allocateur ne lit jamais de donnees brutes : il ne recoit que le Belief.

Tous les portefeuilles du projet sont long-only et pleinement investis : les poids sont
positifs et somment a 1 (le "simplexe").
"""

import numpy as np


def clean_weights(x, tol=1e-10):
    """Nettoie des poids sortis d'un solveur pour qu'ils soient exactement dans le simplexe.

    Le solveur renvoie parfois des valeurs minuscules (1e-12, -1e-13...) a cause des
    arrondis : elles sont mises a 0, puis on renormalise pour que la somme fasse 1.
    Une valeur vraiment negative (inferieure a -tol) signale un probleme : on leve une erreur.
    """
    x = np.asarray(x, dtype=float).copy()
    if np.any(x < -tol):
        raise ValueError(f"Poids negatif au-dela de la tolerance : min = {x.min():.3e}.")
    x[np.abs(x) <= tol] = 0.0  # bruit numerique -> 0
    return x / x.sum()


def check_weights(x, d, tol=1e-9):
    """Verifie que x est un vecteur de d poids positifs qui somment a 1 (a tol pres).

    Simple garde-fou : leve une erreur si une strategie renvoie des poids invalides.
    """
    x = np.asarray(x)
    if x.shape != (d,) or not np.all(np.isfinite(x)) or np.any(x < -tol) or abs(x.sum() - 1.0) > tol:
        raise ValueError(f"Poids hors du simplexe : {x}.")
