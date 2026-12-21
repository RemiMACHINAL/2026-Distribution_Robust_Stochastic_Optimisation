"""Estimateur empirique : loi uniforme sur les N rendements de la fenetre d'estimation.

C'est la loi utilisee par SAA et par la DRO Wasserstein sans contexte.
"""

from quantlab.models.base import Belief


class EmpiricalEstimator:
    """Renvoie la loi empirique (poids 1/N) des rendements de la fenetre."""

    def predict(self, view):
        """Belief empirique construit avec les rendements de la vue."""
        return Belief.empirical(view.returns_array())

    def describe(self):
        """Aucun parametre a enregistrer."""
        return {}
