"""Strategie = estimateur + allocateur.

Une strategie est un objet avec :
- name : nom affiche dans les resultats ;
- decide(view) : poids cibles (d,) a la date view.asof, calcules avec la seule DataView
  (fenetre d'estimation tronquee a la date de decision) ;
- describe() : hyperparametres courants, enregistres dans les resultats a chaque date.

ComposedStrategy ne fait aucun calcul : decide = allocator.allocate(estimator.predict(view)).
La strategie calibree par validation temporelle est dans experiments/calibration.py.
"""

from quantlab.allocation.base import check_weights


class ComposedStrategy:
    """Assemble un estimateur (donnees -> Belief) et un allocateur (Belief -> poids)."""

    def __init__(self, estimator, allocator, name=None):
        self.estimator = estimator
        self.allocator = allocator
        # nom par defaut : "NomEstimateur+NomAllocateur"
        self.name = name or f"{type(estimator).__name__}+{type(allocator).__name__}"

    def decide(self, view):
        """Estime la loi des rendements sur la vue, puis calcule les poids du portefeuille."""
        belief = self.estimator.predict(view)
        x = self.allocator.allocate(belief)
        check_weights(x, view.returns.shape[1])  # cadre long-only : x >= 0 et somme des x = 1
        return x

    def describe(self):
        """Parametres de l'estimateur et de l'allocateur, reunis dans un seul dictionnaire."""
        return {**self.estimator.describe(), **self.allocator.describe()}
