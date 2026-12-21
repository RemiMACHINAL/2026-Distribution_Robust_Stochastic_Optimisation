"""Portefeuille equipondere : chaque actif recoit le poids 1/d.

C'est la reference la plus simple ; il n'utilise du Belief que le nombre d'actifs.
"""

import numpy as np


class EqualWeight:
    """Allocateur equipondere (aucun parametre)."""

    def allocate(self, belief):
        """Renvoie le vecteur (1/d, ..., 1/d)."""
        d = belief.n_assets
        return np.full(d, 1.0 / d)

    def describe(self):
        """Aucun parametre a enregistrer."""
        return {}
