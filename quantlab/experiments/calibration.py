"""Calibration d'un hyperparametre (epsilon, nu, k_frac, h, ou un couple) par validation temporelle.

Schema, a chaque date de decision et A L'INTERIEUR de la fenetre d'estimation de N observations :

    - n_folds blocs de validation consecutifs de ``block`` semaines, places a la fin de la fenetre ;
    - pour le bloc j, entrainement sur les N - n_folds * block observations qui le precedent
      immediatement (fenetre glissante de longueur fixe) ;
    - pour chaque candidat de la grille : decision sur le bloc d'entrainement, puis portefeuille
      tenu sans rebalancement (derive buy-and-hold, comme dans le backtest) sur le bloc de
      validation ;
    - critere : ratio de Sharpe des rendements de validation mis bout a bout (par defaut), ou
      toute autre fonction ``score`` de ces rendements (plus grand = meilleur) ;
    - en cas d'egalite : le premier candidat de la grille.

Puis la strategie est reestimee sur toute la fenetre avec le candidat retenu.
Les blocs de validation sont strictement posterieurs aux blocs d'entrainement, et la periode
de test (apres la date de decision) n'est jamais utilisee : la vue ne la contient pas.
"""

import numpy as np

from quantlab.backtest.metrics.core import sharpe_ratio
from quantlab.portfolio.drift import buy_and_hold


def validation_splits(n, n_folds=4, block=8):
    """Decoupage d'une fenetre de n observations en blocs d'entrainement et de validation.

    Renvoie une liste [((debut, fin) entrainement, (debut, fin) validation), ...] en positions
    dans la fenetre (fin exclue).
    """
    train_len = n - n_folds * block
    if train_len < 2:
        raise ValueError(f"Fenetre trop courte ({n}) pour {n_folds} blocs de {block}.")
    splits = []
    for j in range(n_folds):
        b = train_len + j * block  # debut du bloc de validation j
        splits.append(((b - train_len, b), (b, b + block)))
    return splits


class CalibratedStrategy:
    """Strategie qui choisit, a chaque decision, la meilleure valeur de ``grid`` par validation.

    make_strategy(valeur) construit la strategie correspondant a un candidat de la grille.
    param_name est le nom sous lequel la valeur choisie est enregistree dans les resultats.
    score(r) note les rendements de validation r (plus grand = meilleur) ; par defaut le Sharpe.
    """

    def __init__(self, name, make_strategy, grid, param_name, n_folds=4, block=8, score=sharpe_ratio):
        self.name = name
        self.make_strategy = make_strategy
        self.grid = list(grid)
        self.param_name = param_name
        self.n_folds = n_folds
        self.block = block
        self.score = score
        self.chosen = None  # valeur retenue a la derniere decision
        self.best_score = None  # son score de validation (Sharpe par defaut)
        self.inner = None  # strategie reestimee sur toute la fenetre

    def validation_scores(self, view):
        """Score de validation de chaque candidat de la grille (meme ordre que la grille)."""
        R = view.returns_array()
        splits = validation_splits(len(view), self.n_folds, self.block)
        scores = []
        for value in self.grid:
            r_val = []
            for (a, b), (c, e) in splits:
                w = self.make_strategy(value).decide(view.subview(a, b))  # decision sur l'entrainement
                r, _ = buy_and_hold(w, R[c:e])  # rendements sur le bloc de validation
                r_val.append(r)
            scores.append(self.score(np.concatenate(r_val)))
        return scores

    def decide(self, view):
        """Calibre sur la vue, puis decide avec le candidat retenu reestime sur toute la vue."""
        scores = self.validation_scores(view)
        self.best_score = max(scores)
        # premier candidat dont le score egale le meilleur (a 1e-12 pres, pour les arrondis)
        i = next(k for k, s in enumerate(scores) if s >= self.best_score - 1e-12)
        self.chosen = self.grid[i]
        self.inner = self.make_strategy(self.chosen)
        return self.inner.decide(view)

    def describe(self):
        """Parametres de la strategie retenue, valeur choisie et son Sharpe de validation."""
        out = self.inner.describe() if self.inner is not None else {}
        out[self.param_name] = self.chosen
        # nom de la cle : val_sharpe pour le critere par defaut, val_score sinon
        out["val_sharpe" if self.score is sharpe_ratio else "val_score"] = self.best_score
        return out
