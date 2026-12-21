"""Tests de la calibration par validation temporelle (decoupage, choix du meilleur, ex aequo)."""

import numpy as np
import pytest

from quantlab.allocation.cvar_dro import CVaRDRO
from quantlab.data.views import MarketData
from quantlab.experiments.calibration import CalibratedStrategy, validation_splits
from quantlab.models.empirical import EmpiricalEstimator
from quantlab.strategies.composed import ComposedStrategy


def test_splits_are_ordered_and_non_overlapping():
    """4 blocs de validation de 8 semaines a la fin de la fenetre, chacun apres son entrainement."""
    sp = validation_splits(100, n_folds=4, block=8)
    assert len(sp) == 4
    for (a, b), (c, e) in sp:
        assert b - a == 68 and e - c == 8  # entrainement de 100 - 32 = 68 semaines
        assert c >= b  # validation strictement posterieure a l'entrainement
    assert sp[-1][1][1] == 100  # le dernier bloc finit a la fin de la fenetre
    with pytest.raises(ValueError):
        validation_splits(32, 4, 8)  # fenetre trop courte


def _dro(eps):
    """Strategie DRO empirique de rayon eps."""
    return ComposedStrategy(EmpiricalEstimator(), CVaRDRO(eps))


def test_calibration_picks_argmax_and_refits_on_full_window(weekly_returns):
    """Le candidat choisi a le meilleur Sharpe de validation, puis il est reestime sur toute la fenetre."""
    view = MarketData(weekly_returns).view(until=weekly_returns.index[150], window=104)
    grid = [0.0, 1e-3, 1e-2, 1.0]
    s = CalibratedStrategy("DRO", _dro, grid, "epsilon")
    w = s.decide(view)
    assert s.chosen == grid[int(np.argmax(s.validation_scores(view)))]
    assert s.describe()["epsilon"] == s.chosen
    # meme decision qu'une strategie a epsilon fixe estimee sur toute la fenetre
    np.testing.assert_allclose(w, _dro(s.chosen).decide(view))


def test_ties_choose_first_candidate(weekly_returns):
    """En cas d'egalite, le premier candidat de la grille est retenu."""
    view = MarketData(weekly_returns).view(until=weekly_returns.index[150], window=104)
    s = CalibratedStrategy("DRO", _dro, [1.0, 10.0], "epsilon")  # les deux donnent l'equipondere
    s.decide(view)
    assert s.chosen == 1.0
