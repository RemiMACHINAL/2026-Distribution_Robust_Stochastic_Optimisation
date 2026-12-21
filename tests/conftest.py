"""Donnees de test partagees par tous les fichiers de tests (fixtures pytest).

Les tests n'utilisent jamais les vraies donnees : ils travaillent sur des rendements simules
avec une graine fixe, pour etre rapides et reproductibles.
"""

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def weekly_returns():
    """200 semaines de rendements simules pour 4 actifs A, B, C, D (graine fixe)."""
    rng = np.random.default_rng(0)
    idx = pd.date_range("2015-01-02", periods=200, freq="W-FRI")
    return pd.DataFrame(rng.normal(0.001, 0.02, size=(200, 4)), index=idx, columns=list("ABCD"))
