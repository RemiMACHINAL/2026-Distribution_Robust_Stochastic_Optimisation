"""Tests du LP mean-CVaR SAA / DRO (rapport final, sections 2 a 4).

On verifie les proprietes theoriques du rapport : egalite SAA / DRO pour epsilon = 0,
portefeuille equipondere pour epsilon grand, proposition 1 (DRO = SAA + penalite sur le plus
gros poids), contraintes, poids nuls (kNN), monotonie en epsilon, cas calcule a la main et
formule de Rockafellar-Uryasev.
"""

import numpy as np
import pytest
from scipy.optimize import linprog

from quantlab.allocation.cvar_dro import CVaRDRO, CVaRSAA
from quantlab.allocation.problems.mean_cvar import build_mean_cvar_lp, cvar_coefficients, loss
from quantlab.backtest.metrics.core import empirical_cvar
from quantlab.models.base import Belief

ALPHA, RHO = 0.2, 10.0
C = 1 + RHO / ALPHA  # constante de Lipschitz (1 + rho/alpha)


@pytest.fixture
def belief():
    """Loi empirique de 120 rendements simules a queues epaisses (Student a 4 degres) pour 6 actifs."""
    rng = np.random.default_rng(0)
    return Belief.empirical(rng.standard_t(df=4, size=(120, 6)) * 0.02 + 0.002)


def _value(x, xi, w):
    """E_w[perte] + rho * CVaR_alpha(perte) calcule SANS LP (par tri des pertes), pour x donne."""
    L = -(xi @ x)
    return float(w @ L + RHO * empirical_cvar(L, ALPHA, w))


def _scipy_solve(lp):
    """Resout le LP avec scipy : un chemin de code independant de solvers/highs.py."""
    bounds = [(None if np.isinf(l) else l, None if np.isinf(u) else u) for l, u in zip(lp["lb"], lp["ub"])]
    res = linprog(lp["c"], A_ub=lp["A_ub"], b_ub=lp["b_ub"], A_eq=lp["A_eq"], b_eq=lp["b_eq"], bounds=bounds,
                  method="highs")
    assert res.status == 0
    return res


def test_1_epsilon_zero_equals_saa(belief):
    """Avec epsilon = 0, le DRO-LP donne la meme valeur et la meme solution que SAA."""
    saa, dro = CVaRSAA(ALPHA, RHO).solve(belief), CVaRDRO(0.0, ALPHA, RHO).solve(belief)
    assert dro.objective == pytest.approx(saa.objective, abs=1e-7)
    np.testing.assert_allclose(dro.x, saa.x, atol=1e-6)


def test_2_large_epsilon_gives_equal_weights(belief):
    """Avec epsilon tres grand, la solution tend vers l'equipondere [1, proposition 7.2(i)]."""
    x = CVaRDRO(1e3, ALPHA, RHO).allocate(belief)
    np.testing.assert_allclose(x, 1 / belief.n_assets, atol=1e-6)


@pytest.mark.parametrize("eps", [1e-4, 1e-3, 5e-3])
def test_3_proposition_1(belief, eps):
    """Proposition 1 : valeur DRO = min SAA + epsilon * (1 + rho/alpha) * max_i x_i."""
    dro = CVaRDRO(eps, ALPHA, RHO).solve(belief)
    # (a) lambda optimal = (1 + rho/alpha) * max_i x_i
    assert dro.lam == pytest.approx(C * dro.x_raw.max(), abs=1e-8)
    # (b) LP penalise construit a la main : variables [x, eta, s, m] avec m >= x_i,
    #     objectif somme w_t s_t + epsilon * C * m, resolu avec scipy
    xi, w = belief.xi, belief.w
    n, d = xi.shape
    a1, a2, b1, b2 = cvar_coefficients(ALPHA, RHO)
    A = np.zeros((2 * n + d, d + 1 + n + 1))
    for k, (a, b) in enumerate([(a1, b1), (a2, b2)]):
        A[k * n:(k + 1) * n, :d] = a * xi
        A[k * n:(k + 1) * n, d] = b
        A[k * n:(k + 1) * n, d + 1:d + 1 + n] = -np.eye(n)
    A[2 * n:, :d] = np.eye(d)  # x_i - m <= 0
    A[2 * n:, -1] = -1.0
    c = np.concatenate([np.zeros(d + 1), w, [eps * C]])
    a_eq = np.concatenate([np.ones(d), np.zeros(n + 2)])[None, :]
    bounds = [(0, None)] * d + [(None, None)] * (n + 1) + [(0, None)]
    ref = linprog(c, A_ub=A, b_ub=np.zeros(2 * n + d), A_eq=a_eq, b_eq=[1.0], bounds=bounds, method="highs")
    assert ref.status == 0
    assert dro.objective == pytest.approx(ref.fun, abs=1e-8)
    # (c) meme valeur calculee sans LP au point optimal
    assert dro.objective == pytest.approx(_value(dro.x_raw, xi, w) + eps * C * dro.x_raw.max(), abs=1e-7)


@pytest.mark.parametrize("eps", [0.0, 1e-3, 1e-1])
def test_4_constraints(belief, eps):
    """Les poids sont positifs et somment a 1."""
    x = CVaRDRO(eps, ALPHA, RHO).allocate(belief)
    assert x.min() >= -1e-9 and abs(x.sum() - 1) <= 1e-9


def test_5_uniform_weights_equal_noncontextual(belief):
    """Des poids uniformes donnes explicitement redonnent exactement le cas sans contexte."""
    n = belief.xi.shape[0]
    explicit = Belief(xi=belief.xi, w=np.full(n, 1 / n))
    a, b = CVaRDRO(1e-3).solve(belief), CVaRDRO(1e-3).solve(explicit)
    assert a.objective == pytest.approx(b.objective, abs=1e-12)
    np.testing.assert_allclose(a.x, b.x, atol=1e-12)


def test_6_dropping_zero_weights(belief):
    """Cas kNN : retirer les scenarios de poids nul ne change ni la valeur ni la solution."""
    n, k = belief.xi.shape[0], 30
    w = np.zeros(n)
    w[np.random.default_rng(3).choice(n, k, replace=False)] = 1 / k  # 30 "voisins" de poids 1/30
    full = Belief(xi=belief.xi, w=w)
    reduced = full.drop_zero_weights()
    for eps in (0.0, 1e-3):
        # resolution SANS suppression (LP complet) contre resolution avec suppression (allocateur)
        lp = build_mean_cvar_lp(full.xi, full.w, ALPHA, RHO, eps)
        r_full = _scipy_solve(lp)
        r_red = CVaRDRO(eps).solve(reduced)
        assert r_red.objective == pytest.approx(r_full.fun, abs=1e-8)
        assert r_red.objective == pytest.approx(CVaRDRO(eps).solve(full).objective, abs=1e-12)
        assert len(lp["c"]) == 6 + n + 2  # taille d + N + 2 du rapport


def test_7_max_weight_nonincreasing_in_epsilon(belief):
    """Le plus gros poids diminue (ou reste egal) quand epsilon augmente, jusqu'a 1/d."""
    grid = [0.0, 1e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1]
    m = [CVaRDRO(e).allocate(belief).max() for e in grid]
    assert all(m[i + 1] <= m[i] + 1e-7 for i in range(len(m) - 1))
    assert m[-1] == pytest.approx(1 / 6, abs=1e-7)


@pytest.mark.parametrize("eps, x_star, value", [
    (0.0, [1.0, 0.0], 11 * -0.02),
    (0.005, [1.0, 0.0], 11 * (-0.02 + 0.005)),
    (0.02, [0.5, 0.5], 11 * (-0.015 + 0.01)),
])
def test_8_toy_case(eps, x_star, value):
    """Cas jouet calcule a la main : d = 2, 3 scenarios, alpha = 1 (la CVaR vaut l'esperance).

    Objectif = (1 + rho) * (-mu^T x) + epsilon * (1 + rho) * max_i x_i avec mu = (0.02, 0.01).
    Sur x = (t, 1 - t) avec t >= 1/2, la pente vaut (1 + rho)(-0.01 + epsilon) : t = 1 si
    epsilon < 0.01 et t = 1/2 si epsilon > 0.01.
    """
    xi = np.array([[0.03, 0.00], [0.01, 0.02], [0.02, 0.01]])
    sol = CVaRDRO(eps, alpha=1.0, rho=10.0).solve(Belief.empirical(xi))
    np.testing.assert_allclose(sol.x, x_star, atol=1e-9)
    assert sol.objective == pytest.approx(value, abs=1e-10)


@pytest.mark.parametrize("alpha", [0.2, 0.05, 0.37, 1.0])
def test_9_rockafellar_uryasev_matches_sorted_cvar(alpha):
    """Rockafellar-Uryasev : min sur eta de eta + E[(L - eta)+] / alpha = CVaR calculee par tri."""
    rng = np.random.default_rng(7)
    L = rng.normal(size=53)
    w = rng.uniform(0.1, 1.0, size=53)
    w /= w.sum()
    # fonction convexe et affine par morceaux en eta : son minimum est atteint en un point de L
    ru = min(eta + (w @ np.maximum(L - eta, 0.0)) / alpha for eta in L)
    assert ru == pytest.approx(empirical_cvar(L, alpha, w), abs=1e-12)


def test_9b_saa_value_equals_mean_plus_rho_cvar(belief):
    """La valeur optimale SAA vaut E[perte] + rho * CVaR, et la moyenne de l au point optimal."""
    sol = CVaRSAA(ALPHA, RHO).solve(belief)
    assert sol.objective == pytest.approx(_value(sol.x_raw, belief.xi, belief.w), abs=1e-8)
    l = loss(sol.x_raw, sol.eta, belief.xi, ALPHA, RHO)
    assert belief.w @ l == pytest.approx(sol.objective, abs=1e-8)


def test_lp_size_matches_report():
    """Le DRO-LP a d + N + 2 variables et 2N + d + 1 contraintes (rapport final, section 3)."""
    lp = build_mean_cvar_lp(np.zeros((10, 3)) + 0.01, np.full(10, 0.1), ALPHA, RHO, 0.1)
    assert len(lp["c"]) == 3 + 10 + 2
    assert lp["A_ub"].shape[0] + lp["A_eq"].shape[0] == 2 * 10 + 3 + 1
