"""Programmes lineaires mean-CVaR : SAA et DRO Wasserstein (rapport final, sections 2 a 4).

Ce fichier construit les donnees (c, A_ub, b_ub, A_eq, b_eq, bornes) du LP a resoudre ; la
resolution elle-meme est faite par solvers/highs.py.

Notations : d actifs, N scenarios de rendements xi_t avec un poids w_t chacun (somme des
w_t = 1 ; w_t = 1/N pour la loi empirique, poids kNN ou Nadaraya-Watson en contextuel),
niveau de CVaR alpha dans (0, 1], poids de la CVaR rho > 0, rayon epsilon >= 0.

La perte "enveloppe" de Rockafellar-Uryasev est le maximum de deux fonctions affines :
    l(x, eta, xi) = max( a1 * x^T xi + b1 * eta ,  a2 * x^T xi + b2 * eta )
    avec a1 = -1, b1 = rho, a2 = -1 - rho/alpha, b2 = rho * (1 - 1/alpha).

SAA (rapport, equation SAA). Variables z = [x (d), eta, s (N)] :
    minimiser    somme_t w_t s_t
    sous         a_k xi_t^T x + b_k eta - s_t <= 0     pour tout t et k = 1, 2
                 somme des x = 1, x >= 0 ; eta et s libres.

DRO-LP (boule de Wasserstein d'ordre 1 de rayon epsilon, norme l1 sur les rendements,
support non borne) [1, corollaire 5.1]. Variables z = [x, eta, lambda, s] :
    minimiser    lambda * epsilon + somme_t w_t s_t
    sous         a_k xi_t^T x + b_k eta - s_t <= 0     pour tout t et k = 1, 2
                 (1 + rho/alpha) x_i - lambda <= 0      pour tout actif i
                 somme des x = 1, x >= 0, lambda >= 0 ; eta et s libres.
La contrainte de Lipschitz vient de |a_k| x_i <= lambda ; seule k = 2 est active car
|a2| > |a1| (rapport final, section 3).

Taille du DRO-LP : d + N + 2 variables et 2N + d + 1 contraintes, quel que soit epsilon
[1, remarque 5.5]. eta est place hors du sup (rapport final, section 3), comme dans [1, 7.1].
"""

import numpy as np


def cvar_coefficients(alpha, rho):
    """Renvoie les coefficients (a1, a2, b1, b2) des deux morceaux affines de la perte l."""
    if not 0 < alpha <= 1:
        raise ValueError("alpha doit etre dans (0, 1].")
    if rho <= 0:
        raise ValueError("rho doit etre > 0.")
    a1, a2 = -1.0, -1.0 - rho / alpha
    b1, b2 = rho, rho * (1.0 - 1.0 / alpha)
    return a1, a2, b1, b2


def loss(x, eta, xi, alpha, rho):
    """Calcule la perte l(x, eta, xi_t) pour chaque scenario (chaque ligne de xi).

    Sert surtout aux tests : la moyenne ponderee de l au point optimal doit redonner la
    valeur optimale du LP.
    """
    a1, a2, b1, b2 = cvar_coefficients(alpha, rho)
    port = xi @ x  # rendement du portefeuille dans chaque scenario
    return np.maximum(a1 * port + b1 * eta, a2 * port + b2 * eta)


def build_mean_cvar_lp(xi, w, alpha, rho, epsilon=None):
    """Construit le LP SAA (epsilon=None) ou le DRO-LP (epsilon >= 0).

    Entrees : xi (N, d) scenarios de rendements, w (N,) leurs poids, alpha, rho, epsilon.
    Renvoie un dictionnaire avec les donnees du LP (cles c, A_ub, b_ub, A_eq, b_eq, lb, ub,
    au format de solvers.highs.solve_lp) et la position des variables dans z
    (i_eta, i_lam qui vaut None pour SAA, i_s debut du bloc s).
    """
    xi = np.asarray(xi, dtype=float)
    w = np.asarray(w, dtype=float)
    n, d = xi.shape
    a1, a2, b1, b2 = cvar_coefficients(alpha, rho)
    dro = epsilon is not None  # True : DRO-LP (avec lambda) ; False : SAA
    if dro and epsilon < 0:
        raise ValueError("epsilon doit etre >= 0.")

    # Positions des variables dans z = [x, eta, (lambda), s]
    i_eta = d
    i_lam = d + 1 if dro else None
    i_s = d + 2 if dro else d + 1
    n_var = i_s + n

    # Objectif : somme_t w_t s_t (+ epsilon * lambda pour la DRO)
    c = np.zeros(n_var)
    c[i_s:] = w
    if dro:
        c[i_lam] = epsilon

    # Contraintes d'epigraphe : lignes 0 a N-1 pour k = 1, lignes N a 2N-1 pour k = 2
    n_rows = 2 * n + (d if dro else 0)
    A_ub = np.zeros((n_rows, n_var))
    A_ub[:n, :d] = a1 * xi  # a1 * xi_t^T x
    A_ub[:n, i_eta] = b1  # + b1 * eta
    A_ub[:n, i_s:] = -np.eye(n)  # - s_t
    A_ub[n:2 * n, :d] = a2 * xi
    A_ub[n:2 * n, i_eta] = b2
    A_ub[n:2 * n, i_s:] = -np.eye(n)

    # Contraintes de Lipschitz (DRO seulement) : (1 + rho/alpha) x_i - lambda <= 0
    if dro:
        A_ub[2 * n:, :d] = (1.0 + rho / alpha) * np.eye(d)
        A_ub[2 * n:, i_lam] = -1.0
    b_ub = np.zeros(n_rows)

    # Budget : somme des x = 1
    A_eq = np.zeros((1, n_var))
    A_eq[0, :d] = 1.0
    b_eq = np.array([1.0])

    # Bornes : x >= 0, lambda >= 0, eta et s libres
    lb = np.full(n_var, -np.inf)
    ub = np.full(n_var, np.inf)
    lb[:d] = 0.0
    if dro:
        lb[i_lam] = 0.0

    return {"c": c, "A_ub": A_ub, "b_ub": b_ub, "A_eq": A_eq, "b_eq": b_eq, "lb": lb, "ub": ub,
            "i_eta": i_eta, "i_lam": i_lam, "i_s": i_s}
