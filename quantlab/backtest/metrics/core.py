"""Metriques de performance hors echantillon, calculees a partir des rendements et des poids.

Conventions (rapport final, section 5.3) :
- rendements simples par semaine ; periods_per_year = 52 ;
- rendement annualise = moyenne arithmetique * 52 ;
- volatilite annualisee = ecart-type (ddof = 1) * racine(52) ;
- ratio de Sharpe annualise = moyenne / ecart-type * racine(52), SANS taux sans risque ;
- CVaR empirique des pertes L = -r au niveau alpha : moyenne des alpha * 100 % pires pertes,
  calculee exactement sur la loi empirique (une fraction d'observation est comptee quand
  alpha * N n'est pas entier) [2] ;
- drawdown maximal = plus grande baisse relative de la valeur depuis son plus haut.
"""

import numpy as np


def annualized_mean(r, periods_per_year=52):
    """Rendement moyen annualise."""
    return float(np.mean(r) * periods_per_year)


def annualized_vol(r, periods_per_year=52):
    """Volatilite annualisee (ecart-type avec ddof = 1)."""
    return float(np.std(r, ddof=1) * np.sqrt(periods_per_year))


def sharpe_ratio(r, periods_per_year=52):
    """Ratio de Sharpe annualise sans taux sans risque ; 0 si la volatilite est nulle."""
    r = np.asarray(r, dtype=float)
    sd = np.std(r, ddof=1)
    if sd == 0 or not np.isfinite(sd):
        return 0.0
    return float(np.mean(r) / sd * np.sqrt(periods_per_year))


def empirical_cvar(losses, alpha, weights=None):
    """CVaR au niveau alpha des pertes ``losses`` (poids ``weights``, uniformes par defaut).

    C'est la moyenne des pertes de la queue de masse alpha : on trie les pertes de la plus
    grande a la plus petite et on accumule leurs poids jusqu'a alpha ; la perte a cheval sur
    le seuil n'est comptee que pour la fraction manquante.
    """
    if not 0 < alpha <= 1:
        raise ValueError("alpha doit etre dans (0, 1].")
    L = np.asarray(losses, dtype=float)
    w = np.full(L.shape[0], 1.0 / L.shape[0]) if weights is None else np.asarray(weights, dtype=float)
    order = np.argsort(-L, kind="stable")  # pertes de la plus grande a la plus petite
    L, w = L[order], w[order]
    cum_before = np.concatenate([[0.0], np.cumsum(w)[:-1]])  # masse deja prise avant chaque perte
    take = np.clip(alpha - cum_before, 0.0, w)  # masse prise sur chaque perte (au total alpha)
    return float(take @ L / alpha)


def max_drawdown(r):
    """Drawdown maximal : max sur t de 1 - V_t / (plus haut de V avant t), V = valeur cumulee."""
    v = np.cumprod(1.0 + np.asarray(r, dtype=float))  # valeur du portefeuille (depart a 1)
    peak = np.maximum.accumulate(np.concatenate([[1.0], v]))[1:]  # plus haut atteint jusqu'a t
    return float(np.max(1.0 - v / peak))


def avg_turnover(returns):
    """Turnover moyen par rebalancement, sans le premier (achat initial depuis le cash, turnover = 1)."""
    to = returns.loc[returns["rebalance"].astype(bool), "turnover"]
    return float(to.iloc[1:].mean()) if len(to) > 1 else 0.0


def summarize(returns, weights, periods_per_year=52, alphas=(0.2, 0.05)):
    """Toutes les metriques d'un Result, calculees sur les rendements nets.

    alphas : niveaux auxquels la CVaR hors echantillon est calculee (20 % et 5 %).
    """
    r = returns["net"].to_numpy()
    out = {
        "ann_return": annualized_mean(r, periods_per_year),
        "ann_vol": annualized_vol(r, periods_per_year),
        "sharpe": sharpe_ratio(r, periods_per_year),
        "max_drawdown": max_drawdown(r),
        "cum_return": float(np.prod(1.0 + r) - 1.0),
        "avg_turnover": avg_turnover(returns),
        "avg_max_weight": float(weights.max(axis=1).mean()),
        "avg_n_assets": float((weights > 1e-4).sum(axis=1).mean()),  # actifs de poids > 0.01 %
        "n_periods": int(len(r)),
    }
    for a in alphas:
        out[f"cvar_{int(round(a * 100))}"] = empirical_cvar(-r, a)
    return out
