"""Robustesse des resultats : couts de transaction et tests de significativite (rapport final, section 6.7).

Ce script ne refait aucune optimisation : il relit les rendements deja enregistres par les
experiences 1 et 2 (results/<experience>/N<fenetre>/<strategie>/returns.csv).

1) Couts de transaction. Les decisions ne dependent pas des couts (ni l'optimisation ni la
   calibration ne les utilisent), donc on peut les appliquer apres coup, avec exactement la
   formule du backtest : a chaque rebalancement, cout = c * turnover et rendement net de la
   premiere semaine = r - cout * (1 + r).

2) Tests de significativite. Pour deux strategies A et B evaluees sur les memes semaines, on
   estime la loi de la difference d'une mesure (Sharpe ou CVaR a 20 %) par bootstrap par blocs
   circulaires : on tire des blocs de BLOCK semaines consecutives (en revenant au debut apres la
   fin), les memes pour A et B, ce qui conserve la dependance temporelle et la correlation entre
   strategies. L'idee suit Ledoit et Wolf (2008). Le p-value bilateral est la proportion des
   differences bootstrap centrees qui depassent, en valeur absolue, la difference observee.

Usage :

    python -m quantlab.experiments.robustness
"""

import numpy as np
import pandas as pd

from quantlab.backtest.metrics.core import empirical_cvar, sharpe_ratio, summarize
from quantlab.experiments.runner import RESULTS_DIR

WINDOWS = (104, 156, 260)
PORTFOLIOS = ("global12", "alt12")
COSTS_BPS = (10.0, 25.0)  # couts testes, en points de base par unite de turnover
BLOCK = 8  # longueur des blocs du bootstrap (semaines) : la duree d'un rebalancement
N_BOOT = 5000  # nombre de tirages bootstrap
SEED = 0  # graine fixe : resultats reproductibles

# Paires testees : (experience, strategie A, strategie B) ; on teste mesure(A) - mesure(B)
PAIRS = (("nocontext", "DRO", "SAA"), ("contextual", "kNN-SAA", "SAA"), ("contextual", "kNN-DRO", "SAA"),
         ("nocontext", "EW", "DRO"), ("nocontext", "EW", "SAA"))


def load_returns(experiment, portfolio, N, strategy):
    """Rendements enregistres (colonnes gross, net, turnover, cost, rebalance) d'une strategie."""
    path = RESULTS_DIR / f"{experiment}_{portfolio}" / f"N{N}" / strategy.replace(" ", "_").replace("=", "")
    return pd.read_csv(path / "returns.csv", index_col=0, parse_dates=True)


def with_costs(returns, c_bps):
    """Recalcule la colonne net avec un cout proportionnel c_bps (meme formule que le backtest)."""
    out = returns.copy()
    reb = out["rebalance"].astype(bool)
    cost = c_bps / 1e4 * out["turnover"]  # turnover non nul seulement aux rebalancements
    out["cost"] = cost.where(reb, 0.0)
    out["net"] = out["gross"] - out["cost"] * (1.0 + out["gross"])
    return out


def cost_table():
    """Sharpe et rendement annualise avec 0, 10 et 25 points de base de couts."""
    rows = []
    for p in PORTFOLIOS:
        for N in WINDOWS:
            for exp, names in (("nocontext", ("EW", "Markowitz", "SAA", "DRO")),
                               ("contextual", ("kNN-SAA", "kNN-DRO", "NW-SAA", "NW-DRO"))):
                for name in names:
                    r = load_returns(exp, p, N, name)
                    w = pd.DataFrame([[1.0]])  # poids non utilises ici (seulement pour summarize)
                    row = {"portfolio": p, "N": N, "strategy": name}
                    for c in (0.0,) + COSTS_BPS:
                        m = summarize(with_costs(r, c), w)
                        row[f"sharpe_{c:g}bps"] = m["sharpe"]
                        row[f"ann_return_{c:g}bps"] = m["ann_return"]
                    rows.append(row)
    return pd.DataFrame(rows)


def circular_block_indices(n, block, rng):
    """Indices d'un tirage bootstrap par blocs circulaires de longueur ``block`` (n indices)."""
    starts = rng.integers(0, n, size=int(np.ceil(n / block)))  # debut de chaque bloc
    idx = (starts[:, None] + np.arange(block)[None, :]) % n  # blocs, en revenant au debut
    return idx.ravel()[:n]


def bootstrap_test(a, b, stat, block=BLOCK, n_boot=N_BOOT, seed=SEED):
    """Difference observee stat(a) - stat(b), intervalle a 95 % et p-value bilateral (bootstrap)."""
    rng = np.random.default_rng(seed)
    diff = stat(a) - stat(b)
    boots = np.empty(n_boot)
    for k in range(n_boot):
        idx = circular_block_indices(len(a), block, rng)  # memes semaines pour a et b
        boots[k] = stat(a[idx]) - stat(b[idx])
    p_value = float(np.mean(np.abs(boots - diff) >= abs(diff)))  # loi centree sous H0 : difference nulle
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return diff, lo, hi, p_value


def significance_table():
    """Tests sur le Sharpe et sur la CVaR a 20 % des paires PAIRS, pour chaque portefeuille et fenetre."""
    stats = {"sharpe": sharpe_ratio, "cvar_20": lambda r: empirical_cvar(-r, 0.2)}
    rows = []
    for p in PORTFOLIOS:
        for N in WINDOWS:
            for exp, A, B in PAIRS:
                # la strategie B (SAA ou DRO) est la meme dans les deux experiences
                exp_b = "nocontext" if B in ("SAA", "DRO") else exp
                a = load_returns(exp, p, N, A)["net"].to_numpy()
                b = load_returns(exp_b, p, N, B)["net"].to_numpy()
                for sname, f in stats.items():
                    diff, lo, hi, pv = bootstrap_test(a, b, f)
                    rows.append({"portfolio": p, "N": N, "A": A, "B": B, "stat": sname,
                                 "diff": diff, "ci_low": lo, "ci_high": hi, "p_value": pv})
    return pd.DataFrame(rows)


def main():
    """Ecrit results/robustness/costs.csv et results/robustness/significance.csv."""
    out = RESULTS_DIR / "robustness"
    out.mkdir(parents=True, exist_ok=True)
    costs = cost_table()
    costs.to_csv(out / "costs.csv", index=False)
    sig = significance_table()
    sig.to_csv(out / "significance.csv", index=False)
    pd.set_option("display.width", 200)
    print(costs.round(3).to_string())
    print(sig.round(4).to_string())
    print(f"Resultats : {out}")


if __name__ == "__main__":
    main()
