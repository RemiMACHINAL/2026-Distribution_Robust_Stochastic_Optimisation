"""Boucle commune aux experiences : memes donnees, fenetres et dates de decision pour toutes
les strategies.

Les reglages communs (actifs, periode, rebalancement, couts, date de premiere decision) sont
definis ici une seule fois. Resultats ecrits dans results/<nom>/N<fenetre>/<strategie>/
(poids, rendements, meta.json), avec summary.csv par fenetre et summary_all.csv pour toutes
les fenetres. Relancer une experience ecrase ses resultats precedents.
"""

import time
from pathlib import Path

import pandas as pd

from quantlab.backtest.engine import run_backtest
from quantlab.backtest.metrics.core import summarize
from quantlab.data.build import load_market_data
from quantlab.data.universe import GLOBAL_12

ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = ROOT / "results"  # <racine du projet>/results

# Donnees
TICKERS = GLOBAL_12
START, END = "2007-01-01", "2026-11-30"
FREQ = "W-FRI"  # semaines se terminant le vendredi

# Backtest
REBALANCE_EVERY = 8  # une decision toutes les 8 semaines
C_BPS = 0.0  # couts de transaction nuls
# Premiere date de decision commune a toutes les fenetres : 1re date ou N = 260 est disponible
# (30/12/2011), donc premiere semaine de test le 06/01/2012 pour N = 104, 156 et 260.
FIRST_DECISION = "2011-12-30"


def run_experiment(name, make_strategies, windows, config, with_contexts=False, tickers=TICKERS):
    """Backteste les strategies de make_strategies() pour chaque fenetre de ``windows``.

    make_strategies est une fonction qui renvoie une liste de strategies neuves (on en cree
    de nouvelles pour chaque fenetre). ``config`` (parametres de l'experience) est enregistre
    avec chaque resultat. ``tickers`` : actifs du portefeuille (GLOBAL_12 par defaut). Renvoie le tableau des metriques (une ligne par fenetre et par strategie).
    """
    data = load_market_data(tickers, START, END, FREQ, with_contexts=with_contexts)
    print(f"Donnees : {data.dates[0].date()} -> {data.dates[-1].date()}, {len(data.dates)} semaines")
    config = {"tickers": tickers, "start": START, "end": END, "freq": FREQ, "windows": list(windows),
              "rebalance_every": REBALANCE_EVERY, "c_bps": C_BPS, "first_decision": FIRST_DECISION,
              "contexts": None if data.contexts is None else list(data.contexts.columns), **config}
    out_root = RESULTS_DIR / name
    rows = []
    for N in windows:
        out_dir = out_root / f"N{N}"
        window_rows = []
        for strat in make_strategies():
            t0 = time.time()
            res = run_backtest(strat, data, window=N, rebalance_every=REBALANCE_EVERY,
                               first_decision=FIRST_DECISION, c_bps=C_BPS)
            res.config = {**config, "window": N}
            res.metrics = summarize(res.returns, res.weights)
            res.save(out_dir / strat.name.replace(" ", "_").replace("=", ""))  # nom de dossier sans espace ni "="
            m = res.metrics
            window_rows.append({"N": N, "strategy": strat.name, **m,
                                "first_test": str(res.returns.index[0].date()),
                                "last_test": str(res.returns.index[-1].date())})
            print(f"N={N:>3} {strat.name:<18} Sharpe={m['sharpe']:.3f} ret={m['ann_return']:.3%} "
                  f"vol={m['ann_vol']:.3%} CVaR20={m['cvar_20']:.4f} maxw={m['avg_max_weight']:.3f} "
                  f"({time.time() - t0:.0f} s)", flush=True)
        pd.DataFrame(window_rows).to_csv(out_dir / "summary.csv", index=False)
        rows += window_rows
    summary = pd.DataFrame(rows)
    summary.to_csv(out_root / "summary_all.csv", index=False)
    print(f"Resultats : {out_root}")
    return summary
