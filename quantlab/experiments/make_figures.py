"""Figures du rapport final, tracees a partir des CSV de results/ (aucun calcul d'optimisation).

A lancer apres run_dro, run_contextual et run_reference. Chaque figure est un PNG :
- fig_wealth.png      : valeur cumulee hors echantillon (N = 156) ;
- fig_epsilon.png     : DRO a epsilon fixe, Sharpe et poids maximal moyen selon epsilon ;
- fig_certificate.png : certificat J_N(epsilon) contre cout realise, et taux de couverture ;
- fig_weights.png     : poids decides au cours du temps (SAA, DRO, kNN-SAA ; N = 156) ;
- fig_hyper.png       : frequence des hyperparametres choisis par validation (N = 156).

Usage :

    python -m quantlab.experiments.make_figures --out results/figures
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # trace sans ecran
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from quantlab.experiments.runner import RESULTS_DIR  # noqa: E402

# Palette categorielle (ordre fixe : une strategie garde toujours sa couleur)
COLORS = {"EW": "#257de0", "Markowitz": "#f47230", "SAA": "#00b894", "DRO": "#f2a600",
          "kNN-SAA": "#ee7fac", "kNN-DRO": "#008a17", "NW-DRO": "#6a4ce2", "EV": "#ec4647"}
WINDOW_COLORS = {104: "#257de0", 156: "#f47230", 260: "#00b894"}
TEXT, GRID = "#191919", "#dddddd"

plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#999999", "axes.labelcolor": TEXT,
                     "xtick.color": "#666666", "ytick.color": "#666666", "axes.grid": True,
                     "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
                     "axes.spines.right": False, "lines.linewidth": 1.6, "legend.frameon": False})


def strategy_dir(name):
    """Dossier des resultats d'une strategie (experience 1 ou 2) pour N = 156."""
    for exp in ("contextual_global12", "nocontext_global12"):
        p = RESULTS_DIR / exp / "N156" / name
        if p.exists():
            return p
    raise FileNotFoundError(name)


def fig_wealth(out):
    """Valeur cumulee (echelle log) des principales strategies, N = 156."""
    fig, ax = plt.subplots(figsize=(6.6, 3.2))
    for name in ("EW", "Markowitz", "SAA", "DRO", "kNN-SAA", "kNN-DRO", "NW-DRO"):
        r = pd.read_csv(strategy_dir(name) / "returns.csv", index_col=0, parse_dates=True)["net"]
        ax.plot((1 + r).cumprod(), color=COLORS[name], label=name, lw=1.4)
    ax.set_yscale("log")
    ax.set_yticks([1, 2, 3, 4, 6, 8], ["1", "2", "3", "4", "6", "8"])
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())  # pas d'etiquettes secondaires
    ax.set_ylabel("Valeur (depart 1, echelle log)")
    ax.legend(ncol=4, loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "fig_wealth.png", dpi=200)
    plt.close(fig)


def fig_epsilon(out):
    """Sharpe et poids maximal moyen de la DRO a epsilon fixe ; epsilon = 0 est la SAA."""
    s = pd.read_csv(RESULTS_DIR / "nocontext_global12" / "summary_all.csv")
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.6))
    for N, g in s.groupby("N"):
        g = g[g.strategy.str.startswith("DRO eps=") | (g.strategy == "SAA")].copy()
        g["eps"] = [0.0 if n == "SAA" else float(n.split("=")[1]) for n in g.strategy]
        g = g.sort_values("eps")
        for ax, col in zip(axes, ("sharpe", "avg_max_weight")):
            ax.plot(g.eps, g[col], marker="o", ms=4, color=WINDOW_COLORS[N], label=f"N = {N}")
    for ax, lab in zip(axes, ("Ratio de Sharpe", "Poids maximal moyen")):
        ax.set_xscale("symlog", linthresh=1e-4)
        ax.set_xlabel("epsilon (0 = SAA)")
        ax.set_ylabel(lab)
    axes[1].axhline(1 / 12, color="#999999", lw=1, ls="--")
    axes[1].text(2e-4, 1 / 12 + 0.01, "1/d", color="#666666", fontsize=8)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "fig_epsilon.png", dpi=200)
    plt.close(fig)


def fig_certificate(out):
    """Certificat moyen J_N(epsilon) contre cout realise, et taux de couverture P(cout <= J)."""
    c = pd.read_csv(RESULTS_DIR / "reference" / "dro_certificate_summary.csv")
    c = c[c.epsilon <= 0.1]
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.6))
    g = c[c.N == 156]
    axes[0].plot(g.epsilon, g.J, marker="o", ms=4, color="#257de0", label="certificat J (dans l'echantillon)")
    axes[0].plot(g.epsilon, g.oos, marker="s", ms=4, color="#f47230", label="cout realise (52 sem. suivantes)")
    axes[0].set_ylabel("Cout mean-CVaR moyen")
    axes[0].legend(fontsize=7, loc="upper left")
    axes[0].set_title("N = 156", fontsize=9)
    for N, g in c.groupby("N"):
        axes[1].plot(g.epsilon, g.coverage, marker="o", ms=4, color=WINDOW_COLORS[N], label=f"N = {N}")
    axes[1].set_ylabel("Taux de couverture")
    axes[1].set_ylim(0, 1.05)
    axes[1].legend(fontsize=8, loc="lower right")
    for ax in axes:
        ax.set_xscale("symlog", linthresh=1e-4)
        ax.set_xlabel("epsilon")
        ax.set_xlim(-2e-5, 0.13)  # pas de partie negative sur l'axe symlog
    fig.tight_layout()
    fig.savefig(out / "fig_certificate.png", dpi=200)
    plt.close(fig)


def fig_weights(out):
    """Cartes des poids decides (actifs en lignes, dates en colonnes) pour trois strategies."""
    names = ("SAA", "DRO", "kNN-SAA")
    fig, axes = plt.subplots(1, 3, figsize=(6.8, 2.9), sharey=True)
    for ax, name in zip(axes, names):
        w = pd.read_csv(strategy_dir(name) / "weights.csv", index_col=0, parse_dates=True)
        im = ax.imshow(w.T.to_numpy(), aspect="auto", cmap="Blues", vmin=0, vmax=1, interpolation="nearest")
        years = w.index.year
        ticks = [i for i in range(len(w)) if i == 0 or years[i] != years[i - 1]][::4]
        ax.set_xticks(ticks, [str(years[i]) for i in ticks], fontsize=7)
        ax.set_yticks(range(w.shape[1]), w.columns, fontsize=7)
        ax.set_title(name, fontsize=9)
        ax.grid(False)
    fig.colorbar(im, ax=axes, fraction=0.025, pad=0.02, label="poids")
    fig.savefig(out / "fig_weights.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def chosen(name, key):
    """Liste des valeurs de l'hyperparametre ``key`` choisies a chaque date (N = 156)."""
    meta = json.loads((strategy_dir(name) / "meta.json").read_text())
    return [h[key] for h in meta["hyperparams"].values()]


def fig_hyper(out):
    """Frequence des valeurs choisies : epsilon (DRO, kNN-DRO) et k_frac (kNN-SAA, kNN-DRO)."""
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.5))
    eps_grid = (0.0, 1e-4, 2.5e-4, 5e-4, 1e-3, 2.5e-3, 5e-3, 1e-2)
    k_grid = (0.1, 0.2, 0.3, 0.5)
    for ax, key, grid, names in ((axes[0], "epsilon", eps_grid, ("DRO", "kNN-DRO")),
                                 (axes[1], "k_frac", k_grid, ("kNN-SAA", "kNN-DRO"))):
        pos = np.arange(len(grid))
        for j, name in enumerate(names):
            vals = chosen(name, key)
            freq = [np.mean([v == g for v in vals]) for g in grid]
            ax.bar(pos + (j - 0.5) * 0.38, freq, width=0.36, color=COLORS[name], label=name)
        ax.set_xticks(pos, [f"{g:g}" for g in grid], fontsize=7, rotation=35)
        ax.set_xlabel(key)
        ax.set_ylabel("Frequence")
        ax.legend(fontsize=8)
        ax.grid(axis="x", visible=False)
    fig.tight_layout()
    fig.savefig(out / "fig_hyper.png", dpi=200)
    plt.close(fig)


def main(out):
    """Trace toutes les figures dans le dossier ``out``."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for f in (fig_wealth, fig_epsilon, fig_certificate, fig_weights, fig_hyper):
        f(out)
    print(f"Figures : {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(RESULTS_DIR / "figures"))
    main(ap.parse_args().out)
