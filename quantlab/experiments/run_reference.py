"""Solutions de reference et verifications numeriques (rapport final, sections 6.2 et 6.3).

Ce script ne change aucune strategie des experiences 1 a 3 : il relit les memes donnees et
les memes dates de decision, puis calcule a chaque date de decision :
- la VSS (valeur de la solution stochastique) : cout empirique de la solution du probleme en
  valeur moyenne (EV) moins cout empirique de la solution SAA ;
- l'EVPI (valeur de l'information parfaite) : cout SAA moins cout "wait-and-see" (WS), ou
  l'on choisirait le portefeuille apres avoir vu chaque scenario ;
- le certificat DRO : valeur optimale J_N(epsilon) du DRO-LP comparee au cout realise hors
  echantillon (52 semaines suivantes) avec la meme decision (x, eta) [1, theoreme 3.5] ;
- des controles du LP : epsilon = 0 redonne SAA, proposition 1, epsilon grand donne 1/d,
  temps de resolution HiGHS.
Il backteste aussi la solution EV (tout sur l'actif de meilleure moyenne) hors echantillon.

Les couts sont ceux du critere mean-CVaR : f(x) = E[perte] + rho * CVaR_alpha(perte).

Usage :

    python -m quantlab.experiments.run_reference --windows 104 156 260
"""

import argparse
import time

import numpy as np
import pandas as pd

from quantlab.allocation.cvar_dro import CVaRDRO, CVaRSAA
from quantlab.allocation.problems.mean_cvar import loss
from quantlab.backtest.engine import decision_dates, run_backtest
from quantlab.backtest.metrics.core import empirical_cvar, summarize
from quantlab.data.build import load_market_data
from quantlab.experiments.run_dro import ALPHA, EPS_GRID, RHO
from quantlab.experiments.runner import (C_BPS, END, FIRST_DECISION, FREQ, REBALANCE_EVERY, RESULTS_DIR,
                                         START, TICKERS)
from quantlab.models.base import Belief
from quantlab.models.empirical import EmpiricalEstimator
from quantlab.strategies.composed import ComposedStrategy

# Grille du certificat : la grille de calibration, plus de grands rayons pour voir la limite 1/d
EPS_CERT = EPS_GRID + (2.5e-2, 5e-2, 1e-1, 1.0)
HORIZON = 52  # semaines hors echantillon utilisees pour estimer le cout realise


def mean_cvar_cost(x, xi, alpha=ALPHA, rho=RHO):
    """Cout empirique f(x) = moyenne des pertes + rho * CVaR_alpha des pertes, sur les lignes de xi."""
    L = -(xi @ x)  # perte dans chaque scenario
    return float(L.mean() + rho * empirical_cvar(L, alpha))


def wait_and_see_cost(xi, rho=RHO):
    """Cout "wait-and-see" : pour un scenario connu, la CVaR d'une perte certaine vaut cette perte.

    Le meilleur choix est alors tout sur le meilleur actif du scenario, de cout (1 + rho) * min_i(-xi_ti).
    """
    return float(np.mean((1.0 + rho) * np.min(-xi, axis=1)))


class MeanValue:
    """Allocateur du probleme en valeur moyenne (EV) : on remplace xi par sa moyenne.

    Le critere devient -(1 + rho) * mu^T x, minimise sur le simplexe par tout le capital sur
    l'actif de plus grande moyenne empirique.
    """

    def allocate(self, belief):
        """Renvoie le vecteur avec 1 sur l'actif de meilleure moyenne ponderee, 0 ailleurs."""
        mu = belief.w @ belief.xi  # moyenne ponderee des scenarios
        x = np.zeros(belief.n_assets)
        x[int(np.argmax(mu))] = 1.0
        return x

    def describe(self):
        """Aucun parametre."""
        return {}


def analyse_window(data, N):
    """Calcule VSS, EVPI, certificat et controles a chaque date de decision pour la fenetre N.

    Renvoie deux tableaux : une ligne par date (VSS, EVPI, controles) et une ligne par
    (date, epsilon) pour le certificat DRO.
    """
    R = data.returns.to_numpy(dtype=float)
    d = R.shape[1]
    dates = decision_dates(data.dates, N, REBALANCE_EVERY, FIRST_DECISION)
    rows, cert = [], []
    for t_d in dates:
        i = data.dates.get_loc(t_d)
        xi = data.view(until=t_d, window=N).returns_array()  # fenetre d'estimation (N, d)
        future = R[i + 1: i + 1 + HORIZON]  # semaines hors echantillon (jamais vues)
        belief = Belief.empirical(xi)

        t0 = time.perf_counter()
        saa = CVaRSAA(ALPHA, RHO).solve(belief)
        t_saa = time.perf_counter() - t0
        x_ev = MeanValue().allocate(belief)
        f_saa = saa.objective  # = f(x_saa) sur la loi empirique
        f_ev = mean_cvar_cost(x_ev, xi)
        ws = wait_and_see_cost(xi)
        row = {"N": N, "date": t_d.date(), "f_saa": f_saa, "f_ev": f_ev, "ws": ws,
               "vss": f_ev - f_saa, "evpi": f_saa - ws, "t_saa": t_saa,
               "f_saa_check": mean_cvar_cost(saa.x_raw, xi)}  # doit egaler f_saa (formule RU)
        if len(future) == HORIZON:
            row["oos_saa"] = mean_cvar_cost(saa.x, future)
            row["oos_ev"] = mean_cvar_cost(x_ev, future)

        for eps in EPS_CERT:
            t0 = time.perf_counter()
            sol = CVaRDRO(eps, ALPHA, RHO).solve(belief)
            t_dro = time.perf_counter() - t0
            # Proposition 1 : J = moyenne de l(x, eta, xi_t) + eps * (1 + rho/alpha) * max_i x_i
            prop1 = loss(sol.x_raw, sol.eta, xi, ALPHA, RHO).mean() + eps * (1 + RHO / ALPHA) * sol.x_raw.max()
            c = {"N": N, "date": t_d.date(), "epsilon": eps, "J": sol.objective,
                 "prop1_gap": abs(sol.objective - prop1), "max_weight": sol.x.max(),
                 "dist_ew": np.abs(sol.x - 1.0 / d).max(), "t_dro": t_dro}
            if eps == 0.0:
                row["dro0_minus_saa"] = sol.objective - f_saa
            if len(future) == HORIZON:
                # cout realise de la meme decision (x, eta) : moyenne de l sur les 52 semaines suivantes
                c["oos"] = float(loss(sol.x_raw, sol.eta, future, ALPHA, RHO).mean())
                c["covered"] = c["oos"] <= c["J"]
            cert.append(c)
        rows.append(row)
    return pd.DataFrame(rows), pd.DataFrame(cert)


def main(windows):
    """Lance l'analyse pour chaque fenetre et ecrit les CSV dans results/reference/."""
    data = load_market_data(TICKERS, START, END, FREQ, with_contexts=False)
    out = RESULTS_DIR / "reference"
    out.mkdir(parents=True, exist_ok=True)
    by_date, certs, summary, backtests = [], [], [], []
    for N in windows:
        rows, cert = analyse_window(data, N)
        by_date.append(rows)
        certs.append(cert)
        summary.append({
            "N": N, "f_saa": rows.f_saa.mean(), "f_ev": rows.f_ev.mean(), "ws": rows.ws.mean(),
            "vss": rows.vss.mean(), "evpi": rows.evpi.mean(),
            "oos_saa": rows.oos_saa.mean(), "oos_ev": rows.oos_ev.mean(),
            "max_dro0_minus_saa": rows.dro0_minus_saa.abs().max(),
            "max_ru_check": (rows.f_saa - rows.f_saa_check).abs().max(),
            "max_prop1_gap": cert.prop1_gap.max(),
            "dist_ew_eps1": cert.loc[cert.epsilon == 1.0, "dist_ew"].max(),
            "mean_t_saa_ms": 1000 * rows.t_saa.mean(), "mean_t_dro_ms": 1000 * cert.t_dro.mean(),
        })
        # backtest hors echantillon de la solution EV (meme protocole que les experiences)
        res = run_backtest(ComposedStrategy(EmpiricalEstimator(), MeanValue(), name="EV"), data, window=N,
                           rebalance_every=REBALANCE_EVERY, first_decision=FIRST_DECISION, c_bps=C_BPS)
        backtests.append({"N": N, "strategy": "EV", **summarize(res.returns, res.weights)})
        print(f"N={N} : VSS={summary[-1]['vss']:.4f} EVPI={summary[-1]['evpi']:.4f}", flush=True)

    pd.concat(by_date).to_csv(out / "vss_evpi_by_date.csv", index=False)
    cert = pd.concat(certs)
    cert.to_csv(out / "dro_certificate_by_date.csv", index=False)
    # resume du certificat : moyenne de J, du cout realise et taux de couverture par (N, epsilon)
    cert.groupby(["N", "epsilon"]).agg(J=("J", "mean"), oos=("oos", "mean"), coverage=("covered", "mean"),
                                       max_weight=("max_weight", "mean")).reset_index() \
        .to_csv(out / "dro_certificate_summary.csv", index=False)
    pd.DataFrame(summary).to_csv(out / "vss_evpi_summary.csv", index=False)
    pd.DataFrame(backtests).to_csv(out / "ev_backtest.csv", index=False)
    print(f"Resultats : {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--windows", type=int, nargs="+", default=[104, 156, 260])
    main(ap.parse_args().windows)
