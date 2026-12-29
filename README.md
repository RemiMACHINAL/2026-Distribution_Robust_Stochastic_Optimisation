# Portefeuille mean-CVaR : SAA, DRO Wasserstein et optimisation contextuelle

Code du projet IFT6512 (Programmation stochastique). On compare, sur 12 actions internationales
et un backtest hebdomadaire 2012-2026, le portefeuille mean-CVaR obtenu par :

- SAA (loi empirique) ;
- DRO Wasserstein (Mohajerin Esfahani et Kuhn, 2018) ;
- loi empirique pondérée par le contexte de marché, kNN ou Nadaraya-Watson (Bertsimas, McCord et Sturt, 2023), avec ou sans DRO ;
- références : équipondéré, Markowitz, problème en valeur moyenne.

Tous les programmes linéaires et quadratiques sont résolus par HiGHS (`highspy`).

## Installation

Python 3.11 ou plus récent.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

## Données

Les prix sont téléchargés depuis Yahoo Finance (`yfinance`) et les taux depuis FRED (CSV public), puis
mis en cache dans `data/cache/` au premier lancement. Le code de téléchargement et de construction est
dans `quantlab/data/`. Les prix ajustés de Yahoo peuvent être révisés : un nouveau téléchargement peut
donner des résultats très légèrement différents.

## Reproduire les résultats du rapport

À lancer depuis la racine du projet, dans cet ordre :

```bash
python -m quantlab.experiments.run_dro --windows 104 156 260         # expérience 1
python -m quantlab.experiments.run_contextual --windows 104 156 260  # expérience 2
python -m quantlab.experiments.run_sensitivity                       # expérience 3 (N = 156)
python -m quantlab.experiments.run_reference --windows 104 156 260   # VSS, EVPI, certificat DRO, EV
python -m quantlab.experiments.make_figures --out pdf/RENDU_FINAL/figures
```

Second portefeuille (ALT_12, aucun titre commun avec GLOBAL_12), cité en section 6.6 du rapport :

```bash
python -m quantlab.experiments.run_dro --windows 104 156 260 --portfolio alt12
python -m quantlab.experiments.run_contextual --windows 104 156 260 --portfolio alt12
```

Les résultats vont dans `results/nocontext_alt12/` et `results/contextual_alt12/`.

Robustesse (section 6.7 du rapport), à lancer après les commandes précédentes :

```bash
python -m quantlab.experiments.run_meancvar_calibration --portfolio global12   # calibration sur le coût mean-CVaR
python -m quantlab.experiments.run_meancvar_calibration --portfolio alt12
python -m quantlab.experiments.robustness   # coûts de transaction et tests bootstrap (graine fixée)
```

Résultats : `results/meancvar_calib_<portefeuille>/`, `results/robustness/costs.csv` et
`results/robustness/significance.csv`.

Les expériences n'utilisent aucun générateur aléatoire : leurs résultats sont déterministes. Seul le bootstrap de `robustness` tire au hasard, avec une graine fixée (`SEED = 0`). Les résultats sont
écrits dans `results/` (CSV, parquet, et `meta.json` avec les hyperparamètres choisis à chaque date).

| Élément du rapport | Script | Fichier produit |
|---|---|---|
| Tableau 2 (expérience 1) | `run_dro`, `run_reference` (ligne EV) | `results/nocontext_global12/summary_all.csv`, `results/reference/ev_backtest.csv` |
| Tableau 3 (VSS, EVPI) | `run_reference` | `results/reference/vss_evpi_summary.csv` |
| Tableau 4 (expérience 2) | `run_contextual` | `results/contextual_global12/summary_all.csv` |
| Tableau 5 (expérience 3) | `run_sensitivity` | `results/sensitivity_N156_summary.csv` |
| Vérifications numériques (section 6.2) | `run_reference` | `results/reference/vss_evpi_summary.csv` |
| Figure 1 (valeur cumulée) | `make_figures` | `fig_wealth.png` |
| Figure 2 (DRO à epsilon fixé) | `make_figures` | `fig_epsilon.png` |
| Figure 3 (poids) | `make_figures` | `fig_weights.png` |
| Figure 4 (certificat DRO) | `make_figures` | `fig_certificate.png` |
| Figure 5 (hyperparamètres choisis) | `make_figures` | `fig_hyper.png` |

## Tests

```bash
python -m pytest
```

Les tests vérifient les propriétés théoriques du rapport (epsilon = 0 redonne la SAA, proposition 1,
epsilon grand donne 1/d, taille du LP, formule de Rockafellar-Uryasev) et l'absence de fuite
d'information dans le temps.

## Organisation du code

```
quantlab/
  data/         téléchargement, cache, rendements en USD, contextes, fenêtres DataView
  models/       estimation de la loi : empirique, Ledoit-Wolf, kNN, Nadaraya-Watson
  allocation/   allocateurs (équipondéré, Markowitz, mean-CVaR SAA/DRO), LP et solveur HiGHS
  strategies/   stratégie = estimateur + allocateur
  portfolio/    dérive des poids (achat-conservation) et rotation
  backtest/     boucle walk-forward, coûts, métriques, sauvegarde des résultats
  experiments/  calibration par validation temporelle et scripts des expériences
tests/          tests des propriétés théoriques et de l'absence de fuite
```
