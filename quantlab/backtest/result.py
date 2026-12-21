"""Resultat d'un backtest : tout ce qu'il faut pour recalculer les metriques et analyser.

Un resultat est sauvegarde dans un dossier avec : weights.parquet et weights.csv (poids
decides), returns.parquet et returns.csv (rendements semaine par semaine) et meta.json (nom,
config, hyperparametres choisis a chaque date, metriques). Les fichiers parquet servent a
recharger les resultats avec Result.load ; les CSV sont une copie lisible dans un tableur.
"""

import json
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd


@dataclass
class Result:
    """Resultat d'une strategie sur une fenetre ; se sauvegarde et se recharge."""

    strategy: str  # nom de la strategie
    weights: pd.DataFrame  # poids decides : une ligne par date de decision, une colonne par actif
    returns: pd.DataFrame  # une ligne par semaine : gross, net, turnover, cost, rebalance
    hyperparams: dict = field(default_factory=dict)  # {date de decision (texte) : hyperparametres}
    config: dict = field(default_factory=dict)  # parametres de l'experience
    metrics: dict = field(default_factory=dict)  # metriques (backtest/metrics/core.py)

    def save(self, directory):
        """Ecrit les fichiers du resultat dans ``directory`` (cree si besoin) et renvoie ce dossier."""
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        self.weights.to_parquet(d / "weights.parquet")
        self.returns.to_parquet(d / "returns.parquet")
        # copies CSV pour lire les poids et les rendements sans Python
        self.weights.to_csv(d / "weights.csv")
        self.returns.to_csv(d / "returns.csv")
        meta = {"strategy": self.strategy, "hyperparams": self.hyperparams, "config": self.config,
                "metrics": self.metrics}
        (d / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False, default=str))
        return d

    @classmethod
    def load(cls, directory):
        """Recharge un resultat sauvegarde par save."""
        d = Path(directory)
        meta = json.loads((d / "meta.json").read_text())
        return cls(strategy=meta["strategy"], weights=pd.read_parquet(d / "weights.parquet"),
                   returns=pd.read_parquet(d / "returns.parquet"), hyperparams=meta["hyperparams"],
                   config=meta["config"], metrics=meta["metrics"])
