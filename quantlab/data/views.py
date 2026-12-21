"""Acces aux donnees sans fuite : MarketData (jeu complet) et DataView (vue tronquee).

- MarketData contient toute la serie. Seul le backtest (backtest/engine.py) la manipule.
- DataView est la vue tronquee a la date de decision ``asof`` des sa construction : les
  strategies et les estimateurs ne recoivent qu'une DataView et ne voient donc jamais de
  donnee posterieure a la decision.

Convention temporelle : la decision a la date t_d est prise APRES la cloture de t_d, donc la
ligne datee t_d (rendement de t_d - 1 semaine a t_d) fait partie de l'information. Le
rendement obtenu par la decision est celui des semaines suivantes.

Contextes : la ligne datee t de ``contexts`` contient F_t, l'information connue a la cloture
de t (construite de facon causale dans data/contexts.py). Le decalage d'une semaine est fait
a UN SEUL endroit, DataView.context_pairs :

    gamma_t   = F_(t-1)  (contexte associe a xi_t : connu avant le rendement xi_t, hypothese 5)
    gamma_bar = F_(t_d)  (contexte courant, connu au moment de la decision)

Pour former les N paires (gamma_t, xi_t) d'une fenetre, la vue contient aussi la ligne de
contexte qui precede la fenetre (N + 1 lignes de contexte, toutes datees au plus asof).
"""

import pandas as pd


def _context_rows(contexts, returns):
    """Lignes de contexte jusqu'a la derniere date de ``returns``, plus la ligne qui precede ``returns``."""
    upto = contexts.loc[: returns.index[-1]]
    return upto.iloc[-(len(returns) + 1):]  # len(returns) lignes + 1 ligne avant la fenetre


class DataView:
    """Donnees disponibles a la date ``asof`` (a creer avec MarketData.view).

    Attributs : returns (rendements de la fenetre), contexts (contextes de la fenetre ou
    None) et asof (date de decision).
    """

    def __init__(self, returns, contexts, asof):
        if returns.index[-1] > asof or (contexts is not None and contexts.index[-1] > asof):
            raise ValueError("La vue contient des donnees posterieures a asof.")
        self.returns = returns  # rendements simples (T, d), dates <= asof
        self.contexts = contexts  # F_t (T + 1 lignes, dates <= asof) ou None
        self.asof = asof  # date de decision : derniere information disponible

    def __len__(self):
        """Nombre de dates dans la fenetre."""
        return len(self.returns)

    def returns_array(self):
        """Rendements sous forme de tableau numpy (T, d)."""
        return self.returns.to_numpy(dtype=float)

    def subview(self, start, stop):
        """Sous-fenetre des positions [start, stop) A L'INTERIEUR de cette vue.

        Sert a la validation temporelle (blocs d'entrainement) : elle ne peut jamais donner
        acces a une date au-dela de la vue courante.
        """
        if not 0 <= start < stop <= len(self):
            raise IndexError(f"subview({start}, {stop}) hors de [0, {len(self)}].")
        r = self.returns.iloc[start:stop]
        c = None if self.contexts is None else _context_rows(self.contexts, r)
        return DataView(r, c, asof=r.index[-1])

    def context_pairs(self):
        """Paires (gamma_t, xi_t) de la fenetre et contexte courant gamma_bar.

        Renvoie
        - gammas : (n, p) gamma_t = F_(t-1) pour chaque rendement xi_t de la fenetre dont le
          contexte precedent est complet (les paires avec des valeurs manquantes sont retirees) ;
        - xi : (n, d) rendements correspondants ;
        - gamma_bar : (p,) contexte courant F_(asof) (doit etre complet).
        Le contexte courant gamma_bar n'est jamais associe a un rendement de la fenetre.
        """
        if self.contexts is None:
            raise ValueError("Cette vue n'a pas de contextes.")
        prev = self.contexts.shift(1).reindex(self.returns.index)  # ligne t <- F_(t-1)
        ok = prev.notna().all(axis=1).to_numpy()  # paires sans valeur manquante
        gamma_bar = self.contexts.iloc[-1]
        if gamma_bar.name != self.returns.index[-1]:
            raise ValueError("Le dernier contexte doit etre date comme le dernier rendement.")
        if gamma_bar.isna().any():
            raise ValueError(f"Contexte courant incomplet en {gamma_bar.name.date()}.")
        return prev.to_numpy(dtype=float)[ok], self.returns_array()[ok], gamma_bar.to_numpy(dtype=float)


class MarketData:
    """Jeu de donnees complet : rendements et, eventuellement, contextes (meme index de dates)."""

    def __init__(self, returns, contexts=None):
        if returns.isna().any().any():
            raise ValueError("returns contient des valeurs manquantes : nettoyer en amont (data/returns.py).")
        if not returns.index.is_monotonic_increasing:
            raise ValueError("Les dates des rendements doivent etre croissantes.")
        if contexts is not None and not contexts.index.equals(returns.index):
            raise ValueError("contexts doit avoir exactement le meme index que returns.")
        self.returns = returns
        self.contexts = contexts

    @property
    def dates(self):
        """Dates (fins de semaine) de toute la serie."""
        return self.returns.index

    @property
    def assets(self):
        """Liste des tickers."""
        return list(self.returns.columns)

    def view(self, until, window):
        """Vue des ``window`` dernieres observations jusqu'a ``until`` inclus.

        La troncature est faite ici, une fois pour toutes : aucune strategie n'a a la refaire.
        """
        until = pd.Timestamp(until)
        r = self.returns.loc[:until]  # rien apres la date de decision
        if len(r) < window:
            raise ValueError(f"Seulement {len(r)} observations avant {until.date()}, window={window}.")
        r = r.iloc[-window:]  # fenetre glissante : les window dernieres semaines
        c = None if self.contexts is None else _context_rows(self.contexts, r)
        return DataView(r, c, asof=until)
