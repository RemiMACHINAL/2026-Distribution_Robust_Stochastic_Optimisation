"""Estimateurs contextuels : loi empirique ponderee selon le contexte courant [4, 3.2].

Les rendements passes xi_t sont conserves, mais leur poids w_t depend de la proximite entre
le contexte gamma_t associe a xi_t et le contexte courant gamma_bar (rapport final, equation 1).
Les poids ne dependent que des contextes, jamais des rendements ; ils sont positifs et
somment a 1. Avec des poids uniformes 1/N, on retrouve la loi empirique : le meme
allocateur SAA / DRO-LP s'applique (rapport final, section 4).

Paires et contexte courant : DataView.context_pairs (gamma_t = F_(t-1), gamma_bar = F_(t_d)).
Standardisation (rapport final, section 4) : moyenne et ecart-type des gamma_t de la fenetre
uniquement, appliques aux gamma_t ET a gamma_bar. Distance : euclidienne sur les contextes
standardises.

- kNN [4, definition 1] : t est un des k plus proches voisins de gamma_bar si le nombre de
  points strictement plus proches que lui est inferieur a k. Les voisins recoivent tous le
  meme poids (1/k sans ex aequo ; avec ex aequo il peut y avoir plus de k voisins et on
  divise par leur nombre pour que la somme fasse 1).
- Nadaraya-Watson [4, definition 2] : w_t proportionnel a K(distance_t / h), avec le noyau
  gaussien K(u) = exp(-u^2 / 2) / racine(2 pi). Si tous les K valent 0 (h trop petit :
  l'exponentielle vaut 0 en machine), on prend la limite h -> 0 : poids uniformes sur le
  ou les plus proches voisins.
"""

import numpy as np

from quantlab.models.base import Belief


def standardize(gammas, gamma_bar):
    """Standardise les contextes avec la moyenne et l'ecart-type des seuls gammas de la fenetre.

    Renvoie (gammas standardises, gamma_bar standardise). Le contexte courant gamma_bar
    n'entre pas dans le calcul de la moyenne et de l'ecart-type.
    """
    mu = gammas.mean(axis=0)
    sd = gammas.std(axis=0, ddof=0)
    sd = np.where(sd > 0, sd, 1.0)  # variable constante sur la fenetre : pas de mise a l'echelle
    return (gammas - mu) / sd, (gamma_bar - mu) / sd


def context_distances(view):
    """Distances entre chaque contexte gamma_t de la fenetre et le contexte courant gamma_bar.

    Renvoie (distances (n,), rendements xi_t associes (n, d)).
    """
    gammas, xi, gamma_bar = view.context_pairs()
    z, z_bar = standardize(gammas, gamma_bar)
    return np.linalg.norm(z - z_bar, axis=1), xi


def knn_weights(dist, k):
    """Poids kNN selon la definition du rapport, ex aequo compris."""
    n = dist.shape[0]
    if not 1 <= k <= n:
        raise ValueError(f"k = {k} hors de [1, {n}].")
    # pour chaque point t : nombre de points strictement plus proches que lui
    n_closer = np.searchsorted(np.sort(dist), dist, side="left")
    neighbours = n_closer < k  # True pour les k plus proches voisins
    return neighbours / neighbours.sum()


def kernel_weights(dist, h):
    """Poids de Nadaraya-Watson a noyau gaussien de largeur h.

    Si la somme des noyaux vaut 0, repli sur le ou les plus proches voisins.
    """
    if h <= 0:
        raise ValueError("h doit etre > 0.")
    u = dist / h
    K = np.exp(-0.5 * u**2) / np.sqrt(2 * np.pi)  # noyau gaussien
    s = K.sum()
    if s <= 0 or not np.isfinite(s):
        K = (dist == dist.min()).astype(float)  # 1 pour le(s) plus proche(s), 0 ailleurs
        s = K.sum()
    return K / s


class KNNEstimator:
    """Estimateur kNN avec k = round(k_frac * n), au moins 1.

    On fixe une fraction k_frac plutot qu'un nombre k : la fraction reste la meme pendant la
    validation (fenetre de N - 32 observations) et pour la decision (N observations).
    """

    def __init__(self, k_frac):
        if not 0 < k_frac <= 1:
            raise ValueError("k_frac doit etre dans (0, 1].")
        self.k_frac = k_frac
        self.k = None  # nombre de voisins utilise a la derniere estimation

    def predict(self, view):
        """Belief pondere par les k plus proches voisins du contexte courant."""
        dist, xi = context_distances(view)
        self.k = max(1, int(round(self.k_frac * len(dist))))
        return Belief(xi=xi, w=knn_weights(dist, self.k))

    def describe(self):
        """Parametres enregistres dans les resultats."""
        return {"k_frac": self.k_frac, "k": self.k}


class KernelEstimator:
    """Estimateur de Nadaraya-Watson a noyau gaussien de largeur h.

    h est exprime en unites de contexte standardise.
    """

    def __init__(self, h):
        if h <= 0:
            raise ValueError("h doit etre > 0.")
        self.h = h

    def predict(self, view):
        """Belief pondere par le noyau gaussien autour du contexte courant."""
        dist, xi = context_distances(view)
        return Belief(xi=xi, w=kernel_weights(dist, self.h))

    def describe(self):
        """Parametre enregistre dans les resultats."""
        return {"h": self.h}
