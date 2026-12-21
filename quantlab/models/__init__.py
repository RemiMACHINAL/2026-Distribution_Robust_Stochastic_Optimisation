"""Estimateurs de la loi des rendements.

Un estimateur recoit une DataView (fenetre d'estimation) et renvoie un Belief : un ensemble
de scenarios de rendements avec un poids de probabilite par scenario. Estimateurs
disponibles : loi empirique, moments avec shrinkage (Markowitz), kNN et Nadaraya-Watson
(contextuels).
"""
