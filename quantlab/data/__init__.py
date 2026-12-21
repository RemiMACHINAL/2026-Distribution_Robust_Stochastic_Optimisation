"""Donnees du projet.

Ce sous-package telecharge les prix (Yahoo Finance) et les taux (FRED), les garde en cache,
les convertit en rendements hebdomadaires en USD, construit les variables de contexte et
fournit les vues tronquees a la date de decision (MarketData et DataView), qui empechent
toute fuite d'information du futur vers les strategies.
"""
