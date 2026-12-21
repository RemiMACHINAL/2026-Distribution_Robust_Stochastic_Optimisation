"""quantlab : optimisation de portefeuille mean-CVaR (projet IFT6512).

Le package compare plusieurs facons de construire un portefeuille sur donnees reelles :
equipondere, Markowitz, mean-CVaR empirique (SAA), mean-CVaR robuste en distribution
(DRO Wasserstein) et leurs versions contextuelles (kNN, Nadaraya-Watson).

Organisation (chaque sous-package a un role unique) :
- data        : telechargement des prix, rendements en USD, contextes, vues sans fuite ;
- models      : estimateurs qui transforment les donnees en "Belief" (loi des rendements) ;
- allocation  : allocateurs qui transforment un Belief en poids de portefeuille ;
- strategies  : assemblage d'un estimateur et d'un allocateur ;
- portfolio   : evolution des poids entre deux rebalancements ;
- backtest    : boucle walk-forward, couts, resultats et metriques ;
- experiments : calibration des hyperparametres et scripts des experiences 1 a 3.
"""
