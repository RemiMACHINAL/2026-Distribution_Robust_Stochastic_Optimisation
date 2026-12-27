"""Univers d'actifs (50 titres, 6 devises, plusieurs secteurs) et portefeuille etudie.

UNIVERSE associe chaque ticker Yahoo a sa devise de cotation (GBp = pence, converti en
GBP / 100). L'ordre des tickers est celui du cache data/cache/universe_close.parquet : le
changer provoquerait un nouveau telechargement (et donc des prix legerement differents).

Biais du survivant (a mentionner dans le rapport) : l'univers est choisi en 2026, parmi des
entreprises qui existent et sont cotees aujourd'hui ; leur selection utilise donc une
information posterieure au debut du backtest.
"""

UNIVERSE = {
    # --- Etats-Unis
    "AAPL": "USD", "MSFT": "USD", "NVDA": "USD", "GOOGL": "USD",  # tech
    "AMZN": "USD",                                                # consommation
    "JPM": "USD", "BAC": "USD", "GS": "USD", "MA": "USD",         # finance
    "JNJ": "USD", "PFE": "USD", "UNH": "USD",                     # sante
    "CAT": "USD", "GE": "USD", "HON": "USD",                      # industrie
    "XOM": "USD", "CVX": "USD",                                   # energie
    "PG": "USD", "KO": "USD", "WMT": "USD", "HD": "USD",          # consommation
    # --- Zone euro
    "SAP.DE": "EUR", "ASML.AS": "EUR",                            # tech
    "SIE.DE": "EUR",                                              # industrie
    "ALV.DE": "EUR", "BNP.PA": "EUR", "SAN.MC": "EUR",            # finance
    "SAN.PA": "EUR",                                              # sante
    "AIR.PA": "EUR",                                              # industrie
    "TTE.PA": "EUR",                                              # energie
    "MC.PA": "EUR", "OR.PA": "EUR",                               # consommation
    "ENEL.MI": "EUR",                                             # services publics
    # --- Royaume-Uni (cotes en pence)
    "HSBA.L": "GBp", "AZN.L": "GBp", "SHEL.L": "GBp", "ULVR.L": "GBp", "BP.L": "GBp", "GSK.L": "GBp",
    # --- Suisse (RO.SW : Roche, action au porteur ; ROG.SW introuvable sur Yahoo)
    "NESN.SW": "CHF", "NOVN.SW": "CHF", "RO.SW": "CHF", "ZURN.SW": "CHF",
    # --- Japon
    "7203.T": "JPY", "6758.T": "JPY", "8306.T": "JPY", "6501.T": "JPY",
    # --- Canada
    "RY.TO": "CAD", "TD.TO": "CAD", "ENB.TO": "CAD",
}

# Portefeuille de reference des experiences : 12 actifs, 6 devises, 6 secteurs.
GLOBAL_12 = (
    "AAPL", "SAP.DE",            # tech
    "JPM", "RY.TO",              # finance
    "JNJ", "AZN.L",              # sante
    "XOM", "TTE.PA",             # energie
    "PG", "NESN.SW", "7203.T",   # consommation
    "SIE.DE",                    # industrie
)

# Second portefeuille, pour verifier les conclusions : aucun titre commun avec GLOBAL_12,
# memes 6 devises, plus cyclique (banques, luxe, semi-conducteurs, industrie) et plus volatil.
ALT_12 = (
    "MSFT", "ASML.AS",           # tech
    "GS", "BNP.PA", "HSBA.L",    # finance
    "TD.TO",                     # finance (Canada)
    "NOVN.SW",                   # sante
    "CVX",                       # energie
    "KO", "MC.PA",               # consommation
    "CAT", "6758.T",             # industrie, electronique
)

# Portefeuilles disponibles dans les scripts (option --portfolio)
PORTFOLIOS = {"global12": GLOBAL_12, "alt12": ALT_12}

# Paire de change Yahoo donnant le prix d'une unite de devise locale en USD.
FX_TICKERS = {
    "EUR": "EURUSD=X",
    "GBP": "GBPUSD=X",
    "CHF": "CHFUSD=X",
    "JPY": "JPYUSD=X",
    "CAD": "CADUSD=X",
}
