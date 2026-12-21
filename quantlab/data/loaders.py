"""Telechargement des prix ajustes (Yahoo Finance) et des taux (FRED), avec cache parquet.

C'est le seul fichier qui accede au reseau et au disque. Chaque telechargement est garde
dans data/cache/<nom>.parquet ; la liste des tickers, la periode et la date de
telechargement sont stockees dans les metadonnees du fichier (cle "quantlab"). Le cache est
reutilise tant que la demande (tickers, periode) est identique ; refresh=True force un
nouveau telechargement.

Prix ajustes : auto_adjust=True (dividendes et splits). Limite connue : l'ajustement est
retroactif (recalcule par Yahoo le jour du telechargement) ; un nouveau telechargement peut
donc donner des prix legerement differents, et donc des resultats differents.
"""

import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

CACHE_DIR = Path(__file__).resolve().parents[2] / "data" / "cache"  # <racine du projet>/data/cache
FRED_CSV_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}"


def save_cache(df, name, meta):
    """Ecrit df dans le cache ``name``, avec ``meta`` et la date du jour dans les metadonnees."""
    path = CACHE_DIR / f"{name}.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = {**meta, "downloaded_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    table = pa.Table.from_pandas(df)
    # on ajoute nos metadonnees (en JSON) a celles que pandas a deja mises dans le fichier
    table = table.replace_schema_metadata({**(table.schema.metadata or {}), b"quantlab": json.dumps(meta).encode()})
    pq.write_table(table, path)


def read_cache(name):
    """Lit le cache ``name`` : renvoie (DataFrame, metadonnees), ou (None, {}) s'il n'existe pas."""
    path = CACHE_DIR / f"{name}.parquet"
    if not path.exists():
        return None, {}
    table = pq.read_table(path)
    meta = json.loads((table.schema.metadata or {}).get(b"quantlab", b"{}"))
    return table.to_pandas(), meta


def download_close(tickers, start, end):
    """Telecharge les prix de cloture ajustes quotidiens (une colonne par ticker, devise locale)."""
    import yfinance as yf  # importe ici : seulement necessaire pour un telechargement

    df = yf.download(list(tickers), start=start, end=end, auto_adjust=True, progress=False, threads=True)["Close"]
    if isinstance(df, pd.Series):  # un seul ticker : yfinance renvoie une Series
        df = df.to_frame(tickers[0])
    df.index = pd.DatetimeIndex(df.index).tz_localize(None).normalize()  # dates sans heure ni fuseau
    df.index.name = "date"
    missing = [t for t in tickers if t not in df.columns or df[t].isna().all()]
    if missing:
        raise RuntimeError(f"Aucune donnee telechargee pour : {missing}")
    return df[list(tickers)].sort_index()


def load_close(tickers, start, end, name, refresh=False):
    """Prix des ``tickers`` depuis le cache ``name`` ou, a defaut, telecharges puis mis en cache."""
    wanted = {"tickers": list(tickers), "start": start, "end": end}
    df, meta = read_cache(name)
    # le cache n'est valable que si la demande est exactement la meme
    if df is not None and not refresh and all(meta.get(k) == v for k, v in wanted.items()):
        return df
    save_cache(download_close(list(tickers), start, end), name, wanted)
    return read_cache(name)[0]


def download_fred(series):
    """Telecharge des series FRED quotidiennes (export CSV public, sans cle API).

    Les dates sont les dates de REFERENCE des observations (pas de publication) : le
    decalage de disponibilite est applique dans data/contexts.py.
    """
    frames = []
    for sid in series:
        df = pd.read_csv(FRED_CSV_URL.format(sid=sid), na_values=["."])  # "." = valeur manquante
        df = df.rename(columns={df.columns[0]: "date"}).set_index("date")
        df.index = pd.DatetimeIndex(df.index)
        frames.append(df[[sid]].astype(float))
    out = pd.concat(frames, axis=1).sort_index()
    out.index.name = "date"
    return out


def load_fred(series, name, refresh=False):
    """Series FRED depuis le cache ``name`` ou, a defaut, telechargees puis mises en cache."""
    df, meta = read_cache(name)
    if df is not None and not refresh and meta.get("series") == list(series):
        return df
    save_cache(download_fred(list(series)), name, {"series": list(series), "source": "FRED fredgraph.csv"})
    return read_cache(name)[0]
