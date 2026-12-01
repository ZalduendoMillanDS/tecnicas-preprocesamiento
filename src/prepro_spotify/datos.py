"""Carga y limpieza básica del dataset *Most Streamed Spotify Songs 2024*.

La limpieza reproduce las operaciones del trabajo original que **no aprenden nada de los datos**
(cambios de tipo, eliminación de columnas vacías o de identificadores, duplicados exactos y filas
sin variable objetivo). Todo lo que sí aprende de los datos (imputación, selección, escalado...) se
hace después de separar entrenamiento y test.
"""

from __future__ import annotations

import hashlib
from functools import lru_cache
from pathlib import Path

import pandas as pd
import yaml
from sklearn.model_selection import train_test_split

RAIZ = Path(__file__).resolve().parents[2]


@lru_cache(maxsize=1)
def cargar_config() -> dict:
    """Lee ``config/config.yaml``."""
    with open(RAIZ / "config" / "config.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def ruta_datos() -> Path:
    return RAIZ / cargar_config()["datos"]["archivo"]


def sha256(ruta: Path) -> str:
    h = hashlib.sha256()
    with open(ruta, "rb") as f:
        for bloque in iter(lambda: f.read(1 << 20), b""):
            h.update(bloque)
    return h.hexdigest()


def cargar_csv(ruta: str | Path | None = None, comprobar_huella: bool = True) -> pd.DataFrame:
    """Lee el CSV original (codificación latin-1, como en Kaggle).

    Si ``comprobar_huella`` es verdadero, verifica que el archivo es exactamente el original
    (SHA-256), para garantizar que los resultados son reproducibles.
    """
    cfg = cargar_config()["datos"]
    ruta = Path(ruta) if ruta is not None else ruta_datos()
    if comprobar_huella:
        huella = sha256(ruta)
        if huella != cfg["sha256"]:
            raise ValueError(
                f"El archivo {ruta} no coincide con el original (SHA-256 {huella[:12]}…). "
                "Los resultados pueden no ser reproducibles."
            )
    return pd.read_csv(ruta, encoding=cfg["codificacion"])


def columnas_texto_numerico(df: pd.DataFrame) -> list[str]:
    """Columnas numéricas guardadas como texto con coma de miles (de Spotify Streams a TIDAL)."""
    columnas = list(df.columns)
    inicio = columnas.index("Spotify Streams")
    fin = columnas.index("TIDAL Popularity")
    return columnas[inicio : fin + 1]


def limpiar(df: pd.DataFrame) -> pd.DataFrame:
    """Limpieza del trabajo original, en el mismo orden.

    Devuelve 4.485 canciones y 22 columnas: ``Artist``, ``Release Date`` (año), 19 métricas
    numéricas (incluida la variable objetivo) y ``Explicit Track`` (categórica).
    """
    cfg = cargar_config()["datos"]
    df = df.drop(columns=[c for c in cfg["columnas_descartadas_inicio"] if c in df.columns])
    df["Release Date"] = pd.to_datetime(df["Release Date"]).dt.year
    for col in columnas_texto_numerico(df):
        df[col] = pd.to_numeric(df[col].astype(str).str.replace(",", "", regex=False), errors="coerce")
    df = df.drop(columns=cfg["columnas_vacias"])
    df = df.drop_duplicates()
    df = df.drop(columns=cfg["columnas_identificadores"])
    df["Explicit Track"] = df["Explicit Track"].astype("object")
    df = df.dropna(subset=[cfg["objetivo"]])
    df = df.drop(columns=cfg["columnas_muy_incompletas"])
    return df


def columnas_modelo(df: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Devuelve (numéricas, categóricas) explicativas, sin la variable objetivo."""
    cfg = cargar_config()["datos"]
    categoricas = list(cfg["categoricas"])
    numericas = [c for c in df.columns if c not in categoricas and c != cfg["objetivo"]]
    return numericas, categoricas


def particion(df: pd.DataFrame):
    """Separa entrenamiento (80 %) y test (20 %) con la misma semilla que el trabajo (42).

    Devuelve ``X_train, X_test, y_train, y_test``. El test no se vuelve a mirar hasta el final.
    """
    cfg = cargar_config()
    objetivo = cfg["datos"]["objetivo"]
    X = df.drop(columns=objetivo)
    y = df[objetivo]
    return train_test_split(
        X, y, test_size=cfg["particion"]["test_size"], random_state=cfg["particion"]["random_state"]
    )


def datos_listos():
    """Atajo: carga, limpia y separa. Devuelve ``X_train, X_test, y_train, y_test``."""
    return particion(limpiar(cargar_csv()))
