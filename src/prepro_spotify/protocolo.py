"""Protocolo de evaluación sin fuga de información.

Reglas:

* El conjunto de test se separa al principio y solo se usa en la evaluación final.
* Todas las decisiones se toman con validación cruzada repetida (10 pliegues x 3 repeticiones)
  sobre el conjunto de entrenamiento, con los mismos pliegues para todas las alternativas
  (comparaciones emparejadas).
* Toda técnica que aprende de los datos (imputación, codificación, detección de atípicos, selección,
  escalado, transformaciones...) va dentro de un ``Pipeline`` y se ajusta en cada pliegue solo con
  la parte de entrenamiento de ese pliegue.
* En cada etapa se compara con la opción de no aplicar la técnica y se adopta la alternativa con
  menor MAE medio. Para saber si una diferencia es distinguible del ruido se usa el contraste t
  corregido de Nadeau y Bengio (2003) para validación cruzada repetida.
"""

from __future__ import annotations

import json
import os
import warnings
from dataclasses import asdict, dataclass, field
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Memory
from scipy import stats
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.exceptions import ConvergenceWarning
from sklearn.experimental import enable_iterative_imputer  # noqa: F401  (habilita IterativeImputer)
from sklearn.feature_selection import f_regression, mutual_info_regression
from sklearn.impute import IterativeImputer, KNNImputer, SimpleImputer
from sklearn.model_selection import RepeatedKFold, cross_val_score
from sklearn.neighbors import LocalOutlierFactor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, MinMaxScaler, OneHotEncoder, StandardScaler

from .datos import RAIZ, cargar_config

CACHE = Memory(RAIZ / ".cache", verbose=0)


def silenciar_avisos() -> None:
    """Silencia avisos repetitivos que no afectan a los resultados (también en los procesos hijos)."""
    os.environ["PYTHONWARNINGS"] = "ignore::UserWarning,ignore::FutureWarning"
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    warnings.filterwarnings("ignore", message="Found unknown categories")
    warnings.filterwarnings("ignore", message=".*feature names.*")


# --------------------------------------------------------------------------------------------
# Validación cruzada
# --------------------------------------------------------------------------------------------

def cv() -> RepeatedKFold:
    c = cargar_config()["validacion"]
    return RepeatedKFold(n_splits=c["n_splits"], n_repeats=c["n_repeats"], random_state=c["random_state"])


@CACHE.cache(ignore=["n_jobs"])
def _mae_pliegues(estimador, X, y, n_splits, n_repeats, random_state, n_jobs):
    silenciar_avisos()
    validacion = RepeatedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=random_state)
    with warnings.catch_warnings():
        silenciar_avisos()
        puntuaciones = cross_val_score(
            estimador, X, y, cv=validacion, scoring="neg_mean_absolute_error", n_jobs=n_jobs
        )
    return -puntuaciones


def _canonico(X):
    """Copia de X con una estructura interna que no depende de cómo se construyó.

    Dos DataFrames con el mismo contenido pueden guardarse en memoria de forma distinta (y dar huellas
    distintas a la caché); ``take`` los deja iguales.
    """
    return X.take(np.arange(len(X))) if isinstance(X, pd.DataFrame) else X


def mae_pliegues(estimador, X, y, n_jobs: int = -1) -> np.ndarray:
    """MAE de cada uno de los 30 pliegues (se guarda en caché en ``.cache/``)."""
    c = cargar_config()["validacion"]
    return _mae_pliegues(estimador, _canonico(X), y, c["n_splits"], c["n_repeats"], c["random_state"], n_jobs)


def contraste_nadeau_bengio(a: np.ndarray, b: np.ndarray) -> float:
    """p-valor bilateral del contraste t corregido para validación cruzada repetida.

    Compara los MAE emparejados por pliegue de dos alternativas. La corrección tiene en cuenta que
    los pliegues comparten observaciones de entrenamiento (Nadeau y Bengio, 2003).
    """
    c = cargar_config()["validacion"]
    d = np.asarray(a) - np.asarray(b)
    n = len(d)
    if np.allclose(d, 0, rtol=0, atol=1e-6 * np.abs(a).mean()):
        return 1.0
    ratio = 1 / (c["n_splits"] - 1)  # tamaño de validación / tamaño de entrenamiento
    var = d.var(ddof=1) * (1 / n + ratio)
    if var == 0:  # diferencia idéntica en todos los pliegues
        return 0.0
    t = d.mean() / np.sqrt(var)
    return float(2 * stats.t.sf(abs(t), df=n - 1))


# --------------------------------------------------------------------------------------------
# Registro de resultados
# --------------------------------------------------------------------------------------------

EFECTOS = {
    "mejora": "mejora distinguible del ruido",
    "mejora dentro del ruido": "mejora no distinguible del ruido",
    "sin efecto": "sin efecto",
    "empeora": "ninguna alternativa mejora a la referencia",
}


@dataclass
class Alternativa:
    nombre: str
    familia: str
    mae: float
    std: float
    pliegues: list[float]
    delta_pct: float = 0.0
    p_valor: float = 1.0


@dataclass
class Etapa:
    id: str
    titulo: str
    modelo: str
    referencia: str
    alternativas: list[Alternativa] = field(default_factory=list)
    elegida: str = ""
    efecto: str = ""
    nota: str = ""

    def elegir(self, nombre: str, nota: str = "") -> None:
        """Fija la alternativa elegida cuando la decisión se justifica por otra razón (``nota``)."""
        assert nombre in [a.nombre for a in self.alternativas], nombre
        self.elegida, self.nota = nombre, nota

    def alternativa(self, nombre: str) -> Alternativa:
        return next(a for a in self.alternativas if a.nombre == nombre)

    def tabla(self) -> pd.DataFrame:
        filas = [
            {
                "Alternativa": a.nombre,
                "MAE (CV)": a.mae,
                "Desv. típica": a.std,
                "Δ MAE vs. referencia (%)": a.delta_pct,
                "p-valor": a.p_valor,
            }
            for a in self.alternativas
        ]
        return pd.DataFrame(filas).sort_values("MAE (CV)").reset_index(drop=True)


class Registro:
    """Acumula las etapas del protocolo y las guarda en JSON."""

    def __init__(self):
        self.etapas: list[Etapa] = []
        self.extra: dict = {}

    def evaluar_etapa(
        self,
        id: str,
        titulo: str,
        modelo: str,
        alternativas: dict[str, tuple[str, object]],
        X,
        y,
        referencia: str,
        decidir: bool = True,
        n_jobs: int = -1,
    ) -> Etapa:
        """Evalúa ``alternativas`` ({nombre: (familia, estimador)}) con los mismos pliegues.

        ``referencia`` es la alternativa que representa el estado previo (no aplicar la técnica).
        Si ``decidir`` es verdadero se elige la de menor MAE medio. Si la mejor alternativa no mejora
        a la referencia en más de la tolerancia se mantiene la referencia: "sin efecto" si la diferencia
        es menor que la tolerancia y "empeora" si todas las alternativas son peores.
        """
        tol = cargar_config()["decision"]["tolerancia_sin_efecto"]
        resultados = {}
        for nombre, (familia, est) in alternativas.items():
            pl = mae_pliegues(est, X, y, n_jobs=n_jobs)
            resultados[nombre] = Alternativa(nombre, familia, float(pl.mean()), float(pl.std()), pl.tolist())
        ref = resultados[referencia]
        for a in resultados.values():
            a.delta_pct = 100 * (a.mae - ref.mae) / ref.mae
            a.p_valor = 1.0 if a.nombre == referencia else contraste_nadeau_bengio(a.pliegues, ref.pliegues)
        etapa = Etapa(id, titulo, modelo, referencia, list(resultados.values()))
        if decidir:
            otras = [a for a in resultados.values() if a.nombre != referencia]
            mejor = min(otras, key=lambda a: a.mae)
            if mejor.delta_pct <= -100 * tol:
                etapa.elegida = mejor.nombre
                etapa.efecto = "mejora" if mejor.p_valor < 0.05 else "mejora dentro del ruido"
            elif abs(mejor.delta_pct) < 100 * tol:
                etapa.elegida, etapa.efecto = referencia, "sin efecto"
            else:
                etapa.elegida, etapa.efecto = referencia, "empeora"
        self.etapas = [e for e in self.etapas if e.id != id] + [etapa]
        return etapa

    def etapa(self, id: str) -> Etapa:
        return next(e for e in self.etapas if e.id == id)

    def guardar(self, ruta: str | Path) -> None:
        ruta = Path(ruta)
        ruta.parent.mkdir(parents=True, exist_ok=True)
        datos = {"etapas": [asdict(e) for e in self.etapas], **self.extra}
        ruta.write_text(json.dumps(datos, ensure_ascii=False, indent=1), encoding="utf-8")


# --------------------------------------------------------------------------------------------
# Piezas de los pipelines
# --------------------------------------------------------------------------------------------

def modelo(nombre: str):
    """``'lineal'`` (regresión lineal) o ``'rf'`` (Random Forest con semilla fija)."""
    if nombre == "lineal":
        return LinearRegression()
    if nombre == "rf":
        return RandomForestRegressor(random_state=cargar_config()["semillas"]["random_forest"])
    raise ValueError(nombre)


def imputador(tipo: str, **kw):
    cfg = cargar_config()
    if tipo == "simple":
        return SimpleImputer(strategy=kw["estrategia"])
    if tipo == "iterativo":
        return IterativeImputer(
            max_iter=kw["iteraciones"],
            imputation_order=kw["orden"],
            initial_strategy=cfg["etapas"]["imputacion"]["iterativa_estrategia_inicial"],
            random_state=cfg["semillas"]["imputador_iterativo"],
        )
    if tipo == "knn":
        return KNNImputer(n_neighbors=kw["k"])
    raise ValueError(tipo)


def alternativas_imputacion() -> dict[str, tuple[str, dict]]:
    """Todas las configuraciones de imputación: {nombre: (familia, parámetros)}."""
    c = cargar_config()["etapas"]["imputacion"]
    alt = {}
    nombres = {"mean": "media", "median": "mediana", "most_frequent": "más frecuente", "constant": "constante"}
    for s in c["simple"]:
        alt[f"Simple ({nombres.get(s, s)})"] = ("SimpleImputer", {"tipo": "simple", "estrategia": s})
    for o in c["iterativa_orden"]:
        for i in c["iterativa_iteraciones"]:
            alt[f"Iterativa ({o}, {i})"] = ("IterativeImputer", {"tipo": "iterativo", "orden": o, "iteraciones": i})
    for k in c["knn_vecinos"]:
        alt[f"KNN (k={k})"] = ("KNNImputer", {"tipo": "knn", "k": k})
    return alt


def a_texto(X):
    """Las categóricas se tratan como texto (los nulos de Artist pasan a ser la categoría 'nan')."""
    return X.astype(str)


def preprocesador(imp, numericas, categoricas=None, drop=None, disperso=False, pasos_num=None) -> ColumnTransformer:
    """Imputación (y pasos opcionales) de numéricas y, opcionalmente, one-hot de categóricas.

    ``pasos_num`` es una lista ``[(nombre, transformador), ...]`` que se aplica **solo al bloque
    numérico** después de imputar (selección, escalado, transformaciones, polinomios, PCA...).
    """
    num = clone(imp) if not pasos_num else Pipeline([("imp", clone(imp))] + [(n, clone(t)) for n, t in pasos_num])
    transformadores = [("num", num, numericas)]
    if categoricas:
        cod = Pipeline(
            [
                ("texto", FunctionTransformer(a_texto, feature_names_out="one-to-one")),
                ("onehot", OneHotEncoder(drop=drop, handle_unknown="ignore", sparse_output=disperso)),
            ]
        )
        transformadores.append(("cat", cod, categoricas))
    return ColumnTransformer(transformadores, remainder="drop", sparse_threshold=0.3 if disperso else 0)


class RegresorSinAtipicos(BaseEstimator, RegressorMixin):
    """Elimina atípicos con LOF **solo en los datos de entrenamiento** y después ajusta ``regresor``.

    ``detector`` prepara las variables sobre las que se calcula el LOF (imputación y, si se desea,
    codificación); después se estandarizan, porque el LOF calcula distancias. Todo el ``regresor``
    (imputación incluida) se ajusta solo con las canciones no atípicas. Al predecir no se elimina
    nada: las canciones de validación o de test se predicen todas.
    """

    def __init__(self, regresor=None, detector=None, n_neighbors: int = 20, contamination: float = 0.05):
        self.regresor = regresor
        self.detector = detector
        self.n_neighbors = n_neighbors
        self.contamination = contamination

    def fit(self, X, y):
        Z = clone(self.detector).fit_transform(X, y)
        Z = Z.toarray() if hasattr(Z, "toarray") else np.asarray(Z)
        Zs = StandardScaler().fit_transform(Z)
        lof = LocalOutlierFactor(n_neighbors=self.n_neighbors, contamination=self.contamination)
        self.mascara_ = lof.fit_predict(Zs) != -1
        self.n_eliminados_ = int((~self.mascara_).sum())
        Xi = X[self.mascara_] if hasattr(X, "iloc") else np.asarray(X)[self.mascara_]
        self.regresor_ = clone(self.regresor).fit(Xi, np.asarray(y)[self.mascara_])
        return self

    def predict(self, X):
        return self.regresor_.predict(X)


def mi(random_state: int | None = None):
    """Información mutua con semilla fija (el estimador por vecinos añade ruido aleatorio)."""
    if random_state is None:
        random_state = cargar_config()["semillas"]["informacion_mutua"]
    return partial(mutual_info_regression, random_state=random_state)


class SelectorUnion(BaseEstimator, TransformerMixin):
    """Une las ``k`` mejores variables según la F de Pearson y según la información mutua."""

    def __init__(self, k: int = 10, random_state: int = 0):
        self.k = k
        self.random_state = random_state

    def fit(self, X, y):
        X = np.asarray(X)
        f = f_regression(X, y)[0]
        info = mutual_info_regression(X, y, random_state=self.random_state)
        top_f = set(np.argsort(-f)[: self.k])
        top_mi = set(np.argsort(-info)[: self.k])
        self.soporte_ = np.array(sorted(top_f | top_mi))
        return self

    def transform(self, X):
        return np.asarray(X)[:, self.soporte_]

    def get_feature_names_out(self, input_features=None):
        nombres = np.asarray(input_features) if input_features is not None else np.array(
            [f"x{i}" for i in range(int(self.soporte_.max()) + 1)])
        return nombres[self.soporte_]


class MinMaxRecortado(MinMaxScaler):
    """MinMaxScaler que recorta a [0, 1] los valores fuera del rango visto en entrenamiento."""

    def transform(self, X):
        return np.clip(super().transform(X), 0, 1)


def pipeline_lineal(pasos: dict, modelo, lof=None) -> Pipeline:
    """``Pipeline([('prep', pasos['prep']), ('modelo', modelo)])`` (etapas de imputación y codificación)."""
    return Pipeline([("prep", clone(pasos["prep"])), ("modelo", clone(modelo))])


ORDEN_NUMERICO = ["sel", "esc", "dist", "nuevas"]


def pipeline_completo(imp, numericas, categoricas, pasos_num: dict, modelo, lof: dict | None = None,
                      drop="first", disperso=False):
    """Pipeline completo: ``prep (imputación -> sel -> esc -> dist -> nuevas | one-hot) -> modelo``.

    Si ``lof`` no es ``None`` ({'variables': 'numericas'|'todas', 'n_neighbors', 'contamination'}),
    se envuelve en :class:`RegresorSinAtipicos`.
    """
    num = [(n, pasos_num[n]) for n in ORDEN_NUMERICO if pasos_num.get(n) is not None]
    prep = preprocesador(imp, numericas, categoricas, drop=drop, disperso=disperso, pasos_num=num)
    pipe = Pipeline([("prep", prep), ("modelo", clone(modelo))])
    if lof is None:
        return pipe
    cats_det = categoricas if lof.get("variables", "numericas") == "todas" else None
    detector = preprocesador(imp, numericas, cats_det, drop=drop)
    return RegresorSinAtipicos(pipe, detector, n_neighbors=lof["n_neighbors"], contamination=lof["contamination"])


def nombres_salida(pipeline_ajustado) -> list[str]:
    """Nombres de las variables que llegan al modelo (sin prefijos ``num__``/``cat__``)."""
    pipe = pipeline_ajustado.regresor_ if hasattr(pipeline_ajustado, "regresor_") else pipeline_ajustado
    nombres = pipe.named_steps["prep"].get_feature_names_out()
    return [n.split("__", 1)[1] for n in nombres]


# --------------------------------------------------------------------------------------------
# Utilidades para el cuaderno
# --------------------------------------------------------------------------------------------

def formatear(tabla: pd.DataFrame, filas: int | None = None) -> pd.DataFrame:
    """Da formato legible a la tabla de una etapa (MAE en notación científica, Δ en %)."""
    t = tabla.head(filas).copy() if filas else tabla.copy()
    t["MAE (CV)"] = t["MAE (CV)"].map("{:.4e}".format)
    t["Desv. típica"] = t["Desv. típica"].map("{:.2e}".format)
    t["Δ MAE vs. referencia (%)"] = t["Δ MAE vs. referencia (%)"].map("{:+.2f}".format)
    t["p-valor"] = t["p-valor"].map("{:.3f}".format)
    return t


def importancia_permutacion_cv(pipeline, X, y, columnas, n_repeats: int = 10, random_state: int = 1):
    """Importancia por permutación calculada en los pliegues de validación (no en el test).

    Para cada uno de los 10 pliegues de la primera repetición se ajusta el pipeline con la parte de
    entrenamiento y se mide cuánto aumenta el MAE al permutar cada variable en la parte de validación.
    Devuelve la media y la desviación típica del aumento del MAE.
    """
    from sklearn.inspection import permutation_importance
    from sklearn.model_selection import KFold

    c = cargar_config()["validacion"]
    kf = KFold(n_splits=c["n_splits"], shuffle=True, random_state=c["random_state"])
    resultados = []
    for tr, va in kf.split(X):
        modelo_ = clone(pipeline).fit(X.iloc[tr], y.iloc[tr])
        r = permutation_importance(
            modelo_, X.iloc[va], y.iloc[va],
            scoring="neg_mean_absolute_error", n_repeats=n_repeats, random_state=random_state,
        )
        resultados.append(r.importances_mean)
    resultados = np.array(resultados)
    idx = [list(X.columns).index(c) for c in columnas]
    return pd.DataFrame(
        {"variable": columnas, "aumento_mae": resultados[:, idx].mean(0), "desv": resultados[:, idx].std(0)}
    ).sort_values("aumento_mae", ascending=False).reset_index(drop=True)
