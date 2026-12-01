"""Las piezas del protocolo no filtran información y se comportan como se describe."""

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import cross_val_score
from sklearn.preprocessing import StandardScaler

from prepro_spotify import protocolo as P
from prepro_spotify.datos import columnas_modelo, datos_listos


@pytest.fixture(scope="module")
def datos():
    X_train, X_test, y_train, y_test = datos_listos()
    numericas, categoricas = columnas_modelo(X_train)
    return X_train, y_train, numericas, categoricas


def test_imputador_aprende_solo_de_los_datos_de_ajuste(datos):
    X, y, numericas, _ = datos
    mitad = X.iloc[: len(X) // 2]
    pipe = P.pipeline_completo(P.imputador(tipo="simple", estrategia="mean"), numericas, None, {}, LinearRegression())
    pipe.fit(mitad, y.iloc[: len(X) // 2])
    medias = pipe.named_steps["prep"].named_transformers_["num"].statistics_
    np.testing.assert_allclose(medias, mitad[numericas].mean().values)


def test_lof_solo_elimina_en_entrenamiento(datos):
    X, y, numericas, _ = datos
    pipe = P.pipeline_completo(P.imputador(tipo="simple", estrategia="mean"), numericas, None, {}, LinearRegression(),
                               lof={"n_neighbors": 20, "contamination": 0.05, "variables": "numericas"})
    pipe.fit(X, y)
    assert pipe.n_eliminados_ == pytest.approx(0.05 * len(X), abs=2)
    assert len(pipe.predict(X)) == len(X)


def test_selector_union(datos):
    X, y, numericas, _ = datos
    Xn = P.imputador(tipo="simple", estrategia="mean").fit_transform(X[numericas])
    sel = P.SelectorUnion(k=10).fit(Xn, y)
    assert 10 <= len(sel.soporte_) <= 19
    assert sel.transform(Xn).shape[1] == len(sel.soporte_)


def test_contraste_nadeau_bengio():
    rng = np.random.default_rng(0)
    a = rng.normal(100, 5, 30)
    assert P.contraste_nadeau_bengio(a, a) == 1.0
    assert P.contraste_nadeau_bengio(a - 20, a) < 0.001


def test_estandarizar_no_cambia_la_regresion_lineal(datos):
    """Hallazgo del trabajo: la regresión lineal da las mismas predicciones con o sin estandarizar."""
    X, y, numericas, _ = datos
    imp = P.imputador(tipo="simple", estrategia="mean")
    sin = P.pipeline_completo(imp, numericas, None, {}, LinearRegression())
    con = P.pipeline_completo(imp, numericas, None, {"esc": StandardScaler()}, LinearRegression())
    a = -cross_val_score(sin, X, y, cv=P.cv(), scoring="neg_mean_absolute_error")
    b = -cross_val_score(con, X, y, cv=P.cv(), scoring="neg_mean_absolute_error")
    np.testing.assert_allclose(a, b, rtol=1e-6)
