"""Reproduce desde cero (sin caché) una etapa publicada en resultados/resultados.json.

Se recalcula la etapa del LOF con las decisiones previas registradas (imputación y codificación) y
se comprueba que el MAE de cada uno de los 30 pliegues coincide con el publicado.
"""

import json

import numpy as np
from sklearn.linear_model import LinearRegression

from prepro_spotify import protocolo as P
from prepro_spotify.datos import RAIZ, cargar_config, columnas_modelo, datos_listos


def test_reproduce_etapa_lof():
    res = json.loads((RAIZ / "resultados" / "resultados.json").read_text(encoding="utf-8"))
    etapas = {e["id"]: e for e in res["etapas"]}
    cfg = cargar_config()
    X_train, _, y_train, _ = datos_listos()
    numericas, categoricas = columnas_modelo(X_train)

    params = P.alternativas_imputacion()[etapas["imputacion_lineal"]["elegida"]][1]
    cats = categoricas if etapas["codificacion_lineal"]["elegida"] != "Sin categóricas" else None
    imp = P.imputador(**params)
    variantes = {"Sin LOF": None, "LOF sobre numéricas": {**cfg["etapas"]["lof"], "variables": "numericas"}}
    if cats:
        variantes["LOF sobre numéricas y categóricas"] = {**cfg["etapas"]["lof"], "variables": "todas"}

    c = cfg["validacion"]
    for nombre, lof in variantes.items():
        pipe = P.pipeline_completo(imp, numericas, cats, {}, LinearRegression(), lof=lof)
        pliegues = P._mae_pliegues.func(pipe, X_train, y_train, c["n_splits"], c["n_repeats"], c["random_state"], -1)
        publicado = next(a for a in etapas["lof"]["alternativas"] if a["nombre"] == nombre)["pliegues"]
        np.testing.assert_allclose(pliegues, publicado, rtol=1e-7)
