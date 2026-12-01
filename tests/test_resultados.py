"""Los resultados publicados (resultados/resultados.json) son coherentes y se pueden reproducir."""

import json

import pytest

from prepro_spotify.datos import RAIZ, cargar_config

RESULTADOS = RAIZ / "resultados" / "resultados.json"


@pytest.fixture(scope="module")
def resultados():
    return json.loads(RESULTADOS.read_text(encoding="utf-8"))


def test_cada_etapa_usa_los_mismos_pliegues(resultados):
    n = cargar_config()["validacion"]["n_splits"] * cargar_config()["validacion"]["n_repeats"]
    for etapa in resultados["etapas"]:
        for alt in etapa["alternativas"]:
            assert len(alt["pliegues"]) == n


def test_la_regla_de_decision_se_cumple(resultados):
    tol = 100 * cargar_config()["decision"]["tolerancia_sin_efecto"]
    for etapa in resultados["etapas"]:
        if not etapa["elegida"] or etapa["nota"]:
            continue
        alts = {a["nombre"]: a for a in etapa["alternativas"]}
        mejor = min(alts.values(), key=lambda a: a["mae"])
        if etapa["elegida"] == etapa["referencia"]:
            assert mejor["nombre"] == etapa["referencia"] or abs(mejor["delta_pct"]) < tol
        else:
            assert etapa["elegida"] == mejor["nombre"]


def test_el_test_solo_se_usa_al_final(resultados):
    # Las decisiones se registran con MAE de validación cruzada; el test aparece solo en el bloque final
    assert "test" in resultados
    for etapa in resultados["etapas"]:
        assert "test" not in json.dumps(etapa["alternativas"]).lower()
