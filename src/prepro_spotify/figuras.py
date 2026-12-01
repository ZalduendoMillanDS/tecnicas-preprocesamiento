"""Figuras del README generadas a partir de ``resultados/resultados.json``."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

from .datos import RAIZ  # noqa: E402

# Paleta (validada para daltonismo): tinta, gris secundario, serie principal y colores de estado
TINTA = "#191919"
SECUNDARIO = "#666666"
REJILLA = "#e7e7e7"
EJE = "#c2c2c2"
SERIE = "#257de0"
ESTADOS = {
    "mejora": ("#0aac23", "#e6f6e9", "✔"),
    "mejora dentro del ruido": ("#d28e05", "#fdf3dc", "≈"),
    "sin efecto": ("#8a8a8a", "#f2f2f2", "="),
    "empeora": ("#8a8a8a", "#f2f2f2", "–"),
}
MEJORA_TXT = "#006c10"
EMPEORA_TXT = "#c22f30"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "text.color": TINTA,
    "axes.edgecolor": EJE,
    "axes.labelcolor": SECUNDARIO,
    "xtick.color": SECUNDARIO,
    "ytick.color": SECUNDARIO,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

TITULOS = {
    "imputacion_lineal": "Imputación de numéricas",
    "imputacion_rf": "Imputación de numéricas",
    "codificacion_lineal": "Variables categóricas",
    "codificacion_rf": "Variables categóricas",
    "lof": "Atípicos (LOF)",
    "seleccion": "Selección de variables numéricas",
    "escalado": "Escalado",
    "ttr": "Transformar la variable objetivo",
    "distribucion": "Transformaciones de distribución",
    "nuevas": "Discretización, polinomios y PCA",
}
TRONCO_LINEAL = ["imputacion_lineal", "codificacion_lineal", "lof", "seleccion", "escalado", "ttr",
                 "distribucion", "nuevas"]
TRONCO_RF = ["imputacion_rf", "codificacion_rf"]


def cargar(ruta: str | Path | None = None) -> dict:
    ruta = Path(ruta) if ruta else RAIZ / "resultados" / "resultados.json"
    return json.loads(ruta.read_text(encoding="utf-8"))


def millones(x: float) -> str:
    """1.4712e8 -> '147,1 M' (coma decimal)."""
    return f"{x / 1e6:,.1f} M".replace(",", "X").replace(".", ",").replace("X", ".")


def pct(x: float) -> str:
    return f"{x:+.1f} %".replace(".", ",").replace("-", "−")


def _etapas(res: dict) -> dict:
    return {e["id"]: e for e in res["etapas"]}


def _alt(etapa: dict, nombre: str) -> dict:
    return next(a for a in etapa["alternativas"] if a["nombre"] == nombre)


def _hojas(etapa: dict, maximo: int = 4) -> list[dict]:
    """Mejor alternativa descartada de cada familia (sin la elegida ni la referencia)."""
    mejores = {}
    for a in sorted(etapa["alternativas"], key=lambda a: a["mae"]):
        if a["nombre"] in (etapa["elegida"], etapa["referencia"]):
            continue
        clave = a["familia"] if a["familia"] != "SimpleImputer" else a["nombre"]
        mejores.setdefault(clave, a)
    if etapa["referencia"] != etapa["elegida"]:
        mejores["__ref"] = _alt(etapa, etapa["referencia"])
    return sorted(mejores.values(), key=lambda a: a["mae"])[:maximo]


def _estado(etapa: dict) -> str:
    return "sin efecto" if etapa.get("nota") else etapa["efecto"]


def _p(x: float) -> str:
    return "< 0,001" if x < 0.001 else f"{x:.3f}".replace(".", ",")


def _texto_nodo(etapa: dict) -> tuple[str, str]:
    elegida = _alt(etapa, etapa["elegida"])
    _, _, simbolo = ESTADOS[_estado(etapa)]
    if etapa["elegida"] == etapa["referencia"]:
        linea = f"{simbolo} Se mantiene: {etapa['elegida']}"
        motivo = "sin efecto (Δ = 0)" if etapa["efecto"] == "sin efecto" else "ninguna alternativa mejora"
        detalle = f"MAE {millones(elegida['mae'])} · {motivo}"
    else:
        linea = f"{simbolo} {etapa['elegida']}"
        etiqueta = "mejora" if etapa["efecto"] == "mejora" else "no significativo"
        detalle = f"MAE {millones(elegida['mae'])} · {pct(elegida['delta_pct'])} · p {'' if elegida['p_valor'] < 0.001 else '= '}{_p(elegida['p_valor'])} ({etiqueta})"
    return linea, detalle


def _caja(ax, x, y, w, h, borde, relleno, lw=1.6, radio=0.012):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle=f"round,pad=0,rounding_size={radio}",
                                linewidth=lw, edgecolor=borde, facecolor=relleno, zorder=2))


def _linea(ax, x0, y0, x1, y1, color=EJE, lw=1.4):
    ax.plot([x0, x1], [y0, y1], color=color, lw=lw, zorder=1, solid_capstyle="round")


def arbol(res: dict, ruta: str | Path) -> None:
    """Árbol de decisiones: tronco de cada modelo con la decisión de cada etapa y hojas descartadas."""
    et = _etapas(res)
    tronco_l = [i for i in TRONCO_LINEAL if i in et]
    tronco_r = [i for i in TRONCO_RF if i in et]
    paso, hn, w = 1.0, 0.64, 0.40
    filas = len(tronco_l) + 3.3
    fig, ax = plt.subplots(figsize=(15.5, 0.95 * filas + 0.4))
    ax.set_xlim(-0.06, 1.48)
    ax.set_ylim(-0.1, filas + 0.15)
    ax.axis("off")
    fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01)
    ytop = filas - 0.55

    ax.text(-0.01, filas + 0.05, "Árbol de decisiones del preprocesamiento", fontsize=18, weight="bold", va="top")
    ax.text(-0.01, filas - 0.38, "MAE medio de validación cruzada (10 pliegues × 3 repeticiones, solo entrenamiento). "
            "Δ y p-valor respecto a no aplicar la técnica.", fontsize=11, color=SECUNDARIO, va="top")

    xl, xrf = 0.47, 1.0
    xr, yr = (xl + xrf) / 2, ytop - 0.55
    _caja(ax, xr, yr, 0.42, 0.52, EJE, "#ffffff")
    ax.text(xr, yr + 0.1, "Conjunto de entrenamiento", ha="center", va="center", fontsize=12, weight="bold")
    ax.text(xr, yr - 0.13, "3.588 canciones · 19 numéricas + 2 categóricas", ha="center", va="center",
            fontsize=10.5, color=SECUNDARIO)
    for x, nombre in [(xl, "Regresión lineal"), (xrf, "Random Forest")]:
        _linea(ax, xr, yr - 0.26, x, yr - 0.62)
        ax.text(x, yr - 0.74, nombre, ha="center", va="center", fontsize=13, weight="bold", color=SERIE)

    def dibujar(tronco, x, lado):
        y_prev = yr - 0.86
        for i, id_ in enumerate(tronco):
            etapa = et[id_]
            y = yr - 1.65 - i * paso
            _linea(ax, x, y_prev, x, y + hn / 2)
            borde, relleno, _ = ESTADOS[_estado(etapa)]
            _caja(ax, x, y, w, hn, borde, relleno, lw=2)
            linea, detalle = _texto_nodo(etapa)
            x0 = x - w / 2 + 0.012
            ax.text(x0, y + 0.19, TITULOS.get(id_, etapa["titulo"]), ha="left", va="center", fontsize=10, color=SECUNDARIO)
            ax.text(x0, y + 0.0, linea, ha="left", va="center", fontsize=11.5, weight="bold")
            ax.text(x0, y - 0.19, detalle, ha="left", va="center", fontsize=9.8, color=SECUNDARIO)
            hojas = _hojas(etapa)
            borde_x = x - w / 2 if lado < 0 else x + w / 2
            for j, h in enumerate(hojas):
                yh = y + 0.25 - j * 0.5 / max(len(hojas) - 1, 1) if len(hojas) > 1 else y
                xh = borde_x + lado * 0.025
                _linea(ax, borde_x, y, xh, yh, color=REJILLA, lw=1.1)
                color = MEJORA_TXT if h["delta_pct"] < -0.05 else (EMPEORA_TXT if h["delta_pct"] > 0.05 else SECUNDARIO)
                ha = "right" if lado < 0 else "left"
                nombre = h["nombre"] if len(h["nombre"]) <= 30 else h["nombre"][:29] + "…"
                ax.text(xh + lado * 0.004, yh, pct(h["delta_pct"]), ha=ha, va="center", fontsize=9.3, color=color,
                        weight="bold")
                ax.text(xh + lado * 0.074, yh, nombre, ha=ha, va="center", fontsize=9.3, color=SECUNDARIO)
            y_prev = y - hn / 2
        return y_prev

    fin_l = dibujar(tronco_l, xl, -1)
    fin_r = dibujar(tronco_r, xrf, +1)

    test = res.get("test", {})

    def final(x, y_desde, titulo, clave):
        y = y_desde - 0.55
        _linea(ax, x, y_desde, x, y + 0.26)
        _caja(ax, x, y, w, 0.52, SERIE, "#eef5fd", lw=2)
        ax.text(x, y + 0.1, titulo, ha="center", va="center", fontsize=11, weight="bold")
        if f"{clave}: pipeline final" in test:
            a, b = test[f"{clave}: punto de partida"], test[f"{clave}: pipeline final"]
            ax.text(x, y - 0.13, f"Test: MAE {millones(b)} · punto de partida {millones(a)} ({pct(100 * (b - a) / a)})",
                    ha="center", va="center", fontsize=9.8, color=SECUNDARIO)

    final(xrf, fin_r, "Fin del estudio del Random Forest", "Random Forest")
    final(xl, fin_l, "Pipeline final de la regresión lineal", "Regresión lineal")

    # Leyenda de estados (símbolo + texto, nunca solo color)
    leyenda = [("mejora", "✔ mejora significativa (p < 0,05)"), ("mejora dentro del ruido", "≈ mejora no significativa"),
               ("sin efecto", "= sin efecto      – ninguna alternativa mejora")]
    xl0, yl0 = 0.83, fin_r - 1.6
    for k, (estado, txt) in enumerate(leyenda):
        borde, relleno, _ = ESTADOS[estado]
        yy = yl0 - k * 0.34
        _caja(ax, xl0, yy, 0.03, 0.22, borde, relleno, lw=1.6, radio=0.006)
        ax.text(xl0 + 0.028, yy, txt, va="center", fontsize=10.5, color=SECUNDARIO)
    ax.text(xl0 - 0.015, yl0 - 3 * 0.34, "Hojas: mejor alternativa descartada de cada familia\n"
            "y su Δ respecto a no aplicar la técnica.", va="center", fontsize=10.5, color=SECUNDARIO)

    fig.savefig(ruta, dpi=130, facecolor="white")
    plt.close(fig)


def evolucion(res: dict, ruta: str | Path) -> None:
    """MAE de validación cruzada tras cada etapa adoptada de la regresión lineal."""
    et = _etapas(res)
    ref_imp = et["imputacion_lineal"]["referencia"]
    puntos = [("Punto de partida\n(imputación por la media)", _alt(et["imputacion_lineal"], ref_imp)["mae"], None)]
    for id_ in TRONCO_LINEAL:
        e = et.get(id_)
        if not e or e["elegida"] == e["referencia"]:
            continue
        a = _alt(e, e["elegida"])
        puntos.append((f"+ {e['elegida']}", a["mae"], a["p_valor"]))
    n = len(puntos)
    fig, ax = plt.subplots(figsize=(10, 0.72 * n + 1.9))
    fig.subplots_adjust(left=0.27, right=0.97, top=1 - 1.05 / (0.72 * n + 1.9), bottom=0.6 / (0.72 * n + 1.9) + 0.06)
    valores = [v for _, v, _ in puntos]
    ys = list(range(n))[::-1]
    ax.plot(valores, ys, color=SERIE, lw=2, zorder=2)
    ax.scatter(valores, ys, s=80, color=SERIE, edgecolor="white", linewidth=2, zorder=3)
    for k, ((_, v, p), yv) in enumerate(zip(puntos, ys)):
        txt = millones(v)
        if k:
            txt += f"   {pct(100 * (v - valores[k - 1]) / valores[k - 1])}, p {'' if p < 0.001 else '= '}{_p(p)}"
        ax.text(v - (max(valores) - min(valores)) * 0.03, yv, txt, ha="right", va="center", fontsize=10.5, color=TINTA)
    ax.set_yticks(ys)
    ax.set_yticklabels([e for e, _, _ in puntos], fontsize=10.5)
    ax.set_ylim(-0.6, n - 0.4)
    lo, hi = min(valores), max(valores)
    ax.set_xlim(lo - (hi - lo) * 0.95, hi + (hi - lo) * 0.08)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, _: millones(x)))
    ax.grid(axis="x", color=REJILLA, lw=0.8)
    ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("MAE medio de validación cruzada (reproducciones)")
    alto = 0.72 * n + 1.9
    fig.text(0.02, 1 - 0.3 / alto, "Regresión lineal: MAE tras cada técnica adoptada", fontsize=15, weight="bold")
    sub = "Solo las etapas que cambian el pipeline. Junto a cada MAE, cambio respecto al paso anterior y p-valor (el eje no empieza en cero)."
    ref = res.get("referencia_mediana_cv")
    if ref:
        sub += f"\nReferencia ingenua (predecir siempre la mediana): {millones(ref)}."
    fig.text(0.02, 1 - 0.62 / alto, sub, fontsize=10, color=SECUNDARIO, va="top")
    fig.savefig(ruta, dpi=150, facecolor="white")
    plt.close(fig)


def importancia(res: dict, ruta: str | Path) -> None:
    """Importancia por permutación del pipeline final (pliegues de validación)."""
    datos = res.get("permutacion")
    if not datos:
        return
    ceros = [d["variable"] for d in datos if d["aumento_mae"] == 0]
    datos = sorted([d for d in datos if d["aumento_mae"] != 0], key=lambda d: d["aumento_mae"])
    alto = 0.42 * len(datos) + 1.9
    fig, ax = plt.subplots(figsize=(9.5, alto))
    fig.subplots_adjust(left=0.3, right=0.97, top=1 - 1.15 / alto, bottom=0.75 / alto)
    ax.barh([d["variable"] for d in datos], [d["aumento_mae"] for d in datos], xerr=[d["desv"] for d in datos],
            color=SERIE, height=0.6, error_kw={"ecolor": SECUNDARIO, "lw": 1, "capsize": 2})
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, _: millones(x)))
    ax.grid(axis="x", color=REJILLA, lw=0.8)
    ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0, labelsize=10.5)
    ax.set_xlabel("Aumento del MAE al permutar la variable")
    fig.text(0.02, 1 - 0.3 / alto, "Importancia por permutación del pipeline final", fontsize=15, weight="bold")
    sub = "Media ± desviación típica en los 10 pliegues de validación (no se usa el test)."
    if ceros:
        sub += f"\nLas {len(ceros)} variables que RFE no selecciona en ningún pliegue tienen importancia cero y no se muestran."
    fig.text(0.02, 1 - 0.6 / alto, sub, fontsize=10, color=SECUNDARIO, va="top")
    fig.savefig(ruta, dpi=150, facecolor="white")
    plt.close(fig)
