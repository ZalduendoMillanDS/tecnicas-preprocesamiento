"""Genera las figuras del README a partir de resultados/resultados.json.

Uso:  python scripts/generar_figuras.py
"""
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))

from prepro_spotify import figuras  # noqa: E402

res = figuras.cargar()
destino = RAIZ / "docs" / "figuras"
destino.mkdir(parents=True, exist_ok=True)
figuras.arbol(res, destino / "arbol_decisiones.png")
figuras.evolucion(res, destino / "evolucion_mae.png")
figuras.importancia(res, destino / "importancia_permutacion.png")
print("Figuras guardadas en", destino.relative_to(RAIZ))
