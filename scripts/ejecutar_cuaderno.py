"""Ejecuta el cuaderno de arriba abajo (guarda las salidas) y regenera las figuras.

Uso:  python scripts/ejecutar_cuaderno.py
La primera ejecución tarda algo más de una hora (el Random Forest se valida 30 veces por cada
imputación); los resultados quedan en la caché .cache/ y las siguientes ejecuciones tardan minutos.
"""
import subprocess
import sys
from pathlib import Path

import nbformat
from nbclient import NotebookClient

RAIZ = Path(__file__).resolve().parents[1]
ruta = RAIZ / "notebooks" / "tecnicas_preprocesamiento.ipynb"
nb = nbformat.read(ruta, as_version=4)
NotebookClient(nb, timeout=None, kernel_name="python3", resources={"metadata": {"path": str(ruta.parent)}}).execute()
nbformat.write(nb, ruta)
print("Cuaderno ejecutado:", ruta.relative_to(RAIZ))
subprocess.run([sys.executable, str(RAIZ / "scripts" / "generar_figuras.py")], check=True)
