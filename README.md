# Técnicas de preprocesamiento: qué mejora y qué no

Predicción de las reproducciones en Spotify de las canciones más escuchadas de 2024 a partir de sus métricas en
otras plataformas (YouTube, TikTok, Shazam, Apple Music, Deezer, radio...). Se aplican de forma sistemática
técnicas de preprocesamiento (imputación, codificación, detección de atípicos, selección de variables, escalado,
transformaciones, polinomios y PCA) y se mide cuáles mejoran el error del modelo y cuáles no.

Todas las decisiones se toman con **validación cruzada sobre el conjunto de entrenamiento** y con el
preprocesado **dentro del pipeline**, de modo que ninguna técnica aprende de los datos con los que se evalúa.
El conjunto de test se usa una sola vez, al final.

Autoría: [ZalduendoMillanDS](https://github.com/ZalduendoMillanDS). Adaptación de un trabajo académico de preparación de datos.

## Árbol de decisiones

![Árbol de decisiones del preprocesamiento](docs/figuras/arbol_decisiones.png)

Cada caja es una etapa: muestra la alternativa adoptada, su MAE medio de validación cruzada y el cambio respecto
a no aplicar la técnica. Las hojas laterales son la mejor alternativa descartada de cada familia.

## Resultados

**Regresión lineal** (MAE medio de validación cruzada; Δ respecto a no aplicar la técnica):

| Etapa | Decisión | MAE | Δ MAE | Efecto |
|---|---|---|---|---|
| Imputación de numéricas | Simple (media) | 154,3 M | mejor alternativa: Iterativa (arabic, 5) (+0,4 %) | – ninguna alternativa mejora |
| Variables categóricas | One-hot (Artist, Explicit) | 147,1 M | −4,7 % (p = 0,052) | ≈ mejora no significativa |
| Atípicos (LOF) | LOF sobre numéricas | 142,8 M | −3,0 % (p = 0,007) | ✔ mejora |
| Selección de variables numéricas | RFE lineal (n=8) | 141,7 M | −0,7 % (p = 0,583) | ≈ mejora no significativa |
| Escalado | MinMaxScaler (recortado) | 141,4 M | −0,2 % (p = 0,427) | ≈ mejora no significativa |
| Transformar la variable objetivo | Sin transformar y | 141,4 M | mejor alternativa: TTR (y estandarizada) (+0,0 %) | = sin efecto |
| Transformaciones de distribución | Sin transformar | 141,4 M | mejor alternativa: Yeo-Johnson (+35,5 %) | – ninguna alternativa mejora |
| Discretización, polinomios y PCA | Sin cambios | 141,4 M | mejor alternativa: PCA (8 comp.) (+0,0 %) | = sin efecto |

**Random Forest** (solo imputación y codificación):

| Etapa | Decisión | MAE | Δ MAE | Efecto |
|---|---|---|---|---|
| Imputación de numéricas | Iterativa (random, 1) | 107,5 M | −5,7 % (p < 0,001) | ✔ mejora |
| Variables categóricas | One-hot (Artist, Explicit) | 104,8 M | −2,5 % (p = 0,005) | ✔ mejora |

En la regresión lineal, el preprocesado reduce el MAE de validación cruzada de 154,3 M a 141,4 M (−8,4 %). En el test, usado una sola vez al final, el MAE pasa de 154,1 M a 145,1 M (−5,9 %). En el Random Forest pasa de 111,7 M a 101,7 M (−9,0 %). Como referencia, predecir siempre la mediana da un MAE de 367,9 M en el test.

![MAE tras cada técnica adoptada](docs/figuras/evolucion_mae.png)

![Importancia por permutación del pipeline final](docs/figuras/importancia_permutacion.png)

## Metodología

- **Limpieza previa sin aprendizaje:** conversión de tipos, columnas vacías, duplicados exactos y canciones sin
  variable objetivo. Después, una única partición 80/20 (3.588 canciones de entrenamiento y 897 de test).
- **Análisis exploratorio y decisiones de columnas** solo con el entrenamiento.
- **Validación cruzada repetida** (10 pliegues × 3 repeticiones) con los mismos pliegues para todas las
  alternativas. Cada técnica va dentro de un `Pipeline` y se ajusta en cada pliegue solo con su parte de
  entrenamiento; el LOF elimina atípicos solo del entrenamiento de cada pliegue.
- **Regla de decisión:** en cada etapa se compara con no aplicar la técnica y se adopta la alternativa con menor
  MAE medio. Para saber si la diferencia es distinguible del ruido se usa el contraste t corregido de Nadeau y
  Bengio (2003) para validación cruzada repetida.
- **Métrica:** error absoluto medio (MAE), en reproducciones.
- **Semillas fijas** y versiones de librerías fijadas en `requirements.txt`. Todas las decisiones están en
  [`config/config.yaml`](config/config.yaml).

## Limitaciones

- El error sigue siendo alto en términos absolutos: en el test, el pipeline final de la regresión lineal se equivoca de media en 145 millones de reproducciones, cuando una canción típica del test (la mediana) tiene unos 231 millones. Las mejoras del preprocesado son reales pero modestas.
- La búsqueda es secuencial (cada etapa parte de lo elegido en la anterior), así que el orden de las etapas
  influye y no se exploran todas las combinaciones.
- La calidad de los datos limita más que el preprocesado: algunas versiones y covers aparecen con las
  reproducciones de la canción original y casi sin presencia en playlists (ver [`data/README.md`](data/README.md)).

## Estructura

```
├── notebooks/tecnicas_preprocesamiento.ipynb   # el trabajo completo, ejecutado de arriba abajo
├── src/prepro_spotify/                         # datos, protocolo de validación y figuras
├── config/config.yaml                          # todas las decisiones metodológicas
├── data/raw/                                   # CSV original (CC BY-SA 4.0)
├── resultados/resultados.json                  # MAE de cada alternativa en cada pliegue
├── docs/figuras/                               # figuras de esta portada
├── scripts/                                    # ejecutar el cuaderno, figuras, comprobación de seguridad
└── tests/
```

## Reproducir

```bash
pip install -r requirements-dev.txt
python scripts/ejecutar_cuaderno.py   # más de 1 h la primera vez (Random Forest); después, minutos
pytest                                # incluye la reproducción desde cero de una etapa publicada
```

## Licencias

Código bajo [MIT](LICENSE); textos y figuras bajo CC BY 4.0; datos de
[Elgiriyewithana (2024)](https://www.kaggle.com/datasets/nelgiriyewithana/most-streamed-spotify-songs-2024) bajo
CC BY-SA 4.0. Detalles en [`LICENCIA-CONTENIDO.md`](LICENCIA-CONTENIDO.md).
