# Datos

## Fuente

Elgiriyewithana, N. (2024). *Most Streamed Spotify Songs 2024* [conjunto de datos]. Kaggle.
https://www.kaggle.com/datasets/nelgiriyewithana/most-streamed-spotify-songs-2024

Licencia: **CC BY-SA 4.0**. Este directorio se distribuye bajo la misma licencia.

## Archivo

| | |
|---|---|
| Archivo | `raw/Most_Streamed_Spotify_Songs_2024.csv` |
| Nombre original | `Most Streamed Spotify Songs 2024.csv` (solo se han cambiado los espacios por guiones bajos) |
| Contenido | 4.600 canciones × 29 columnas, sin modificar |
| Codificación | latin-1, saltos de línea CRLF |
| SHA-256 | `315901b55195440eb764845cd7dde3d6ac91ae3e15136276c32ba6dd859af9a2` |

`prepro_spotify.datos.cargar_csv()` comprueba la huella SHA-256 antes de usar el archivo. Para que Git no altere
los saltos de línea, `.gitattributes` marca los CSV como `-text`.

## Cambios

El archivo no se modifica. La limpieza (tipos, columnas eliminadas, duplicados, nulos) se hace en el código
y está descrita en el cuaderno y en `config/config.yaml`.

## Limitaciones conocidas

- Los caracteres no latinos de algunos títulos y artistas se perdieron en la fuente y aparecen como `ý`.
- Algunas versiones, covers y resubidas aparecen con el número de reproducciones de la canción original
  pero casi sin presencia en playlists (por ejemplo, *Danza Kuduro - Cover*). Son errores de la fuente que
  dificultan la predicción; no se corrigen para no alterar los datos.
