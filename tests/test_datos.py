"""El archivo es el original y la limpieza produce los tamaños esperados."""

import pandas as pd

from prepro_spotify.datos import cargar_config, cargar_csv, columnas_modelo, limpiar, particion, ruta_datos, sha256


def test_huella_del_archivo_original():
    assert sha256(ruta_datos()) == cargar_config()["datos"]["sha256"]


def test_lectura():
    df = cargar_csv()
    assert df.shape == (4600, 29)


def test_limpieza():
    df = limpiar(cargar_csv())
    assert df.shape == (4485, 22)
    assert not df.duplicated().any()
    assert df["Spotify Streams"].notna().all()
    for col in ["All Time Rank", "Track Score", "TIDAL Popularity", "ISRC", "Track", "Album Name", "Soundcloud Streams"]:
        assert col not in df.columns
    assert pd.api.types.is_numeric_dtype(df["Spotify Streams"])


def test_particion():
    X_train, X_test, y_train, y_test = particion(limpiar(cargar_csv()))
    assert len(X_train) == 3588 and len(X_test) == 897
    assert set(X_train.index).isdisjoint(X_test.index)
    numericas, categoricas = columnas_modelo(X_train)
    assert len(numericas) == 19
    assert categoricas == ["Artist", "Explicit Track"]
