import numpy as np
import pytest

from psi_lab.lab1.muestreo import frecuencia_alias, muestrear


def test_muestrear_instantes_y_largo():
    t, x = muestrear(lambda t: 2 * t, fs=50, duracion=2)
    assert t.size == x.size == 100
    assert t[1] - t[0] == pytest.approx(1 / 50)
    assert x == pytest.approx(2 * t)


def test_muestrear_parametros_invalidos():
    with pytest.raises(ValueError):
        muestrear(np.sin, fs=0, duracion=1)
    with pytest.raises(ValueError):
        muestrear(np.sin, fs=10, duracion=-1)


@pytest.mark.parametrize(
    "f, fs, esperado",
    [(3, 10, 3), (7, 10, 3), (13, 10, 3), (23, 10, 3), (5, 10, 5), (10, 10, 0), (0, 10, 0)],
)
def test_frecuencia_alias_casos_conocidos(f, fs, esperado):
    assert frecuencia_alias(f, fs) == pytest.approx(esperado)


def test_frecuencia_alias_rango_y_periodicidad():
    rng = np.random.default_rng(0)
    for f, fs in zip(rng.uniform(0, 500, 200), rng.uniform(1, 200, 200)):
        a = frecuencia_alias(f, fs)
        assert 0 <= a <= fs / 2
        assert frecuencia_alias(f + fs, fs) == pytest.approx(a)
        assert frecuencia_alias(-f, fs) == pytest.approx(a)


def test_frecuencia_alias_fs_invalida():
    with pytest.raises(ValueError):
        frecuencia_alias(3, 0)


def test_frecuencias_con_mismo_alias_dan_mismas_muestras():
    _, x3 = muestrear(lambda t: np.sin(2 * np.pi * 3 * t), 10.0, 5)
    _, x13 = muestrear(lambda t: np.sin(2 * np.pi * 13 * t), 10.0, 5)
    assert x13 == pytest.approx(x3, abs=1e-9)
