import numpy as np
import pytest

from psi_lab.lab1.filtros import (
    filtrar,
    fir_pasaaltos,
    fir_pasabajos,
    fir_pasabanda,
    fir_rechazabanda,
    respuesta_frecuencia,
)

FS = 1000.0
N_COEF = 101

DISENOS = {
    "pasabajos": lambda: fir_pasabajos(100, FS, N_COEF),
    "pasaaltos": lambda: fir_pasaaltos(100, FS, N_COEF),
    "pasabanda": lambda: fir_pasabanda(150, 250, FS, N_COEF),
    "rechazabanda": lambda: fir_rechazabanda(150, 250, FS, N_COEF),
}

# (banda de paso, banda de rechazo) en Hz, fuera de la zona de transición (~26 Hz)
BANDAS = {
    "pasabajos": ([(0, 70)], [(140, 500)]),
    "pasaaltos": ([(140, 500)], [(0, 60)]),
    "pasabanda": ([(185, 215)], [(0, 110), (290, 500)]),
    "rechazabanda": ([(0, 110), (290, 500)], [(185, 215)]),
}


@pytest.mark.parametrize("tipo", DISENOS)
def test_coeficientes_simetricos(tipo):
    h = DISENOS[tipo]()
    assert np.allclose(h, h[::-1])


@pytest.mark.parametrize("tipo", DISENOS)
def test_ganancia_paso_y_rechazo(tipo):
    freqs, H = respuesta_frecuencia(DISENOS[tipo](), FS)
    paso, rechazo = BANDAS[tipo]

    for f_ini, f_fin in paso:
        banda = (freqs >= f_ini) & (freqs <= f_fin)
        assert np.allclose(np.abs(H[banda]), 1, atol=0.02)

    for f_ini, f_fin in rechazo:
        banda = (freqs >= f_ini) & (freqs <= f_fin)
        assert np.all(20 * np.log10(np.abs(H[banda])) < -40)


@pytest.mark.parametrize("ventana", ["rect", "hamming", "hann"])
def test_pasabajos_ganancia_unitaria_en_dc(ventana):
    h = fir_pasabajos(100, FS, N_COEF, ventana)
    assert np.isclose(h.sum(), 1)


def test_atenuacion_depende_de_la_ventana():
    atenuaciones = {}
    for ventana in ("rect", "hann", "hamming"):
        freqs, H = respuesta_frecuencia(fir_pasabajos(100, FS, 51, ventana), FS)
        atenuaciones[ventana] = -20 * np.log10(np.abs(H[freqs >= 160]).max())

    assert atenuaciones["rect"] < atenuaciones["hann"] < atenuaciones["hamming"]


def test_respuesta_frecuencia_coincide_con_np_fft():
    h = fir_pasabajos(100, FS, N_COEF)
    freqs, H = respuesta_frecuencia(h, FS, n=1024)

    assert np.allclose(H, np.fft.rfft(h, n=1024))
    assert np.allclose(freqs, np.fft.rfftfreq(1024, d=1 / FS))


@pytest.mark.parametrize("tipo", DISENOS)
def test_filtrar_no_desplaza_un_pulso(tipo):
    x = np.zeros(401)
    x[200] = 1.0
    y = filtrar(x, DISENOS[tipo]())

    assert y.size == x.size
    assert np.argmax(np.abs(y)) == 200


def test_filtrar_coincide_con_np_convolve_same():
    x = np.random.default_rng(0).standard_normal(300)
    h = fir_pasabajos(100, FS, N_COEF)

    assert np.allclose(filtrar(x, h), np.convolve(x, h, mode="same"))


def test_filtrar_elimina_tono_en_banda_de_rechazo():
    t = np.arange(2000) / FS
    x = np.sin(2 * np.pi * 30 * t) + np.sin(2 * np.pi * 300 * t)
    y = filtrar(x, fir_pasabajos(100, FS, N_COEF))
    centro = slice(200, -200)

    assert np.allclose(y[centro], np.sin(2 * np.pi * 30 * t)[centro], atol=0.02)


@pytest.mark.parametrize(
    "diseno",
    [
        lambda: fir_pasabajos(100, FS, N_COEF, "triangular"),
        lambda: fir_pasabajos(600, FS, N_COEF),
        lambda: fir_pasabajos(100, FS, 100),
        lambda: fir_pasabanda(250, 150, FS, N_COEF),
    ],
)
def test_parametros_invalidos(diseno):
    with pytest.raises(ValueError):
        diseno()
