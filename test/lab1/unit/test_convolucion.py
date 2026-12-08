import numpy as np
import pytest

from psi_lab.lab1.convolucion import convolucion_directa, convolucion_fft

CONVOLUCIONES = [convolucion_directa, convolucion_fft]


@pytest.fixture
def senales():
    rng = np.random.default_rng(0)
    return rng.normal(size=40), rng.normal(size=9)


@pytest.mark.parametrize("conv", CONVOLUCIONES)
def test_coincide_con_np_convolve(conv, senales):
    x, h = senales
    assert conv(x, h) == pytest.approx(np.convolve(x, h), abs=1e-9)


@pytest.mark.parametrize("conv", CONVOLUCIONES)
@pytest.mark.parametrize("nx, nh", [(1, 1), (1, 5), (5, 1), (8, 8), (13, 4)])
def test_largo_del_resultado(conv, nx, nh):
    assert conv(np.ones(nx), np.ones(nh)).size == nx + nh - 1


def test_directa_y_fft_coinciden(senales):
    x, h = senales
    assert convolucion_directa(x, h) == pytest.approx(convolucion_fft(x, h), abs=1e-9)


@pytest.mark.parametrize("conv", CONVOLUCIONES)
def test_conmutativa(conv, senales):
    x, h = senales
    assert conv(x, h) == pytest.approx(conv(h, x), abs=1e-9)




#Test no revisados 

@pytest.mark.parametrize("conv", CONVOLUCIONES)
@pytest.mark.parametrize("retardo", [0, 1, 5])
def test_impulso_desplazado_desplaza_la_senal(conv, retardo, senales):
    x, _ = senales
    delta = np.zeros(retardo + 1)
    delta[retardo] = 1
    y = conv(x, delta)
    assert y[:retardo] == pytest.approx(0, abs=1e-9)
    assert y[retardo : retardo + x.size] == pytest.approx(x, abs=1e-9)


@pytest.mark.parametrize("conv", CONVOLUCIONES)
def test_lineal_en_x(conv, senales):
    x, h = senales
    y = np.random.default_rng(1).normal(size=x.size)
    assert conv(2 * x + 3 * y, h) == pytest.approx(2 * conv(x, h) + 3 * conv(y, h), abs=1e-9)


def test_fft_sin_relleno_es_convolucion_circular(senales):
    x, h = senales
    n = x.size
    circular = np.fft.ifft(np.fft.fft(x) * np.fft.fft(h, n))
    assert convolucion_fft(x, h, rellenar=False) == pytest.approx(circular, abs=1e-9)


def test_fft_sin_relleno_difiere_de_la_lineal(senales):
    x, h = senales
    sin_relleno = convolucion_fft(x, h, rellenar=False)
    assert sin_relleno.size == x.size
    assert not np.allclose(sin_relleno, convolucion_fft(x, h)[: x.size])


@pytest.mark.parametrize("conv", CONVOLUCIONES)
@pytest.mark.parametrize(
    "x, h", [(np.ones((2, 2)), np.ones(3)), (np.ones(3), np.ones((2, 2))), (np.array([]), np.ones(3)), (np.ones(3), np.array([]))]
)
def test_parametros_invalidos(conv, x, h):
    with pytest.raises(ValueError):
        conv(x, h)
