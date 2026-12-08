import numpy as np
import pytest

from psi_lab.lab1.dft import dft, espectro, idft, ventana_de


@pytest.fixture
def x_real():
    return np.random.default_rng(0).normal(size=64)


@pytest.mark.parametrize("n", [1, 2, 7, 16, 33])
def test_dft_coincide_con_fft(n):
    x = np.random.default_rng(n).normal(size=n)
    assert dft(x) == pytest.approx(np.fft.fft(x), abs=1e-9)


def test_idft_recupera_la_senal(x_real):
    assert idft(dft(x_real)) == pytest.approx(x_real, abs=1e-9)


def test_idft_coincide_con_ifft():
    X = np.fft.fft(np.random.default_rng(2).normal(size=20))
    assert idft(X) == pytest.approx(np.fft.ifft(X), abs=1e-9)


def test_simetria_hermitiana_para_senal_real(x_real):
    X = dft(x_real)
    k = np.arange(1, x_real.size)
    assert X[x_real.size - k] == pytest.approx(np.conj(X[k]), abs=1e-9)


def test_parseval(x_real):
    X = dft(x_real)
    assert np.sum(x_real**2) == pytest.approx(np.sum(np.abs(X) ** 2) / x_real.size)


def test_dft_de_impulso_es_constante():
    x = np.zeros(16)
    x[0] = 1
    assert dft(x) == pytest.approx(np.ones(16))


def test_dft_es_lineal():
    rng = np.random.default_rng(4)
    x, y = rng.normal(size=32), rng.normal(size=32)
    assert dft(2 * x + 3 * y) == pytest.approx(2 * dft(x) + 3 * dft(y), abs=1e-9)


@pytest.mark.parametrize("funcion", [dft, idft])
def test_dft_e_idft_rechazan_no_vectores(funcion):
    with pytest.raises(ValueError):
        funcion(np.ones((4, 4)))


@pytest.mark.parametrize("nombre", ["rect", "hann", "hamming"])
def test_ventana_de_largo_y_simetria(nombre):
    w = ventana_de(nombre, 51)
    assert w.size == 51
    assert w == pytest.approx(w[::-1])


def test_ventana_de_desconocida():
    with pytest.raises(ValueError):
        ventana_de("blackman", 8)


@pytest.mark.parametrize("ventana", ["rect", "hann", "hamming"])
def test_espectro_pico_y_amplitud(ventana):
    fs, n = 1000.0, 1000
    t = np.arange(n) / fs
    freqs, amp = espectro(3.0 * np.sin(2 * np.pi * 50 * t), fs, ventana)
    assert freqs[np.argmax(amp)] == pytest.approx(50.0)
    assert amp.max() == pytest.approx(3.0, rel=1e-6)


def test_espectro_eje_de_frecuencias():
    freqs, amp = espectro(np.ones(100), fs=200.0)
    assert freqs[0] == 0 and freqs[-1] == pytest.approx(100.0)
    assert freqs.size == amp.size == 51


def test_espectro_nfft_rellena_con_ceros():
    x = np.sin(2 * np.pi * 10 * np.arange(100) / 100)
    freqs, amp = espectro(x, fs=100.0, nfft=800)
    assert freqs.size == amp.size == 401
    assert freqs[1] == pytest.approx(100.0 / 800)
    assert freqs[np.argmax(amp)] == pytest.approx(10.0)


def test_espectro_dc():
    _, amp = espectro(np.full(64, 2.5), fs=64.0)
    assert amp[0] == pytest.approx(2.5)


@pytest.mark.parametrize(
    "x, fs, kwargs",
    [
        (np.ones((2, 2)), 10.0, {}),
        (np.array([]), 10.0, {}),
        (np.ones(8), 0.0, {}),
        (np.ones(8), -5.0, {}),
        (np.ones(8), 10.0, {"nfft": 4}),
        (np.ones(8), 10.0, {"ventana": "blackman"}),
    ],
)
def test_espectro_parametros_invalidos(x, fs, kwargs):
    with pytest.raises(ValueError):
        espectro(x, fs, **kwargs)
