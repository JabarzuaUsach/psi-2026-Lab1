import numpy as np

from psi_lab.lab1.convolucion import convolucion_fft
from psi_lab.lab1.dft import dft


def _obtener_ventana(n_coef, ventana):
    """Construye la ventana solicitada para los coeficientes FIR"""
    ventanas = {"rect": np.ones, "hann": np.hanning, "hamming": np.hamming, }

    if ventana not in ventanas:
        raise ValueError("La ventana debe ser 'rect', 'hann' o 'hamming'")

    return ventanas[ventana](n_coef)


def _validar_parametros(fc, fs, n_coef):
    """Comprueba los parámetros comunes de los filtros"""
    if not np.isfinite(fs) or fs <= 0:
        raise ValueError("fs debe ser positiva")

    if not np.isfinite(fc) or not 0 < fc < fs / 2:
        raise ValueError("fc debe estar entre 0 y fs/2")

    if not isinstance(n_coef, (int, np.integer)) or n_coef < 3:
        raise ValueError("n_coef debe ser un entero mayor o igual a 3")

    if n_coef % 2 == 0:
        raise ValueError("n_coef debe ser impar para obtener retardo entero")


def _fir_pasabajos_sin_normalizar(fc, fs, n_coef, ventana):
    """Calcula la sinc ideal truncada y multiplicada por una ventana"""
    centro = (n_coef - 1) / 2
    n = np.arange(n_coef) - centro

    # np.sinc(u) = sin(pi*u)/(pi*u)
    h_ideal = (2 * fc / fs) * np.sinc(2 * fc * n / fs)

    return h_ideal * _obtener_ventana(n_coef, ventana)


def _ganancia(h, frecuencia, fs):
    """Calcula la magnitud de la respuesta del filtro en una frecuencia"""
    n = np.arange(len(h))
    respuesta = np.sum(h * np.exp(-2j * np.pi * frecuencia * n / fs))
    return abs(respuesta)


def fir_pasabajos(fc, fs, n_coef, ventana = "hamming"):
    """Diseña un FIR pasa-bajos con ganancia unitaria en DC"""
    _validar_parametros(fc, fs, n_coef)

    h = _fir_pasabajos_sin_normalizar(fc, fs, n_coef, ventana)

    # DC corresponde a frecuencia cero: H(0) = suma de coeficientes
    return h / np.sum(h)


def fir_pasaaltos(fc, fs, n_coef, ventana = "hamming"):
    """Diseña un FIR pasa-altos mediante inversión espectral"""
    _validar_parametros(fc, fs, n_coef)

    h_bajos = fir_pasabajos(fc, fs, n_coef, ventana)

    # Inversión espectral: delta[n] - h_bajos[n]
    h = -h_bajos.copy()
    h[n_coef // 2] += 1.0

    # Normaliza la ganancia en Nyquist (fs/2)
    ganancia = _ganancia(h, fs / 2, fs)
    if ganancia < 1e-12:
        raise ValueError("No se pudo normalizar el filtro pasa-altos")

    return h / ganancia


def fir_pasabanda(f1, f2, fs, n_coef, ventana = "hamming"):
    """Diseña un FIR pasa-banda entre f1 y f2"""
    _validar_parametros(f1, fs, n_coef)

    if not np.isfinite(f2) or not f1 < f2 < fs / 2:
        raise ValueError("Debe cumplirse 0 < f1 < f2 < fs/2")

    h_f2 = _fir_pasabajos_sin_normalizar(f2, fs, n_coef, ventana)
    h_f1 = _fir_pasabajos_sin_normalizar(f1, fs, n_coef, ventana)

    # Resta de pasa-bajos: conserva las frecuencias entre f1 y f2
    h = h_f2 - h_f1

    frecuencia_central = (f1 + f2) / 2
    ganancia = _ganancia(h, frecuencia_central, fs)

    if ganancia < 1e-12:
        raise ValueError("No se pudo normalizar el filtro pasa-banda")

    return h / ganancia


def fir_rechazabanda(f1, f2, fs, n_coef, ventana = "hamming"):
    """Diseña un FIR rechazabanda mediante inversión espectral"""
    _validar_parametros(f1, fs, n_coef)

    if not np.isfinite(f2) or not f1 < f2 < fs / 2:
        raise ValueError("Debe cumplirse 0 < f1 < f2 < fs/2")

    h_banda = fir_pasabanda(f1, f2, fs, n_coef, ventana)

    # Inversión espectral: delta[n] - h_banda[n]
    h = -h_banda.copy()
    h[n_coef // 2] += 1.0

    # Ajusta la ganancia en DC a uno
    return h / np.sum(h)


def respuesta_frecuencia(h, fs, n=4096):
    """Retorna las frecuencias no negativas y la respuesta compleja H(f)
    n determina el número de puntos de la FFT y debe ser al menos tan grande como el número de coeficientes del filtro"""
    h = np.asarray(h)

    if h.ndim != 1 or h.size == 0:
        raise ValueError("h debe ser un arreglo unidimensional no vacío")

    if not np.isfinite(fs) or fs <= 0:
        raise ValueError("fs debe ser positiva")

    if not isinstance(n, (int, np.integer)) or n < h.size:
        raise ValueError("n debe ser un entero mayor o igual a len(h)")

    # La DFT propia sobre h rellenada con ceros interpola la respuesta en frecuencia
    cantidad = n // 2 + 1
    H = dft(np.pad(h, (0, n - h.size)))[:cantidad]
    freqs = np.arange(cantidad) * fs / n

    return freqs, H


def filtrar(x, h):
    """Aplica un FIR y devuelve una señal del mismo largo que x
    Compensa el retardo de grupo (len(h) - 1) / 2, suponiendo un filtro FIR simétrico de longitud impar"""
    x = np.asarray(x)
    h = np.asarray(h)

    if x.ndim != 1 or h.ndim != 1:
        raise ValueError("x y h deben ser arreglos unidimensionales")

    if x.size == 0 or h.size == 0:
        raise ValueError("x y h no pueden estar vacíos")

    if (h.size - 1) % 2 != 0:
        raise ValueError("h debe tener un número impar de coeficientes")

    y_completa = convolucion_fft(x, h)
    if not (np.iscomplexobj(x) or np.iscomplexobj(h)):
        y_completa = y_completa.real

    retardo = (h.size - 1) // 2

    return y_completa[retardo:retardo + x.size]
