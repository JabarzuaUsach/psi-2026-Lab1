import numpy as np

def muestrear(fun, fs, duracion):
    """Evalua fun(t) en t = n / fs, n = 0..N-1. Retorna (t, x)."""
    if fs <= 0:
        raise ValueError("La frecuencia debe ser positiva")

    if duracion < 0:
        raise ValueError("La duración debe ser no negativa")

    n = round(fs * duracion)
    t = np.arange(n) / fs
    x = np.asarray(fun(t))

    return t, x


"""Verificar fórmula"""
def frecuencia_alias(f, fs):
    """Frecuencia aparente en [0, fs/2] de una senoidal."""
    if fs <= 0:
        raise ValueError("La frecuencia de muestreo debe ser positiva")

    return abs(((f + fs / 2) % fs) - fs / 2)

