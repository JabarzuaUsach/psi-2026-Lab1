import numpy as np

from psi_lab.lab1.dft import dft, idft

def convolucion_directa(x, h):
    """Convolucion discreta de x[n] y h[n]."""
    x = np.asarray(x)
    h = np.asarray(h)

    if x.ndim != 1 or h.ndim != 1:
        raise ValueError("x y h deben ser vectores")

    if x.size == 0 or h.size == 0:
        raise ValueError("x y h no pueden estar vacíos")

    largo_x = x.size
    largo_h = h.size
    y = np.zeros(largo_x + largo_h - 1, dtype = complex)

    for n in range(largo_x + largo_h - 1):
        suma = 0j

        for k in range(largo_x):
            if 0 <= n - k < largo_h:
                suma += x[k] * h[n - k]

        y[n] = suma

    return y


def convolucion_fft(x, h, rellenar=True):
    """Convolucion lineal via el teorema de la convolucion.
    rellenar=False omite el relleno con ceros y entrega la convolucion circular."""
    x = np.asarray(x)
    h = np.asarray(h)

    if x.ndim != 1 or h.ndim != 1:
        raise ValueError("x y h deben ser vectores")

    if x.size == 0 or h.size == 0:
        raise ValueError("x y h no pueden estar vacíos")

    largo = x.size + h.size - 1 if rellenar else max(x.size, h.size)

    xp = np.pad(x, (0, largo - x.size))
    hp = np.pad(h, (0, largo - h.size))

    return idft(dft(xp) * dft(hp))
