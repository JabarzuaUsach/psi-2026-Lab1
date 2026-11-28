import numpy as np

def convolucion(x, h):
    """Convolucion discreta de x[n] y h[n]."""
    x = np.asarray(x)
    h = np.asarray(h)

    if x.ndim != 1 or h.ndim != 1:
        raise ValueError("x y h deben ser vectores")

    if x.size == 0 or h.size == 0:
        raise ValueError("x y h no pueden estar vacíos")

    n = x.size
    m = h.size
    y = np.zeros(n + m - 1, dtype = complex)

    for i in range(n):
        for j in range(m):
            y[i + j] += x[i] * h[j]

    return y
