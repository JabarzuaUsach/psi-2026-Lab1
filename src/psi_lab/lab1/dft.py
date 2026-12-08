import numpy as np


def dft(x):
    """DFT por definicion, O(N^2): X[k] = sum_n x[n] exp(-2j pi k n / N)."""
    x = np.asarray(x)

    if x.ndim != 1:
        raise ValueError("x debe ser un vector")

    n = x.size
    m = np.arange(n)
    X = np.zeros(n, dtype=complex)

    for k in range(n):
        angulo = 2 * np.pi * ((k * m) % n) / n
        X[k] = np.sum(x * (np.cos(angulo) - 1j * np.sin(angulo)))

    return X


def idft(X):
    """DFT inversa por definicion."""
    X = np.asarray(X)

    if X.ndim != 1:
        raise ValueError("X debe ser un vector")

    n = X.size
    k = np.arange(n)
    x = np.zeros(n, dtype=complex)

    for m in range(n):
        angulo = 2 * np.pi * ((k * m) % n) / n
        x[m] = np.sum(X * (np.cos(angulo) + 1j * np.sin(angulo))) / n

    return x


def ventana_de(nombre, n):
    """Ventana de n puntos: "rect", "hann" o "hamming"."""
    ventanas = {"rect": np.ones, "hann": np.hanning, "hamming": np.hamming}

    if nombre not in ventanas:
        raise ValueError('ventana debe ser "rect", "hann" o "hamming"')

    return ventanas[nombre](n)


def espectro(x, fs, ventana="rect", nfft=None):
    """Espectro de amplitud de un lado. ventana en {"rect", "hann", "hamming"};
    nfft > len(x) rellena con ceros. Retorna (freqs, amp)."""
    x = np.asarray(x, dtype=float)

    if x.ndim != 1:
        raise ValueError("x debe ser un vector")

    if x.size == 0:
        raise ValueError("x no puede estar vacío")

    if not np.isfinite(fs) or fs <= 0:
        raise ValueError("fs debe ser un número positivo")

    n = x.size
    nfft = n if nfft is None else int(nfft)

    if nfft < n:
        raise ValueError("nfft debe ser mayor o igual que len(x)")

    w = ventana_de(ventana, n)
    X = dft(np.pad(x * w, (0, nfft - n)))

    cantidad = nfft // 2 + 1
    freqs = np.arange(cantidad) * fs / nfft
    amp = np.abs(X[:cantidad]) / w.sum()
    amp[1:(nfft + 1) // 2] *= 2

    return freqs, amp
