import numpy as np

def dft(x):
    """DFT por definicion, O(N^2): X[k] = sum_n x[n] exp(-2j pi k n / N)."""
    x = np.asarray(x)

    if x.ndim != 1:
        raise ValueError("x debe ser un vector")

    n = x.size
    X = np.zeros(n, dtype = complex)

    for k in range(n):
        suma = 0j #Esto por números compelos

        for m in range(n):
            angulo = 2* np.pi * k * m/n
            suma += x[m] * (np.cos(angulo) - 1j * np.sin(angulo))

        X[k] = suma

    return X

def idft(X):
    """DFT inversa por definicion."""
    X = np.asarray(X)

    if X.ndim != 1:
        raise ValueError("X debe ser un vector")

    n = X.size
    x = np.zeros(n, dtype = complex)

    for m in range(n):
        suma = 0j  #Esto por números compelos

        for k in range(n):
            angulo = 2* np.pi * k * m/n
            suma += X[k] * (np.cos(angulo) + 1j * np.sin(angulo))

        x[m] = suma / n

    return x

def espectro(x, fs, ventana="rect", nfft=None):
    """Espectro de amplitud de un lado. ventana en {"rect", "hann", "hamming"}; 
    nfft > len(x) rellena con ceros. Retorna (freqs, amp)."""
    x = np.asarray(x, dtype = float)

    if x.ndim != 1:
        raise ValueError("x debe ser un vector")

    if x.size == 0:
        raise ValueError("x no puede estar vacío")

    if not np.isfinite(fs) or fs <= 0:
        raise ValueError("fs debe ser un número positivo")

    n = x.size

    X = dft(x)

    cantidad = n//2 + 1
    X_positivo = X[:cantidad]

    freqs = np.arange(cantidad) * fs / n
    amp = np.abs(X_positivo)/n

    amp[1:(n + 1)//2] *= 2

    return freqs, amp


