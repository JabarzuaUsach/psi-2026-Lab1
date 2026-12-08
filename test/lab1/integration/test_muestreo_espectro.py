import numpy as np
import pytest

from psi_lab.lab1.dft import espectro
from psi_lab.lab1.muestreo import frecuencia_alias, muestrear


def test_pico_del_espectro_en_la_frecuencia_alias():
    rng = np.random.default_rng(1)
    duracion = 2.0
    resolucion = 1 / duracion
    comprobados = 0
    for _ in range(15):
        fs = rng.uniform(40, 120)
        f = rng.uniform(0.05 * fs, 4 * fs)
        alias = frecuencia_alias(f, fs)
        # Cerca de DC o Nyquist el pico se confunde con su imagen
        if not resolucion < alias < fs / 2 - resolucion:
            continue
        _, x = muestrear(lambda t: np.sin(2 * np.pi * f * t + 0.3), fs, duracion)
        freqs, amp = espectro(x, fs, ventana="hann")
        assert freqs[np.argmax(amp)] == pytest.approx(alias, abs=resolucion)
        comprobados += 1
    assert comprobados > 0
