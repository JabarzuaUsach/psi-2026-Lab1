from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

from psi_lab.lab1.dft import espectro
from psi_lab.lab1.muestreo import frecuencia_alias, muestrear

SALIDA = Path("out")


def senoidal(f):
    return lambda t: np.sin(2 * np.pi * f * t)


def main(salida=SALIDA):
    salida.mkdir(parents=True, exist_ok=True)
    fs = 10.0

    filas = ["| f [Hz] | alias predicho [Hz] | pico medido [Hz] |", "|---|---|---|"]
    for f in (3, 7, 13, 23):
        _, x = muestrear(senoidal(f), fs, 10.0)
        freqs, amp = espectro(x, fs)
        filas.append(f"| {f} | {frecuencia_alias(f, fs):.1f} | {freqs[np.argmax(amp)]:.1f} |")
    (salida / "tarea1_tabla.md").write_text("\n".join(filas) + "\n")

    fig = Figure(figsize=(8, 4))
    ax = fig.subplots()
    for f, estilo in ((3, "-"), (13, "--")):
        t, x = muestrear(senoidal(f), 1000.0, 1.0)
        ax.plot(t, x, estilo, label=f"{f} Hz (continua)")
    t, x = muestrear(senoidal(3), fs, 1.0)
    ax.plot(t, x, "ko", label="muestras, fs = 10 Hz")
    ax.set(xlabel="t [s]", ylabel="x(t)", title="3 Hz y 13 Hz dan las mismas muestras")
    ax.legend()
    fig.tight_layout()
    fig.savefig(salida / "tarea1.png", dpi=120)

    # Punto 4: con f y fs aleatorios, el pico cae en la frecuencia alias
    rng = np.random.default_rng(1)
    duracion = 2.0
    resolucion = 1 / duracion
    filas = ["| fs [Hz] | f [Hz] | alias predicho [Hz] | pico medido [Hz] |", "|---|---|---|---|"]
    for _ in range(15):
        fs = rng.uniform(40, 120)
        f = rng.uniform(0.05 * fs, 4 * fs)
        alias = frecuencia_alias(f, fs)
        # Cerca de DC o Nyquist el pico se confunde con su imagen
        if not resolucion < alias < fs / 2 - resolucion:
            continue
        _, x = muestrear(lambda t: np.sin(2 * np.pi * f * t + 0.3), fs, duracion)
        freqs, amp = espectro(x, fs, ventana="hann")
        medida = freqs[np.argmax(amp)]
        assert abs(medida - alias) <= resolucion
        filas.append(f"| {fs:.2f} | {f:.2f} | {alias:.2f} | {medida:.2f} |")
    (salida / "tarea1_aleatorio.md").write_text("\n".join(filas) + "\n")


if __name__ == "__main__":
    main()
