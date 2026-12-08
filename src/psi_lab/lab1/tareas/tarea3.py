from pathlib import Path
from timeit import repeat

import numpy as np
from matplotlib.figure import Figure

from psi_lab.lab1.convolucion import convolucion_directa, convolucion_fft

SALIDA = Path("out")


def main(salida=SALIDA):
    salida.mkdir(parents=True, exist_ok=True)
    fig = Figure(figsize=(9, 8), layout="constrained")
    ax1, ax2 = fig.subplots(2, 1)

    # Punto 2: sin relleno con ceros se obtiene la convolución circular
    x = np.arange(1.0, 33.0)
    h = np.ones(8) / 8
    correcta = convolucion_fft(x, h).real
    circular = convolucion_fft(x, h, rellenar=False).real
    ax1.plot(correcta, "o-", label="lineal (con relleno)")
    ax1.plot(circular, "x--", label="circular (sin relleno)")
    ax1.axvline(h.size - 1, color="gray", linestyle=":")
    ax1.set(xlabel="n", ylabel="y[n]", title="Rampa de 32 muestras con promedio móvil de 8")
    ax1.legend()

    # Punto 3: tiempos en función del largo del filtro
    rng = np.random.default_rng(0)
    x = rng.normal(size=1024)
    largos = 2 ** np.arange(1, 11)
    t_directa, t_fft = [], []
    for m in largos:
        h = rng.normal(size=m)
        t_directa.append(min(repeat(lambda: convolucion_directa(x, h), number=1, repeat=3)))
        t_fft.append(min(repeat(lambda: convolucion_fft(x, h), number=1, repeat=3)))

    filas = ["| largo del filtro | directa [s] | fft [s] |", "|---|---|---|"]
    filas += [f"| {m} | {a:.2e} | {b:.2e} |" for m, a, b in zip(largos, t_directa, t_fft)]
    (salida / "tarea3_tiempos.md").write_text("\n".join(filas) + "\n")

    ax2.loglog(largos, t_directa, "o-", label="convolucion_directa")
    ax2.loglog(largos, t_fft, "s-", label="convolucion_fft")
    ax2.set(xlabel="largo del filtro", ylabel="tiempo [s]", title=f"Tiempos con len(x) = {x.size}")
    ax2.grid(True, which="both", alpha=0.3)
    ax2.legend()

    fig.savefig(salida / "tarea3.png", dpi=120)


if __name__ == "__main__":
    main()
