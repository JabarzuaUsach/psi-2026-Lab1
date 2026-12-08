from pathlib import Path
from timeit import repeat

import numpy as np
from matplotlib.figure import Figure

from psi_lab.lab1.dft import dft, espectro
from psi_lab.lab1.muestreo import muestrear

SALIDA = Path("out")


def main(salida=SALIDA):
    salida.mkdir(parents=True, exist_ok=True)
    figura = Figure(figsize=(10, 19), layout="constrained")
    paneles = figura.subfigures(4, 1, height_ratios=[5, 6, 4, 4])

    # Punto 2: tiempos de dft y np.fft.fft (se usa solo como referencia)
    rng = np.random.default_rng(0)
    largos = 2 ** np.arange(4, 13)
    t_dft, t_fft = [], []
    for n in largos:
        x = rng.normal(size=n)
        # Se toma el mínimo para reducir el efecto de otros procesos
        t_dft.append(min(repeat(lambda: dft(x), number=1, repeat=3)))
        t_fft.append(min(repeat(lambda: np.fft.fft(x), number=100, repeat=5)) / 100)

    filas = ["| N | dft [s] | np.fft.fft [s] |", "|---|---|---|"]
    filas += [f"| {n} | {a:.2e} | {b:.2e} |" for n, a, b in zip(largos, t_dft, t_fft)]

    # La pendiente en log-log se ajusta con los N grandes, donde pesa menos el costo fijo
    p_dft = np.polyfit(np.log(largos[-4:]), np.log(t_dft[-4:]), 1)[0]
    p_fft = np.polyfit(np.log(largos[-4:]), np.log(t_fft[-4:]), 1)[0]
    filas += ["", f"Pendiente dft: {p_dft:.2f}", f"Pendiente np.fft.fft: {p_fft:.2f}"]
    (salida / "tarea2_tiempos.md").write_text("\n".join(filas) + "\n")

    fig = paneles[0]
    ax = fig.subplots()
    ax.loglog(largos, t_dft, "o-", label=f"dft (pendiente {p_dft:.2f})")
    ax.loglog(largos, t_fft, "s-", label=f"np.fft.fft (pendiente {p_fft:.2f})")
    ax.set(xlabel="N", ylabel="tiempo [s]", title="Tiempo de cálculo")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()

    # Punto 3: resolución con dos tonos de 50 y 52 Hz
    fs = 1000.0
    fig = paneles[1]
    for ax, duracion in zip(fig.subplots(2, 2).flat, (0.25, 0.5, 1.0, 2.0)):
        _, x = muestrear(
            lambda t: np.sin(2 * np.pi * 50 * t) + np.sin(2 * np.pi * 52 * t), fs, duracion
        )
        freqs, amp = espectro(x, fs)
        ax.plot(freqs, amp, "o-")
        for f in (50, 52):
            ax.axvline(f, color="gray", linestyle=":")
        ax.set(xlim=(40, 62), xlabel="f [Hz]", ylabel="amplitud",
               title=f"T = {duracion} s, Δf = {1 / duracion} Hz")

    # Punto 4: relleno con ceros, T = 0.25 s y nfft = 8N
    _, x = muestrear(
        lambda t: np.sin(2 * np.pi * 50 * t) + np.sin(2 * np.pi * 52 * t), fs, 0.25
    )
    fig = paneles[2]
    ax = fig.subplots()
    freqs, amp = espectro(x, fs, nfft=8 * x.size)
    ax.plot(freqs, amp, ".-", label="nfft = 8N")
    freqs, amp = espectro(x, fs)
    ax.plot(freqs, amp, "ko", label="nfft = N")
    for f in (50, 52):
        ax.axvline(f, color="gray", linestyle=":")
    ax.set(xlim=(30, 72), xlabel="f [Hz]", ylabel="amplitud", title="T = 0.25 s")
    ax.legend()

    # Punto 5: fuga y ventanas. T = 0.51 s deja 25.5 ciclos de 50 Hz, así hay fuga
    _, x = muestrear(
        lambda t: np.sin(2 * np.pi * 50 * t) + 1e-3 * np.sin(2 * np.pi * 80 * t), fs, 0.51
    )
    fig = paneles[3]
    ax = fig.subplots()
    for ventana in ("rect", "hann"):
        freqs, amp = espectro(x, fs, ventana)
        ax.plot(freqs, 20 * np.log10(np.maximum(amp, 1e-12)), label=ventana)
    ax.axvline(80, color="gray", linestyle=":")
    ax.set(xlim=(0, 150), ylim=(-120, 5), xlabel="f [Hz]", ylabel="amplitud [dB]",
           title="50 Hz (amplitud 1) y 80 Hz (amplitud 0.001)")
    ax.legend()

    figura.savefig(salida / "tarea2.png", dpi=120)


if __name__ == "__main__":
    main()
