from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

from psi_lab.lab1.filtros import (
    filtrar,
    fir_pasaaltos,
    fir_pasabajos,
    fir_pasabanda,
    fir_rechazabanda,
    respuesta_frecuencia,
)
from psi_lab.lab1.muestreo import muestrear

SALIDA = Path("out")


def chirp(f0, f1, duracion):
    return lambda t: np.sin(2 * np.pi * (f0 * t + (f1 - f0) * t**2 / (2 * duracion)))


def main(salida=SALIDA):
    salida.mkdir(parents=True, exist_ok=True)
    figura = Figure(figsize=(13, 13), layout="constrained")
    paneles = figura.subfigures(3, 1, height_ratios=[4, 4, 5])
    fs, fc = 1000.0, 100.0

    # Pasabajos de fc = 100 Hz variando n_coef y ventana
    filas = [
        "| ventana | n_coef | ancho de transición [Hz] | atenuación en rechazo [dB] |",
        "|---|---|---|---|",
    ]
    fig = paneles[0]
    ejes = fig.subplots(1, 3, sharey=True)
    for ax, ventana in zip(ejes, ("rect", "hamming", "hann")):
        for n_coef in (21, 51, 101, 201):
            h = fir_pasabajos(fc, fs, n_coef, ventana)
            freqs, H = respuesta_frecuencia(h, fs)
            mag = np.abs(H)
            db = 20 * np.log10(np.maximum(mag, 1e-12))

            # Borde de paso: primera caída bajo -1 dB. Borde de rechazo: primer valle tras fc
            f_paso = freqs[np.argmax(db < -1)]
            valles = np.flatnonzero((mag[1:-1] <= mag[:-2]) & (mag[1:-1] < mag[2:])) + 1
            i_rechazo = valles[freqs[valles] > fc][0]
            atenuacion = -20 * np.log10(mag[i_rechazo:].max())

            filas.append(
                f"| {ventana} | {n_coef} | {freqs[i_rechazo] - f_paso:.1f} | {atenuacion:.1f} |"
            )
            ax.plot(freqs, db, label=f"n_coef = {n_coef}")
        ax.axvline(fc, color="gray", linestyle=":")
        ax.set(xlabel="f [Hz]", title=f"ventana {ventana}", ylim=(-110, 5))
        ax.legend(loc="lower left", fontsize=8)
    ejes[0].set_ylabel("|H(f)| [dB]")
    (salida / "tarea4_tabla.md").write_text("\n".join(filas) + "\n")

    # Los cuatro tipos de filtro, todos derivados del pasabajos
    fig = paneles[1]
    ax = fig.subplots()
    disenos = {
        "pasabajos (100 Hz)": fir_pasabajos(100, fs, 101),
        "pasaaltos (100 Hz)": fir_pasaaltos(100, fs, 101),
        "pasabanda (150-250 Hz)": fir_pasabanda(150, 250, fs, 101),
        "rechazabanda (150-250 Hz)": fir_rechazabanda(150, 250, fs, 101),
    }
    for nombre, h in disenos.items():
        freqs, H = respuesta_frecuencia(h, fs)
        ax.plot(freqs, 20 * np.log10(np.maximum(np.abs(H), 1e-12)), label=nombre)
    ax.set(xlabel="f [Hz]", ylabel="|H(f)| [dB]", ylim=(-100, 5), title="FIR Hamming, n_coef = 101")
    ax.legend(fontsize=8)

    # Chirp 0 a 500 Hz: el filtro actúa cuando la frecuencia instantánea cruza fc
    duracion = 2.0
    t, x = muestrear(chirp(0, fs / 2, duracion), fs, duracion)
    y = filtrar(x, fir_pasabajos(fc, fs, 101))
    t_corte = fc * duracion / (fs / 2)

    fig = paneles[2]
    ax1, ax2 = fig.subplots(2, 1, sharex=True)
    ax1.plot(t, x, linewidth=0.6)
    ax2.plot(t, y, linewidth=0.6, color="tab:red")
    for ax in (ax1, ax2):
        ax.axvline(t_corte, color="gray", linestyle=":")
    ax1.set(ylabel="entrada", title=f"Chirp 0-500 Hz filtrado con pasabajos de {fc:.0f} Hz")
    ax2.set(xlabel="t [s]", ylabel="salida")

    figura.savefig(salida / "tarea4.png", dpi=120)

    # Punto 4: ganancia, atenuación, simetría y retardo (Hamming, n_coef = 101)
    # Cada filtro: coeficientes, bandas de paso y bandas de rechazo en Hz
    casos = {
        "pasabajos": (fir_pasabajos(100, fs, 101), [(0, 70)], [(140, 500)]),
        "pasaaltos": (fir_pasaaltos(100, fs, 101), [(140, 500)], [(0, 60)]),
        "pasabanda": (fir_pasabanda(150, 250, fs, 101), [(185, 215)], [(0, 110), (290, 500)]),
        "rechazabanda": (fir_rechazabanda(150, 250, fs, 101), [(0, 110), (290, 500)], [(185, 215)]),
    }
    filas = [
        "| filtro | error máx. en paso | peor nivel en rechazo [dB] | simétrico | pulso en 200 sale en |",
        "|---|---|---|---|---|",
    ]
    pulso = np.zeros(401)
    pulso[200] = 1.0
    for nombre, (h, paso, rechazo) in casos.items():
        freqs, H = respuesta_frecuencia(h, fs)
        mag = np.abs(H)
        error = max(np.abs(mag[(freqs >= a) & (freqs <= b)] - 1).max() for a, b in paso)
        peor = max(mag[(freqs >= a) & (freqs <= b)].max() for a, b in rechazo)
        peor_db = 20 * np.log10(peor)
        simetrico = np.allclose(h, h[::-1])
        posicion = np.argmax(np.abs(filtrar(pulso, h)))
        assert error <= 0.02 and peor_db < -40 and simetrico and posicion == 200
        filas.append(
            f"| {nombre} | {error:.4f} | {peor_db:.1f} | {'sí' if simetrico else 'no'} | {posicion} |"
        )
    (salida / "tarea4_pruebas.md").write_text("\n".join(filas) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
