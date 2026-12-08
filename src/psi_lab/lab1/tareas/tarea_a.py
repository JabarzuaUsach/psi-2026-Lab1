from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np

from psi_lab.lab1.caso_ecg import (
    agregar_contaminacion,
    calcular_snr,
    detectar_picos_r,
    estimar_deriva,
    evaluar_deteccion,
    extraer_anotaciones_latido,
    filtrar_rapido,
    frecuencia_cardiaca,
    limpiar_ecg,
)
from psi_lab.lab1.datos import REGISTROS_LIMPIOS, cargar_ecg, cargar_ruido
from psi_lab.lab1.dft import espectro
from psi_lab.lab1.filtros import fir_pasaaltos

SALIDA = Path("out/tarea_a")
REGISTRO_DIFICIL = "108"
BANDAS = ((0, 1), (1, 5), (5, 15), (15, 40), (40, 181))


def main():
    SALIDA.mkdir(parents=True, exist_ok=True)
    bw, _ = cargar_ruido("bw")
    ma, _ = cargar_ruido("ma")

    # Tarea 1: contaminación controlada
    filas = ["| registro | pedido [dB] | medido [dB] |", "|---|---|---|"]
    for registro in REGISTROS_LIMPIOS:
        senal, _, fs = cargar_ecg(registro)
        limpia = senal - senal.mean()

        for snr in (12, 6, 0):
            sucia = agregar_contaminacion(limpia, fs, bw, ma, snr)
            medido = calcular_snr(limpia, sucia - limpia)
            filas.append(f"| {registro} | {snr} | {medido:.2f} |")
    texto = "\n".join(filas) + "\n"
    (SALIDA / "tabla_snr.md").write_text(texto, encoding="utf-8")
    print(texto)

    # Los gráficos y espectros usan 30 s del registro 100 a 6 dB
    senal, ann, fs = cargar_ecg("100")
    n = 30 * fs
    limpia = (senal - senal.mean())[:n]
    sucia = agregar_contaminacion(limpia, fs, bw[:n], ma[:n], 6)
    t = np.arange(n) / fs

    figura, ejes = plt.subplots(2, 1, sharex=True, sharey=True, figsize=(16, 6))
    for eje, titulo, x in zip(ejes, ("Limpia", "Contaminada (6 dB)"), (limpia, sucia)):
        eje.plot(t, x, linewidth=0.7)
        eje.set(title=titulo, ylabel="mV")
    ejes[-1].set_xlabel("Tiempo [s]")
    figura.tight_layout()
    figura.savefig(SALIDA / "contaminacion.png", dpi=150)

    # Tarea 2: análisis espectral
    solo_qrs = np.zeros(n)
    radio = int(0.05 * fs)
    for p in extraer_anotaciones_latido(ann):
        if radio <= p < n - radio:
            solo_qrs[p - radio : p + radio] = limpia[p - radio : p + radio]

    # El tono es la diferencia entre contaminar con y sin red
    red = sucia - agregar_contaminacion(limpia, fs, bw[:n], ma[:n], 6, amplitud_red=0)

    senales = {
        "ECG limpio": (limpia, "hann"),
        "Solo QRS": (solo_qrs, "rect"),
        "Ruido bw": (bw[:n], "hann"),
        "Ruido ma": (ma[:n], "hann"),
        "Tono de red": (red, "hann"),
        "Mezcla (6 dB)": (sucia, "hann"),
    }

    figura, ejes = plt.subplots(len(senales), 1, sharex=True, figsize=(10, 13))
    filas = [
        "Energía por banda [%]",
        "",
        "| señal | " + " | ".join(f"{f1}-{f2} Hz" for f1, f2 in BANDAS) + " |",
        "|---" * (len(BANDAS) + 1) + "|",
    ]

    acumuladas = {}
    for eje, (nombre, (x, ventana)) in zip(ejes, senales.items()):
        freqs, amp = espectro(x - x.mean(), fs, ventana=ventana)
        energia = amp**2
        acumuladas[nombre] = 100 * np.cumsum(energia) / energia.sum()
        partes = [100 * energia[(freqs >= f1) & (freqs < f2)].sum() / energia.sum() for f1, f2 in BANDAS]
        filas.append(f"| {nombre} | " + " | ".join(f"{parte:.1f}" for parte in partes) + " |")

        eje.semilogy(freqs, amp)
        eje.set(title=nombre, ylabel="mV")

    ejes[-1].set_xlabel("Frecuencia [Hz]")
    figura.tight_layout()
    figura.savefig(SALIDA / "espectros.png", dpi=150)

    # Energía acumulada y ancho de banda B95
    figura, ejes = plt.subplots(3, 2, sharey=True, figsize=(12, 10))
    filas += ["", "| señal | B95 [Hz] |", "|---|---|"]
    nombres = ("ECG limpio", "Ruido bw", "Ruido ma", "Tono de red", "Mezcla (6 dB)")
    ejes.flat[-1].set_visible(False)
    for eje, nombre in zip(ejes.flat, nombres):
        b95 = freqs[np.searchsorted(acumuladas[nombre], 95)]
        filas.append(f"| {nombre} | {b95:.2f} |")

        eje.plot(freqs, acumuladas[nombre])
        eje.axhline(95, color="gray", linestyle="--")
        eje.axvline(b95, color="red", linestyle=":")
        eje.set(title=f"{nombre} (B95 = {b95:.2f} Hz)")

    texto = "\n".join(filas) + "\n"
    (SALIDA / "tabla_energia.md").write_text(texto, encoding="utf-8")
    print(texto)

    figura.supxlabel("Frecuencia [Hz]")
    figura.supylabel("Energía acumulada [%]")
    figura.tight_layout()
    figura.savefig(SALIDA / "energia_acumulada.png", dpi=150)

    # Tarea 3: comparación de métodos para quitar la deriva
    referencia = limpia - limpia.mean()
    solo_bw = agregar_contaminacion(referencia, fs, bw[:n], np.zeros(n), 6, amplitud_red=0)
    mezcla = agregar_contaminacion(referencia, fs, bw[:n], ma[:n], 6)

    h = fir_pasaaltos(0.5, fs, 2065)
    metodos = {
        "FIR 0,5 Hz": lambda x: filtrar_rapido(x, h),
        "Línea base 0,8 s": lambda x: x - estimar_deriva(x, fs),
    }
    entradas = {"ECG limpio": referencia, "Solo bw (6 dB)": solo_bw, "Mezcla (6 dB)": mezcla}

    # Se excluyen los bordes afectados por el filtro FIR
    borde = len(h) // 2
    centro = slice(borde, n - borde)

    filas = [
        "Deriva: SNR de salida [dB]",
        "",
        "| método | " + " | ".join(entradas) + " | tiempo [ms] |",
        "|---" * (len(entradas) + 2) + "|",
    ]
    antes = [calcular_snr(referencia[centro], (x - referencia)[centro]) for x in entradas.values()]
    filas.append("| Sin filtrar | " + " | ".join(f"{valor:.2f}" for valor in antes) + " | - |")

    salidas = {}
    for nombre, metodo in metodos.items():
        inicio = perf_counter()
        salidas[nombre] = {entrada: metodo(x) for entrada, x in entradas.items()}
        tiempo = 1000 * (perf_counter() - inicio) / len(entradas)
        despues = [calcular_snr(referencia[centro], (y - referencia)[centro]) for y in salidas[nombre].values()]
        filas.append(f"| {nombre} | " + " | ".join(f"{valor:.2f}" for valor in despues) + f" | {tiempo:.2f} |")
    texto = "\n".join(filas) + "\n"
    (SALIDA / "tabla_deriva.md").write_text(texto, encoding="utf-8")
    print(texto)

    # Acercamiento de 4 s
    tramo = slice(10 * fs, 14 * fs)
    figura, ejes = plt.subplots(len(entradas), 1, sharex=True, figsize=(14, 9))
    for eje, (entrada, x) in zip(ejes, entradas.items()):
        eje.plot(t[tramo], x[tramo], color="lightgray", label="Entrada")
        eje.plot(t[tramo], referencia[tramo], color="black", linewidth=0.8, label="Referencia")
        for nombre in metodos:
            eje.plot(t[tramo], salidas[nombre][entrada][tramo], linewidth=0.8, label=nombre)
        eje.set(title=entrada, ylabel="mV")
    ejes[0].legend(loc="upper right")
    ejes[-1].set_xlabel("Tiempo [s]")
    figura.tight_layout()
    figura.savefig(SALIDA / "deriva.png", dpi=150)
    # Tarea 3: limpieza completa (deriva y red) de la mezcla
    limpiada = limpiar_ecg(mezcla, fs)
    t = np.arange(n) / fs
    vista = slice(10 * fs, 14 * fs)
    fig, (arriba, abajo) = plt.subplots(2, 1, figsize=(16, 8))
    for x, nombre, color in ((mezcla, "Antes", "lightgray"), (referencia, "Referencia", "black"),
                             (limpiada, "Después", "tab:orange")):
        arriba.plot(t[vista], x[vista], color=color, linewidth=0.8, label=nombre)
        freqs, amp = espectro(x, fs, "hann")
        abajo.semilogy(freqs, amp, color=color, linewidth=0.7, label=nombre)
    arriba.set(title="Registro 100, mezcla a 6 dB", xlabel="Tiempo [s]", ylabel="mV")
    abajo.set(title="Espectro", xlabel="Frecuencia [Hz]", ylabel="Amplitud [mV]", ylim=(1e-6, 1))
    arriba.legend()
    abajo.legend()
    fig.tight_layout()
    fig.savefig(SALIDA / "limpieza.png", dpi=150)

    filas = ["Limpieza completa: SNR [dB]", "", "| registro | pedido | antes | después |", "|---|---|---|---|"]
    for registro in REGISTROS_LIMPIOS:
        senal, _, fs = cargar_ecg(registro)
        ref = senal - senal.mean()
        for snr in (12, 6, 0):
            sucia = agregar_contaminacion(ref, fs, bw[: len(ref)], ma[: len(ref)], snr)
            antes = calcular_snr(ref, sucia - ref)
            despues = calcular_snr(ref, limpiar_ecg(sucia, fs) - ref)
            filas.append(f"| {registro} | {snr} | {antes:.2f} | {despues:.2f} |")
    texto = "\n".join(filas) + "\n"
    (SALIDA / "tabla_limpieza.md").write_text(texto, encoding="utf-8")
    print(texto)

    # Tarea 4: etapas de Pan–Tompkins en 30 s del registro 100
    senal, _, fs = cargar_ecg("100")
    n = 30 * fs
    ecg = senal[:n] - senal[:n].mean()
    picos, etapas = detectar_picos_r(ecg, fs, con_etapas=True)

    senales = (("ECG", ecg, "mV"),
               ("1. Pasabanda 5–15 Hz", etapas["banda"], "mV"),
               ("2. Derivada", etapas["derivada"], "mV/s"),
               ("3. Cuadrado", etapas["cuadrada"], "(mV/s)²"),
               ("4. Promedio 150 ms y umbral", etapas["integrada"], "(mV/s)²"))

    t = np.arange(n) / fs
    vista = slice(10 * fs, 14 * fs)
    en_vista = picos[(picos >= vista.start) & (picos < vista.stop)]
    fig, ejes = plt.subplots(len(senales), 2, figsize=(16, 12))
    for (tiempo, frecuencia), (nombre, x, unidad) in zip(ejes, senales):
        tiempo.plot(t[vista], x[vista], linewidth=0.8)
        tiempo.set(title=nombre, ylabel=unidad)
        # Se quita la media para que la componente continua no tape el resto
        freqs, amp = espectro(x - x.mean(), fs, "hann")
        frecuencia.plot(freqs[freqs <= 60], amp[freqs <= 60], linewidth=0.8)
        frecuencia.axvspan(5, 15, color="orange", alpha=0.15)
        frecuencia.set(title=f"Espectro: {nombre}", ylabel=unidad)
    ejes[0, 0].plot(t[en_vista], ecg[en_vista], "rv", label="Pico R detectado")
    ejes[0, 0].legend()
    ejes[-1, 0].plot(t[vista], etapas["umbral"][vista], "--", color="red", label="Umbral")
    ejes[-1, 0].legend()
    ejes[-1, 0].set_xlabel("Tiempo [s]")
    ejes[-1, 1].set_xlabel("Frecuencia [Hz]")
    fig.tight_layout()
    fig.savefig(SALIDA / "pan_tompkins.png", dpi=130)
    print(f"Picos detectados en 30 s: {len(picos)}")

    # Tarea 5: detección contra las anotaciones, con tolerancia de 150 ms
    filas = [
        "Detección de picos R",
        "",
        "| registro | señal | limpieza | TP | FP | FN | Se [%] | VPP [%] |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for registro in (*REGISTROS_LIMPIOS, REGISTRO_DIFICIL):
        senal, ann, fs = cargar_ecg(registro)
        ref = senal - senal.mean()
        latidos = extraer_anotaciones_latido(ann)

        for snr in (None, 12, 6, 0):
            x = ref if snr is None else agregar_contaminacion(ref, fs, bw[: len(ref)], ma[: len(ref)], snr)
            condicion = "original" if snr is None else f"{snr} dB"

            for limpieza, entrada in (("no", x), ("si", limpiar_ecg(x, fs))):
                picos = detectar_picos_r(entrada, fs)
                r = evaluar_deteccion(picos, latidos, fs)
                filas.append(f"| {registro} | {condicion} | {limpieza} | {r['TP']} | {r['FP']} | {r['FN']} | "
                             f"{100 * r['sensibilidad']:.2f} | {100 * r['vpp']:.2f} |")

                if registro == REGISTRO_DIFICIL and snr is None and limpieza == "no":
                    dificil = (ref, latidos, picos, fs)

    texto = "\n".join(filas) + "\n"
    (SALIDA / "tabla_deteccion.md").write_text(texto, encoding="utf-8")
    print(texto)

    # Tramo de 10 s del registro difícil con más errores
    x, latidos, picos, fs = dificil
    tolerancia = int(round(0.150 * fs))
    perdidos = [p for p in latidos if not np.any(np.abs(picos - p) <= tolerancia)]
    falsos = [p for p in picos if not np.any(np.abs(latidos - p) <= tolerancia)]
    largo = 10 * fs
    errores = np.histogram(perdidos + falsos, bins=np.arange(0, len(x) + 1, largo))[0]
    inicio = int(np.argmax(errores)) * largo
    t = np.arange(len(x)) / fs

    figura, eje = plt.subplots(figsize=(16, 4))
    eje.plot(t[inicio : inicio + largo], x[inicio : inicio + largo], color="black", linewidth=0.7)
    for posiciones, marca, nombre in ((latidos, "go", "Anotación"), (picos, "rx", "Detectado")):
        visibles = posiciones[(posiciones >= inicio) & (posiciones < inicio + largo)]
        eje.plot(t[visibles], x[visibles], marca, label=nombre, fillstyle="none", markersize=9)
    eje.set(title=f"Registro {REGISTRO_DIFICIL}: tramo con más errores", xlabel="Tiempo [s]", ylabel="mV")
    eje.legend()
    figura.tight_layout()
    figura.savefig(SALIDA / "fallas.png", dpi=150)

    # Tarea 6: frecuencia cardíaca instantánea a partir de los intervalos RR
    filas = [
        "Frecuencia cardíaca [lpm]",
        "",
        "| registro | origen | mediana | mínima | máxima |",
        "|---|---|---|---|---|",
    ]
    figura, ejes = plt.subplots(2, 1, figsize=(16, 7))
    for eje, registro in zip(ejes, ("100", REGISTRO_DIFICIL)):
        senal, ann, fs = cargar_ecg(registro)
        origenes = (("Anotaciones", extraer_anotaciones_latido(ann), "black"),
                    ("Detector", detectar_picos_r(senal - senal.mean(), fs), "tab:orange"))

        for nombre, picos, color in origenes:
            _, bpm = frecuencia_cardiaca(picos, fs)
            eje.plot(picos[1:] / fs / 60, bpm, color=color, linewidth=0.6, label=nombre)
            filas.append(f"| {registro} | {nombre} | {np.median(bpm):.1f} | {bpm.min():.1f} | {bpm.max():.1f} |")

        eje.set(title=f"Registro {registro}", ylabel="lpm")
        eje.legend(loc="upper right")
    texto = "\n".join(filas) + "\n"
    (SALIDA / "tabla_frecuencia.md").write_text(texto, encoding="utf-8")
    print(texto)

    ejes[-1].set_xlabel("Tiempo [min]")
    figura.tight_layout()
    figura.savefig(SALIDA / "frecuencia_cardiaca.png", dpi=150)

    plt.show()


if __name__ == "__main__":
    main()
