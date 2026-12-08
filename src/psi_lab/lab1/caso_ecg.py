import numpy as np

from .filtros import (
    fir_pasabanda,
    fir_rechazabanda,
)


# Símbolos habituales de latidos de la base MIT-BIH.
SIMBOLOS_LATIDO = {"N", "L", "R", "B", "A", "a", "J", "S", "V", "r", "F", "e", "j", "n", "E", "/", "f", "Q",}


def _validar_senal(x, fs):
    x = np.asarray(x, dtype=float)

    if x.ndim != 1 or x.size == 0:
        raise ValueError("La señal debe ser un vector no vacío")

    if not np.all(np.isfinite(x)):
        raise ValueError("La señal contiene valores no finitos")

    if not np.isfinite(fs) or fs <= 0:
        raise ValueError("fs debe ser positiva")

    return x


def calcular_snr(referencia, ruido):
    referencia = np.asarray(referencia, dtype=float)
    ruido = np.asarray(ruido, dtype=float)

    if referencia.shape != ruido.shape or referencia.size == 0:
        raise ValueError("Referencia y ruido deben tener igual tamaño")

    potencia_senal = np.mean(referencia ** 2)
    potencia_ruido = np.mean(ruido ** 2)

    if potencia_ruido == 0:
        return float("inf")

    if potencia_senal == 0:
        return float("-inf")

    return 10 * np.log10(potencia_senal / potencia_ruido)


def ajustar_snr(referencia, ruido, snr_db):
    referencia = np.asarray(referencia, dtype=float)
    ruido = np.asarray(ruido, dtype=float)

    if referencia.shape != ruido.shape or referencia.size == 0:
        raise ValueError("Referencia y ruido deben tener igual tamaño")

    if not np.isfinite(snr_db):
        raise ValueError("snr_db debe ser un número finito")

    p_senal = np.mean(referencia ** 2)
    p_ruido = np.mean(ruido ** 2)

    if p_senal <= 0 or p_ruido <= 0:
        raise ValueError("La señal y el ruido deben tener potencia positiva")

    factor = np.sqrt(p_senal / (p_ruido * 10 ** (snr_db / 10)))
    return ruido * factor


def agregar_contaminacion(ecg, fs, ruido_bw, ruido_ma, snr_db, amplitud_red = 0.1,):
    ecg = _validar_senal(ecg, fs)
    ruido_bw = np.asarray(ruido_bw, dtype=float)
    ruido_ma = np.asarray(ruido_ma, dtype=float)

    if ruido_bw.shape != ecg.shape or ruido_ma.shape != ecg.shape:
        raise ValueError("ECG y ambos ruidos deben tener igual tamaño")

    t = np.arange(ecg.size) / fs

    ruido_combinado = ruido_bw + ruido_ma
    ruido_combinado = ajustar_snr(ecg, ruido_combinado, snr_db)

    ruido_red = amplitud_red * (np.sin(2 * np.pi * 50 * t) + (1 / 3) * np.sin(2 * np.pi * 150 * t))

    contaminado = ecg + ruido_combinado + ruido_red
    return contaminado


def filtrar_rapido(x, h):
    """Mismo resultado que filtrar, pero con np.fft para señales largas."""
    n = len(x) + len(h) - 1
    y = np.fft.irfft(np.fft.rfft(x, n) * np.fft.rfft(h, n), n)
    retardo = (len(h) - 1) // 2
    return y[retardo : retardo + len(x)]


def estimar_deriva(ecg, fs, duracion=0.8):
    ecg = _validar_senal(ecg, fs)

    n = max(3, int(round(duracion * fs)))
    if n % 2 == 0:
        n += 1

    kernel = np.ones(n) / n
    izquierda = n // 2
    derecha = n - 1 - izquierda

    extendida = np.pad(ecg, (izquierda, derecha), mode = "edge")
    deriva = filtrar_rapido(extendida, kernel)[izquierda : izquierda + len(ecg)]

    return deriva


def limpiar_ecg(ecg, fs=360, n_coef_red=361):
    ecg = _validar_senal(ecg, fs)

    sin_deriva = ecg - estimar_deriva(ecg, fs)

    # Los filtros de red necesitan un número impar de coeficientes
    if n_coef_red % 2 == 0:
        raise ValueError("n_coef_red debe ser impar")

    # Las bandas deben estar por debajo de Nyq
    if fs / 2 <= 151:
        raise ValueError("fs debe ser mayor que 302 Hz para estos filtros")

    h_50 = fir_rechazabanda(49, 51, fs, n_coef_red)
    h_150 = fir_rechazabanda(149, 151, fs, n_coef_red)

    sin_red = filtrar_rapido(filtrar_rapido(sin_deriva, h_50), h_150)
    return sin_red


def _promedio_movil(x, n):
    n = max(1, int(n))
    kernel = np.ones(n, dtype=float) / n

    izquierda = (n - 1) // 2
    derecha = n - 1 - izquierda
    extendida = np.pad(x, (izquierda, derecha), mode = "edge")

    return np.convolve(extendida, kernel, mode = "valid")


def detectar_picos_r(ecg, fs=360, con_etapas=False):
    ecg = _validar_senal(ecg, fs)

    if fs / 2 <= 15:
        raise ValueError("La frecuencia de muestreo es insuficiente")

    h = fir_pasabanda(5, 15, fs, 101)
    banda = filtrar_rapido(ecg, h)

    # Derivar
    derivada = np.convolve(banda, np.array([-1, -2, 0, 2, 1]) * (fs / 8), mode = "same",)
    cuadrada = derivada ** 2
    ventana = max(1, int(round(0.150 * fs)))
    integrada = _promedio_movil(cuadrada, ventana)

    # Umbral adaptativo
    ventana_umbral = max(ventana + 1, int(round(2.0 * fs)))
    media = _promedio_movil(integrada, ventana_umbral)
    media2 = _promedio_movil(integrada ** 2, ventana_umbral)
    desviacion = np.sqrt(np.maximum(media2 - media ** 2, 0))

    umbral = media + 0.5 * desviacion

    candidatos = []
    for i in range(1, len(integrada) - 1):
        es_maximo = (integrada[i] >= integrada[i - 1] and integrada[i] > integrada[i + 1])
        if es_maximo and integrada[i] > umbral[i]:
            candidatos.append(i)

    refractario = int(round(0.200 * fs))
    seleccionados = []

    for p in candidatos:
        if not seleccionados or p - seleccionados[-1] >= refractario:
            seleccionados.append(p)
        elif integrada[p] > integrada[seleccionados[-1]]:
            seleccionados[-1] = p

    radio = int(round(0.100 * fs))
    picos_r = []

    for p in seleccionados:
        inicio = max(0, p - radio)
        fin = min(len(banda), p + radio + 1)

        if inicio < fin:
            pico = inicio + np.argmax(np.abs(banda[inicio:fin]))
            picos_r.append(pico)

    picos_finales = []
    for p in sorted(picos_r):
        if not picos_finales or p - picos_finales[-1] >= refractario:
            picos_finales.append(p)

    picos = np.asarray(picos_finales, dtype=int)
    if con_etapas:
        return picos, {"banda": banda, "derivada": derivada, "cuadrada": cuadrada,
                       "integrada": integrada, "umbral": umbral}
    return picos


def extraer_anotaciones_latido(ann):
    return np.asarray([muestra for muestra, simbolo in zip(ann.sample, ann.symbol)
            if simbolo in SIMBOLOS_LATIDO], dtype=int, )


def evaluar_deteccion(picos_detectados, picos_referencia, fs = 360, tolerancia_s = 0.150):
    detectados = np.sort(np.asarray(picos_detectados, dtype = int))
    referencia = np.sort(np.asarray(picos_referencia, dtype = int))

    tolerancia = int(round(tolerancia_s * fs))
    usados = np.zeros(detectados.size, dtype = bool)
    tp = 0

    for r in referencia:
        candidatos = np.where((~usados) & (np.abs(detectados - r) <= tolerancia))[0]

        if candidatos.size:
            # Emparejar con el pico detectado más cercano
            idx = candidatos[np.argmin(np.abs(detectados[candidatos] - r))]
            usados[idx] = True
            tp += 1

    fp = int(detectados.size - tp)
    fn = int(referencia.size - tp)

    sensibilidad = tp / (tp + fn) if tp + fn else 0.0
    vpp = tp / (tp + fp) if tp + fp else 0.0

    return {"TP": tp, "FP": fp, "FN": fn, "sensibilidad": sensibilidad, "vpp": vpp,}


def frecuencia_cardiaca(picos_r, fs = 360):
    picos_r = np.sort(np.asarray(picos_r, dtype = int))

    if not np.isfinite(fs) or fs <= 0:
        raise ValueError("fs debe ser positiva")

    if picos_r.size < 2:
        return np.array([]), np.array([])

    rr = np.diff(picos_r) / fs
    bpm = 60 / rr

    return rr, bpm
