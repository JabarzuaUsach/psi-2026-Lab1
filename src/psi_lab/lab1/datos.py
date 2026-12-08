from pathlib import Path

import wfdb

CARPETA = Path("datos")
REGISTROS_LIMPIOS = ("100", "101", "103")
REGISTROS_DIFICILES = ("105", "108", "203")
RUIDOS = ("bw", "ma")


def _descargar(base, nombre, extensiones, carpeta):
    destino = Path(carpeta) / base

    # Solo se descarga si falta algún archivo
    if not all((destino / f"{nombre}.{ext}").exists() for ext in extensiones):
        anotadores = ["atr"] if "atr" in extensiones else None
        wfdb.dl_database(base, str(destino), records=[nombre], annotators=anotadores)

    return str(destino / nombre)


def cargar_ecg(registro, carpeta=CARPETA, canal=0):
    """Retorna (senal [mV], anotaciones, fs [Hz]) de un registro de mitdb."""
    ruta = _descargar("mitdb", registro, ("hea", "dat", "atr"), carpeta)
    reg = wfdb.rdrecord(ruta)
    ann = wfdb.rdann(ruta, "atr")
    return reg.p_signal[:, canal], ann, reg.fs


def cargar_ruido(nombre, carpeta=CARPETA, canal=0):
    """Retorna (ruido [mV], fs [Hz]) de un registro de nstdb: "bw", "em" o "ma"."""
    ruta = _descargar("nstdb", nombre, ("hea", "dat"), carpeta)
    reg = wfdb.rdrecord(ruta)
    return reg.p_signal[:, canal], reg.fs


def main():
    for registro in REGISTROS_LIMPIOS + REGISTROS_DIFICILES:
        senal, ann, fs = cargar_ecg(registro)
        print(f"{registro}: {senal.size} muestras, {fs} Hz, {len(ann.sample)} anotaciones")

    for nombre in RUIDOS:
        ruido, fs = cargar_ruido(nombre)
        print(f"{nombre}: {ruido.size} muestras, {fs} Hz")


if __name__ == "__main__":
    main()
