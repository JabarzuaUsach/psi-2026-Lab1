from types import SimpleNamespace

import numpy as np
import pytest

from psi_lab.lab1.caso_ecg import (
    agregar_contaminacion,
    ajustar_snr,
    calcular_snr,
    detectar_picos_r,
    estimar_deriva,
    evaluar_deteccion,
    extraer_anotaciones_latido,
    filtrar_rapido,
    frecuencia_cardiaca,
    limpiar_ecg,
)
from psi_lab.lab1.filtros import filtrar, fir_pasabajos

FS = 360
T = np.arange(10 * FS) / FS
# Zona lejos de los bordes de los filtros
CENTRO = slice(2 * FS, -2 * FS)


def seno(f, amplitud=1.0):
    return amplitud * np.sin(2 * np.pi * f * T)


def amplitud_en(x, f):
    return 2 * np.abs(np.fft.rfft(x))[int(round(f * x.size / FS))] / x.size


def test_snr_con_ruido_de_amplitud_diez_veces_menor_es_20_db():
    assert calcular_snr(seno(5), seno(20, 0.1)) == pytest.approx(20)


def test_snr_sin_ruido_es_infinito():
    assert calcular_snr(seno(5), np.zeros_like(T)) == float("inf")


@pytest.mark.parametrize("snr", [12, 6, 0])
def test_ajustar_snr_alcanza_el_valor_pedido(snr):
    ruido = np.random.default_rng(0).standard_normal(T.size)
    assert calcular_snr(seno(5), ajustar_snr(seno(5), ruido, snr)) == pytest.approx(snr)


def test_contaminacion_sin_red_respeta_el_snr():
    rng = np.random.default_rng(1)
    ecg = seno(5)
    sucia = agregar_contaminacion(ecg, FS, rng.standard_normal(T.size),
                                  rng.standard_normal(T.size), 6, amplitud_red=0)
    assert calcular_snr(ecg, sucia - ecg) == pytest.approx(6)


def test_tono_de_red_en_50_y_150_hz():
    rng = np.random.default_rng(2)
    bw, ma = rng.standard_normal(T.size), rng.standard_normal(T.size)
    red = (agregar_contaminacion(seno(5), FS, bw, ma, 6, amplitud_red=0.3)
           - agregar_contaminacion(seno(5), FS, bw, ma, 6, amplitud_red=0))
    assert amplitud_en(red, 50) == pytest.approx(0.3)
    assert amplitud_en(red, 150) == pytest.approx(0.1)


def test_filtrar_rapido_coincide_con_filtrar():
    x = np.random.default_rng(3).standard_normal(300)
    h = fir_pasabajos(40, FS, 51)
    assert np.allclose(filtrar_rapido(x, h), filtrar(x, h))


def test_deriva_de_una_constante_es_la_constante():
    x = np.full(T.size, 2.5)
    assert np.allclose(estimar_deriva(x, FS), x)


def test_deriva_de_una_rampa_es_la_rampa():
    assert np.allclose(estimar_deriva(T, FS)[CENTRO], T[CENTRO])


def test_senal_con_nan_se_rechaza():
    with pytest.raises(ValueError):
        estimar_deriva([1.0, np.nan, 2.0], FS)


@pytest.mark.parametrize("f", [50, 150])
def test_limpieza_elimina_la_red(f):
    assert np.max(np.abs(limpiar_ecg(seno(f), FS)[CENTRO])) < 0.01


def test_limpieza_elimina_la_continua():
    assert np.max(np.abs(limpiar_ecg(np.ones(T.size), FS)[CENTRO])) < 0.01


def test_limpieza_conserva_10_hz():
    salida = limpiar_ecg(seno(10), FS)[CENTRO]
    assert np.allclose(salida, seno(10)[CENTRO], atol=0.05)


def test_limpieza_exige_coeficientes_impares():
    with pytest.raises(ValueError):
        limpiar_ecg(seno(10), FS, n_coef_red=360)


def latidos_sinteticos():
    # Sin pausas largas: en tramos planos el umbral relativo cae a cero
    posiciones = np.arange(FS, T.size - 100, 288)
    ecg = np.zeros(T.size)
    for p in posiciones:
        ecg += np.exp(-0.5 * ((T - p / FS) / 0.01) ** 2)
    return ecg, posiciones


def test_detector_encuentra_los_latidos_sinteticos():
    ecg, posiciones = latidos_sinteticos()
    picos = detectar_picos_r(ecg, FS)
    assert picos.size == posiciones.size
    assert np.all(np.abs(picos - posiciones) <= 2)


def test_detector_con_etapas_entrega_los_mismos_picos():
    ecg, _ = latidos_sinteticos()
    picos, etapas = detectar_picos_r(ecg, FS, con_etapas=True)
    assert np.array_equal(picos, detectar_picos_r(ecg, FS))
    assert set(etapas) == {"banda", "derivada", "cuadrada", "integrada", "umbral"}
    assert all(x.shape == ecg.shape for x in etapas.values())


def test_anotaciones_solo_de_latidos():
    ann = SimpleNamespace(sample=[18, 77, 370, 500, 663], symbol=["+", "N", "V", "~", "A"])
    assert np.array_equal(extraer_anotaciones_latido(ann), [77, 370, 663])


def test_evaluacion_cuenta_aciertos_y_errores():
    r = evaluar_deteccion([103, 395, 1010, 1200], [100, 400, 700, 1000], FS)
    assert (r["TP"], r["FP"], r["FN"]) == (3, 1, 1)
    assert r["sensibilidad"] == pytest.approx(0.75)
    assert r["vpp"] == pytest.approx(0.75)


@pytest.mark.parametrize("desfase, aciertos", [(54, 1), (55, 0)])
def test_evaluacion_tolerancia_de_150_ms(desfase, aciertos):
    assert evaluar_deteccion([1000 + desfase], [1000], FS)["TP"] == aciertos


def test_evaluacion_no_cuenta_dos_veces_un_latido():
    r = evaluar_deteccion([990, 1010], [1000], FS)
    assert (r["TP"], r["FP"]) == (1, 1)


def test_frecuencia_cardiaca_con_rr_de_0_8_s():
    rr, bpm = frecuencia_cardiaca([0, 288, 576], FS)
    assert np.allclose(rr, 0.8)
    assert np.allclose(bpm, 75)


def test_frecuencia_cardiaca_necesita_dos_picos():
    rr, bpm = frecuencia_cardiaca([100], FS)
    assert rr.size == 0 and bpm.size == 0
