"""Flujo completo del caso A con señales sintéticas: contaminar, limpiar, detectar y medir."""

import numpy as np
import pytest

from psi_lab.lab1.caso_ecg import (
    agregar_contaminacion,
    calcular_snr,
    detectar_picos_r,
    evaluar_deteccion,
    frecuencia_cardiaca,
    limpiar_ecg,
)

FS = 360
T = np.arange(30 * FS) / FS
# Un latido cada 0,8 s (75 bpm)
LATIDOS = np.arange(FS // 2, T.size - 100, 288)


def ecg_sintetico():
    ecg = np.zeros(T.size)
    for p in LATIDOS:
        ecg += np.exp(-0.5 * ((T - p / FS) / 0.01) ** 2)
    return ecg - ecg.mean()


@pytest.mark.parametrize("snr", [12, 6, 0])
def test_flujo_completo(snr):
    ecg = ecg_sintetico()
    deriva = np.sin(2 * np.pi * 0.3 * T)
    muscular = 0.2 * np.random.default_rng(0).standard_normal(T.size)

    sucia = agregar_contaminacion(ecg, FS, deriva, muscular, snr)
    limpia = limpiar_ecg(sucia, FS)
    picos = detectar_picos_r(limpia, FS)
    metricas = evaluar_deteccion(picos, LATIDOS, FS)
    _, bpm = frecuencia_cardiaca(picos, FS)

    assert calcular_snr(ecg, limpia - ecg) > calcular_snr(ecg, sucia - ecg)
    assert metricas["sensibilidad"] == 1
    assert metricas["vpp"] == 1
    assert np.median(bpm) == pytest.approx(75, abs=1)
