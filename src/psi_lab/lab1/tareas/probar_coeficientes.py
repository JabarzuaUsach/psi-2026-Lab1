from pathlib import Path

import numpy as np

from psi_lab.lab1.filtros import fir_pasaaltos

SALIDA = Path("out/tarea_a")
SALIDA.mkdir(parents=True, exist_ok=True)

filas = ["| coeficientes | ganancia 0,3 Hz | ganancia 1 Hz | cumple |", "|---|---|---|---|"]
for n in range(361, 5002, 160):
    G = np.abs(np.fft.rfft(fir_pasaaltos(0.5, 360, n), 36000))
    cumple = "si" if G[30] <= 0.05 and G[100] >= 0.99 else "no"
    filas.append(f"| {n} | {G[30]:.3f} | {G[100]:.3f} | {cumple} |")

texto = "\n".join(filas) + "\n"
(SALIDA / "tabla_coeficientes.md").write_text(texto, encoding="utf-8")
print(texto)
