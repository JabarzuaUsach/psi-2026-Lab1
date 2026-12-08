# Laboratorio 1: Procesamiento de Señales e Imágenes

![CI](https://github.com/JabarzuaUsach/psi-2026-Lab1/actions/workflows/ci.yml/badge.svg)

Curso 13318, segundo semestre 2026. Implementación de muestreo, DFT, convolución y filtros FIR con NumPy, y su aplicación al caso A: limpieza de un ECG, detección de picos R y frecuencia cardíaca.

## Requisitos

- Python 3.11 o superior, o Docker con Docker Compose.
- Conexión a internet la primera vez, para instalar las librerías y descargar los registros del caso A.

## Uso sin Docker

Todos los comandos se ejecutan desde la raíz del repositorio.

### Instalación

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1        # Linux o macOS: source .venv/bin/activate
pip install -e ".[dev]"
```

### Pruebas y estilo

```powershell
pytest
ruff check .
```

### Ejecución

Un script:

```powershell
python -m psi_lab.lab1.tareas.tarea1
```

Todos, en PowerShell (lo mismo que hace `lab1` en Docker):

```powershell
foreach ($t in "tarea1","tarea2","tarea3","tarea4","tarea_a","probar_coeficientes") {
    python -m psi_lab.lab1.tareas.$t
}
```

Sin Docker, `tarea_a` abre las figuras en ventanas: hay que cerrarlas para continuar.

| Script | Contenido | Datos |
|---|---|---|
| `tarea1` | Muestreo y aliasing | Sintéticos |
| `tarea2` | DFT | Sintéticos |
| `tarea3` | Convolución | Sintéticos |
| `tarea4` | Filtros FIR | Sintéticos |
| `tarea_a` | Caso A: contaminación, espectros, limpieza, Pan–Tompkins, detección y frecuencia cardíaca | PhysioNet |
| `probar_coeficientes` | Caso A: largo del pasaaltos de 0,5 Hz | No usa señales |

## Uso con Docker

```powershell
docker compose build
docker compose run --rm tests     # pruebas
docker compose run --rm lab1      # figuras y tablas de las tareas 1 a 4 y del caso A
```

## Datos y resultados

- El caso A usa las bases [MIT-BIH Arrhythmia](https://physionet.org/content/mitdb/) (`mitdb`) y [MIT-BIH Noise Stress Test](https://physionet.org/content/nstdb/) (`nstdb`) de PhysioNet. Se descargan automáticamente en `datos/`.
- Las figuras (`.png`) y tablas (`.md`) quedan en `out/` (tareas 1 a 4) y en `out/tarea_a/` (caso A).
- `datos/` y `out/` no se versionan.

## Integración continua

El flujo de GitHub Actions revisa el estilo, ejecuta las pruebas en Python 3.11, 3.12 y 3.13, y construye las imágenes Docker. Las figuras y tablas de las tareas 1 a 4 se publican como el artefacto `figuras-lab1`. El caso A se prueba con señales sintéticas.

## Interfaz pública

Los módulos están en `psi_lab.lab1`. "Vector" es un arreglo NumPy de una dimensión. Los índices y largos se miden en muestras. Los argumentos con `=` son opcionales y muestran su valor por defecto.

Argumentos que se repiten:

| Argumento | Significado | Unidad |
|---|---|---|
| `fs` | Frecuencia de muestreo, positiva | Hz |
| `x` | Señal de entrada, vector | La de la señal (mV en el ECG) |
| `h` | Coeficientes de un filtro FIR, vector | Sin unidad |
| `ecg` | Señal ECG, vector no vacío sin NaN ni infinitos | mV |

### `muestreo`

| Función | Argumentos | Resultado |
|---|---|---|
| `muestrear(fun, fs, duracion)` | `fun`: función de `t` en segundos. `fs` [Hz]. `duracion` [s], no negativa. | `(t, x)`: instantes [s] y valores de `fun`, de `round(fs * duracion)` muestras. |
| `frecuencia_alias(f, fs)` | `f`: frecuencia de la senoidal [Hz]. `fs` [Hz]. | Frecuencia aparente [Hz], entre 0 y `fs/2`. |

### `dft`

| Función | Argumentos | Resultado |
|---|---|---|
| `dft(x)` | `x`: vector real o complejo. | Vector complejo del mismo largo, sin normalizar. |
| `idft(X)` | `X`: vector complejo en frecuencia. | Vector complejo en el tiempo, dividido por `N`. |
| `ventana_de(nombre, n)` | `nombre`: `"rect"`, `"hann"` o `"hamming"`. `n`: largo [muestras]. | Vector de `n` pesos sin unidad. |
| `espectro(x, fs, ventana="rect", nfft=None)` | `x`: vector real no vacío. `fs` [Hz]. `ventana`: nombre de ventana. `nfft`: puntos de la DFT, al menos `len(x)`; `None` usa `len(x)`. | `(freqs, amp)`: frecuencias [Hz] de 0 a `fs/2` y amplitudes en la unidad de `x`. |

### `convolucion`

| Función | Argumentos | Resultado |
|---|---|---|
| `convolucion_directa(x, h)` | `x`, `h`: vectores no vacíos. | Vector complejo de largo `len(x) + len(h) - 1`. |
| `convolucion_fft(x, h, rellenar=True)` | `x`, `h`: vectores no vacíos. `rellenar`: agrega ceros para obtener la convolución lineal. | Vector complejo. Largo `len(x) + len(h) - 1`; con `rellenar=False`, convolución circular de largo `max(len(x), len(h))`. |

### `filtros`

En los cuatro diseños, `n_coef` es la cantidad de coeficientes (entero impar, mínimo 3), `ventana` es `"rect"`, `"hann"` o `"hamming"`, y las frecuencias de corte están entre 0 y `fs/2`.

| Función | Argumentos | Resultado |
|---|---|---|
| `fir_pasabajos(fc, fs, n_coef, ventana="hamming")` | `fc`: corte [Hz]. `fs` [Hz]. | Vector `h` de `n_coef` coeficientes, ganancia 1 en 0 Hz. |
| `fir_pasaaltos(fc, fs, n_coef, ventana="hamming")` | `fc`: corte [Hz]. `fs` [Hz]. | Vector `h`, ganancia 1 en `fs/2`. |
| `fir_pasabanda(f1, f2, fs, n_coef, ventana="hamming")` | `f1 < f2`: bordes de la banda [Hz]. `fs` [Hz]. | Vector `h`, ganancia 1 en el centro de la banda. |
| `fir_rechazabanda(f1, f2, fs, n_coef, ventana="hamming")` | `f1 < f2`: bordes de la banda rechazada [Hz]. `fs` [Hz]. | Vector `h`, ganancia 1 en 0 Hz. |
| `respuesta_frecuencia(h, fs, n=4096)` | `h`. `fs` [Hz]. `n`: puntos de la DFT, al menos `len(h)`. | `(freqs, H)`: frecuencias [Hz] y respuesta compleja sin unidad. |
| `filtrar(x, h)` | `x`. `h` de largo impar y simétrico. | Vector del largo de `x`, en su unidad, con el retardo compensado. |

### `datos`

| Función | Argumentos | Resultado |
|---|---|---|
| `cargar_ecg(registro, carpeta=CARPETA, canal=0)` | `registro`: texto, por ejemplo `"100"`. `carpeta`: destino de la descarga (`datos/`). `canal`: número de canal. | `(senal, anotaciones, fs)`: vector [mV], objeto de anotaciones de `wfdb` y frecuencia [Hz]. |
| `cargar_ruido(nombre, carpeta=CARPETA, canal=0)` | `nombre`: `"bw"`, `"em"` o `"ma"`. `carpeta` y `canal`: igual que arriba. | `(ruido, fs)`: vector [mV] y frecuencia [Hz]. |

### `caso_ecg`

| Función | Argumentos | Resultado |
|---|---|---|
| `calcular_snr(referencia, ruido)` | Dos vectores del mismo largo y unidad. | SNR [dB]. `inf` si el ruido es cero. |
| `ajustar_snr(referencia, ruido, snr_db)` | Dos vectores del mismo largo con potencia positiva. `snr_db`: SNR deseado [dB]. | Vector de ruido escalado. |
| `agregar_contaminacion(ecg, fs, ruido_bw, ruido_ma, snr_db, amplitud_red=0.1)` | `ecg` [mV]. `fs` [Hz]. `ruido_bw`, `ruido_ma`: vectores del largo de `ecg` [mV]. `snr_db` [dB], solo para `bw` + `ma`. `amplitud_red`: tono de 50 Hz [mV]; el de 150 Hz es un tercio. | ECG contaminado [mV]. |
| `filtrar_rapido(x, h)` | `x`, `h`: vectores reales; `h` impar y simétrico. | Vector del largo de `x`, en su unidad. |
| `estimar_deriva(ecg, fs, duracion=0.8)` | `ecg` [mV]. `fs` [Hz]. `duracion`: ventana del promedio móvil [s]. | Línea base estimada [mV], del largo de `ecg`. No la resta. |
| `limpiar_ecg(ecg, fs=360, n_coef_red=361)` | `ecg` [mV]. `fs` [Hz], mayor que 302. `n_coef_red`: coeficientes impares de los rechazabanda. | ECG limpio [mV], del mismo largo. |
| `detectar_picos_r(ecg, fs=360, con_etapas=False)` | `ecg` [mV]. `fs` [Hz], mayor que 30. `con_etapas`: pide las señales intermedias. | `picos`: índices [muestras]. Con `con_etapas=True`: `(picos, etapas)`. |
| `extraer_anotaciones_latido(ann)` | `ann`: anotaciones de `wfdb`. | Índices de los latidos [muestras]. |
| `evaluar_deteccion(picos_detectados, picos_referencia, fs=360, tolerancia_s=0.15)` | Dos vectores de índices [muestras]. `fs` [Hz]. `tolerancia_s`: distancia máxima [s]. | Diccionario con `TP`, `FP`, `FN` (cantidades), `sensibilidad` y `vpp` (de 0 a 1). |
| `frecuencia_cardiaca(picos_r, fs=360)` | `picos_r`: índices [muestras]. `fs` [Hz]. | `(rr, bpm)`: intervalos [s] y frecuencia [latidos por minuto]. Vacíos si hay menos de 2 picos. |

`etapas` es un diccionario con estas señales:

| Clave | Señal | Unidad |
|---|---|---|
| `banda` | Salida del pasabanda de 5 a 15 Hz | mV |
| `derivada` | Derivada, con signo invertido | mV/s |
| `cuadrada` | Derivada al cuadrado | (mV/s)² |
| `integrada` | Promedio móvil de 150 ms | (mV/s)² |
| `umbral` | Umbral adaptativo | (mV/s)² |

## Estructura

```
src/psi_lab/lab1/          módulos
src/psi_lab/lab1/tareas/   scripts que generan figuras y tablas
test/lab1/unit/            pruebas unitarias
test/lab1/integration/     pruebas de integración
informe/                   informe del laboratorio
```
