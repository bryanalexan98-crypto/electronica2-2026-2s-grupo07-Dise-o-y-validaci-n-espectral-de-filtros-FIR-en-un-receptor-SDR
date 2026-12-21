# Diseño y validación espectral de filtros FIR en un receptor SDR

Diseño, simulación y validación espectral de filtros digitales FIR (paso alto y paso banda) en un receptor SDR ADALM-Pluto con Python.

**Proyecto del Segundo Parcial - Electrónica II (TEP220342)**, UNACH, período 2026-2S.

## Equipo

**Grupo 07**
- Bryan Alexander Bonilla Mayorga
- Cristian Alexander Asqui Jiménez
- Victor Elias Remache Guillin

## Objetivo

Diseñar filtros digitales FIR paso alto (250 kHz) y paso banda (300 a 400 kHz) con ventana Hamming en Python (`scipy.signal`) y validar su respuesta en frecuencia sobre señales I/Q capturadas con un ADALM-Pluto a 2,5 MSPS. Si el equipo no está disponible, se valida con señales I/Q sintéticas.

## Parámetros de diseño

| Parámetro | Valor |
|---|---|
| Frecuencia de muestreo | 2,5 MSPS |
| Filtro paso alto | fc = 250 kHz, 65 coeficientes, ventana Hamming |
| Filtro paso banda | 300 a 400 kHz, 64 coeficientes, ventana Hamming |

**Nota de diseño:** el paso alto usa 65 coeficientes y no 64, porque un FIR de longitud par tiene ganancia cero en la frecuencia de Nyquist y no puede ser paso alto.

## Estructura del repositorio

- `src/`: scripts de cada semana
- `results/`: gráficas y coeficientes
- `docs/`: reportes de validación espectral

## Entregas semanales

- **Semana 1 (27 de noviembre de 2026):** diseño de los filtros y respuesta en magnitud y fase.
  Script: `src/semana1_diseno_filtros.py`. Figuras: `results/resp_hp.png` y `results/resp_bp.png`.
  - **Semana 2:** señal I/Q sintética con tonos dentro y fuera de banda, filtrado y comparación de espectros (ruta de simulación, sin ADALM-Pluto).
  Script: `src/semana2_senal_iq_filtrado.py`. Figuras: `results/semana2_espectros_hp.png` y `results/semana2_espectros_bp.png`  Reporte: `docs/reporte_semana2.pdf`.
 - **Semana 3:** transmisión y captura por el aire con el ADALM-Pluto (915 MHz, 2,5 MSPS), filtrado FIR y medición de atenuación y rizado (corrección y continuación del trabajo de la semana 2, ahora con el equipo real).
  Script: `src/semana3_pluto_ota.py`. Figuras: `results/semana3_referencia_vs_tx.png`, `results/semana3_espectros_hp.png`, `results/semana3_espectros_bp.png` y `results/semana3_barrido_ganancia.png`. Reporte: `docs/reporte_semana3.pdf`.
