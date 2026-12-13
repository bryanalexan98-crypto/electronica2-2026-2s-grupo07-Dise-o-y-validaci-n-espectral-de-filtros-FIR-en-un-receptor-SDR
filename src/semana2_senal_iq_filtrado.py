"""
Semana 2 - Señal I/Q sintética, filtrado FIR y comparación de espectros.
Ruta de simulación (plan alterno: sin ADALM-Pluto).
Electrónica II (TEP220342), UNACH, 2026-2S. Grupo 07.
"""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from scipy import signal

# ---------------- Carpeta de resultados ----------------
RES = Path(__file__).resolve().parent.parent / "results"
RES.mkdir(exist_ok=True)

# ---------------- Parámetros ----------------
fs = 2.5e6                 # frecuencia de muestreo (2,5 MSPS)
N = 2**16                  # número de muestras
t = np.arange(N) / fs

# Tonos complejos (I/Q): frecuencia en Hz y amplitud
tonos = {
    100e3: 1.0,            # fuera de banda para ambos filtros
    350e3: 1.0,            # dentro de la banda del paso banda y del paso alto
    700e3: 1.0,            # fuera del paso banda, dentro del paso alto
}

# ---------------- Filtros (los mismos de la semana 1) ----------------
h_hp = signal.firwin(65, 250e3, window="hamming", pass_zero=False, fs=fs)
h_bp = signal.firwin(64, [300e3, 400e3], window="hamming", pass_zero=False, fs=fs)

# ---------------- Señal I/Q de prueba ----------------
rng = np.random.default_rng(0)
iq = sum(a * np.exp(2j * np.pi * f * t) for f, a in tonos.items())
iq = iq + 0.01 * (rng.standard_normal(N) + 1j * rng.standard_normal(N))
np.save(RES / "semana2_iq_entrada.npy", iq)

# ---------------- Filtrado ----------------
# Se descartan las primeras (len(h)-1) muestras del transitorio
iq_hp = signal.lfilter(h_hp, 1.0, iq)[len(h_hp) - 1:]
iq_bp = signal.lfilter(h_bp, 1.0, iq)[len(h_bp) - 1:]
iq_ref = iq[len(h_hp) - 1:]

# ---------------- Espectro ----------------
def espectro(x):
    """Espectro en dB (bilateral, centrado en 0) con ventana Hann."""
    n = len(x)
    w = np.hanning(n)
    X = np.fft.fftshift(np.fft.fft(x * w))
    f = np.fft.fftshift(np.fft.fftfreq(n, 1 / fs))
    P = 20 * np.log10(np.abs(X) / np.sum(w) + 1e-12)
    return f, P

def nivel_tono(x, f0, ancho=5e3):
    """Nivel (dB) del pico cercano a f0 en el espectro de x."""
    f, P = espectro(x)
    m = np.abs(f - f0) < ancho
    return P[m].max()

# ---------------- Gráficas: antes y después ----------------
def comparar(x_antes, x_despues, titulo, archivo):
    f1, P1 = espectro(x_antes)
    f2, P2 = espectro(x_despues)
    fig, ax = plt.subplots(2, 1, figsize=(9, 6), sharex=True, sharey=True)
    ax[0].plot(f1 / 1e3, P1)
    ax[0].set_title("Antes del filtrado")
    ax[1].plot(f2 / 1e3, P2, color="tab:red")
    ax[1].set_title("Después del filtrado: " + titulo)
    for a in ax:
        a.set_ylabel("Magnitud (dB)")
        a.set_ylim(-100, 5)
        a.grid(True)
        for f0 in tonos:
            a.axvline(f0 / 1e3, color="gray", ls=":", lw=0.8)
    ax[1].set_xlabel("Frecuencia (kHz)")
    fig.tight_layout()
    fig.savefig(RES / archivo, dpi=200)

comparar(iq_ref, iq_hp, "paso alto (fc = 250 kHz)", "semana2_espectros_hp.png")
comparar(iq_ref, iq_bp, "paso banda (300-400 kHz)", "semana2_espectros_bp.png")

# ---------------- Tabla de niveles por tono ----------------
print(f"{'Tono (kHz)':>11} | {'Entrada (dB)':>12} | {'Paso alto (dB)':>14} | {'Paso banda (dB)':>15}")
print("-" * 62)
for f0 in tonos:
    e = nivel_tono(iq_ref, f0)
    a = nivel_tono(iq_hp, f0) - e
    b = nivel_tono(iq_bp, f0) - e
    print(f"{f0/1e3:>11.0f} | {e:>12.2f} | {a:>14.2f} | {b:>15.2f}")

plt.show()