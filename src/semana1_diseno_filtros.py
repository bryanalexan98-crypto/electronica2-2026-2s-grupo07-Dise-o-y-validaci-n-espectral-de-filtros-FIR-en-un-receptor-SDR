import numpy as np
import matplotlib.pyplot as plt
from scipy import signal

fs = 2.5e6            # 2,5 MSPS
N_BP = 64             # paso banda
N_HP = 65             # paso alto: debe ser impar (ver nota)

# Paso alto: corte 250 kHz, ventana Hamming
h_hp = signal.firwin(N_HP, 250e3, window="hamming", pass_zero=False, fs=fs)

# Paso banda: 300 a 400 kHz, ventana Hamming
h_bp = signal.firwin(N_BP, [300e3, 400e3], window="hamming", pass_zero=False, fs=fs)

np.save("h_hp.npy", h_hp)
np.save("h_bp.npy", h_bp)

def plot_resp(h, titulo, archivo):
    w, H = signal.freqz(h, worN=8192, fs=fs)
    fig, ax = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
    ax[0].plot(w / 1e3, 20 * np.log10(np.abs(H) + 1e-12))
    ax[0].set_ylabel("Magnitud (dB)")
    ax[0].set_ylim(-100, 5)
    ax[0].grid(True)
    ax[0].set_title(titulo)
    ax[1].plot(w / 1e3, np.unwrap(np.angle(H)))
    ax[1].set_ylabel("Fase (rad)")
    ax[1].set_xlabel("Frecuencia (kHz)")
    ax[1].grid(True)
    fig.tight_layout()
    fig.savefig(archivo, dpi=200)

plot_resp(h_hp, f"Paso alto, {N_HP} coef., Hamming, fc = 250 kHz", "resp_hp.png")
plot_resp(h_bp, f"Paso banda, {N_BP} coef., Hamming, 300-400 kHz", "resp_bp.png")
plt.show()