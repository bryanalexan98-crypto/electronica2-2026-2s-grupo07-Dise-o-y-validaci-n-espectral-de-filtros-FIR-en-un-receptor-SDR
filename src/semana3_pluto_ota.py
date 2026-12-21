"""
Semana 3 - Transmisión por el aire con el ADALM-Pluto (TX -> antena -> antena -> RX),
filtrado FIR de la captura y medición de atenuación y rizado.
Electrónica II (TEP220342), UNACH, 2026-2S. Grupo 07.

Etapas:
  1) Referencia sin TX: espectro del ambiente (ruido, WiFi, raya de 0 Hz).
  2) Tres tonos por el aire (100, 350 y 700 kHz): captura, filtrado y comparación.
  3) Barrido de un tono a la vez: atenuación en banda de rechazo y rizado en banda de paso.

Montaje: antena de TX y antena de RX separadas entre 30 y 50 cm, sin objetos metálicos
entre ellas. Solo ruta real: si el Pluto no responde, el programa se detiene.
Potencia muy baja (G_TX = -50 dB) a 915 MHz, con la configuración que funcionó en el ejemplo.
"""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from scipy import signal
import adi

RES = Path(__file__).resolve().parent.parent / "results"
RES.mkdir(exist_ok=True)

# ---------------- Parámetros ----------------
URI = "ip:192.168.2.1"
fs = 2.5e6
N = 2**16
f_lo = 915e6                 # LO de TX y RX (Hz); el mismo del ejemplo que funcionó
G_RX = 10                   # dB; subir de 10 en 10 si los tonos llegan débiles
G_TX = -50                   # dB; potencia muy baja, igual que el ejemplo; no subir de -30
PRUEBA_ANTENA = True         # pide quitar la antena de TX para comprobar que la señal sale por el aire
CAIDA_MIN = 10               # dB mínimos que debe caer cada tono al quitar la antena de TX
A_TX = 0.3                   # amplitud de TX respecto al fondo de escala del DAC
tonos = {100e3: 1.0, 350e3: 1.0, 700e3: 1.0}
f_barrido = ([50e3, 100e3, 150e3, 200e3, 250e3] + [f * 1e3 for f in range(300, 401, 10)]
             + [450e3, 500e3, 600e3, 700e3, 800e3, 900e3, 1000e3, 1100e3, 1200e3])

# ---------------- Filtros (semana 1) ----------------
h_hp = signal.firwin(65, 250e3, window="hamming", pass_zero=False, fs=fs)
h_bp = signal.firwin(64, [300e3, 400e3], window="hamming", pass_zero=False, fs=fs)
NT = 64                      # muestras de transitorio que se descartan

def resp_teorica(h, f):
    return 20 * np.log10(np.abs(signal.freqz(h, worN=[f], fs=fs)[1][0]) + 1e-12)

# ---------------- Espectro ----------------
def espectro(x):
    n = len(x)
    w = np.hanning(n)
    X = np.fft.fftshift(np.fft.fft(x * w))
    f = np.fft.fftshift(np.fft.fftfreq(n, 1 / fs))
    return f, 20 * np.log10(np.abs(X) / np.sum(w) + 1e-12)

def nivel_tono(x, f0, ancho=5e3):
    f, P = espectro(x)
    return P[np.abs(f - f0) < ancho].max()

def piso_ruido(x, excluir=()):
    f, P = espectro(x)
    m = np.abs(f) > 20e3
    for f0 in excluir:
        m &= np.abs(f - f0) > 10e3
    return np.median(P[m])

def filtrar(x):
    return signal.lfilter(h_hp, 1.0, x)[NT:], signal.lfilter(h_bp, 1.0, x)[NT:], x[NT:]

# ---------------- Pluto ----------------
sdr = adi.Pluto(URI)
sdr.sample_rate = int(fs)
sdr.rx_lo = int(f_lo)
sdr.tx_lo = int(f_lo)
sdr.rx_rf_bandwidth = int(fs)
sdr.tx_rf_bandwidth = int(fs)
sdr.gain_control_mode_chan0 = "manual"
sdr.rx_hardwaregain_chan0 = G_RX
sdr.tx_hardwaregain_chan0 = G_TX
sdr.rx_buffer_size = N
sdr.tx_cyclic_buffer = True
try:
    sdr.loopback = 0                     # 0 = sin lazo interno: la señal debe salir por la antena
    print("Loopback del Pluto:", sdr.loopback, "(debe ser 0)")
except AttributeError:
    print("AVISO: esta versión de pyadi-iio no expone 'loopback'. Actualice: pip install -U pyadi-iio")
t = np.arange(N) / fs

def transmitir(frecuencias):
    sdr.tx_destroy_buffer()
    x = sum(np.exp(2j * np.pi * f * t) for f in frecuencias)
    sdr.tx(A_TX * x / np.max(np.abs(x)) * 2**14)

def capturar(descartar=3):
    for _ in range(descartar):
        sdr.rx()
    x = sdr.rx() / 2**11
    pico = max(np.max(np.abs(x.real)), np.max(np.abs(x.imag)))
    return x, pico

try:
    # ===== Etapa 1: referencia sin TX =====
    sdr.tx_destroy_buffer()
    input("\nEtapa 1: referencia SIN transmisión. Antenas conectadas. Pulse Enter...")
    x_ref, pico = capturar()
    print(f"  Amplitud pico (sin TX): {pico:.3f}")
    fr0, Pr0 = espectro(x_ref[NT:])
    piso0 = np.median(Pr0[np.abs(fr0) > 20e3])
    for f0 in tonos:
        extra = Pr0[np.abs(fr0 - f0) < 5e3].max() - piso0
        if extra > 15:
            raise RuntimeError(
                f"Con el TX apagado ya aparece un tono en {f0/1e3:.0f} kHz ({extra:.0f} dB sobre el ruido). "
                "El TX sigue transmitiendo (de una ejecución anterior) o hay un lazo interno activo. "
                "Desconecte y vuelva a conectar el USB del Pluto y ejecute de nuevo.")

    # ===== Etapa 2: tres tonos por el aire =====
    input("\nEtapa 2: se transmitirán 3 tonos por el aire. Pulse Enter...")
    transmitir(tonos.keys())
    x_tx, pico = capturar()
    print(f"  Amplitud pico (con TX): {pico:.3f} (1,0 = fondo de escala)")
    if pico > 0.9:
        print("  AVISO: posible saturación. Baje G_RX o G_TX y repita.")
    np.save(RES / "semana3_iq_captura.npy", x_tx)

    # Verificación: los tonos deben aparecer claramente respecto a la referencia sin TX
    fr, Pr = espectro(x_ref[NT:])
    ft, Pt = espectro(x_tx[NT:])
    SNR_MIN = 20                                 # dB sobre la referencia
    for f0 in tonos:
        m = np.abs(fr - f0) < 5e3
        subida = Pt[m].max() - Pr[m].max()
        print(f"  Tono de {f0/1e3:.0f} kHz: {subida:.1f} dB sobre la referencia sin TX")
        if subida < SNR_MIN:
            raise RuntimeError(
                f"No se detecta la señal transmitida en {f0/1e3:.0f} kHz "
                f"(solo {subida:.1f} dB sobre el ambiente; mínimo {SNR_MIN} dB). "
                "Revise la antena de TX, las conexiones, la distancia entre antenas "
                "y las ganancias G_TX y G_RX.")

    # ===== Prueba de antena: la señal debe depender de la antena de TX =====
    if PRUEBA_ANTENA:
        input("\nPrueba de antena: QUITE la antena de TX (si puede, ponga una carga de 50 ohm). Pulse Enter...")
        x_sin, _ = capturar()
        fs_, Ps_ = espectro(x_sin[NT:])
        print("  Caída de cada tono al quitar la antena de TX:")
        for f0 in tonos:
            m = np.abs(fs_ - f0) < 5e3
            caida = Pt[np.abs(ft - f0) < 5e3].max() - Ps_[m].max()
            print(f"    {f0/1e3:.0f} kHz: {caida:.1f} dB")
            if caida < CAIDA_MIN:
                raise RuntimeError(
                    f"El tono de {f0/1e3:.0f} kHz solo cae {caida:.1f} dB al quitar la antena de TX "
                    f"(mínimo {CAIDA_MIN} dB). La señal no depende de la antena: revise que el puerto "
                    "quitado sea realmente TX, que el loopback sea 0, o reduzca G_TX / aumente la distancia.")
        input("Vuelva a conectar la antena de TX. Pulse Enter...")

    # ===== Etapa 3: barrido de un tono a la vez =====
    print("\nEtapa 3: barrido de tonos...")
    barrido = []
    for f0 in f_barrido:
        transmitir([f0])
        x, pico = capturar()
        y_hp, y_bp, y_ref = filtrar(x)
        e = nivel_tono(y_ref, f0)
        if e - piso_ruido(y_ref, [f0]) < 20:
            print(f"  AVISO: señal débil en {f0/1e3:.0f} kHz; la medición puede no ser válida.")
        barrido.append(dict(
            f=f0, entrada=e,
            g_hp=nivel_tono(y_hp, f0) - e, g_bp=nivel_tono(y_bp, f0) - e,
            piso_hp=piso_ruido(y_hp, [f0]) - e, piso_bp=piso_ruido(y_bp, [f0]) - e,
            sat=pico > 0.9))
        print(f"  {f0/1e3:7.0f} kHz  entrada {e:7.1f} dB")
finally:
    sdr.tx_destroy_buffer()              # detiene siempre el TX
    print("\nTX detenido.")

# ---------------- Resultados etapa 1 y 2 ----------------
f1, P_ref = espectro(x_ref[NT:])
f2, P_tx = espectro(x_tx[NT:])
fig, ax = plt.subplots(2, 1, figsize=(9, 6), sharex=True, sharey=True)
ax[0].plot(f1 / 1e3, P_ref)
ax[0].set_title("Referencia: sin transmisión (ambiente)")
ax[1].plot(f2 / 1e3, P_tx, color="tab:red")
ax[1].set_title("Con 3 tonos transmitidos por el aire")
for a in ax:
    a.set_ylabel("Magnitud (dB)")
    a.grid(True)
    for f0 in tonos:
        a.axvline(f0 / 1e3, color="gray", ls=":", lw=0.8)
ax[1].set_xlabel("Frecuencia (kHz)")
fig.tight_layout()
fig.savefig(RES / "semana3_referencia_vs_tx.png", dpi=200)

y_hp, y_bp, y_ref = filtrar(x_tx)

def comparar(x_antes, x_despues, titulo, archivo):
    fa, Pa = espectro(x_antes)
    fb, Pb = espectro(x_despues)
    lo = np.floor(min(Pa.min(), Pb.min()) / 10) * 10
    fig, ax = plt.subplots(2, 1, figsize=(9, 6), sharex=True, sharey=True)
    ax[0].plot(fa / 1e3, Pa)
    ax[0].set_title("Antes del filtrado (captura por el aire)")
    ax[1].plot(fb / 1e3, Pb, color="tab:red")
    ax[1].set_title("Después del filtrado: " + titulo)
    for a in ax:
        a.set_ylabel("Magnitud (dB)")
        a.set_ylim(max(lo, -130), 0)
        a.grid(True)
        for f0 in tonos:
            a.axvline(f0 / 1e3, color="gray", ls=":", lw=0.8)
    ax[1].set_xlabel("Frecuencia (kHz)")
    fig.tight_layout()
    fig.savefig(RES / archivo, dpi=200)

comparar(y_ref, y_hp, "paso alto (fc = 250 kHz)", "semana3_espectros_hp.png")
comparar(y_ref, y_bp, "paso banda (300-400 kHz)", "semana3_espectros_bp.png")

piso = piso_ruido(y_ref, tonos.keys())
print("\nETAPA 2: tres tonos por el aire")
print(f"Piso de ruido (mediana por bin): {piso:.1f} dB | sin TX: {piso_ruido(x_ref[NT:]):.1f} dB")
print(f"{'Tono (kHz)':>11} | {'Entrada (dB)':>12} | {'SNR (dB)':>8} | {'Paso alto (dB)':>14} | {'Paso banda (dB)':>15}")
print("-" * 74)
for f0 in tonos:
    e = nivel_tono(y_ref, f0)
    print(f"{f0/1e3:>11.0f} | {e:>12.2f} | {e - piso:>8.1f} | "
          f"{nivel_tono(y_hp, f0) - e:>14.2f} | {nivel_tono(y_bp, f0) - e:>15.2f}")

# ---------------- Resultados etapa 3 ----------------
fb = np.array([b["f"] for b in barrido])
g_hp = np.array([b["g_hp"] for b in barrido])
g_bp = np.array([b["g_bp"] for b in barrido])
# una medición está limitada por el ruido si queda a menos de 11 dB sobre su piso
lim_hp = np.array([b["g_hp"] < b["piso_hp"] + 11 for b in barrido])
lim_bp = np.array([b["g_bp"] < b["piso_bp"] + 11 for b in barrido])

print("\nETAPA 3: barrido de tonos (ganancia = nivel filtrado - nivel de entrada)")
print(f"{'f (kHz)':>8} | {'HP med.':>8} | {'HP teo.':>8} | {'BP med.':>8} | {'BP teo.':>8}")
print("-" * 52)
for i, b in enumerate(barrido):
    mh = "*" if lim_hp[i] else " "
    mb = "*" if lim_bp[i] else " "
    print(f"{b['f']/1e3:>8.0f} | {g_hp[i]:>7.2f}{mh} | {resp_teorica(h_hp, b['f']):>8.2f} | "
          f"{g_bp[i]:>7.2f}{mb} | {resp_teorica(h_bp, b['f']):>8.2f}")
print("* medición limitada por el ruido: la atenuación real es mayor o igual a la indicada.")

pb_hp = fb >= 350e3
pb_bp = (fb >= 300e3) & (fb <= 400e3)
sb_hp = (fb <= 150e3) & ~lim_hp
sb_bp = ((fb <= 200e3) | (fb >= 500e3))
print("\nRESUMEN")
print(f"Paso alto  | rizado en banda de paso (f >= 350 kHz): {np.ptp(g_hp[pb_hp]):.2f} dB")
print(f"Paso alto  | menor atenuación medida en rechazo (f <= 150 kHz): {g_hp[fb <= 150e3].max():.1f} dB")
print(f"Paso banda | variación en 300-400 kHz: {np.ptp(g_bp[pb_bp]):.2f} dB")
print(f"Paso banda | menor atenuación medida en rechazo (f <= 200 kHz o >= 500 kHz): {g_bp[sb_bp].max():.1f} dB")

fig, ax = plt.subplots(2, 1, figsize=(9, 8), sharex=True)
fx = np.linspace(1e3, 1.24e6, 2000)
for a, h, g, lim, nombre in [(ax[0], h_hp, g_hp, lim_hp, "Paso alto"),
                             (ax[1], h_bp, g_bp, lim_bp, "Paso banda")]:
    a.plot(fx / 1e3, [resp_teorica(h, f) for f in fx], color="gray", label="Teórica")
    a.plot(fb[~lim] / 1e3, g[~lim], "o", color="tab:red", label="Medida")
    a.plot(fb[lim] / 1e3, g[lim], "v", color="tab:orange", label="Limitada por ruido")
    a.set_ylabel("Ganancia (dB)")
    a.set_title(nombre)
    a.set_ylim(-100, 5)
    a.grid(True)
    a.legend()
ax[1].set_xlabel("Frecuencia (kHz)")
fig.tight_layout()
fig.savefig(RES / "semana3_barrido_ganancia.png", dpi=200)

plt.show()
