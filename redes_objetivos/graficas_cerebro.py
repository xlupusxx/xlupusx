"""Gráficas de redes vs. cerebro a partir de resultados/cerebro.csv (correr después de comparar_cerebro.py).

    python graficas_cerebro.py
"""
import csv
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import config as C
from graficas import ARQ, CAPA, COLOR, NOMBRE, ORDEN, REJILLA, TINTA, TINTA2, mapa

AREA = {"LGd": "LGN (tálamo)", "VISp": "V1", "VISl": "LM", "VISrl": "RL", "VISal": "AL", "VISpm": "PM",
        "VISam": "AM", "V4": "V4", "IT": "IT"}
FUENTE = {"raton": "Ratón", "mono": "Mono"}


def cargar(medida):
    filas = list(csv.DictReader(open(C.RESULTADOS / "cerebro.csv")))
    v = defaultdict(list)  # (fuente, area, arq, objetivo, capa) -> valores por semilla
    for f in filas:
        v[(f["fuente"], f["area"], f["arquitectura"], f["objetivo"], f["capa"])].append(float(f[medida]))
    columnas = list(dict.fromkeys((f["fuente"], f["area"]) for f in filas))
    arqs = [a for a in C.ARQUITECTURAS if any(f["arquitectura"] == a for f in filas)]
    objetivos = [o for o in ORDEN if any(f["objetivo"] == o for f in filas)]
    return v, columnas, arqs, objetivos


def mejor_capa(v, fuente, area, arq, obj):
    """Puntaje de la mejor capa (promedio de semillas) y cuál es."""
    medias = {c: np.mean(v[(fuente, area, arq, obj, c)]) for c in C.CAPAS if (fuente, area, arq, obj, c) in v}
    if not medias:
        return np.nan, None
    c = max(medias, key=medias.get)
    return medias[c], c


def fig_mejor_capa(v, columnas, arqs, objetivos, medida):
    fig, ejes = plt.subplots(1, len(arqs), figsize=(0.75 * len(columnas) * len(arqs) + 3, 4.8), squeeze=False)
    ejes = ejes[0]
    etiquetas = [f"{FUENTE[f]} {AREA.get(a, a)}" for f, a in columnas]
    for k, (ax, arq) in enumerate(zip(ejes, arqs)):
        m = np.array([[mejor_capa(v, f, a, arq, o)[0] for f, a in columnas] for o in objetivos])
        im = mapa(ax, m, [NOMBRE[o] for o in objetivos] if k == 0 else [""] * len(objetivos), etiquetas, ARQ[arq])
    fig.colorbar(im, ax=ejes.tolist(), shrink=0.7, label=f"{medida.split('_')[0].upper()} / techo de ruido")
    fig.suptitle("¿Qué objetivo produce la red más parecida a cada área del cerebro? (mejor capa de cada red)",
                 x=0.01, ha="left", color=TINTA, fontsize=12)
    fig.savefig(C.FIGS / f"9_cerebro_mejor_capa_{medida.split('_')[0]}.png")
    plt.close(fig)


def fig_perfil(v, columnas, arqs, objetivos):
    """Para cada área, el parecido por capa de cada objetivo (promedio de arquitecturas y semillas)."""
    n = len(columnas)
    cols = min(n, 5)
    filas = int(np.ceil(n / cols))
    fig, ejes = plt.subplots(filas, cols, figsize=(3.4 * cols, 3.0 * filas), sharey=True, squeeze=False)
    ejes = ejes.ravel()
    x = np.arange(len(C.CAPAS))
    for ax, (f, a) in zip(ejes, columnas):
        for o in objetivos:
            y = [np.mean([np.mean(v[(f, a, arq, o, c)]) for arq in arqs if (f, a, arq, o, c) in v]) for c in C.CAPAS]
            ax.plot(x, y, color=COLOR[o], lw=1.8, marker="o", ms=5, ls="--" if o == C.ALEATORIA else "-",
                    label=NOMBRE[o])
        ax.set_title(f"{FUENTE[f]} · {AREA.get(a, a)}", loc="left", color=TINTA, fontsize=10)
        ax.set_xticks(x, ["1", "2", "3", "4", "g"])
        ax.grid(axis="y", color=REJILLA)
    for ax in ejes[n:]:
        ax.axis("off")
    ejes[0].set_ylabel("RSA / techo")
    ejes[0].legend(frameon=False, fontsize=7, loc="upper left", labelcolor=TINTA)
    fig.suptitle("¿En qué capa de las redes aparece cada área? (eje x: bloque 1 a 4 y global)", x=0.01, ha="left",
                 color=TINTA, fontsize=12)
    fig.savefig(C.FIGS / "10_cerebro_por_capa.png")
    plt.close(fig)


def fig_jerarquia(v, columnas, arqs, objetivos):
    """Profundidad relativa de la capa que mejor coincide con cada área, para las redes entrenadas."""
    prof = {c: i / (len(C.CAPAS) - 1) for i, c in enumerate(C.CAPAS)}
    fig, ax = plt.subplots(figsize=(1.0 * len(columnas) + 2, 4.2))
    entrenados = [o for o in objetivos if o != C.ALEATORIA]
    for k, (f, a) in enumerate(columnas):
        for j, o in enumerate(entrenados):
            for i, arq in enumerate(arqs):
                c = mejor_capa(v, f, a, arq, o)[1]
                if c:
                    ax.scatter(k + (j - len(entrenados) / 2) * 0.1 + i * 0.03, prof[c] + (i - 1) * 0.02,
                               color=COLOR[o], s=22, edgecolor="white", linewidth=0.5,
                               label=NOMBRE[o] if k == 0 and i == 0 else None)
    ax.set_xticks(range(len(columnas)), [f"{FUENTE[f]}\n{AREA.get(a, a)}" for f, a in columnas], fontsize=8)
    ax.set_yticks([prof[c] for c in C.CAPAS], [CAPA[c] for c in C.CAPAS])
    ax.grid(axis="y", color=REJILLA)
    ax.legend(frameon=False, fontsize=8, loc="center left", bbox_to_anchor=(1.01, 0.5), labelcolor=TINTA)
    ax.set_title("Capa de la red que mejor coincide con cada área (un punto por arquitectura)", loc="left",
                 color=TINTA, fontsize=12)
    fig.savefig(C.FIGS / "11_cerebro_jerarquia.png")
    plt.close(fig)


def main():
    C.FIGS.mkdir(exist_ok=True)
    for medida in ("rsa_norm", "cka_norm"):
        v, columnas, arqs, objetivos = cargar(medida)
        fig_mejor_capa(v, columnas, arqs, objetivos, medida)
    v, columnas, arqs, objetivos = cargar("rsa_norm")
    fig_perfil(v, columnas, arqs, objetivos)
    fig_jerarquia(v, columnas, arqs, objetivos)
    print("Gráficas en", C.FIGS)


if __name__ == "__main__":
    main()
