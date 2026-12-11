"""Gráficas del reporte a partir de resultados/ (correr después de comparar.py).

    python graficas.py
"""
import csv
from collections import defaultdict
from itertools import product

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import config as C

NOMBRE = {"clasificacion": "Clasificación", "autoencoder": "Autoencoder", "denoising": "Quitar ruido",
          "colorizacion": "Colorización", "rotacion": "Rotación", "contrastivo": "Contrastivo",
          "aleatoria": "Sin entrenar"}
COLOR = {"clasificacion": "#257de0", "autoencoder": "#f47230", "denoising": "#00b894",
         "colorizacion": "#f2a600", "rotacion": "#ee7fac", "contrastivo": "#008a17", "aleatoria": "#8c8c8c"}
CAPA = {"bloque1": "bloque 1", "bloque2": "bloque 2", "bloque3": "bloque 3", "bloque4": "bloque 4",
        "global": "global"}
TINTA, TINTA2, REJILLA = "#1f1f1f", "#6b6b6b", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": REJILLA, "axes.labelcolor": TINTA2,
                     "xtick.color": TINTA2, "ytick.color": TINTA2, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.dpi": 100, "savefig.dpi": 160,
                     "savefig.bbox": "tight"})
MAPA = "Blues"


def cargar():
    d = np.load(C.RESULTADOS / "cka.npz")
    redes, capas = list(d["redes"]), list(d["capas"])
    pos = {(r, c): i for i, (r, c) in enumerate(product(redes, capas))}
    cka = d["cka"]

    def val(ra, ca, rb, cb):
        return cka[pos[(ra, ca)], pos[(rb, cb)]]
    objetivos = [o for o in C.OBJETIVOS + [C.ALEATORIA] if any(C.separar(r)[0] == o for r in redes)]
    por_obj = defaultdict(list)
    for r in redes:
        por_obj[C.separar(r)[0]].append(r)
    return redes, capas, objetivos, por_obj, val


def promedio_objetivos(a, b, capa_a, capa_b, por_obj, val):
    """CKA medio entre redes del objetivo a y del b. Si a == b, solo pares de semillas distintas
    (la línea base: mismo objetivo, otra inicialización)."""
    pares = [(x, y) for x in por_obj[a] for y in por_obj[b] if x != y]
    if a == b:
        pares = [(x, y) for x, y in pares if x < y]
    return np.mean([val(x, capa_a, y, capa_b) for x, y in pares]) if pares else np.nan


def mapa(ax, m, filas, cols, titulo, vmin=0, vmax=1):
    im = ax.imshow(m, cmap=MAPA, vmin=vmin, vmax=vmax)
    ax.set_xticks(range(len(cols)), cols, rotation=45, ha="right")
    ax.set_yticks(range(len(filas)), filas)
    ax.set_title(titulo, color=TINTA, fontsize=11, loc="left")
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            if not np.isnan(m[i, j]):
                ax.text(j, i, f"{m[i, j]:.2f}", ha="center", va="center", fontsize=8,
                        color="white" if m[i, j] > 0.6 else TINTA)
    return im


def fig_objetivo_vs_objetivo(capas, objetivos, por_obj, val):
    fig, ejes = plt.subplots(1, len(capas), figsize=(4.2 * len(capas), 4.6))
    nombres = [NOMBRE[o] for o in objetivos]
    for ax, c in zip(ejes, capas):
        m = np.array([[promedio_objetivos(a, b, c, c, por_obj, val) for b in objetivos] for a in objetivos])
        im = mapa(ax, m, nombres if c == capas[0] else [""] * len(nombres), nombres, CAPA[c])
    fig.colorbar(im, ax=ejes, shrink=0.7, label="CKA (1 = misma representación)")
    fig.suptitle("¿Qué tanto se parecen las redes entrenadas con objetivos distintos? (misma capa)\n"
                 "Diagonal: mismo objetivo con otra semilla, el techo de parecido esperable",
                 x=0.01, ha="left", color=TINTA, fontsize=12)
    fig.savefig(C.FIGS / "1_objetivo_vs_objetivo.png")
    plt.close(fig)


def fig_capa_vs_capa(capas, objetivos, por_obj, val, ref="clasificacion"):
    otros = [o for o in objetivos]
    columnas = 4
    filas = int(np.ceil(len(otros) / columnas))
    fig, ejes = plt.subplots(filas, columnas, figsize=(3.6 * columnas, 3.6 * filas))
    ejes = ejes.ravel()
    nombres = [CAPA[c] for c in capas]
    for k, (ax, o) in enumerate(zip(ejes, otros)):
        m = np.array([[promedio_objetivos(o, ref, ca, cb, por_obj, val) for cb in capas] for ca in capas])
        titulo = f"{NOMBRE[o]} (otra semilla)" if o == ref else NOMBRE[o]
        im = mapa(ax, m, nombres if k % columnas == 0 else [""] * len(nombres), nombres, titulo)
    for ax in ejes[len(otros):]:
        ax.axis("off")
    fig.colorbar(im, ax=ejes.tolist(), shrink=0.6, label="CKA")
    fig.suptitle(f"Capa contra capa: filas = capas de la red del título; columnas = capas de la red de "
                 f"{NOMBRE[ref].lower()}",
                 x=0.01, ha="left", color=TINTA, fontsize=12)
    fig.savefig(C.FIGS / "2_capa_vs_capa.png")
    plt.close(fig)


def fig_por_capa(capas, objetivos, por_obj, val):
    entrenados = [o for o in objetivos if o != C.ALEATORIA]
    misma, distinta, aleat = [], [], []
    for c in capas:
        misma.append([promedio_objetivos(o, o, c, c, por_obj, val) for o in entrenados])
        distinta.append([promedio_objetivos(a, b, c, c, por_obj, val)
                         for i, a in enumerate(entrenados) for b in entrenados[i + 1:]])
        if C.ALEATORIA in objetivos:
            aleat.append([promedio_objetivos(o, C.ALEATORIA, c, c, por_obj, val) for o in entrenados])
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    x = np.arange(len(capas))
    series = [("Mismo objetivo, otra semilla", misma, "#257de0"),
              ("Objetivos distintos", distinta, "#f47230")]
    if aleat:
        series.append(("Entrenada vs. sin entrenar", aleat, "#8c8c8c"))
    for nombre, datos, color in series:
        med = np.array([np.nanmean(d) for d in datos])
        lo = np.array([np.nanmin(d) for d in datos])
        hi = np.array([np.nanmax(d) for d in datos])
        ax.fill_between(x, lo, hi, color=color, alpha=0.12, linewidth=0)
        ax.plot(x, med, color=color, lw=2, marker="o", ms=8, mec="white", mew=2, label=nombre)
    ax.legend(frameon=False, loc="upper right", labelcolor=TINTA)
    ax.set_xticks(x, [CAPA[c] for c in capas])
    ax.set_ylim(0, 1.02)
    ax.set_ylabel("CKA medio (franja: mínimo a máximo)")
    ax.grid(axis="y", color=REJILLA)
    ax.set_title("Parecido capa a capa: mismo objetivo frente a objetivos distintos", loc="left", color=TINTA, fontsize=12)
    fig.savefig(C.FIGS / "3_parecido_por_capa.png")
    plt.close(fig)


def fig_sonda():
    filas = list(csv.DictReader(open(C.RESULTADOS / "sonda_lineal.csv")))
    acc = defaultdict(list)
    for f in filas:
        acc[(f["objetivo"], f["capa"])].append(float(f["precision"]))
    objetivos = [o for o in C.OBJETIVOS + [C.ALEATORIA] if (o, "global") in acc]
    fig, ax = plt.subplots(figsize=(8, 4.8))
    x = np.arange(len(C.CAPAS))
    for o in objetivos:
        y = [np.mean(acc[(o, c)]) for c in C.CAPAS]
        ax.plot(x, y, color=COLOR[o], lw=2, marker="o", ms=8, mec="white", mew=2,
                ls="--" if o == C.ALEATORIA else "-", label=NOMBRE[o])
    ax.legend(frameon=False, loc="center left", bbox_to_anchor=(1.01, 0.5), labelcolor=TINTA)
    ax.axhline(0.1, color=TINTA2, lw=1, ls=":")
    ax.text(0, 0.11, "azar (10 %)", color=TINTA2, fontsize=8)
    ax.set_xticks(x, [CAPA[c] for c in C.CAPAS])
    ax.set_ylim(0, 1)
    ax.set_ylabel("precisión de una sonda lineal (clase CIFAR-10)")
    ax.grid(axis="y", color=REJILLA)
    ax.set_title("¿Cuánto de la clase del objeto se puede leer en cada capa?", loc="left",
                 color=TINTA, fontsize=12)
    fig.savefig(C.FIGS / "4_sonda_lineal.png")
    plt.close(fig)


def fig_arbol(redes, val, capa="global"):
    from scipy.cluster.hierarchy import dendrogram, linkage
    from scipy.spatial.distance import squareform
    d = np.array([[1 - val(a, capa, b, capa) if a != b else 0 for b in redes] for a in redes])
    d = np.clip((d + d.T) / 2, 0, None)
    z = linkage(squareform(d, checks=False), "average")
    fig, ax = plt.subplots(figsize=(8, 5))
    etiquetas = [f"{NOMBRE[C.separar(r)[0]]} s{C.separar(r)[1]}" for r in redes]
    dendrogram(z, labels=etiquetas, orientation="right", ax=ax, color_threshold=0,
               above_threshold_color=TINTA2)
    for t in ax.get_yticklabels():
        t.set_color(COLOR[C.separar(redes[etiquetas.index(t.get_text())])[0]])
    ax.set_xlabel(f"distancia = 1 − CKA (capa {CAPA[capa]})")
    ax.grid(axis="x", color=REJILLA)
    ax.set_title("Árbol de parecido entre las redes (última capa)", loc="left", color=TINTA, fontsize=12)
    fig.savefig(C.FIGS / "5_arbol_redes.png")
    plt.close(fig)


def main():
    C.FIGS.mkdir(exist_ok=True)
    redes, capas, objetivos, por_obj, val = cargar()
    fig_objetivo_vs_objetivo(capas, objetivos, por_obj, val)
    fig_capa_vs_capa(capas, objetivos, por_obj, val)
    fig_por_capa(capas, objetivos, por_obj, val)
    fig_sonda()
    fig_arbol(redes, val)
    print("Gráficas en", C.FIGS)


if __name__ == "__main__":
    main()
