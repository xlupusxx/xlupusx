"""Gráficas del reporte a partir de resultados/ (correr después de comparar.py).

    python graficas.py
"""
import csv
from collections import defaultdict
from itertools import combinations, product

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import config as C

NOMBRE = {"clasificacion": "Clasificación", "autoencoder": "Autoencoder", "denoising": "Quitar ruido",
          "colorizacion": "Colorización", "rotacion": "Rotación", "contrastivo": "Contrastivo",
          "aleatoria": "Sin entrenar"}
ARQ = {"cnn": "CNN", "resnet": "ResNet", "vit": "ViT"}
COLOR = {"clasificacion": "#257de0", "autoencoder": "#f47230", "denoising": "#00b894",
         "colorizacion": "#f2a600", "rotacion": "#ee7fac", "contrastivo": "#008a17", "aleatoria": "#8c8c8c"}
CAPA = {"bloque1": "bloque 1", "bloque2": "bloque 2", "bloque3": "bloque 3", "bloque4": "bloque 4",
        "global": "global"}
# orden por familias: reconstruir píxeles, distinguir, sin entrenar
ORDEN = ["autoencoder", "denoising", "colorizacion", "clasificacion", "rotacion", "contrastivo", "aleatoria"]
TINTA, TINTA2, REJILLA = "#1f1f1f", "#6b6b6b", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": REJILLA, "axes.labelcolor": TINTA2,
                     "xtick.color": TINTA2, "ytick.color": TINTA2, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.dpi": 100, "savefig.dpi": 160,
                     "savefig.bbox": "tight"})
MAPA = "Blues"


class Datos:
    def __init__(self):
        d = np.load(C.RESULTADOS / "cka.npz")
        self.redes, self.capas = list(d["redes"]), list(d["capas"])
        self.pos = {(r, c): i for i, (r, c) in enumerate(product(self.redes, self.capas))}
        self.cka = d["cka"]
        self.grupos = defaultdict(list)  # (arq, objetivo) -> redes (una por semilla)
        for r in self.redes:
            a, o, _ = C.separar(r)
            self.grupos[(a, o)].append(r)
        self.arqs = [a for a in C.ARQUITECTURAS if any(k[0] == a for k in self.grupos)]
        self.objetivos = [o for o in ORDEN if any(k[1] == o for k in self.grupos)]

    def val(self, ra, ca, rb, cb):
        return self.cka[self.pos[(ra, ca)], self.pos[(rb, cb)]]

    def media(self, ga, gb, ca, cb=None):
        """CKA medio entre las redes del grupo ga=(arq, obj) y las del gb. Si son el mismo grupo, solo
        pares de semillas distintas: la línea base de mismo objetivo y arquitectura, otra inicialización."""
        cb = cb or ca
        pares = [(x, y) for x in self.grupos.get(ga, []) for y in self.grupos.get(gb, []) if x != y]
        if ga == gb:
            pares = [(x, y) for x, y in pares if x < y]
        return np.mean([self.val(x, ca, y, cb) for x, y in pares]) if pares else np.nan


def mapa(ax, m, filas, cols, titulo, anotar=True, letra=8):
    im = ax.imshow(m, cmap=MAPA, vmin=0, vmax=1)
    ax.set_xticks(range(len(cols)), cols, rotation=45, ha="right")
    ax.set_yticks(range(len(filas)), filas)
    ax.set_title(titulo, color=TINTA, fontsize=11, loc="left")
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    if anotar:
        for i in range(m.shape[0]):
            for j in range(m.shape[1]):
                if not np.isnan(m[i, j]):
                    ax.text(j, i, f"{m[i, j]:.2f}", ha="center", va="center", fontsize=letra,
                            color="white" if m[i, j] > 0.6 else TINTA)
    return im


def fig_objetivo_vs_objetivo(D, arq):
    fig, ejes = plt.subplots(1, len(D.capas), figsize=(4.2 * len(D.capas), 4.6))
    nombres = [NOMBRE[o] for o in D.objetivos]
    for ax, c in zip(ejes, D.capas):
        m = np.array([[D.media((arq, a), (arq, b), c) for b in D.objetivos] for a in D.objetivos])
        im = mapa(ax, m, nombres if c == D.capas[0] else [""] * len(nombres), nombres, CAPA[c])
    fig.colorbar(im, ax=ejes, shrink=0.7, label="CKA (1 = misma representación)")
    fig.suptitle(f"{ARQ[arq]}: parecido entre objetivos en la misma capa\n"
                 "Diagonal: mismo objetivo con otra semilla", x=0.01, ha="left", color=TINTA, fontsize=12)
    fig.savefig(C.FIGS / f"1_objetivo_vs_objetivo_{arq}.png")
    plt.close(fig)


def fig_capa_vs_capa(D, arq, ref="clasificacion"):
    columnas = 4
    filas = int(np.ceil(len(D.objetivos) / columnas))
    fig, ejes = plt.subplots(filas, columnas, figsize=(3.6 * columnas, 3.6 * filas))
    ejes = ejes.ravel()
    nombres = [CAPA[c] for c in D.capas]
    for k, (ax, o) in enumerate(zip(ejes, D.objetivos)):
        m = np.array([[D.media((arq, o), (arq, ref), ca, cb) for cb in D.capas] for ca in D.capas])
        titulo = f"{NOMBRE[o]} (otra semilla)" if o == ref else NOMBRE[o]
        im = mapa(ax, m, nombres if k % columnas == 0 else [""] * len(nombres), nombres, titulo)
    for ax in ejes[len(D.objetivos):]:
        ax.axis("off")
    fig.colorbar(im, ax=ejes.tolist(), shrink=0.6, label="CKA")
    fig.suptitle(f"{ARQ[arq]}, capa contra capa: filas = capas de la red del título; columnas = capas de la red "
                 f"de {NOMBRE[ref].lower()}", x=0.01, ha="left", color=TINTA, fontsize=12)
    fig.savefig(C.FIGS / f"2_capa_vs_capa_{arq}.png")
    plt.close(fig)


def serie(ax, x, datos, color, nombre):
    med = np.array([np.nanmean(d) if len(d) else np.nan for d in datos])
    lo = np.array([np.nanmin(d) if len(d) else np.nan for d in datos])
    hi = np.array([np.nanmax(d) if len(d) else np.nan for d in datos])
    ax.fill_between(x, lo, hi, color=color, alpha=0.12, linewidth=0)
    ax.plot(x, med, color=color, lw=2, marker="o", ms=8, mec="white", mew=2, label=nombre)


def fig_por_capa(D):
    fig, ejes = plt.subplots(1, len(D.arqs), figsize=(5.2 * len(D.arqs), 4.4), sharey=True, squeeze=False)
    ejes = ejes[0]
    x = np.arange(len(D.capas))
    entrenados = [o for o in D.objetivos if o != C.ALEATORIA]
    for ax, arq in zip(ejes, D.arqs):
        misma = [[D.media((arq, o), (arq, o), c) for o in entrenados] for c in D.capas]
        distinta = [[D.media((arq, a), (arq, b), c) for a, b in combinations(entrenados, 2)] for c in D.capas]
        aleat = [[D.media((arq, o), (arq, C.ALEATORIA), c) for o in entrenados] for c in D.capas]
        serie(ax, x, misma, "#257de0", "Mismo objetivo, otra semilla")
        serie(ax, x, distinta, "#f47230", "Objetivos distintos")
        serie(ax, x, aleat, "#8c8c8c", "Entrenada vs. sin entrenar")
        ax.set_xticks(x, [CAPA[c] for c in D.capas])
        ax.set_ylim(0, 1.02)
        ax.grid(axis="y", color=REJILLA)
        ax.set_title(ARQ[arq], loc="left", color=TINTA, fontsize=11)
    ejes[0].set_ylabel("CKA medio (franja: mínimo a máximo)")
    ejes[0].legend(frameon=False, loc="lower left", labelcolor=TINTA)
    fig.suptitle("Parecido capa a capa dentro de cada arquitectura", x=0.01, ha="left", color=TINTA, fontsize=12)
    fig.savefig(C.FIGS / "3_parecido_por_capa.png")
    plt.close(fig)


def fig_sonda(D):
    acc = defaultdict(list)
    for f in csv.DictReader(open(C.RESULTADOS / "sonda_lineal.csv")):
        acc[(f["arquitectura"], f["objetivo"], f["capa"])].append(float(f["precision"]))
    fig, ejes = plt.subplots(1, len(D.arqs), figsize=(5.2 * len(D.arqs), 4.4), sharey=True, squeeze=False)
    ejes = ejes[0]
    x = np.arange(len(C.CAPAS))
    for ax, arq in zip(ejes, D.arqs):
        for o in D.objetivos:
            if (arq, o, "global") not in acc:
                continue
            y = [np.mean(acc[(arq, o, c)]) for c in C.CAPAS]
            ax.plot(x, y, color=COLOR[o], lw=2, marker="o", ms=7, mec="white", mew=2,
                    ls="--" if o == C.ALEATORIA else "-", label=NOMBRE[o])
        azar = 1 / C.N_CLASES
        ax.axhline(azar, color=TINTA2, lw=1, ls=":")
        ax.text(0, azar + 0.01, f"azar ({100 * azar:.1f} %)".replace(".0 %", " %"), color=TINTA2, fontsize=8)
        ax.set_xticks(x, [CAPA[c] for c in C.CAPAS])
        ax.set_ylim(0, 1)
        ax.grid(axis="y", color=REJILLA)
        ax.set_title(ARQ[arq], loc="left", color=TINTA, fontsize=11)
    ejes[0].set_ylabel(f"precisión de una sonda lineal ({C.N_CLASES} clases)")
    ejes[-1].legend(frameon=False, loc="center left", bbox_to_anchor=(1.01, 0.5), labelcolor=TINTA)
    fig.suptitle("¿Cuánto de la clase del objeto se puede leer en cada capa?", x=0.01, ha="left",
                 color=TINTA, fontsize=12)
    fig.savefig(C.FIGS / "4_sonda_lineal.png")
    plt.close(fig)


def fig_arbol(D, capa="global"):
    from scipy.cluster.hierarchy import dendrogram, linkage
    from scipy.spatial.distance import squareform
    redes = [r for r in D.redes if C.separar(r)[2] == C.SEMILLAS[0]]
    d = np.array([[1 - D.val(a, capa, b, capa) if a != b else 0 for b in redes] for a in redes])
    d = np.clip(np.nan_to_num((d + d.T) / 2, nan=1.0), 0, None)
    z = linkage(squareform(d, checks=False), "average")
    fig, ax = plt.subplots(figsize=(8, 0.32 * len(redes) + 1.5))
    etiquetas = [f"{ARQ[C.separar(r)[0]]} · {NOMBRE[C.separar(r)[1]]}" for r in redes]
    dendrogram(z, labels=etiquetas, orientation="right", ax=ax, color_threshold=0,
               above_threshold_color=TINTA2)
    for t in ax.get_yticklabels():
        t.set_color(COLOR[C.separar(redes[etiquetas.index(t.get_text())])[1]])
    ax.set_xlabel(f"distancia = 1 − CKA (capa {CAPA[capa]})")
    ax.grid(axis="x", color=REJILLA)
    ax.set_title(f"Árbol de parecido entre redes (semilla {C.SEMILLAS[0]}, última capa); color = objetivo",
                 loc="left", color=TINTA, fontsize=12)
    fig.savefig(C.FIGS / "5_arbol_redes.png")
    plt.close(fig)


def fig_entre_arquitecturas(D):
    pares = list(combinations(D.arqs, 2))
    if not pares:
        return
    fig, ejes = plt.subplots(1, len(pares), figsize=(4.4 * len(pares), 4.6), squeeze=False)
    ejes = ejes[0]
    nombres = [NOMBRE[o] for o in D.objetivos]
    for k, (ax, (a, b)) in enumerate(zip(ejes, pares)):
        m = np.array([[D.media((a, o), (b, o), c) for c in D.capas] for o in D.objetivos])
        im = mapa(ax, m, nombres if k == 0 else [""] * len(nombres), [CAPA[c] for c in D.capas],
                  f"{ARQ[a]} vs. {ARQ[b]}")
    fig.colorbar(im, ax=ejes.tolist(), shrink=0.7, label="CKA")
    fig.suptitle("Mismo objetivo, arquitectura distinta (capas a la misma profundidad relativa)",
                 x=0.01, ha="left", color=TINTA, fontsize=12)
    fig.savefig(C.FIGS / "6_entre_arquitecturas.png")
    plt.close(fig)


def fig_objetivo_o_arquitectura(D, capa="global"):
    grupos = [(a, o) for o in D.objetivos for a in D.arqs if (a, o) in D.grupos]
    m = np.array([[D.media(g, h, capa) for h in grupos] for g in grupos])
    etiquetas = [f"{NOMBRE[o]} · {ARQ[a]}" for a, o in grupos]
    lado = 0.42 * len(grupos) + 2
    fig, ax = plt.subplots(figsize=(lado + 1, lado))
    im = mapa(ax, m, etiquetas, etiquetas, "", letra=6)
    for t in ax.get_yticklabels() + ax.get_xticklabels():
        t.set_color(COLOR[grupos[etiquetas.index(t.get_text())][1]])
    n = len(D.arqs)
    for i in range(1, len(D.objetivos)):
        ax.axhline(i * n - 0.5, color="white", lw=2)
        ax.axvline(i * n - 0.5, color="white", lw=2)
    fig.colorbar(im, ax=ax, shrink=0.6, label="CKA")
    ax.set_title(f"¿Pesa más el objetivo o la arquitectura? (capa {CAPA[capa]})\n"
                 "Cuadros: un objetivo en las tres arquitecturas. Diagonal: otra semilla.",
                 loc="left", color=TINTA, fontsize=12)
    fig.savefig(C.FIGS / "7_objetivo_o_arquitectura.png")
    plt.close(fig)


def resumen(D):
    """Las cuatro comparaciones que responden la pregunta, por capa."""
    entrenados = [g for g in D.grupos if g[1] != C.ALEATORIA]
    claves = ["Mismo objetivo, misma arquitectura (otra semilla)", "Mismo objetivo, otra arquitectura",
              "Otro objetivo, misma arquitectura", "Otro objetivo, otra arquitectura"]
    tipos = {k: [] for k in claves}
    for c in D.capas:
        fila = [[] for _ in claves]
        for g in entrenados:
            fila[0].append(D.media(g, g, c))
        for g, h in combinations(entrenados, 2):
            if g[1] == h[1]:
                i = 1
            else:
                i = 2 if g[0] == h[0] else 3
            fila[i].append(D.media(g, h, c))
        for k, f in zip(claves, fila):
            tipos[k].append(f)
    return tipos


def fig_resumen(D, tipos):
    fig, ax = plt.subplots(figsize=(8, 4.8))
    x = np.arange(len(D.capas))
    for (nombre, datos), color in zip(tipos.items(), ["#257de0", "#00b894", "#f47230", "#6a4ce2"]):
        if any(len(d) for d in datos):
            serie(ax, x, datos, color, nombre)
    ax.set_xticks(x, [CAPA[c] for c in D.capas])
    ax.set_ylim(0, 1.02)
    ax.set_ylabel("CKA medio (franja: mínimo a máximo)")
    ax.grid(axis="y", color=REJILLA)
    ax.legend(frameon=False, loc="lower left", labelcolor=TINTA, fontsize=9)
    ax.set_title("¿Qué separa más a dos redes: el objetivo o la arquitectura?", loc="left", color=TINTA,
                 fontsize=12)
    fig.savefig(C.FIGS / "8_resumen.png")
    plt.close(fig)
    with open(C.RESULTADOS / "resumen.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["comparacion"] + D.capas)
        for nombre, datos in tipos.items():
            w.writerow([nombre] + [round(float(np.nanmean(d)), 4) if len(d) else "" for d in datos])


def main():
    C.FIGS.mkdir(exist_ok=True)
    for viejo in C.FIGS.glob("[1-8]_*.png"):  # quita figuras con nombres de corridas anteriores
        viejo.unlink()
    D = Datos()
    for arq in D.arqs:
        fig_objetivo_vs_objetivo(D, arq)
        fig_capa_vs_capa(D, arq)
    fig_por_capa(D)
    fig_sonda(D)
    fig_arbol(D)
    fig_entre_arquitecturas(D)
    fig_objetivo_o_arquitectura(D)
    fig_resumen(D, resumen(D))
    print("Gráficas en", C.FIGS)


if __name__ == "__main__":
    main()
