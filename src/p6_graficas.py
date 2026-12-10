"""Paso 6 · Gráficas finales.

Entradas: data/textos.parquet (paso 4), data/similitud*.csv y data/parecido_contigo_ic.csv (paso 5)
Salidas:  figs/temas_por_autor.png   tabla autor × tema (conteos; color = proporción del autor)
          figs/temas_barras.png      un panel por tema, una barra por autor
          figs/similitud.png         matriz de parecido combinado + parecido contigo por componente
          figs/temas_apilado.png/.html   una barra por tema, segmentada por autor, con sus conteos
          figs/similitud_por_tema.html   tabla de parecido entre autores; menú para elegir el tema
          figs/parecido_contigo_por_tema.png   tu fila de esas tablas: autor × tema (en gris lo que no
                                               se distingue del azar: su intervalo del 95% cruza el 0)
          figs/mapa_red.png          el mapa de la red no supervisada (modo "red" del paso 4): tus temas como
                                     regiones, tus textos como puntos y cada autor donde cae su centro
          data/temas_por_autor.csv
"""
import math
import textwrap
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from scipy.cluster.hierarchy import leaves_list, linkage
from catalogo import AUTORES
from config import DATA, FIGS, MIN_TEXTOS_TEMA, PESO_FORMA
from utiles import lista_temas, AQUA, AZUL, DIVERGENTE, GRIS, NARANJA, SECUENCIAL, TINTA, TINTA2, estilo, rampa

TEMAS = lista_temas()

plt = estilo()
df = pd.read_parquet(DATA / "textos.parquet")
leer = lambda n: pd.read_csv(DATA / f"{n}.csv", index_col=0)
M, Mc, Mf = leer("similitud"), leer("similitud_contenido"), leer("similitud_forma")
ic = pd.read_csv(DATA / "parecido_contigo_ic.csv")
temas = list(TEMAS)
autores = ["Lupus"] + M["Lupus"].drop("Lupus").sort_values(ascending=False).index.tolist()

# ---------- 1. tabla autor × tema ----------
tabla = pd.crosstab(df["fuente"], df["tema"]).reindex(index=autores, columns=temas, fill_value=0)
tabla["total"] = tabla.sum(axis=1)
tabla.to_csv(DATA / "temas_por_autor.csv")
prop = tabla[temas].div(tabla["total"], axis=0).to_numpy()
fig, ax = plt.subplots(figsize=(13, 7.2))
ax.imshow(prop, cmap=rampa(SECUENCIAL), aspect="auto", vmin=0)
for (i, j), v in np.ndenumerate(tabla[temas].to_numpy()):
    if v:
        ax.text(j, i, v, ha="center", va="center", fontsize=8, color="white" if prop[i, j] > prop.max() * 0.6 else TINTA)
ax.set_xticks(range(len(temas)), [textwrap.fill(t, 12) for t in temas], fontsize=8)
ax.set_yticks(range(len(autores)), [f"{a}  (n={tabla.at[a, 'total']})" for a in autores])
ax.get_yticklabels()[0].set_fontweight("bold")
ax.grid(False); ax.tick_params(length=0); [s.set_visible(False) for s in ax.spines.values()]
ax.set_title("Cuántos textos de cada tema tiene cada autor · color = proporción dentro del autor", fontsize=11)
fig.tight_layout(); fig.savefig(FIGS / "temas_por_autor.png")

# ---------- 2. barras: un panel por tema ----------
filas_panel = math.ceil(len(temas) / 5)
fig, axes = plt.subplots(filas_panel, 5, figsize=(15, 3.4 * filas_panel), sharey=True)
y = np.arange(len(autores))
for ax, t in zip(axes.flat, temas):
    v = tabla.loc[autores, t].to_numpy()
    ax.barh(y, v, height=0.7, color=[AZUL if a == "Lupus" else GRIS for a in autores])
    for yi, vi in zip(y[v > 0], v[v > 0]):
        ax.text(vi + 0.3, yi, vi, va="center", fontsize=7, color=TINTA2)
    ax.set_title(t, fontsize=9.5); ax.set_yticks(y, autores, fontsize=7.5); ax.grid(axis="y", visible=False)
axes.flat[0].invert_yaxis()
[ax.axis("off") for ax in list(axes.flat)[len(temas):]]
fig.suptitle(f"Textos por tema y autor (tú en azul: {tabla.at['Lupus', 'total']} textos; "
             f"cada autor ~{int(tabla['total'][1:].median())} fragmentos)", x=0.01, ha="left", fontsize=12)
fig.tight_layout(); fig.savefig(FIGS / "temas_barras.png")

# ---------- 3. parecido entre autores ----------
orden = M.index[leaves_list(linkage(1 - M.to_numpy()[np.triu_indices(len(M), 1)], "average"))].tolist()
Mo = M.loc[orden, orden]
fig, (ax, ax2) = plt.subplots(1, 2, figsize=(16, 7.5), gridspec_kw={"width_ratios": [2.1, 1.2]})
im = ax.imshow(Mo.to_numpy(), cmap=rampa(DIVERGENTE), vmin=-1, vmax=1)
for (i, j), v in np.ndenumerate(Mo.to_numpy()):
    if i != j:
        ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6.5, color="white" if abs(v) > 0.6 else TINTA)
ax.set_xticks(range(len(orden)), orden, rotation=60, ha="right"); ax.set_yticks(range(len(orden)), orden)
for lab in ax.get_xticklabels() + ax.get_yticklabels():
    if lab.get_text() == "Lupus":
        lab.set_color(AZUL); lab.set_fontweight("bold")
ax.grid(False); ax.tick_params(length=0)
fig.colorbar(im, ax=ax, shrink=0.7, label="parecido")
ic_todos = ic[ic["tema"] == "Todos los temas"].set_index("autor")
ax.set_title(f"Quién se parece a quién · {PESO_FORMA:.0%} forma + {1 - PESO_FORMA:.0%} contenido", fontsize=11)
otros = autores[1:]
for k, (nombre, matriz, color) in enumerate([("contenido", Mc, AZUL), ("forma", Mf, NARANJA), ("combinado", M, AQUA)]):
    ax2.barh(np.arange(len(otros)) + (k - 1) * 0.26, matriz.loc[otros, "Lupus"], height=0.26, color=color, label=nombre)
y_comb = np.arange(len(otros)) + 0.26
ax2.errorbar(M.loc[otros, "Lupus"], y_comb, fmt="none", ecolor=TINTA, elinewidth=1, capsize=2,
             xerr=[M.loc[otros, "Lupus"] - ic_todos.loc[otros, "ic_bajo"], ic_todos.loc[otros, "ic_alto"] - M.loc[otros, "Lupus"]],
             label="intervalo 95% (combinado)")
ax2.set_yticks(range(len(otros)), otros); ax2.invert_yaxis(); ax2.axvline(0, color=TINTA2, lw=0.8)
ax2.legend(frameon=False, loc="lower right"); ax2.grid(axis="y", visible=False)
ax2.set_title("Parecido contigo, por componente", fontsize=11)
fig.tight_layout(); fig.savefig(FIGS / "similitud.png")

# ---------- 4. barras apiladas: una por tema, un segmento por autor ----------
# el color sigue al autor (orden fijo del catálogo), no a su lugar en el ranking
PALETA = ["#f47230", "#00b894", "#f2a600", "#8e5bd6", "#e0457b", "#7fb800", "#9c6b4e", "#00a3c4",
          "#6d6d6d", "#c9a0ff", "#ffb3a0", "#2e7d4f", "#ffd966", "#8a1c3c", "#7fd6e8", "#b5651d",
          "#4b6584", "#d1a3a4", "#3c8d93", "#a29bfe", "#e17055", "#55a630", "#6c5ce7", "#c44569",
          "#218c74", "#cc8e35", "#596275", "#f8a5c2"]
COLOR = {"Lupus": AZUL} | {a: PALETA[i % len(PALETA)] for i, a in enumerate(AUTORES)}


def tinta_sobre(color):                       # texto blanco sobre colores oscuros, negro sobre claros
    r, g, b = (int(color[i:i + 2], 16) / 255 for i in (1, 3, 5))
    return "white" if 0.299 * r + 0.587 * g + 0.114 * b < 0.55 else TINTA


por_total = tabla[temas].sum().sort_values().index.tolist()          # el tema más grande arriba
fig, ax = plt.subplots(figsize=(15, 8.5))
izq = np.zeros(len(por_total))
for a in autores:
    v = tabla.loc[a, por_total].to_numpy()
    ax.barh(por_total, v, left=izq, height=0.72, color=COLOR[a], label=f"{a} ({tabla.at[a, 'total']})",
            edgecolor="white", linewidth=1)
    for yi, (x0, vi) in enumerate(zip(izq, v)):
        if vi >= 4:                                                   # el número cabe en el segmento
            ax.text(x0 + vi / 2, yi, vi, ha="center", va="center", fontsize=7.5,
                    color=tinta_sobre(COLOR[a]))
    izq += v
for yi, total in enumerate(izq):
    ax.text(total + 1.5, yi, int(total), va="center", fontsize=9, fontweight="bold", color=TINTA)
ax.grid(axis="y", visible=False); ax.set_xlabel("textos")
ax.legend(ncol=8, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.07), fontsize=8.5)
ax.set_title("Textos por tema, segmentados por autor · el número en cada segmento = textos de ese autor "
             "(los de 1–3 están en temas_apilado.html o temas_por_autor.png)", fontsize=10.5)
fig.tight_layout(); fig.savefig(FIGS / "temas_apilado.png")

fig = go.Figure([go.Bar(y=por_total, x=tabla.loc[a, por_total], name=f"{a} ({tabla.at[a, 'total']})",
                        orientation="h", marker_color=COLOR[a], text=tabla.loc[a, por_total],
                        textfont_color=tinta_sobre(COLOR[a]),
                        hovertemplate=f"<b>{a}</b><br>%{{y}}: %{{x}} textos<extra></extra>") for a in autores])
fig.update_layout(barmode="stack", template="simple_white", height=750, uniformtext=dict(minsize=8, mode="hide"),
                  title="Textos por tema, segmentados por autor (pasa el cursor para ver cada número)",
                  legend=dict(orientation="h", y=-0.08), xaxis_title="textos")
fig.write_html(FIGS / "temas_apilado.html")

# ---------- 5. parecido entre autores, tema por tema ----------
pt = pd.read_csv(DATA / "similitud_por_tema.csv")
escala = [[k / (len(DIVERGENTE) - 1), c] for k, c in enumerate(DIVERGENTE)]
fig, botones = go.Figure(), []
grupos = list(pt.groupby("tema", sort=False))


def ejes(etiquetas):
    k, borde = list(range(len(etiquetas))), len(etiquetas) - 0.5
    return {"xaxis.tickvals": k, "xaxis.ticktext": etiquetas, "xaxis.range": [-0.5, borde],
            "yaxis.tickvals": k, "yaxis.ticktext": etiquetas, "yaxis.range": [borde, -0.5]}   # tú arriba


for k, (tema, g) in enumerate(grupos):
    S = g.pivot(index="autor_a", columns="autor_b", values="parecido")
    quienes = [a for a in autores if a in S.index]                    # tú primero, luego por parecido
    S = S.loc[quienes, quienes].mask(np.eye(len(quienes), dtype=bool))   # la diagonal (1.00) no dice nada
    n = g.drop_duplicates("autor_a").set_index("autor_a")["n_a"]
    etiquetas = [f"{a} ({n[a]})" for a in quienes]
    pares = [[f"{b} ↔ {a}" for a in quienes] for b in quienes]
    fig.add_trace(go.Heatmap(z=S.to_numpy(), zmin=-1, zmax=1, colorscale=escala, visible=k == 0,
                             text=S.round(2).to_numpy(), texttemplate="%{text}", customdata=pares,
                             hovertemplate="%{customdata}: %{z:.2f}<extra></extra>", colorbar_title="parecido"))
    titulo = f"Parecido entre autores · {tema} · (n) = textos en el tema"
    botones.append(dict(label=tema, method="update",
                        args=[{"visible": [i == k for i in range(len(grupos))]}, {"title": titulo} | ejes(etiquetas)]))
fig.update_layout(template="simple_white", height=800, width=1000,
                  updatemenus=[dict(buttons=botones, x=1, xanchor="right", y=1.12)],
                  annotations=[dict(text=f"{PESO_FORMA:.0%} forma + {1 - PESO_FORMA:.0%} contenido · en cada tema "
                                         f"solo autores con ≥{MIN_TEXTOS_TEMA} textos en él",
                                    x=0, y=1.07, xref="paper", yref="paper", showarrow=False, xanchor="left")])
fig.update_layout(botones[0]["args"][1], xaxis_tickangle=-45)
fig.write_html(FIGS / "similitud_por_tema.html")

# tu fila de cada tabla, en una sola: autor × tema
tuyo = pt[(pt["autor_a"] == "Lupus") & (pt["autor_b"] != "Lupus")]
T = tuyo.pivot(index="autor_b", columns="tema", values="parecido")
cols = [c for c in ["Todos los temas"] + temas if c in T.columns]
T = T.reindex(index=autores[1:], columns=cols)
n_tuyo = tuyo.drop_duplicates("tema").set_index("tema")["n_a"]
claro = ic.pivot(index="autor", columns="tema", values="claro").reindex(index=T.index, columns=cols)
claro = claro.fillna(False).astype(bool)
fig, ax = plt.subplots(figsize=(15, 8.5))
ax.imshow(T.where(claro).to_numpy(), cmap=rampa(DIVERGENTE), vmin=-1, vmax=1, aspect="auto")   # solo lo claro, con color
for (i, j), v in np.ndenumerate(T.to_numpy()):
    if np.isnan(v):
        ax.text(j, i, "·", ha="center", va="center", fontsize=8, color=TINTA2)
    elif claro.iat[i, j]:
        ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8, fontweight="bold",
                color="white" if abs(v) > 0.6 else TINTA)
    else:                                                  # el intervalo cruza el 0: puede ser azar
        ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7, color=GRIS)
ax.set_xticks(range(len(cols)), [textwrap.fill(f"{c} (tú: {n_tuyo[c]})", 13) for c in cols], fontsize=8)
ax.set_yticks(range(len(T)), T.index)
ax.grid(False); ax.tick_params(length=0); [s_.set_visible(False) for s_ in ax.spines.values()]
ax.set_title(f"Parecido contigo, tema por tema · negritas = el intervalo del 95% no cruza el 0; gris = puede ser azar; "
             f"«·» = menos de {MIN_TEXTOS_TEMA} textos en el tema", fontsize=10)
fig.tight_layout(); fig.savefig(FIGS / "parecido_contigo_por_tema.png")

# ---------- 6. el mapa de la red (solo si los temas salieron de la red) ----------
if (DATA / "red.npz").exists():
    red = np.load(DATA / "red.npz")
    W, rejilla, region, orden_k = red["W"], red["rejilla"], red["region"], list(red["orden"])
    lado = int(rejilla[:, 0].max()) + 1
    C = np.load(DATA / "contenido.npy")
    tuyos = np.bincount(df.loc[df["fuente"] == "Lupus", "neurona"], minlength=len(W))
    REG = ["#cfe3f7", "#fbd9c4", "#cdeedd", "#efdcf5", "#fbeab8", "#d9e6c3", "#f6cfdc", "#d3e9ee",
           "#e8dccd", "#dcdcf5", "#f2e2e2", "#d7ecd5", "#f5e6d0", "#e0e0e0"]
    nombre_de = dict(zip(orden_k, temas))
    fig, ax = plt.subplots(figsize=(12, 12))
    for n, (i, j) in enumerate(rejilla):
        g = orden_k.index(region[n])
        ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, color=REG[g % len(REG)], lw=0))
        if tuyos[n]:
            ax.scatter(j, i, s=18 * tuyos[n], color=AZUL, alpha=0.55, lw=0, zorder=2)
    for g in orden_k:                                             # bordes entre regiones
        for n in np.flatnonzero(region == g):
            i, j = rejilla[n]
            for di, dj in ((0, 1), (1, 0)):
                m = np.flatnonzero((rejilla[:, 0] == i + di) & (rejilla[:, 1] == j + dj))
                if len(m) and region[m[0]] != g:
                    x0, y0 = (j + 0.5, i - 0.5) if dj else (j - 0.5, i + 0.5)
                    x1, y1 = (j + 0.5, i + 0.5) if dj else (j + 0.5, i + 0.5)
                    ax.plot([x0, x1], [y0, y1], color="white", lw=3, zorder=1)
    for g in orden_k:
        i, j = rejilla[region == g].mean(axis=0)
        ax.text(j, i, textwrap.fill(nombre_de[g], 16), ha="center", va="center", fontsize=10, fontweight="bold",
                color=TINTA, zorder=4, bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="none", alpha=0.85))
    ocupado = {}
    for a in autores[1:]:                                         # cada autor: la neurona de su centro
        c = C[(df["fuente"] == a).to_numpy()].mean(axis=0)
        n = int(np.argmax(W @ (c / np.linalg.norm(c))))
        i, j = rejilla[n]
        k = ocupado.get(n, 0); ocupado[n] = k + 1
        ax.text(j, i - 0.3 + 0.2 * k, a, ha="center", va="center", fontsize=8, color=NARANJA,
                fontweight="bold", zorder=5)
    fondo = max([lado - 0.5] + [rejilla[n][0] - 0.2 + 0.2 * k for n, k in ocupado.items()])
    ax.set(xlim=(-0.5, lado - 0.5), ylim=(fondo + 0.1, -0.5), aspect="equal")
    ax.axis("off")
    ax.set_title("El mapa de tus escritos · una red de Kohonen aprendió sola a acomodar tus textos (puntos azules: "
                 "cuántos caen en cada neurona);\nlas regiones son los temas que encontró, y en naranja, dónde cae "
                 "el centro de cada autor", fontsize=11)
    fig.tight_layout(); fig.savefig(FIGS / "mapa_red.png")

print("figuras guardadas en figs/: temas_por_autor.png, temas_barras.png, similitud.png, temas_apilado.png/.html, "
      "similitud_por_tema.html, parecido_contigo_por_tema.png" + (", mapa_red.png" if (DATA / "red.npz").exists() else ""))
