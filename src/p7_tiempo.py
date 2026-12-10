"""Paso 7 · Tu escritura en el tiempo: cómo cambian tus temas y a qué autores te pareces, periodo por periodo.

Los años traen cantidades muy distintas de textos (casi todos son de 2025–2026), así que no se
compara año contra año: los meses se juntan, en orden, hasta tener al menos MIN_TEXTOS_PERIODO
textos tuyos fechados; si el último periodo queda corto, se une al anterior.
Ojo: la fecha es la de creación de la entrada en tu documento. Si pasaste textos viejos al documento
después de escribirlos, aparecen en el periodo en que los pasaste.

Temas: proporción de tus textos de cada periodo en cada tema, con intervalo del 95% (Wilson).
Autores: el mismo parecido del paso 5 (PESO_FORMA de forma + el resto de contenido), pero con el
centro de tus textos de ese periodo. El centro común es el del paso 5 (todos los autores y tú, cada
uno con el mismo peso). Intervalo del 95% por bootstrap (se remuestrean tus textos del periodo y los
de cada autor).

Entradas: data/textos.parquet (paso 4), data/contenido.npy (paso 4), data/forma.npy (paso 5)
Salidas:  data/temas_en_el_tiempo.csv   (periodo, tema, n, total, proporcion, ic_bajo, ic_alto)
          data/autores_en_el_tiempo.csv (periodo, autor, parecido, ic_bajo, ic_alto, claro, n_tuyos)
          figs/7_temas_en_el_tiempo.png, figs/7_autores_en_el_tiempo.png
"""
import textwrap
import numpy as np
import pandas as pd
from config import BOOTSTRAP, DATA, FIGS, MIN_TEXTOS_PERIODO, PESO_FORMA, SEMILLA
from utiles import lista_temas, AZUL, DIVERGENTE, GRIS, TINTA, TINTA2, estilo, rampa

TEMAS = lista_temas()

plt = estilo()
df = pd.read_parquet(DATA / "textos.parquet")
C, F = np.load(DATA / "contenido.npy"), np.load(DATA / "forma.npy")
pf, pc = PESO_FORMA, 1 - PESO_FORMA
fuente = df["fuente"].to_numpy()
es_tuyo = fuente == "Lupus"

# ---------- periodos ----------
fechados = df[es_tuyo & df["creado"].notna()]
mes = fechados["creado"].dt.to_period("M")
por_mes = mes.value_counts().sort_index()
cortes, actual, n = [], [], 0
for m, k in por_mes.items():
    actual.append(m); n += k
    if n >= MIN_TEXTOS_PERIODO:
        cortes.append(actual); actual, n = [], 0
if actual:                                                    # el resto corto se une al último
    if cortes:
        cortes[-1] += actual
    else:
        cortes.append(actual)
etiqueta = {}
for meses in cortes:
    ini, fin = meses[0], meses[-1]
    nombre = ini.strftime("%m/%Y") if ini == fin else f"{ini.strftime('%m/%Y')} – {fin.strftime('%m/%Y')}"
    etiqueta.update({m: nombre for m in meses})
periodos = list(dict.fromkeys(etiqueta[m[0]] for m in cortes))
df["periodo"] = None
df.loc[fechados.index, "periodo"] = mes.map(etiqueta)
n_periodo = df["periodo"].value_counts().reindex(periodos)
print("periodos (textos tuyos):", ", ".join(f"{p}: {n_periodo[p]}" for p in periodos),
      f"· sin fecha: {(es_tuyo & df['creado'].isna()).sum()}")


# ---------- temas en el tiempo ----------
def wilson(k, n, z=1.96):
    p = k / n
    centro = (p + z * z / (2 * n)) / (1 + z * z / n)
    medio = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centro - medio, centro + medio


yo = df[df["periodo"].notna()]
conteo = pd.crosstab(yo["periodo"], yo["tema"]).reindex(index=periodos, columns=list(TEMAS), fill_value=0)
filas = []
for p in periodos:
    total = conteo.loc[p].sum()
    for t in TEMAS:
        k = conteo.at[p, t]
        lo, hi = wilson(k, total)
        filas.append(dict(periodo=p, tema=t, n=k, total=total, proporcion=k / total, ic_bajo=lo, ic_alto=hi))
temas_t = pd.DataFrame(filas)
temas_t.round(3).to_csv(DATA / "temas_en_el_tiempo.csv", index=False)

principales = conteo.sum().sort_values(ascending=False)
principales = principales[principales >= 10].index.tolist()          # temas con material suficiente
cols = 4
filas_fig = -(-len(principales) // cols)
fig, axes = plt.subplots(filas_fig, cols, figsize=(15, 3 * filas_fig), sharex=True, sharey=True)
x = np.arange(len(periodos))
for ax, t in zip(axes.flat, principales):
    g = temas_t[temas_t["tema"] == t]
    ax.fill_between(x, g["ic_bajo"], g["ic_alto"], color=AZUL, alpha=0.15, lw=0)
    ax.plot(x, g["proporcion"], color=AZUL, marker="o", ms=3)
    ax.set_title(f"{t} (tú: {conteo[t].sum()})", fontsize=9.5)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
for ax in axes.flat[len(principales):]:
    ax.axis("off")
for ax in axes[-1]:
    ax.set_xticks(x, [textwrap.fill(p, 9) for p in periodos], fontsize=7)
fig.suptitle("Qué parte de tus textos cae en cada tema, periodo por periodo · franja = intervalo del 95% "
             f"(periodos de ≥{MIN_TEXTOS_PERIODO} textos)", x=0.01, ha="left", fontsize=11)
fig.tight_layout(); fig.savefig(FIGS / "7_temas_en_el_tiempo.png")


# ---------- autores en el tiempo ----------
autores = sorted(set(fuente) - {"Lupus"})
idx_autor = {a: np.flatnonzero(fuente == a) for a in autores}
idx_tuyo = np.flatnonzero(es_tuyo)


def centro_comun(M):
    return np.mean([M[idx_autor[a]].mean(axis=0) for a in autores] + [M[idx_tuyo].mean(axis=0)], axis=0)


def unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True).clip(1e-9)


cc_C, cc_F = centro_comun(C), centro_comun(F)


def parecido(idx_p, idx_a):
    """Parecido combinado entre tu periodo (índices idx_p) y cada autor (lista de índices)."""
    out = []
    for M, cc, w in ((C, cc_C, pc), (F, cc_F, pf)):
        yo_ = unit(M[idx_p].mean(axis=0) - cc)
        ellos = unit(np.stack([M[i].mean(axis=0) for i in idx_a]) - cc)
        out.append(w * ellos @ yo_)
    return out[0] + out[1]


rng = np.random.default_rng(SEMILLA)
filas = []
for p in periodos:
    idx_p = np.flatnonzero((df["periodo"] == p).to_numpy())
    base = parecido(idx_p, [idx_autor[a] for a in autores])
    boot = np.array([parecido(rng.choice(idx_p, len(idx_p)),
                              [rng.choice(idx_autor[a], len(idx_autor[a])) for a in autores])
                     for _ in range(BOOTSTRAP)])
    lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
    filas += [dict(periodo=p, autor=a, parecido=b, ic_bajo=l, ic_alto=h, claro=(l > 0) | (h < 0), n_tuyos=len(idx_p))
              for a, b, l, h in zip(autores, base, lo, hi)]
aut_t = pd.DataFrame(filas)
aut_t.round(3).to_csv(DATA / "autores_en_el_tiempo.csv", index=False)

orden = aut_t.groupby("autor")["parecido"].mean().sort_values(ascending=False).index.tolist()
T = aut_t.pivot(index="autor", columns="periodo", values="parecido").reindex(index=orden, columns=periodos)
claro = aut_t.pivot(index="autor", columns="periodo", values="claro").reindex(index=orden, columns=periodos).astype(bool)
fig, (ax, ax2) = plt.subplots(1, 2, figsize=(16, 7.5), gridspec_kw={"width_ratios": [1.6, 1]})
ax.imshow(T.where(claro).to_numpy(dtype=float), cmap=rampa(DIVERGENTE), vmin=-1, vmax=1, aspect="auto")
for (i, j), v in np.ndenumerate(T.to_numpy()):
    ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7.5 if claro.iat[i, j] else 7,
            fontweight="bold" if claro.iat[i, j] else "normal", color=TINTA if claro.iat[i, j] else GRIS)
ax.set_xticks(range(len(periodos)), [textwrap.fill(f"{p} ({n_periodo[p]})", 10) for p in periodos], fontsize=7.5)
ax.set_yticks(range(len(orden)), orden)
ax.grid(False); ax.tick_params(length=0); [s.set_visible(False) for s in ax.spines.values()]
ax.set_title("Parecido contigo por periodo · negritas = el intervalo del 95% no cruza el 0; gris = puede ser azar",
             fontsize=10)
COLORES = ["#f47230", "#00b894", "#8e5bd6", "#e0457b", "#f2a600"]
for a, color in zip(orden[:5], COLORES):
    g = aut_t[aut_t["autor"] == a]
    ax2.fill_between(x, g["ic_bajo"], g["ic_alto"], color=color, alpha=0.12, lw=0)
    ax2.plot(x, g["parecido"], marker="o", ms=3, color=color, label=a)
ax2.axhline(0, color=TINTA2, lw=0.8)
ax2.set_xticks(x, [textwrap.fill(p, 9) for p in periodos], fontsize=7)
ax2.legend(frameon=False, fontsize=8); ax2.set_ylabel("parecido")
ax2.set_title("Los 5 más cercanos en promedio · franja = intervalo del 95%", fontsize=10)
fig.tight_layout(); fig.savefig(FIGS / "7_autores_en_el_tiempo.png")

print("\nTemas que más cambian (proporción en el primer y el último periodo):")
for t in principales:
    g = temas_t[temas_t["tema"] == t].set_index("periodo")["proporcion"]
    print(f"  {t:30s} {g.iloc[0]:4.0%} -> {g.iloc[-1]:4.0%}")
print("\nTus 3 más cercanos en cada periodo (* = el intervalo no cruza el 0):")
for p, g in aut_t.groupby("periodo", sort=False):
    top = g.nlargest(3, "parecido")
    print(f"  {p:20s} (tú: {g['n_tuyos'].iloc[0]:3d}) " +
          ", ".join(f"{r.autor} {r.parecido:+.2f}{'*' if r.claro else ''}" for r in top.itertuples()))
print("figuras: figs/7_temas_en_el_tiempo.png, figs/7_autores_en_el_tiempo.png")
