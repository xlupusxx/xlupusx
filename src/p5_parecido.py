"""Paso 5 · Parecido entre textos y entre autores: PESO_FORMA de forma + el resto de contenido.

Cada texto tiene dos vectores de largo 1 (paso 4): contenido y forma. Parecido entre autores =
coseno entre los centros (promedios) de sus textos, restando el centro común para que destaque lo
propio de cada uno, con  parecido = (1 - PESO_FORMA) · coseno_contenido + PESO_FORMA · coseno_forma.
Por tema: lo mismo, pero solo con los textos de ese tema (y los "dobles" del paso 4, que cuentan
en sus dos temas). El centro común del tema sale de TODOS los autores que escriben de él (si saliera solo de 3 autores, el parecido saldría negativo de por sí);
en la tabla solo aparecen los que tienen al menos MIN_TEXTOS_TEMA textos en él.

Intervalo de confianza (bootstrap): se remuestrean con reemplazo los textos de cada autor
BOOTSTRAP veces y se recalcula todo; el intervalo del 95% dice cuánto podría moverse el parecido
solo por qué textos/fragmentos tocaron. Si cruza el 0, ese parecido no se distingue del azar.

Salidas: data/similitud.csv (combinada), data/similitud_contenido.csv, data/similitud_forma.csv
         data/similitud_por_tema.csv (formato largo: tema, autor_a, autor_b, parecido, n_a, n_b)
         data/parecido_contigo_ic.csv (tema, autor, parecido, ic_bajo, ic_alto, claro, n_tuyos, n_autor)
"""
import numpy as np
import pandas as pd
from config import BOOTSTRAP, DATA, MIN_TEXTOS_TEMA, PESO_FORMA, SEMILLA
from utiles import lista_temas, unitarios

TEMAS = lista_temas()
df = pd.read_parquet(DATA / "textos.parquet")
C, F = np.load(DATA / "contenido.npy"), np.load(DATA / "forma.npy")       # del paso 4
fuente = df["fuente"].to_numpy()
pf, pc = PESO_FORMA, 1 - PESO_FORMA


def similitud(idx, mostrar, rng=None):
    """Parecido (combinado, contenido, forma) entre los autores de `mostrar`, con los textos `idx`.
    Centro común = promedio de TODOS los autores presentes en idx, cada uno con el mismo peso.
    Con rng, los textos de cada autor se remuestrean con reemplazo (bootstrap)."""
    grupos, de = np.unique(fuente[idx], return_inverse=True)
    P = np.zeros((len(grupos), len(idx)))                  # grupos × textos: pesos del promedio
    for g in range(len(grupos)):
        pos = np.flatnonzero(de == g)
        if rng is not None:
            pos = rng.choice(pos, len(pos))
        np.add.at(P[g], pos, 1 / len(pos))
    sel = np.searchsorted(grupos, mostrar)
    salida = []
    for M in (C, F):
        cent = P @ M[idx]
        cent = unitarios((cent - cent.mean(axis=0))[sel])
        salida.append(cent @ cent.T)
    return pc * salida[0] + pf * salida[1], salida[0], salida[1]


def intervalo(idx, mostrar, rng):
    """Intervalo del 95% de tu parecido con cada autor, por bootstrap."""
    yo, otros = mostrar.index("Lupus"), [a for a in mostrar if a != "Lupus"]
    boot = np.array([np.delete(similitud(idx, mostrar, rng)[0][yo], yo) for _ in range(BOOTSTRAP)])
    return pd.DataFrame({"ic_bajo": np.percentile(boot, 2.5, axis=0),
                         "ic_alto": np.percentile(boot, 97.5, axis=0)}, index=otros)


todos = np.arange(len(df))
autores = sorted(set(fuente))
M, Mc, Mf = (pd.DataFrame(S, index=autores, columns=autores) for S in similitud(todos, autores))
for nombre, matriz in [("similitud", M), ("similitud_contenido", Mc), ("similitud_forma", Mf)]:
    matriz.round(3).to_csv(DATA / f"{nombre}.csv")

rng = np.random.default_rng(SEMILLA)
n_todos = df["fuente"].value_counts()
ic = intervalo(todos, autores, rng)
contigo = pd.DataFrame({"contenido": Mc["Lupus"], "forma": Mf["Lupus"], "combinado": M["Lupus"]}) \
            .drop("Lupus").join(ic).sort_values("combinado", ascending=False)
print(f"Parecido contigo ({pf:.0%} forma + {pc:.0%} contenido; ic = intervalo del 95%):\n{contigo.round(2).to_string()}")

# ---------- parecido entre autores, tema por tema ----------
def a_largo(S, tema, n):
    larga = S.stack().rename_axis(["autor_a", "autor_b"]).reset_index(name="parecido")
    return larga.assign(tema=tema, n_a=larga["autor_a"].map(n), n_b=larga["autor_b"].map(n))


def tabla_ic(contigo_tema, ic, tema, n):
    t = ic.assign(parecido=contigo_tema.loc[ic.index], tema=tema, autor=ic.index,
                  n_tuyos=n["Lupus"], n_autor=n.loc[ic.index].to_numpy())
    t["claro"] = (t["ic_bajo"] > 0) | (t["ic_alto"] < 0)          # el intervalo no cruza el 0
    return t


partes = [a_largo(M, "Todos los temas", n_todos)]
ics = [tabla_ic(M.loc["Lupus"], ic, "Todos los temas", n_todos)]
doble = df["doble"].to_numpy()
for tema in TEMAS:
    en_tema = (df["tema"].to_numpy() == tema) | (doble & (df["tema_2"].to_numpy() == tema))
    idx = np.flatnonzero(en_tema)
    n = df.loc[en_tema, "fuente"].value_counts()
    quienes = sorted(n.index[n >= MIN_TEXTOS_TEMA])
    if len(quienes) < 2:
        continue
    S = pd.DataFrame(similitud(idx, quienes)[0], index=quienes, columns=quienes)
    partes.append(a_largo(S, tema, n))
    if "Lupus" in quienes:
        ics.append(tabla_ic(S.loc["Lupus"], intervalo(idx, quienes, rng), tema, n))
por_tema = pd.concat(partes, ignore_index=True)
por_tema[["tema", "autor_a", "autor_b", "parecido", "n_a", "n_b"]].round(3) \
    .to_csv(DATA / "similitud_por_tema.csv", index=False)
ics = pd.concat(ics, ignore_index=True)
ics[["tema", "autor", "parecido", "ic_bajo", "ic_alto", "claro", "n_tuyos", "n_autor"]].round(3) \
    .to_csv(DATA / "parecido_contigo_ic.csv", index=False)

print("\nQuién se te parece más en cada tema (autores con ≥%d textos en él; * = el intervalo no cruza el 0):"
      % MIN_TEXTOS_TEMA)
for tema, g in ics.groupby("tema", sort=False):
    top = g.nlargest(3, "parecido")
    print(f"  {tema:30s} (tú: {g['n_tuyos'].iloc[0]:3d}) " +
          ", ".join(f"{r.autor} {r.parecido:+.2f}{'*' if r.claro else ''}" for r in top.itertuples()))
