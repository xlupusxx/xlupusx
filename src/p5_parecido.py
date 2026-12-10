"""Paso 5 · Parecido entre textos y entre autores: PESO_FORMA de forma + el resto de contenido.

Cada texto tiene dos vectores de largo 1: contenido (paso 4) y forma (rasgos_forma.py).
Se pegan ponderados por la raíz de su peso, así el coseno del vector combinado es exactamente
  peso_contenido · coseno_contenido + peso_forma · coseno_forma.
Parecido entre autores = coseno entre los centros (promedios) de sus textos, restando el centro
común para que destaque lo propio de cada uno.
Por tema: lo mismo, pero solo con los textos de ese tema. El centro común del tema sale de TODOS
los autores que escriben de él (si saliera solo de 3 autores, el parecido saldría negativo de por sí);
en la tabla solo aparecen los que tienen al menos MIN_TEXTOS_TEMA textos en él.

Salidas: data/similitud.csv (combinada), data/similitud_contenido.csv, data/similitud_forma.csv
         data/similitud_por_tema.csv (formato largo: tema, autor_a, autor_b, parecido, n_a, n_b)
"""
import numpy as np
import pandas as pd
from catalogo import AUTOMATICA
from config import DATA, MIN_TEXTOS_TEMA, PESO_FORMA
from limpieza import desenvolver
from rasgos_forma import rasgos
from temas_def import TEMAS
from utiles import quitar_longitud

df = pd.read_parquet(DATA / "textos.parquet")
C = np.load(DATA / "contenido.npy")

# ---------- forma ----------
def texto_forma(r):
    if r.fuente == "Lupus":                                  # tu texto tal cual (o su versión en
        return r.texto if r.idioma == "es" else r.texto_es   # español si lo escribiste en inglés)
    return desenvolver(r.texto_es if r.traduccion == AUTOMATICA else r.texto)

R = pd.DataFrame([rasgos(texto_forma(r)) for r in df.itertuples()])
Z = ((R - R.mean()) / R.std()).clip(-4, 4).fillna(0)
F = quitar_longitud(Z.to_numpy() / np.linalg.norm(Z, axis=1, keepdims=True).clip(1e-9), df["palabras"])

# ---------- parecido entre autores ----------
pf, pc = PESO_FORMA, 1 - PESO_FORMA
fuente = df["fuente"].to_numpy()


def entre_autores(M, filas=slice(None), mostrar=None):
    centros = pd.DataFrame(M[filas]).groupby(fuente[filas]).mean()
    centros -= centros.mean()                 # centro común: todos los autores pesan igual
    if mostrar is not None:
        centros = centros.loc[mostrar]
    centros = centros.div(np.linalg.norm(centros, axis=1), axis=0)
    return centros @ centros.T


Mc, Mf = entre_autores(C), entre_autores(F)
M = pc * Mc + pf * Mf
for nombre, matriz in [("similitud", M), ("similitud_contenido", Mc), ("similitud_forma", Mf)]:
    matriz.round(3).to_csv(DATA / f"{nombre}.csv")

contigo = pd.DataFrame({"contenido": Mc["Lupus"], "forma": Mf["Lupus"], "combinado": M["Lupus"]}) \
            .drop("Lupus").sort_values("combinado", ascending=False)
print(f"Parecido contigo ({pf:.0%} forma + {pc:.0%} contenido):\n{contigo.round(2).to_string()}")
tu_forma = Z[df["fuente"].eq("Lupus").to_numpy()].mean().sort_values()
print("\nTu forma frente al promedio (z):", ", ".join(f"{k} {v:+.1f}" for k, v in tu_forma.items()))

# ---------- parecido entre autores, tema por tema ----------
def a_largo(S, tema, n):
    larga = S.stack().rename_axis(["autor_a", "autor_b"]).reset_index(name="parecido")
    return larga.assign(tema=tema, n_a=larga["autor_a"].map(n), n_b=larga["autor_b"].map(n))


partes = [a_largo(M, "Todos los temas", df["fuente"].value_counts())]
for tema in TEMAS:
    en_tema = (df["tema"] == tema).to_numpy()
    n = df.loc[en_tema, "fuente"].value_counts()
    quienes = n.index[n >= MIN_TEXTOS_TEMA]
    if len(quienes) < 2:
        continue
    S = pc * entre_autores(C, en_tema, quienes) + pf * entre_autores(F, en_tema, quienes)
    partes.append(a_largo(S, tema, n))
por_tema = pd.concat(partes, ignore_index=True)
por_tema[["tema", "autor_a", "autor_b", "parecido", "n_a", "n_b"]].round(3) \
    .to_csv(DATA / "similitud_por_tema.csv", index=False)

print("\nQuién se te parece más en cada tema (autores con ≥%d textos en él):" % MIN_TEXTOS_TEMA)
tuyo = por_tema[(por_tema["autor_a"] == "Lupus") & (por_tema["autor_b"] != "Lupus")]
for tema, g in tuyo.groupby("tema", sort=False):
    top = g.nlargest(2, "parecido")
    print(f"  {tema:28s} " + ", ".join(f"{r.autor_b} {r.parecido:+.2f}" for r in top.itertuples()))
