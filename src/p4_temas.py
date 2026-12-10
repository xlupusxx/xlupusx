"""Paso 4 · Vectores de cada texto (contenido y forma) y temas descubiertos por una red no supervisada.

Contenido: español (paso 3) -> sin formato (normalizar) -> ortografía moderna -> embedding -> sin sesgo
de longitud. Los nombres dentro de los textos se conservan; de las cartas solo se quitó el encabezado
del destinatario (paso 1).
Forma: rasgos de estilo que sobreviven a la traducción (rasgos_forma.py), estandarizados.

Temas: una red neuronal no supervisada (mapa autoorganizado de Kohonen, red.py) se entrena SOLO con
tus textos y los acomoda en un mapa; los temas son regiones del mapa, la red elige cuántas, y cada
una se nombra con sus palabras más distintivas. Nadie define los temas de antemano. Los autores no
entrenan la red (si lo hicieran, aprendería sobre todo a separar autores): se ubican después en tu
mapa, sin su "huella" si CENTRAR_AUTORES (se les quita su centro y se les pone el tuyo, así su tema
depende de qué distingue a cada fragmento dentro de su autor y no del género o la época).
La fracción FRACCION_DOBLE de textos más empatados entre su tema y el siguiente queda marcada como
"doble": en el paso 5 cuenta en los dos.

Salidas: data/textos.parquet (una fila por texto: datos, tema, tema_2, margen, doble, neurona)
         data/contenido.npy, data/forma.npy (vectores de cada texto, mismo orden)
         data/temas.json, data/red.npz (los temas y la red)
"""
import json
import numpy as np
import pandas as pd
from catalogo import AUTOMATICA
from config import CENTRAR_AUTORES, DATA, EXCLUIR, FRACCION_DOBLE, SEMILLA, TEMAS_RANGO
from limpieza import desenvolver, modernizar, normalizar
from rasgos_forma import rasgos
from red import bmu, entrenar_som, error_topografico, nombres, regiones
from utiles import embeber, quitar_longitud, sesgo_longitud, unitarios

yo = pd.read_parquet(DATA / "corpus_es.parquet")
yo = yo[~yo["tipo"].isin(EXCLUIR)].assign(fuente="Lupus")
aut = pd.read_parquet(DATA / "autores.parquet").rename(columns={"autor": "fuente"})
df = pd.concat([yo[["fuente", "id", "tipo", "creado", "destinatario", "idioma", "texto", "texto_es"]],
                aut[["fuente", "categoria", "libro", "tipo", "traduccion", "texto", "texto_es"]]],
               ignore_index=True)
lupus = (df["fuente"] == "Lupus").to_numpy()

# ---------- contenido ----------
df["texto_limpio"] = [modernizar(normalizar(t)) for t in df["texto_es"]]
df["palabras"] = df["texto_limpio"].str.split().str.len()
X0 = embeber(df["texto_limpio"].tolist())
X = quitar_longitud(X0, df["palabras"])
print(f"sesgo de longitud: {sesgo_longitud(X0, df['palabras']):.2f} -> {sesgo_longitud(X, df['palabras']):.2f}"
      "  (1.0 = sin sesgo)")
np.save(DATA / "contenido.npy", X)


# ---------- forma ----------
def texto_forma(r):
    if r.fuente == "Lupus":                                  # tu texto tal cual (o su versión en
        return r.texto if r.idioma == "es" else r.texto_es   # español si lo escribiste en inglés)
    return desenvolver(r.texto_es if r.traduccion == AUTOMATICA else r.texto)


R = pd.DataFrame([rasgos(texto_forma(r)) for r in df.itertuples()])
Z = ((R - R.mean()) / R.std()).clip(-4, 4).fillna(0)
np.save(DATA / "forma.npy", quitar_longitud(unitarios(Z.to_numpy()), df["palabras"]))
print("tu forma frente al promedio (z):",
      ", ".join(f"{k} {v:+.1f}" for k, v in Z[lupus].mean().sort_values().items()))

# ---------- la red: entrenada solo con tus textos ----------
lado = max(4, round((5 * np.sqrt(lupus.sum())) ** 0.5))                 # ~5·√n neuronas
W, rejilla = entrenar_som(X[lupus], lado, lado, semilla=SEMILLA)
region, siluetas = regiones(W, X[lupus], *TEMAS_RANGO)
k = region.max() + 1
print(f"red: {lado}×{lado} neuronas · error topográfico {error_topografico(X[lupus], W, rejilla):.2f} · "
      f"{k} temas (silueta {siluetas[k]:.3f}; 0 = sin grupos nítidos, 1 = grupos perfectos)")

Xp = X.copy()                                                            # dónde se ubica cada texto
if CENTRAR_AUTORES:
    tu_centro = X[lupus].mean(axis=0)
    for a in np.unique(df.loc[~lupus, "fuente"]):
        m = (df["fuente"] == a).to_numpy()
        Xp[m] += tu_centro - X[m].mean(axis=0)
    Xp = unitarios(Xp)
df["neurona"] = bmu(Xp, W)
grupo = region[df["neurona"]]                                            # tema = región de su neurona

nombre = nombres(df.loc[lupus, "texto_limpio"], grupo[lupus])
temas = [nombre[g] for g in range(k)]
if len(set(temas)) < k:                                                  # dos temas con el mismo nombre
    temas = [f"{g + 1}. {t}" for g, t in enumerate(temas)]
S = Xp @ unitarios(np.stack([W[region == g].mean(axis=0) for g in range(k)])).T
filas = np.arange(len(df))
propio = S[filas, grupo]
S[filas, grupo] = -np.inf
df["tema"] = np.array(temas)[grupo]
df["tema_2"] = np.array(temas)[S.argmax(axis=1)]
df["margen"] = propio - S.max(axis=1)
df["doble"] = df["margen"] < df["margen"].quantile(FRACCION_DOBLE)
print(f"margen mediano entre 1er y 2º tema: tuyos {df.loc[lupus, 'margen'].median():.3f}, "
      f"autores {df.loc[~lupus, 'margen'].median():.3f} · dobles: {df['doble'].mean():.0%}")

df.to_parquet(DATA / "textos.parquet")
np.savez(DATA / "red.npz", W=W, rejilla=rejilla, region=region)
(DATA / "temas.json").write_text(json.dumps(
    [dict(tema=t, textos_tuyos=int((grupo[lupus] == g).sum())) for g, t in enumerate(temas)],
    ensure_ascii=False, indent=1), encoding="utf-8")

conteo = pd.crosstab(df["tema"], np.where(lupus, "Lupus", "autores")).reindex(temas, fill_value=0).rename_axis(columns=None)
print(conteo[["autores", "Lupus"]].to_string())
