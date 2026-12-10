"""Paso 4 · Temas de todos los textos (tuyos y de los autores), SOLO por contenido.

Para comparar únicamente la esencia, cada texto pasa por: español (paso 3) -> sin formato
(normalizar) -> ortografía moderna -> embedding -> sin sesgo de longitud.
Los nombres dentro de los textos se conservan; de las cartas solo se quitó el encabezado
del destinatario (paso 1).

Temas (config.TEMAS_MODO):
- "red" (por defecto): una red neuronal no supervisada (mapa autoorganizado de Kohonen, red.py) se
  entrena SOLO con tus textos y los acomoda en un mapa; los temas son regiones del mapa, la red elige
  cuántas, y cada una se nombra con sus palabras más distintivas. Nadie define los temas de antemano.
  Los textos de los autores se ubican después en TU mapa (no lo entrenan: si lo hicieran, el mapa
  aprendería sobre todo a separar autores).
- "anclados": cada texto va al tema de temas_def.py cuyas frases-prototipo se le parecen más.

Si la diferencia (margen) entre el primer y el segundo tema es menor que FRACCION_DOBLE, el texto
queda marcado como "doble": en el paso 5 cuenta en los dos temas.

Salidas: data/textos.parquet (una fila por texto, con sus datos extra, su tema y su neurona)
         data/temas.json, data/red.npz (los temas y la red, modo "red")
         data/contenido.npy  (vector de contenido de cada texto, mismo orden)
"""
import json
import numpy as np
import pandas as pd
from config import DATA, EXCLUIR, FRACCION_DOBLE, CENTRAR_AUTORES, SEMILLA, TEMAS_MODO, TEMAS_RANGO
from limpieza import modernizar, normalizar
from red import bmu, entrenar_som, error_topografico, nombres, regiones
from temas_def import TEMAS
from utiles import embeber, quitar_longitud, sesgo_longitud

yo = pd.read_parquet(DATA / "corpus_es.parquet")
yo = yo[~yo["tipo"].isin(EXCLUIR)].assign(fuente="Lupus")
aut = pd.read_parquet(DATA / "autores.parquet").rename(columns={"autor": "fuente"})
df = pd.concat([yo[["fuente", "id", "tipo", "creado", "destinatario", "idioma", "texto", "texto_es"]],
                aut[["fuente", "categoria", "libro", "tipo", "traduccion", "texto", "texto_es"]]],
               ignore_index=True)

# ---------- contenido limpio ----------
df["texto_limpio"] = [modernizar(normalizar(t)) for t in df["texto_es"]]
df["palabras"] = df["texto_limpio"].str.split().str.len()

X0 = embeber(df["texto_limpio"].tolist())
X = quitar_longitud(X0, df["palabras"])
print(f"sesgo de longitud: {sesgo_longitud(X0, df['palabras']):.2f} -> {sesgo_longitud(X, df['palabras']):.2f}"
      "  (1.0 = sin sesgo)")
np.save(DATA / "contenido.npy", X)

lupus = (df["fuente"] == "Lupus").to_numpy()

if TEMAS_MODO == "red":
    # ---------- temas descubiertos: red de Kohonen entrenada SOLO con tus textos ----------
    # (con todos los textos, la red aprendería sobre todo a separar autores y épocas)
    lado = max(4, round((5 * np.sqrt(lupus.sum())) ** 0.5))          # ~5·√n neuronas
    W, rejilla = entrenar_som(X[lupus], lado, lado, semilla=SEMILLA)
    region, k, siluetas = regiones(W, X[lupus], rejilla, *TEMAS_RANGO)
    print(f"red: {lado}×{lado} neuronas · error topográfico {error_topografico(X[lupus], W, rejilla):.2f} · "
          f"{k} temas (silueta {siluetas[k]:.3f}; 0 = sin grupos nítidos, 1 = grupos perfectos)")
    # los autores se ubican SIN su huella: a cada uno se le quita su centro y se le pone el tuyo, así su
    # tema depende de qué distingue a cada fragmento dentro de su autor y no del género o la época
    Xp = X.copy()
    if CENTRAR_AUTORES:
        tu_centro = X[lupus].mean(axis=0)
        for a in df.loc[~lupus, "fuente"].unique():
            m = (df["fuente"] == a).to_numpy()
            Xp[m] = X[m] - X[m].mean(axis=0) + tu_centro
        Xp /= np.linalg.norm(Xp, axis=1, keepdims=True)
    de_texto = region[bmu(Xp, W)]                                      # el tema de cada texto: el de su neurona
    nombre = nombres(df.loc[lupus, "texto_limpio"], de_texto[lupus])
    tamanos = pd.Series(de_texto[lupus]).value_counts()
    orden_k = tamanos.index.tolist() + [g for g in range(k) if g not in tamanos.index]
    etiqueta = {g: f"{nombre[g]}" for g in orden_k}
    nombres_temas = list(dict.fromkeys(etiqueta.values()))
    if len(nombres_temas) < k:                                         # dos temas con el mismo nombre
        etiqueta = {g: f"{i + 1}. {nombre[g]}" for i, g in enumerate(orden_k)}
        nombres_temas = list(etiqueta.values())
    centros = np.stack([W[region == g].mean(axis=0) for g in orden_k])
    centros /= np.linalg.norm(centros, axis=1, keepdims=True)
    S = Xp @ centros.T
    df["tema"] = [etiqueta[g] for g in de_texto]
    pos = {g: i for i, g in enumerate(orden_k)}
    propio = S[np.arange(len(df)), [pos[g] for g in de_texto]]
    S_otros = S.copy(); S_otros[np.arange(len(df)), [pos[g] for g in de_texto]] = -np.inf
    df["tema_2"] = [nombres_temas[i] for i in S_otros.argmax(axis=1)]
    df["margen"] = propio - S_otros.max(axis=1)
    df["neurona"] = bmu(Xp, W)
    np.savez(DATA / "red.npz", W=W, rejilla=rejilla, region=region, orden=np.array(orden_k))
    (DATA / "temas.json").write_text(json.dumps(
        [dict(tema=etiqueta[g], region=int(g), textos_tuyos=int(tamanos.get(g, 0))) for g in orden_k],
        ensure_ascii=False, indent=1), encoding="utf-8")
else:
    # ---------- temas anclados: el de las frases-prototipo más parecidas (promedio de sus 2 mejores) ----------
    (DATA / "temas.json").unlink(missing_ok=True)
    nombres_temas = list(TEMAS)
    P = embeber([f for t in nombres_temas for f in TEMAS[t]])
    de_tema = np.repeat(np.arange(len(nombres_temas)), [len(TEMAS[t]) for t in nombres_temas])
    S = np.stack([np.sort(X @ P[de_tema == i].T, axis=1)[:, -2:].mean(axis=1) for i in range(len(nombres_temas))], axis=1)
    orden = np.argsort(-S, axis=1)
    df["tema"] = [nombres_temas[i] for i in orden[:, 0]]
    df["tema_2"] = [nombres_temas[i] for i in orden[:, 1]]
    df["margen"] = np.take_along_axis(S, orden[:, :1], 1)[:, 0] - np.take_along_axis(S, orden[:, 1:2], 1)[:, 0]
df["doble"] = df["margen"] < df["margen"].quantile(FRACCION_DOBLE)
lupus = df["fuente"] == "Lupus"
print(f"margen mediano entre 1er y 2º tema: tuyos {df.loc[lupus, 'margen'].median():.3f}, "
      f"autores {df.loc[~lupus, 'margen'].median():.3f} · dobles: {df['doble'].mean():.0%}")

df.to_parquet(DATA / "textos.parquet")

conteo = pd.crosstab(df["tema"], df["fuente"] == "Lupus").reindex(nombres_temas, fill_value=0)
conteo.columns = ["autores", "Lupus"]
print(conteo.to_string())
