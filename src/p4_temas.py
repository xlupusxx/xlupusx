"""Paso 4 · Temas de todos los textos (tuyos y de los autores), SOLO por contenido.

Para comparar únicamente la esencia, cada texto pasa por: español (paso 3) -> sin formato
(normalizar) -> ortografía moderna -> embedding -> sin sesgo de longitud.
Los nombres dentro de los textos se conservan; de las cartas solo se quitó el encabezado
del destinatario (paso 1).

Temas ANCLADOS (temas_def.py) y no agrupamiento libre: con KMeans la silueta salía ~0.03
(no hay grupos nítidos) y los grupos se formaban por autor, no por tema. Así, cada texto va
al tema cuyas frases-prototipo se le parecen más: la misma regla para todos.

Si la diferencia (margen) entre el primer y el segundo tema es menor que MARGEN_DOBLE, el texto
queda marcado como "doble": en el paso 5 cuenta en los dos temas.

Tus correcciones: copia data/revision_temas.csv a temas_manual.csv (en ~/xlupusx, fuera de git) y
llena la columna "correcto": "sí" si el tema está bien, o el nombre del tema bueno (tal cual está en
temas_def.py). Las filas vacías no cuentan. Vuelve a correr desde este paso: tus respuestas mandan
sobre lo automático (tema_auto guarda lo que salió solo).

Salidas: data/textos.parquet (una fila por texto, con sus datos extra y su tema)
         data/contenido.npy  (vector de contenido de cada texto, mismo orden)
         data/revision_temas.csv  (muestra de tus textos para que confirmes o corrijas su tema)
"""
import numpy as np
import pandas as pd
from config import DATA, EXCLUIR, MARGEN_DOBLE, SEMILLA, TEMAS_MANUAL
from limpieza import modernizar, normalizar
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

# ---------- tema = el de las frases-prototipo más parecidas (promedio de sus 2 mejores) ----------
nombres_temas = list(TEMAS)
P = embeber([f for t in nombres_temas for f in TEMAS[t]])                 # todas las frases-prototipo
de_tema = np.repeat(np.arange(len(nombres_temas)), [len(TEMAS[t]) for t in nombres_temas])
S = np.stack([np.sort(X @ P[de_tema == i].T, axis=1)[:, -2:].mean(axis=1) for i in range(len(nombres_temas))], axis=1)
orden = np.argsort(-S, axis=1)
df["tema"] = [nombres_temas[i] for i in orden[:, 0]]
df["tema_2"] = [nombres_temas[i] for i in orden[:, 1]]
df["margen"] = np.take_along_axis(S, orden[:, :1], 1)[:, 0] - np.take_along_axis(S, orden[:, 1:2], 1)[:, 0]
df["doble"] = df["margen"] < MARGEN_DOBLE
df["tema_auto"] = df["tema"]
lupus = df["fuente"] == "Lupus"
print(f"margen mediano entre 1er y 2º tema: tuyos {df.loc[lupus, 'margen'].median():.3f}, "
      f"autores {df.loc[~lupus, 'margen'].median():.3f} · dobles: {df['doble'].mean():.0%}")

# ---------- tus correcciones (temas_manual.csv: id, correcto) ----------
SI = {"sí", "si", "ok", "x", "bien"}
if TEMAS_MANUAL.exists():
    manual = pd.read_csv(TEMAS_MANUAL, dtype={"correcto": str}).dropna(subset=["correcto"])
    manual["correcto"] = manual["correcto"].str.strip()
    manual = manual[manual["correcto"] != ""].set_index("id")["correcto"]
    desconocidos = set(manual) - set(nombres_temas) - SI
    assert not desconocidos, f"temas que no existen en temas_def.py: {desconocidos}"
    fila = lupus & df["id"].isin(manual.index)
    respuesta = df.loc[fila, "id"].map(manual)
    df.loc[fila, "tema"] = respuesta.where(~respuesta.str.lower().isin(SI), df.loc[fila, "tema_auto"])
    df.loc[fila, "doble"] = False                       # ya lo decidiste tú
    cambiados = (df.loc[fila, "tema"] != df.loc[fila, "tema_auto"]).sum()
    print(f"tus correcciones: {fila.sum()} textos revisados, {cambiados} cambiaron de tema "
          f"(acierto automático {1 - cambiados / max(fila.sum(), 1):.0%})")
df.to_parquet(DATA / "textos.parquet")

# ---------- muestra para revisar: los 30 más dudosos + 2 al azar de cada tema ----------
yo = df[lupus]
dudosos = yo.nsmallest(30, "margen")
resto = yo.drop(dudosos.index)
azar = resto.sample(frac=1, random_state=SEMILLA).groupby("tema").head(2)
revision = pd.concat([dudosos, azar]).assign(extracto=lambda d: d["texto"].str.slice(0, 300).str.replace("\n", " "),
                                             correcto="")
revision.assign(id=revision["id"].astype(int))[["id", "tema", "tema_2", "margen", "correcto", "extracto"]].round(3) \
    .to_csv(DATA / "revision_temas.csv", index=False)
print(f"data/revision_temas.csv: {len(revision)} textos tuyos para revisar")

conteo = pd.crosstab(df["tema"], df["fuente"] == "Lupus").reindex(nombres_temas, fill_value=0)
conteo.columns = ["autores", "Lupus"]
print(conteo.to_string())
