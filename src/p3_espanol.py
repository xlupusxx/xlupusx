"""Paso 3 · Todo en español: fragmentos de autores (catalogo.py) y tus textos en inglés.

- Descarga las obras (una sola vez), las corta en fragmentos y toma una muestra por autor.
- Traduce con el LLM local lo que no está en español (lo ya traducido se lee de la caché).

Salidas: data/autores.parquet (autor, categoria, libro, tipo, traduccion, texto, texto_es)
         data/corpus_es.parquet (tus textos + texto_es)
"""
import numpy as np
import pandas as pd
from catalogo import AUTORES
from config import DATA, FRAGMENTOS_POR_AUTOR, SEMILLA
from limpieza import idioma, verso_o_prosa
from utiles import fragmentar, gutenberg, traducir, wikisource, wikisource_indice

LEER = {"gutenberg": gutenberg, "wikisource": wikisource, "wikisource_indice": wikisource_indice}

# ---------- autores ----------
filas = []
for autor, info in AUTORES.items():
    pool = [dict(autor=autor, categoria=info["categoria"], traduccion=info["traduccion"],
                 libro=f"{sitio}:{ref}", tipo=tipo, texto=f)
            for sitio, ref, tipo, _ in info["fuentes"]
            for f in fragmentar(LEER[sitio](ref), solo_espanol=info["idioma"] == "es")]
    rng = np.random.default_rng(SEMILLA + sum(map(ord, autor)))     # muestra estable por autor
    muestra = rng.choice(len(pool), size=min(FRAGMENTOS_POR_AUTOR, len(pool)), replace=False)
    filas += [pool[i] for i in sorted(muestra)]
    print(f"  {autor:12s} {len(pool):5d} fragmentos -> {len(muestra)}")

aut = pd.DataFrame(filas)
aut["tipo"] = [verso_o_prosa(t) if tp == "mixto" else tp for t, tp in zip(aut["texto"], aut["tipo"])]
aut["texto_es"] = aut["texto"]
for autor, info in AUTORES.items():
    if info["idioma"] != "es":
        m = aut["autor"] == autor
        print(f"  traduciendo {m.sum()} fragmentos de {autor} ({info['idioma']})")
        aut.loc[m, "texto_es"] = traducir(aut.loc[m, "texto"].tolist(), info["idioma"])
aut.to_parquet(DATA / "autores.parquet")

# ---------- tus textos ----------
yo = pd.read_parquet(DATA / "corpus.parquet")
yo["idioma"] = yo["texto"].map(idioma)
yo["texto_es"] = yo["texto"]
m = yo["idioma"] == "en"
print(f"  traduciendo {m.sum()} textos tuyos del inglés")
yo.loc[m, "texto_es"] = traducir(yo.loc[m, "texto"].tolist(), "inglés")
yo.to_parquet(DATA / "corpus_es.parquet")
print(f"{len(aut)} fragmentos de {aut['autor'].nunique()} autores · {len(yo)} textos tuyos")
