"""Paso 3 · Todo en español: fragmentos de autores (catalogo.py) y tus textos en inglés.

- Descarga las obras (una sola vez), las corta en fragmentos y toma una muestra por autor.
- Traduce con el LLM local lo que no está en español (lo ya traducido se lee de la caché).
  Cada fuente puede tener su propio idioma (p. ej. el diario de Baudelaire, en francés).

Salidas: data/autores.parquet (autor, categoria, libro, tipo, idioma, traduccion, texto, texto_es)
         data/corpus_es.parquet (tus textos + texto_es)
"""
import numpy as np
import pandas as pd
from catalogo import AUTORES, idioma_de, traduccion_de
from config import DATA, FRAGMENTOS_POR_AUTOR, FRAGMENTOS_TRADUCIDOS, SEMILLA
from limpieza import idioma, verso_o_prosa
from utiles import fragmentar, gutenberg, traducir, wikisource, wikisource_autor, wikisource_indice

LEER = {"gutenberg": gutenberg, "wikisource": wikisource, "wikisource_indice": wikisource_indice,
        "wikisource_autor": wikisource_autor}


def leer(fuente):
    """Texto de una fuente; si falla (página que no existe, red), avisa y sigue con las demás."""
    try:
        ref = fuente[1]
        return LEER[fuente[0]](*ref) if isinstance(ref, tuple) else LEER[fuente[0]](ref)
    except Exception as e:
        print(f"  ! no se pudo leer {fuente[0]}:{fuente[1]} ({type(e).__name__}: {e})")
        return ""

# ---------- autores ----------
filas = []
for autor, info in AUTORES.items():
    pool = [dict(autor=autor, categoria=info["categoria"], idioma=idioma_de(info, f),
                 traduccion=traduccion_de(info, f), libro=f"{f[0]}:{f[1]}", tipo=f[2], texto=frag)
            for f in info["fuentes"]
            for frag in fragmentar(leer(f), solo_espanol=idioma_de(info, f) == "es")]
    if not pool:
        print(f"  ! {autor}: sin fragmentos, queda fuera")
        continue
    traduce = any(p["idioma"] != "es" for p in pool)
    tope = FRAGMENTOS_TRADUCIDOS if traduce else FRAGMENTOS_POR_AUTOR
    rng = np.random.default_rng(SEMILLA + sum(map(ord, autor)))     # muestra estable por autor
    muestra = rng.choice(len(pool), size=min(tope, len(pool)), replace=False)
    filas += [pool[i] for i in sorted(muestra)]
    print(f"  {autor:18s} {len(pool):5d} fragmentos -> {len(muestra)}")

aut = pd.DataFrame(filas)
aut["tipo"] = [verso_o_prosa(t) if tp == "mixto" else tp for t, tp in zip(aut["texto"], aut["tipo"])]
aut["texto_es"] = aut["texto"]
for (autor, lengua), g in aut[aut["idioma"] != "es"].groupby(["autor", "idioma"], sort=False):
    print(f"  traduciendo {len(g)} fragmentos de {autor} ({lengua})")
    aut.loc[g.index, "texto_es"] = traducir(g["texto"].tolist(), lengua)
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
