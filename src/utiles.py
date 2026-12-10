"""Herramientas compartidas: descargas, modelos (con caché en disco), corrección de longitud y estilo."""
import hashlib
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
import numpy as np
import pandas as pd
from config import CACHE, DATA, DISPOSITIVO, MODELO_EMB, MODELO_LLM, PALABRAS_FRAGMENTO
from limpieza import es_espanol


# ====================== descargas (una sola vez; luego se leen del disco) ======================
def descargar(url, ruta, intentos=6):
    if not ruta.exists():
        ruta.parent.mkdir(parents=True, exist_ok=True)
        req = urllib.request.Request(url, headers={"User-Agent": "xlupusx-estudio-personal"})
        for k in range(intentos):
            try:
                ruta.write_bytes(urllib.request.urlopen(req, timeout=60).read())
                break
            except urllib.error.HTTPError as e:      # 429 = "demasiadas peticiones": esperar y reintentar
                if e.code != 429 or k == intentos - 1:
                    raise
                time.sleep(10 * (k + 1))
        time.sleep(1)                                 # cortesía con el servidor
    return ruta.read_text(encoding="utf-8", errors="ignore")


def gutenberg(libro_id):
    """Texto de un libro de Gutenberg sin la licencia, sin el primer 5% (prólogos) ni el último 3%."""
    t = descargar(f"https://www.gutenberg.org/cache/epub/{libro_id}/pg{libro_id}.txt",
                  CACHE / "gutenberg" / f"{libro_id}.txt")
    ini, fin = re.search(r"\*\*\* ?START OF.*?\*\*\*", t), re.search(r"\*\*\* ?END OF", t)
    t = t[ini.end() if ini else 0: fin.start() if fin else len(t)]
    return t[int(len(t) * 0.05): int(len(t) * 0.97)]


def _wikisource_html(pagina):
    p = urllib.parse.urlencode({"action": "parse", "page": pagina, "prop": "text",
                                "format": "json", "formatversion": 2})
    ruta = CACHE / "wikisource" / (re.sub(r"[^\w]+", "_", pagina) + ".json")
    return json.loads(descargar("https://es.wikisource.org/w/api.php?" + p, ruta))["parse"]["text"]


def wikisource(pagina):
    """Texto limpio de una página de Wikisource (sin encabezados, notas ni números de página)."""
    from bs4 import BeautifulSoup
    sopa = BeautifulSoup(_wikisource_html(pagina), "html.parser")
    for e in sopa.select("style, script, table, sup, #headertemplate, .ws-noexport, .noprint, "
                         ".reference, .references, .mw-editsection, .pagenum, .ws-pagenum"):
        e.decompose()
    for br in sopa.find_all("br"):
        br.replace_with("\n")
    bloques = [b.get_text().strip() for b in sopa.find_all(["p", "div", "dd", "li"]) if not b.find(["p", "div"])]
    return "\n\n".join(b for b in bloques if b)


def wikisource_indice(pagina):
    """Todas las páginas enlazadas desde un índice (p. ej. cada poema de Las flores del mal)."""
    from bs4 import BeautifulSoup
    sopa = BeautifulSoup(_wikisource_html(pagina), "html.parser")
    titulos = dict.fromkeys(urllib.parse.unquote(a["href"][6:]).replace("_", " ")
                            for a in sopa.select("a[href^='/wiki/']"))
    return "\n\n".join(wikisource(t) for t in titulos if ":" not in t)


def _palabras(texto):
    return len(texto.split())


def _partir(texto, maximo):
    """Parte un texto de más de `maximo` palabras en trozos parejos, sin perder nada.
    Corta entre versos si es verso y entre oraciones si es prosa; una oración enorme, entre palabras."""
    n = _palabras(texto)
    if n <= maximo:
        return [texto]
    lineas = [l for l in texto.split("\n") if l.strip()]
    if len(lineas) >= 4 and sum(map(len, lineas)) / len(lineas) < 55:         # verso: unidad = verso
        unidades, junta = lineas, "\n"
    else:                                                                      # prosa: unidad = oración
        unidades, junta = [o for o in re.split(r"(?<=[.!?…;:»])\s+", texto) if o.strip()], " "
    if any(_palabras(u) > maximo for u in unidades):                           # oración enorme: por palabras
        unidades = [" ".join(texto.split()[i:i + maximo // 2]) for i in range(0, n, maximo // 2)]
        junta = " "
    meta = n / -(-n // maximo)                                                 # largo parejo de cada trozo
    trozos, actual = [], []
    for u in unidades:
        if actual and _palabras(junta.join(actual + [u])) > maximo:
            trozos.append(junta.join(actual)); actual = []
        actual.append(u)
        if _palabras(junta.join(actual)) >= meta:
            trozos.append(junta.join(actual)); actual = []
    if actual:
        resto = junta.join(actual)
        if trozos and _palabras(resto) < meta / 3:                             # resto corto: al anterior
            trozos[-1] += junta + resto
        else:
            trozos.append(resto)
    return trozos


_MESES = set("enero febrero marzo abril mayo junio julio agosto septiembre octubre noviembre diciembre".split())


def _enlaces(pagina):
    """Títulos de las páginas de obras (espacio principal) enlazadas desde una página."""
    from bs4 import BeautifulSoup
    sopa = BeautifulSoup(_wikisource_html(pagina), "html.parser")
    titulos = dict.fromkeys(urllib.parse.unquote(a["href"][6:]).replace("_", " ").split("#")[0]
                            for a in sopa.select("a[href^='/wiki/']"))
    return [t for t in titulos if t and ":" not in t and t.lower() not in _MESES]   # sin calendarios


def wikisource_autor(pagina, excluir=(), minimo_palabras=150):
    """Obras enlazadas desde una página de autor (p. ej. "Autor:César Vallejo"), sin las de `excluir`
    (prosa, cartas de otros, países, editoriales...; "Texto*" excluye todo lo que empiece así). Si una obra es un libro-índice (poco texto propio),
    se leen sus poemas. Cada poema entra una sola vez aunque esté enlazado en dos lugares."""
    prefijos = tuple(x[:-1] for x in excluir if x.endswith("*"))       # "Carta de*" = todo lo que empiece así
    vistos, textos = {pagina, *excluir}, []

    def leer(titulo, profundidad):
        if titulo in vistos or (prefijos and titulo.startswith(prefijos)):
            return
        vistos.add(titulo)
        try:
            t = wikisource(titulo)
        except Exception as e:                        # página que no existe o no se pudo leer
            print(f"    (sin texto: {titulo}: {type(e).__name__})")
            return
        if len(t.split()) >= minimo_palabras:
            textos.append(t)
        elif profundidad:                             # libro-índice: sus poemas
            for hijo in _enlaces(titulo):
                leer(hijo, profundidad - 1)
        elif len(t.split()) >= 20:                    # poema corto
            textos.append(t)

    for obra in _enlaces(pagina):
        leer(obra, 1)
    return "\n\n".join(textos)


def fragmentar(texto, solo_espanol=True):
    """Junta párrafos hasta tener entre PALABRAS_FRAGMENTO[0] y [1] palabras.
    Los párrafos más largos que el máximo NO se tiran: se parten en trozos (ver _partir)."""
    minimo, maximo = PALABRAS_FRAGMENTO
    frags, actual = [], []
    for p in (p.strip() for p in re.split(r"\n\s*\n", texto.replace("\r", ""))):
        if not p:
            continue
        actual.append(p)
        bloque = "\n\n".join(actual)
        n = _palabras(bloque)
        if n >= minimo:
            frags += _partir(bloque, maximo)
            actual = []
    return [f for f in frags if _palabras(f) >= minimo // 2                     # sin restos sueltos
            and sum(c.isalpha() for c in f) / len(f) > 0.7                      # sin índices ni notas
            and (es_espanol(f) or not solo_espanol)]


# ====================== modelos con caché (solo se calcula lo nuevo) ======================
def _clave(*partes):
    return hashlib.sha1("\x1f".join(map(str, partes)).encode()).hexdigest()


def _cache(nombre):
    ruta = CACHE / f"{nombre}.parquet"
    return ruta, (dict(pd.read_parquet(ruta).itertuples(index=False)) if ruta.exists() else {})


def _guardar(ruta, cache):
    pd.DataFrame({"clave": list(cache), "valor": list(cache.values())}).to_parquet(ruta)


_emb = None
def embeber(textos):
    """Embeddings normalizados (largo 1). Los textos ya vistos se leen de la caché."""
    global _emb
    ruta, cache = _cache("embeddings")
    claves = [_clave(MODELO_EMB, t) for t in textos]
    faltan = {k: t for k, t in zip(claves, textos) if k not in cache}
    if faltan:
        if _emb is None:
            from sentence_transformers import SentenceTransformer
            _emb = SentenceTransformer(MODELO_EMB, device=DISPOSITIVO)
        vecs = _emb.encode(list(faltan.values()), batch_size=8, normalize_embeddings=True)
        cache.update(zip(faltan, map(list, vecs)))
        _guardar(ruta, cache)
    return np.array([cache[k] for k in claves], dtype=np.float32)


_llm = None
INSTRUCCION = ("Eres un traductor literario profesional. Traduce al español el siguiente fragmento "
               "escrito en {idioma}. Sé fiel al sentido y al tono; conserva los saltos de línea si es verso. "
               "Responde SOLO con la traducción, sin títulos, notas ni comentarios.\n\n{texto}")

def traducir(textos, idioma):
    """Traducción con el LLM local (MLX). Lo ya traducido se lee de la caché (~10 s por fragmento)."""
    global _llm
    ruta, cache = _cache("traducciones")
    claves = [_clave(MODELO_LLM, idioma, t) for t in textos]
    faltan = [(k, t) for k, t in dict(zip(claves, textos)).items() if k not in cache]
    if faltan:
        from mlx_lm import generate, load
        from mlx_lm.sample_utils import make_sampler
        if _llm is None:
            _llm = load(MODELO_LLM)
        modelo, tok = _llm
        for i, (k, t) in enumerate(faltan):
            msg = [{"role": "user", "content": INSTRUCCION.format(idioma=idioma, texto=t)}]
            prompt = tok.apply_chat_template(msg, add_generation_prompt=True, tokenize=False)
            cache[k] = generate(modelo, tok, prompt=prompt, sampler=make_sampler(temp=0.0),
                                max_tokens=int(len(tok.encode(t)) * 2.2) + 50).strip()
            if i % 10 == 0:                           # guarda cada 10: si se interrumpe, no se pierde
                print(f"   traduciendo {i}/{len(faltan)}", flush=True)
                _guardar(ruta, cache)
        _guardar(ruta, cache)
    return [cache[k] for k in claves]


# ====================== temas en uso ======================
def lista_temas():
    """Los temas del último paso 4: los descubiertos por la red (data/temas.json) o los fijos."""
    ruta = DATA / "temas.json"
    if ruta.exists():
        return [t["tema"] for t in json.loads(ruta.read_text(encoding="utf-8"))]
    from temas_def import TEMAS
    return list(TEMAS)


# ====================== sesgo de longitud ======================
def quitar_longitud(X, palabras):
    """Quita de cada vector la parte que solo cambia con el largo del texto (regresión lineal
    contra log(palabras)) y lo vuelve a largo 1. Si no, los textos cortos se juntan por ser cortos."""
    z = np.log(np.asarray(palabras, dtype=float).clip(1))
    z = (z - z.mean())[:, None]
    b = np.linalg.lstsq(z, X - X.mean(axis=0), rcond=None)[0]
    Xr = X - z @ b
    return Xr / np.linalg.norm(Xr, axis=1, keepdims=True).clip(1e-9)


def sesgo_longitud(X, palabras, k=10):
    """1.0 = los vecinos más cercanos no se eligen por largo; cerca de 0 = sí."""
    z = np.log(np.asarray(palabras, dtype=float).clip(1))
    S = X @ X.T
    np.fill_diagonal(S, -np.inf)
    vecinos = np.argsort(-S, axis=1)[:, :k]
    azar = np.random.default_rng(0).integers(0, len(z), size=(len(z), k))
    return np.abs(z[:, None] - z[vecinos]).mean() / np.abs(z[:, None] - z[azar]).mean()


# ====================== estilo de gráficas ======================
AZUL, NARANJA, AQUA, GRIS = "#257de0", "#f47230", "#00b894", "#b8b8b8"
TINTA, TINTA2 = "#191919", "#666666"

def estilo():
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "axes.spines.top": False, "axes.spines.right": False, "font.size": 9, "figure.dpi": 150,
        "axes.edgecolor": TINTA2, "xtick.color": TINTA2, "ytick.color": TINTA2,
        "axes.labelcolor": TINTA, "axes.titlecolor": TINTA, "axes.titlelocation": "left",
        "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "axes.axisbelow": True})
    return plt


def rampa(colores):
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list("rampa", colores)

SECUENCIAL = ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1757ac"]
DIVERGENTE = ["#1757ac", "#84b9f3", "#f2f2f2", "#f6a77a", "#c2521a"]
