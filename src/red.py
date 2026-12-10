"""Red neuronal no supervisada: mapa autoorganizado (SOM, red de Kohonen) y temas que salen de él.

La red es una rejilla de neuronas; cada una tiene un vector del mismo espacio que los embeddings.
Al entrenar, cada texto "jala" hacia sí a la neurona que más se le parece (su BMU) y, con menos
fuerza, a sus vecinas en la rejilla. Al final, textos parecidos caen en neuronas cercanas: un mapa.
Nadie le dice a la red qué temas hay: los temas son regiones del mapa (grupos de neuronas vecinas
y parecidas) y se nombran con las palabras que más distinguen a sus textos.
"""
import re
from collections import Counter
import numpy as np


# ====================== el mapa ======================
def entrenar_som(X, filas, cols, epocas=60, semilla=42):
    """SOM por lotes (determinista). X: vectores de largo 1. Devuelve W (filas·cols × d)."""
    rng = np.random.default_rng(semilla)
    rejilla = np.array([(i, j) for i in range(filas) for j in range(cols)], dtype=float)
    d2 = ((rejilla[:, None, :] - rejilla[None, :, :]) ** 2).sum(-1)     # distancia en la rejilla
    W = X[rng.choice(len(X), filas * cols, replace=len(X) < filas * cols)].copy()
    sigma0, sigma1 = max(filas, cols) / 2, 0.8
    for e in range(epocas):
        sigma = sigma0 * (sigma1 / sigma0) ** (e / max(epocas - 1, 1))   # el vecindario se encoge
        bmu = np.argmax(X @ W.T, axis=1)
        H = np.exp(-d2[bmu] / (2 * sigma ** 2))                          # textos × neuronas
        W = (H.T @ X) / H.sum(0)[:, None].clip(1e-9)
        W /= np.linalg.norm(W, axis=1, keepdims=True).clip(1e-9)
    return W, rejilla


def bmu(X, W):
    return np.argmax(X @ W.T, axis=1)


def error_topografico(X, W, rejilla):
    """Fracción de textos cuya 1ª y 2ª neurona no son vecinas en la rejilla (0 = mapa ordenado)."""
    orden = np.argsort(-(X @ W.T), axis=1)[:, :2]
    return float(np.mean(np.abs(rejilla[orden[:, 0]] - rejilla[orden[:, 1]]).max(1) > 1))


# ====================== temas = regiones del mapa ======================
def silueta(D, etiquetas):
    """Silueta media (D: distancias entre textos). Vectorizada: distancia media de cada texto a cada grupo."""
    grupos, etq = np.unique(etiquetas, return_inverse=True)
    uno = np.eye(len(grupos))[etq]                                    # textos × grupos
    n = uno.sum(0)
    media = D @ uno / np.maximum(n - uno, 1)                          # sin contarse a sí mismo
    dentro = media[np.arange(len(etq)), etq]
    media[np.arange(len(etq)), etq] = np.inf
    fuera = media.min(1)
    s = (fuera - dentro) / np.maximum(dentro, fuera)
    return float(np.where(n[etq] > 1, s, 0).mean())


def regiones(W, X, k_min, k_max):
    """Agrupa las neuronas con textos (Ward) y elige cuántos temas hay con la mejor silueta de los
    textos. Devuelve (tema de cada neurona, numerados por tamaño: 0 = el más grande; siluetas por k)."""
    from scipy.cluster.hierarchy import fcluster, linkage
    asig = bmu(X, W)
    usadas = np.unique(asig)
    Z = linkage(W[usadas], "ward")
    D = 1 - X @ X.T
    sil, etiquetas = {}, {}
    for k in range(k_min, min(k_max, len(usadas)) + 1):
        etq = np.full(len(W), -1)
        etq[usadas] = fcluster(Z, k, "maxclust") - 1
        sil[k], etiquetas[k] = silueta(D, etq[asig]), etq
    k = max(sil, key=sil.get)
    etq = etiquetas[k]
    sin = etq < 0                                       # neuronas sin textos: región de la más parecida
    etq[sin] = etq[~sin][np.argmax(W[sin] @ W[~sin].T, axis=1)]
    tamano = np.bincount(etq[asig], minlength=k)
    rango = np.empty(k, int); rango[np.argsort(-tamano, kind="stable")] = np.arange(k)
    return rango[etq], sil


# ====================== nombres: palabras que distinguen a cada tema ======================
_VACIAS = set("""a al algo algunos ante antes aquel aquella aqui así aun aunque bien cada casi como con contra cual cuando
de del desde donde dos e el ella ellas ellos en entre era eran es esa esas ese eso esos esta estaba estado estar este
esto estos fue fueron ha había han hasta hay he la las le les lo los más me mi mis mismo mucho muy nada ni no nos
nosotros o otra otras otro otros para pero poco por porque que qué quien se sea ser si sí sido sin sobre solo son su sus
también tan tanto te ti tiene tienen todo todos tu tus tú un una uno unos usted vez y ya yo mí él puede puedo hace hacer
voy va ver cosa cosas así eres estoy está están estás soy sé creo tengo tener quiero sido siempre nunca ahora hoy aún
ese esa algo alguien bueno mejor menos tal tanto donde dónde cómo cuál cuándo porqué pues entonces luego toda todas
veces parte podía podría puede pueden quién quien crees cree creía logrado sabes sabe saber digo dice decir dijo hecho
haber había habría haya sería será siendo hacia mientras demasiado incluso quizá quizás vida cosa forma manera
momento tiempo día días años nadie mucha muchas muchos pocos poca cual cuales tuve tenía tienes estaba estoy
estar siento sentir ningún ninguna cierto realmente simplemente solamente mismo misma después antes además""".split())


def _propios(textos):
    """Palabras que casi siempre van con mayúscula a media oración: nombres de personas o lugares."""
    may, todas = Counter(), Counter()
    for t in textos:
        for m in re.finditer(r"(?<![.!?¿¡\n])\s+([A-Za-záéíóúñüÁÉÍÓÚÑÜ]+)", t):
            w = m.group(1)
            todas[w.lower()] += 1
            may[w.lower()] += w[0].isupper()
    return {w for w, n in todas.items() if may[w] / n > 0.5}


def nombres(textos, etiquetas, n_palabras=3):
    """c-TF-IDF por documentos: palabras que aparecen en muchos textos de un tema y en pocos de los
    demás. Se saltan palabras vacías y nombres propios (no deben nombrar un tema)."""
    textos = list(textos)
    propios = _propios(textos)
    docs = [{w for w in re.findall(r"[a-záéíóúñü]+", t.lower())
             if len(w) > 3 and w not in _VACIAS and w not in propios} for t in textos]
    etiquetas = np.asarray(etiquetas)
    en_todos = Counter(w for d in docs for w in d)
    salida = {}
    for g in sorted(set(etiquetas)):
        idx = np.flatnonzero(etiquetas == g)
        en_g = Counter(w for i in idx for w in docs[i])
        peso = {w: (k / len(idx)) * np.log(len(docs) / en_todos[w])
                for w, k in en_g.items() if k >= max(3, 0.1 * len(idx))}
        salida[g] = " · ".join(w for w, _ in sorted(peso.items(), key=lambda x: -x[1])[:n_palabras]) or f"tema {g + 1}"
    return salida
