"""Compara cada capa de cada red con cada área del cerebro (ratón y mono).

    python cerebro_datos.py     # una vez: baja y resume los registros neuronales
    python comparar.py          # deja los pesos finales en modelos/
    python comparar_cerebro.py  # -> resultados/cerebro.csv y resultados/cerebro_techo.csv

A cada red se le muestran las mismas imágenes que vio el animal (en grises, reescaladas al tamaño de la
red) y se compara su representación con la de las neuronas con dos medidas:

* RSA: se arma la matriz de disimilitud entre todas las parejas de imágenes (1 - correlación) en la red
  y en el cerebro, y se correlacionan (Spearman).
* CKA lineal sin sesgo, la misma medida que se usa entre redes.

Las dos se dividen entre su techo de ruido: lo que se parecen entre sí dos mitades de las repeticiones
del mismo cerebro. 1 = la red se parece al cerebro tanto como el cerebro a sí mismo (con el ruido de la
medición); 0 = nada.
"""
import csv

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import rankdata

import config as C
from comparar import Gram, hsic
from datos import dispositivo
from modelos import Red

FUENTES = {"raton": "Ratón (Allen)", "mono": "Mono (Majaj y Hong)"}
N_MONO = 1280  # imágenes del mono que se usan (160 por categoría); las 3 200 no caben en memoria a 64x64


def cargar_fuente(nombre):
    ruta = C.DATOS / "cerebro" / f"{nombre}.npz"
    if not ruta.exists():
        return None
    d = np.load(ruta)
    idx = np.arange(len(d["imagenes"]))
    if nombre == "mono":
        g = np.random.default_rng(0)
        cat = d["categoria"]
        idx = np.sort(np.concatenate([g.choice(np.where(cat == c)[0], N_MONO // 8, replace=False)
                                      for c in np.unique(cat)]))
    areas = [str(a) for a in d["areas"]]
    resp = {a: {k: d[a + s][idx] for k, s in (("total", ""), ("a", "_a"), ("b", "_b"))} for a in areas}
    return torch.from_numpy(d["imagenes"][idx]), areas, resp


def a_entrada(imagenes):
    """uint8 [N,128,128] en grises -> float [N,3,LADO,LADO] (tres canales iguales)."""
    x = imagenes.float()[:, None] / 255.0
    x = F.interpolate(x, size=(C.LADO, C.LADO), mode="bilinear", antialias=True, align_corners=False)
    return x.expand(-1, 3, -1, -1).contiguous()


def triangulo(m):
    i, j = np.triu_indices(len(m), 1)
    return m[i, j]


def rdm_de_gram(k):
    """Matriz de disimilitud 1 - correlación a partir del producto punto de vectores ya centrados."""
    d = np.sqrt(np.clip(np.diag(k), 1e-12, None))
    return 1 - k / np.outer(d, d)


def centrar_filas(x):
    return x - x.mean(1, keepdims=True)


def rdm_neuronal(r):
    z = (r - r.mean(0)) / (r.std(0) + 1e-6)  # cada neurona con el mismo peso
    z = centrar_filas(z).astype(np.float64)
    return rdm_de_gram(z @ z.T), z


def spearman(a, b):
    return np.corrcoef(rankdata(a), rankdata(b))[0, 1]


def cka(ga, gb):
    den = hsic(ga, ga) * hsic(gb, gb)
    return (hsic(ga, gb) / torch.sqrt(den)).item() if den > 0 else 0.0


def main():
    dev = dispositivo()
    redes = [r for r in C.nombres_redes() if (C.MODELOS / f"{r}.pt").exists()]
    if not redes:
        raise SystemExit(f"No hay pesos en {C.MODELOS}; corre antes comparar.py")
    filas, techos = [], []
    for fuente in FUENTES:
        datos = cargar_fuente(fuente)
        if datos is None:
            print(f"Sin datos de {fuente}; corre cerebro_datos.py")
            continue
        imagenes, areas, resp = datos
        x = a_entrada(imagenes)
        neuro = {}
        for area in areas:
            rdm_t, z_t = rdm_neuronal(resp[area]["total"])
            rdm_a, z_a = rdm_neuronal(resp[area]["a"])
            rdm_b, z_b = rdm_neuronal(resp[area]["b"])
            r = spearman(triangulo(rdm_a), triangulo(rdm_b))
            techo_rsa = 2 * r / (1 + r)  # Spearman-Brown: de media mitad a todos los datos
            c = cka(Gram(torch.from_numpy(z_a).float()), Gram(torch.from_numpy(z_b).float()))
            techo_cka = 2 * c / (1 + c)
            neuro[area] = (triangulo(rdm_t), Gram(torch.from_numpy(z_t).float()), techo_rsa, techo_cka)
            techos.append({"fuente": fuente, "area": area, "neuronas": resp[area]["total"].shape[1],
                           "imagenes": len(imagenes), "techo_rsa": round(techo_rsa, 4), "techo_cka": round(techo_cka, 4)})
            print(f"{fuente} {area}: {resp[area]['total'].shape[1]} neuronas, techo RSA {techo_rsa:.2f}, "
                  f"CKA {techo_cka:.2f}", flush=True)

        for nombre in redes:
            arq, objetivo, semilla = C.separar(nombre)
            red = Red(objetivo, arq)
            red.load_state_dict({k: v.float() if v.is_floating_point() else v
                                 for k, v in torch.load(C.MODELOS / f"{nombre}.pt", map_location="cpu").items()})
            red = red.to(dev).eval()
            acts = {c: [] for c in C.CAPAS}
            with torch.no_grad():
                for i in range(0, len(x), 128):
                    for c, a in red.cod(x[i:i + 128].to(dev), todas=True).items():
                        acts[c].append(a.reshape(len(a), -1).float().cpu())
            for c in C.CAPAS:
                f = torch.cat(acts[c])
                acts[c] = None
                g = Gram(f - f.mean(0))  # CKA: características centradas
                fc = f - f.mean(1, keepdim=True)  # RSA: correlación entre imágenes
                rdm = triangulo(rdm_de_gram((fc @ fc.t()).double().numpy()))
                del f, fc
                for area in areas:
                    t_rdm, g_n, techo_rsa, techo_cka = neuro[area]
                    rsa, ck = spearman(rdm, t_rdm), cka(g, g_n)
                    filas.append({"fuente": fuente, "area": area, "red": nombre, "arquitectura": arq,
                                  "objetivo": objetivo, "semilla": semilla, "capa": c,
                                  "rsa": round(rsa, 4), "rsa_norm": round(rsa / techo_rsa, 4),
                                  "cka": round(ck, 4), "cka_norm": round(ck / techo_cka, 4)})
            mejor = max((f for f in filas if f["red"] == nombre and f["fuente"] == fuente), key=lambda f: f["rsa_norm"])
            print(f"  {nombre}: mejor {mejor['area']} {mejor['capa']} RSA normalizado {mejor['rsa_norm']:.2f}",
                  flush=True)

    C.RESULTADOS.mkdir(parents=True, exist_ok=True)
    for archivo, datos in (("cerebro.csv", filas), ("cerebro_techo.csv", techos)):
        with open(C.RESULTADOS / archivo, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(datos[0]))
            w.writeheader()
            w.writerows(datos)
    print("Listo:", C.RESULTADOS / "cerebro.csv")


if __name__ == "__main__":
    main()
