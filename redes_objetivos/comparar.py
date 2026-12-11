"""Compara las representaciones internas de todas las redes con CKA, capa por capa.

    python comparar.py

Para cada red y cada capa toma las activaciones sobre las mismas N_SONDA imágenes de
prueba y calcula CKA lineal (versión sin sesgo) entre todos los pares (red, capa).
Además entrena una sonda lineal por capa: cuánto de la clase de la imagen se puede leer
linealmente de esa representación, aunque la red nunca haya visto etiquetas.

Con 3 arquitecturas son 42 redes; tarda unos minutos.

Escribe resultados/cka.npz, resultados/cka.csv, resultados/sonda_lineal.csv,
resultados/entrenamiento.csv y modelos/<red>.pt (pesos finales en float16).
"""
import argparse
import csv

import numpy as np
import torch
import torch.nn.functional as F

import config as C
from datos import a_float, a_grises, cargar, dispositivo
from entrenar import ruta_ckpt
from modelos import Red


def entrada_nativa(objetivo, x):
    """Las mismas imágenes, en el formato que cada red sabe ver: la de colorización solo
    conoce imágenes en grises; las demás las ven en color, sin ruido ni rotación."""
    return a_grises(x) if objetivo == "colorizacion" else x


def promediar(a):
    """Promedio espacial (CNN/ResNet: [B,C,H,W]) o sobre las fichas (ViT: [B,64,C])."""
    return a.mean(dim=(2, 3)) if a.dim() == 4 else a.mean(dim=1) if a.dim() == 3 else a


@torch.no_grad()
def activaciones(red, objetivo, x_uint8, dev, lote=250, promedio=False):
    salida = {c: [] for c in C.CAPAS}
    for i in range(0, len(x_uint8), lote):
        x = entrada_nativa(objetivo, a_float(x_uint8[i:i + lote].to(dev)))
        for c, a in red.cod(x, todas=True).items():
            if promedio:
                a = promediar(a)
            salida[c].append(a.float().cpu())
    return {c: torch.cat(v) for c, v in salida.items()}


class Gram:
    """Matriz de Gram lineal lista para el HSIC sin sesgo (Song et al. 2012). Se guarda en float32
    (con 42 redes x 5 capas son 210 matrices) y las sumas se hacen en float64."""

    def __init__(self, a):
        x = a.reshape(len(a), -1)
        k = (x @ x.t()).double()
        k.fill_diagonal_(0)
        self.fila = k.sum(1)
        self.total = self.fila.sum()
        self.escala = k.abs().max()
        self.k = (k / self.escala).float()


def hsic(a, b):
    n = a.k.shape[0]
    prod = (a.k * b.k).sum(dtype=torch.float64) * a.escala * b.escala
    t = prod + a.total * b.total / ((n - 1) * (n - 2)) - 2 / (n - 2) * (a.fila @ b.fila)
    return t / (n * (n - 3))


def sonda_lineal(f_tr, y_tr, f_te, y_te, dev, pasos=300):
    """Regresión logística sobre activaciones promediadas espacialmente."""
    media, desv = f_tr.mean(0), f_tr.std(0) + 1e-6
    f_tr, f_te = ((f_tr - media) / desv).to(dev), ((f_te - media) / desv).to(dev)
    torch.manual_seed(0)
    w = torch.nn.Linear(f_tr.shape[1], 10).to(dev)
    opt = torch.optim.Adam(w.parameters(), lr=1e-2, weight_decay=1e-4)
    y_tr = y_tr.to(dev)
    for _ in range(pasos):
        opt.zero_grad()
        F.cross_entropy(w(f_tr), y_tr).backward()
        opt.step()
    with torch.no_grad():
        return (w(f_te).argmax(1).cpu() == y_te).float().mean().item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sinteticos", action="store_true")
    a = ap.parse_args()

    dev = dispositivo()
    xtr, ytr, xte, yte = cargar(a.sinteticos)
    n = min(C.N_SONDA, len(xte))
    m = min(C.N_SONDA_LINEAL, len(xtr))
    x_sonda, y_sonda = xte[:n], yte[:n]
    g = torch.Generator().manual_seed(0)
    idx_tr = torch.randperm(len(xtr), generator=g)[:m]

    redes = [r for r in C.nombres_redes() if ruta_ckpt(r).exists()]
    faltan = sorted(set(C.nombres_redes()) - set(redes))
    if faltan:
        print("Aviso: faltan por entrenar:", ", ".join(faltan))

    C.RESULTADOS.mkdir(parents=True, exist_ok=True)
    (C.RAIZ / "modelos").mkdir(exist_ok=True)
    grams, sondas, entreno = [], [], []
    for r in redes:
        arq, objetivo, semilla = C.separar(r)
        ck = torch.load(ruta_ckpt(r), map_location="cpu", weights_only=False)
        if ck.get("sinteticos", False) != a.sinteticos:
            raise SystemExit(f"{r}: su checkpoint es de datos {'sintéticos' if ck.get('sinteticos') else 'reales'}; "
                             "borra checkpoints/ o usa la misma opción --sinteticos")
        red = Red(objetivo, arq)
        red.load_state_dict(ck["modelo"])
        red = red.to(dev).eval()
        torch.save({k: v.half() if v.is_floating_point() else v for k, v in red.state_dict().items()},
                   C.RAIZ / "modelos" / f"{r}.pt")
        if ck["historial"]:
            h = ck["historial"][-1]
            entreno.append({"red": r, "arquitectura": arq, "objetivo": objetivo, "semilla": semilla, "epocas": h["epoca"],
                            "perdida": round(h["perdida"], 5), "metrica_prueba": round(h["metrica_prueba"], 5),
                            "minutos": round(sum(e["segundos"] for e in ck["historial"]) / 60, 1)})

        act = activaciones(red, objetivo, x_sonda, dev)
        act_tr = activaciones(red, objetivo, xtr[idx_tr], dev, promedio=True)
        for c in C.CAPAS:
            grams.append(Gram(act[c]))
            acc = sonda_lineal(act_tr[c], ytr[idx_tr], promediar(act[c]), y_sonda, dev)
            sondas.append({"red": r, "arquitectura": arq, "objetivo": objetivo, "semilla": semilla, "capa": c, "precision": round(acc, 4)})
        print(f"{r}: listo  (sonda lineal global {sondas[-1]['precision']:.3f})", flush=True)

    k = len(grams)
    autos = [hsic(gm, gm) for gm in grams]
    for (r, c), au in zip([(r, c) for r in redes for c in C.CAPAS], autos):
        if au <= 0:
            print(f"Aviso: {r} {c} no tiene varianza (neuronas muertas); su CKA queda en 0")
    cka = np.eye(k)
    for i in range(k):
        for j in range(i + 1, k):
            den = autos[i] * autos[j]
            # una capa sin varianza (p. ej. todas sus neuronas muertas) no se parece a nada
            v = (hsic(grams[i], grams[j]) / torch.sqrt(den)).item() if den > 0 else 0.0
            cka[i, j] = cka[j, i] = v

    etiquetas = [(r, c) for r in redes for c in C.CAPAS]
    np.savez(C.RESULTADOS / "cka.npz", cka=cka, redes=np.array(redes), capas=np.array(C.CAPAS))
    with open(C.RESULTADOS / "cka.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["red_a", "capa_a", "red_b", "capa_b", "cka"])
        for i, (ra, ca) in enumerate(etiquetas):
            for j, (rb, cb) in enumerate(etiquetas):
                if j > i:
                    w.writerow([ra, ca, rb, cb, round(cka[i, j], 5)])
    for nombre, filas in (("sonda_lineal.csv", sondas), ("entrenamiento.csv", entreno)):
        if filas:
            with open(C.RESULTADOS / nombre, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(filas[0]))
                w.writeheader()
                w.writerows(filas)
    print(f"CKA de {len(redes)} redes x {len(C.CAPAS)} capas guardado en {C.RESULTADOS}")


if __name__ == "__main__":
    main()
