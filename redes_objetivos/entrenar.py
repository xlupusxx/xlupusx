"""Entrena las redes, una por objetivo y semilla, con checkpoint al final de cada época.

    python entrenar.py                      # entrena todo lo que falte (retoma lo interrumpido)
    python entrenar.py --red vit-rotacion_s0     # solo una red
    python entrenar.py --arq vit                 # solo una arquitectura (cnn, resnet o vit)
    python entrenar.py --max-minutos 20     # se detiene limpio a los 20 min; vuelve a correrlo para seguir

Si el proceso se corta (se apaga la laptop, Colab se desconecta), al volver a correrlo
retoma desde la última época guardada.
"""
import argparse
import time

import torch
import torch.nn.functional as F

import config as C
from datos import a_float, a_grises, aumento_simclr, aumento_simple, cargar, dispositivo, rotar
from modelos import Red


def nt_xent(z1, z2, tau=0.2):
    """Pérdida contrastiva de SimCLR: cada vista debe reconocer a su pareja entre 2B-1."""
    z = F.normalize(torch.cat([z1, z2]), dim=1)
    sim = z @ z.t() / tau
    n = z1.shape[0]
    sim.fill_diagonal_(float("-inf"))
    destino = torch.cat([torch.arange(n, 2 * n), torch.arange(0, n)]).to(z.device)
    return F.cross_entropy(sim, destino), (sim.argmax(1) == destino).float().mean()


def paso(red, objetivo, x, y, entrenando=True):
    """Devuelve (pérdida, métrica) para un lote x (float en [0,1]) con etiquetas y."""
    if objetivo == "contrastivo":
        v1, v2 = aumento_simclr(x), aumento_simclr(x)
        return nt_xent(red(v1), red(v2))
    if entrenando:
        x = aumento_simple(x)
    if objetivo == "clasificacion":
        out = red(x)
        return F.cross_entropy(out, y), (out.argmax(1) == y).float().mean()
    if objetivo == "rotacion":
        xr, k = rotar(x)
        out = red(xr)
        return F.cross_entropy(out, k), (out.argmax(1) == k).float().mean()
    if objetivo == "autoencoder":
        entrada = x
    elif objetivo == "denoising":
        entrada = (x + 0.2 * torch.randn_like(x)).clamp(0, 1)
    elif objetivo == "colorizacion":
        entrada = a_grises(x)
    else:
        raise ValueError(objetivo)
    perdida = F.mse_loss(red(entrada), x)
    return perdida, perdida.detach()


def ruta_ckpt(nombre):
    p = C.CHECKPOINTS / f"{nombre}.pt"
    viejo = C.CHECKPOINTS / f"{nombre.removeprefix('cnn-')}.pt"  # nombres de la primera corrida (solo CNN)
    if nombre.startswith("cnn-") and viejo.exists() and not p.exists():
        viejo.rename(p)
    return p


def terminada(nombre, epocas):
    p = ruta_ckpt(nombre)
    return p.exists() and torch.load(p, map_location="cpu", weights_only=False)["epoca"] >= epocas


def entrenar(nombre, datos, epocas, limite, sinteticos):
    arq, objetivo, semilla = C.separar(nombre)
    dev = dispositivo()
    torch.manual_seed(semilla)
    red = Red(objetivo, arq).to(dev)
    C.CHECKPOINTS.mkdir(parents=True, exist_ok=True)

    if objetivo == C.ALEATORIA:  # línea base: se guarda sin entrenar
        torch.save({"epoca": epocas, "modelo": red.state_dict(), "historial": [], "sinteticos": sinteticos},
                   ruta_ckpt(nombre))
        print(f"{nombre}: guardada sin entrenar")
        return True

    xtr, ytr, xte, yte = datos
    pasos_epoca = len(xtr) // C.TAM_LOTE
    opt = torch.optim.AdamW(red.parameters(), lr=C.LR[arq], weight_decay=C.PESO_DECAY[arq])
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=C.LR[arq], total_steps=epocas * pasos_epoca, pct_start=0.15)
    inicio, historial = 0, []
    if ruta_ckpt(nombre).exists():
        ck = torch.load(ruta_ckpt(nombre), map_location=dev, weights_only=False)
        red.load_state_dict(ck["modelo"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        sched.total_steps = epocas * pasos_epoca  # por si cambió --epocas
        inicio, historial = ck["epoca"], ck["historial"]
        torch.set_rng_state(ck["rng"].cpu())  # map_location lo habría mandado a la GPU
        print(f"{nombre}: retomando en la época {inicio + 1}")

    gen = torch.Generator().manual_seed(semilla)
    for _ in range(inicio):  # mismo orden de datos que si no se hubiera cortado
        torch.randperm(len(xtr), generator=gen)

    for epoca in range(inicio, epocas):
        if limite is not None and time.time() > limite:
            print("Tiempo agotado; vuelve a correr el script para continuar.")
            return False
        t0 = time.time()
        red.train()
        orden = torch.randperm(len(xtr), generator=gen)
        suma = 0.0
        for i in range(pasos_epoca):
            idx = orden[i * C.TAM_LOTE:(i + 1) * C.TAM_LOTE]
            x = a_float(xtr[idx].to(dev))
            perdida, _ = paso(red, objetivo, x, ytr[idx].to(dev))
            opt.zero_grad(set_to_none=True)
            perdida.backward()
            opt.step()
            sched.step()
            suma += perdida.item()
        red.eval()
        with torch.no_grad():
            metricas = []
            for i in range(0, min(len(xte), 2000), 500):
                x = a_float(xte[i:i + 500].to(dev))
                metricas.append(paso(red, objetivo, x, yte[i:i + 500].to(dev), entrenando=False)[1].item())
        fila = {"epoca": epoca + 1, "perdida": suma / pasos_epoca, "metrica_prueba": sum(metricas) / len(metricas),
                "segundos": time.time() - t0}
        historial.append(fila)
        torch.save({"epoca": epoca + 1, "modelo": red.state_dict(), "opt": opt.state_dict(),
                    "sched": sched.state_dict(), "historial": historial, "rng": torch.get_rng_state(),
                    "sinteticos": sinteticos}, ruta_ckpt(nombre))
        print(f"{nombre} época {epoca + 1}/{epocas}: pérdida {fila['perdida']:.4f}  "
              f"prueba {fila['metrica_prueba']:.4f}  ({fila['segundos']:.0f} s)", flush=True)
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--red", help="nombre de una red (p. ej. vit-rotacion_s0); por omisión, todas")
    ap.add_argument("--arq", choices=C.ARQUITECTURAS, help="solo esta arquitectura")
    ap.add_argument("--epocas", type=int, default=C.EPOCAS)
    ap.add_argument("--max-minutos", type=float, help="detenerse limpio tras este tiempo")
    ap.add_argument("--sinteticos", action="store_true", help="datos al azar, solo para probar el código")
    a = ap.parse_args()

    if torch.cuda.is_available():  # en GPU NVIDIA (Colab, Azure): TF32 y autoajuste de cuDNN, mucho más rápido
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")
    limite = time.time() + 60 * a.max_minutos if a.max_minutos else None
    datos = cargar(a.sinteticos)
    print(f"Dispositivo: {dispositivo()}  ·  {len(datos[0])} imágenes de entrenamiento")
    for nombre in [a.red] if a.red else C.nombres_redes([a.arq] if a.arq else None):
        if terminada(nombre, a.epocas):
            continue
        if not entrenar(nombre, datos, a.epocas, limite, a.sinteticos):
            break


if __name__ == "__main__":
    main()
