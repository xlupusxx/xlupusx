"""CIFAR-10 (o Tiny ImageNet en la escala grande) cargado entero en memoria, con aumentos hechos en lote en el dispositivo.

No usa DataLoader: así es rápido en laptop (mps/cpu) y en Colab (cuda) y no hay
procesos hijos que se queden colgados.
"""
import math

import torch
import torch.nn.functional as F

from config import DATASET, DATOS, LADO, N_CLASES

URL_TINY = "http://cs231n.stanford.edu/tiny-imagenet-200.zip"

CLASES = ["avión", "auto", "pájaro", "gato", "venado", "perro", "rana", "caballo", "barco", "camión"]


def dispositivo():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def cargar(sinteticos=False):
    """Devuelve (x_train, y_train, x_test, y_test); x en uint8 [N,3,32,32].

    sinteticos=True genera datos al azar con la misma forma (solo para probar el código
    sin descargar nada).
    """
    if sinteticos:
        g = torch.Generator().manual_seed(0)
        xtr = torch.randint(0, 256, (3000, 3, LADO, LADO), dtype=torch.uint8, generator=g)
        xte = torch.randint(0, 256, (1000, 3, LADO, LADO), dtype=torch.uint8, generator=g)
        return (xtr, torch.randint(0, N_CLASES, (3000,), generator=g),
                xte, torch.randint(0, N_CLASES, (1000,), generator=g))

    cache = DATOS / f"{DATASET}.pt"
    if cache.exists():
        return torch.load(cache)
    if DATASET == "tinyimagenet":
        return _cargar_tiny(cache)
    import numpy as np
    from torchvision.datasets import CIFAR10

    DATOS.mkdir(parents=True, exist_ok=True)
    partes = []
    for train in (True, False):
        ds = CIFAR10(DATOS, train=train, download=True)
        x = torch.from_numpy(np.asarray(ds.data)).permute(0, 3, 1, 2).contiguous()
        partes += [x, torch.tensor(ds.targets)]
    torch.save(tuple(partes), cache)
    return tuple(partes)


def _cargar_tiny(cache):
    """Tiny ImageNet: 200 clases, 500 imágenes de entrenamiento y 50 de validación por clase, 64x64.
    La validación hace de conjunto de prueba (el de prueba oficial no trae etiquetas)."""
    import io
    import urllib.request
    import zipfile

    import numpy as np
    from PIL import Image

    DATOS.mkdir(parents=True, exist_ok=True)
    zpath = DATOS / "tiny-imagenet-200.zip"
    if not zpath.exists():
        print("Descargando Tiny ImageNet (237 MB)...", flush=True)
        tmp = zpath.with_suffix(".part")
        urllib.request.urlretrieve(URL_TINY, tmp)
        tmp.rename(zpath)
    z = zipfile.ZipFile(zpath)
    clases = sorted(z.read("tiny-imagenet-200/wnids.txt").decode().split())
    indice = {c: i for i, c in enumerate(clases)}

    def leer(nombre):
        im = Image.open(io.BytesIO(z.read(nombre))).convert("RGB")
        return np.asarray(im, dtype=np.uint8)

    xtr, ytr = [], []
    for n in z.namelist():
        if n.startswith("tiny-imagenet-200/train/") and n.endswith(".JPEG"):
            xtr.append(leer(n))
            ytr.append(indice[n.split("/")[2]])
    xte, yte = [], []
    for linea in z.read("tiny-imagenet-200/val/val_annotations.txt").decode().splitlines():
        archivo, wnid = linea.split("\t")[:2]
        xte.append(leer(f"tiny-imagenet-200/val/images/{archivo}"))
        yte.append(indice[wnid])
    a_t = lambda xs: torch.from_numpy(np.stack(xs)).permute(0, 3, 1, 2).contiguous()
    partes = (a_t(xtr), torch.tensor(ytr), a_t(xte), torch.tensor(yte))
    torch.save(partes, cache)
    return partes


def a_float(x):
    return x.float() / 255.0


def a_grises(x):
    """[B,3,H,W] -> [B,3,H,W] con los tres canales iguales (luminancia)."""
    l = 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]
    return l.expand(-1, 3, -1, -1)


def aumento_simple(x):
    """Recorte aleatorio con relleno de 1/8 del lado (4 píxeles en 32x32) + espejo horizontal."""
    b, lado = x.shape[0], x.shape[-1]
    p = lado // 8
    x = F.pad(x, (p, p, p, p), mode="reflect")
    i = torch.randint(0, 2 * p + 1, (b,), device=x.device)
    j = torch.randint(0, 2 * p + 1, (b,), device=x.device)
    filas = (i[:, None] + torch.arange(lado, device=x.device))  # [B,lado]
    cols = (j[:, None] + torch.arange(lado, device=x.device))
    x = x[torch.arange(b, device=x.device)[:, None, None, None],
          torch.arange(3, device=x.device)[None, :, None, None],
          filas[:, None, :, None], cols[:, None, None, :]]
    espejo = torch.rand(b, device=x.device) < 0.5
    return torch.where(espejo[:, None, None, None], x.flip(3), x)


def aumento_simclr(x):
    """Aumentos fuertes al estilo SimCLR: recorte con cambio de escala, espejo,
    variación de color y a veces grises."""
    b, dev = x.shape[0], x.device
    # recorte aleatorio de 20-100% del área, reescalado al tamaño original con grid_sample
    area = torch.empty(b, device=dev).uniform_(0.2, 1.0)
    razon = torch.exp(torch.empty(b, device=dev).uniform_(math.log(3 / 4), math.log(4 / 3)))
    sx = torch.sqrt(area * razon).clamp(max=1.0)
    sy = torch.sqrt(area / razon).clamp(max=1.0)
    tx = (torch.rand(b, device=dev) * 2 - 1) * (1 - sx)
    ty = (torch.rand(b, device=dev) * 2 - 1) * (1 - sy)
    signo = torch.where(torch.rand(b, device=dev) < 0.5, -1.0, 1.0)
    theta = torch.zeros(b, 2, 3, device=dev)
    theta[:, 0, 0], theta[:, 0, 2] = sx * signo, tx
    theta[:, 1, 1], theta[:, 1, 2] = sy, ty
    rejilla = F.affine_grid(theta, list(x.shape), align_corners=False)
    x = F.grid_sample(x, rejilla, mode="bilinear", padding_mode="reflection", align_corners=False)
    # variación de color (con prob. 0.8): brillo, contraste, saturación
    aplica = (torch.rand(b, 1, 1, 1, device=dev) < 0.8).float()
    brillo = 1 + (torch.rand(b, 1, 1, 1, device=dev) * 0.8 - 0.4) * aplica
    contraste = 1 + (torch.rand(b, 1, 1, 1, device=dev) * 0.8 - 0.4) * aplica
    satur = 1 + (torch.rand(b, 1, 1, 1, device=dev) * 0.8 - 0.4) * aplica
    x = x * brillo
    media = x.mean(dim=(1, 2, 3), keepdim=True)
    x = (x - media) * contraste + media
    gris = a_grises(x)
    x = (x - gris) * satur + gris
    # grises con prob. 0.2
    g = torch.rand(b, 1, 1, 1, device=dev) < 0.2
    x = torch.where(g, a_grises(x), x)
    return x.clamp(0, 1)


def rotar(x):
    """Rota cada imagen 0/90/180/270° al azar. Devuelve (x_rotada, etiqueta 0-3)."""
    k = torch.randint(0, 4, (x.shape[0],), device=x.device)
    salida = x.clone()
    for r in range(1, 4):
        m = k == r
        if m.any():
            salida[m] = torch.rot90(x[m], r, dims=(2, 3))
    return salida, k
