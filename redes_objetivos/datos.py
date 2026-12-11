"""CIFAR-10 cargado entero en memoria, con aumentos hechos en lote en el dispositivo.

No usa DataLoader: así es rápido en laptop (mps/cpu) y en Colab (cuda) y no hay
procesos hijos que se queden colgados.
"""
import math

import torch
import torch.nn.functional as F

from config import DATOS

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
        xtr = torch.randint(0, 256, (3000, 3, 32, 32), dtype=torch.uint8, generator=g)
        xte = torch.randint(0, 256, (1000, 3, 32, 32), dtype=torch.uint8, generator=g)
        return xtr, torch.randint(0, 10, (3000,), generator=g), xte, torch.randint(0, 10, (1000,), generator=g)

    cache = DATOS / "cifar10.pt"
    if cache.exists():
        return torch.load(cache)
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


def a_float(x):
    return x.float() / 255.0


def a_grises(x):
    """[B,3,H,W] -> [B,3,H,W] con los tres canales iguales (luminancia)."""
    l = 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]
    return l.expand(-1, 3, -1, -1)


def aumento_simple(x):
    """Recorte aleatorio con relleno de 4 píxeles + espejo horizontal."""
    b = x.shape[0]
    x = F.pad(x, (4, 4, 4, 4), mode="reflect")
    i = torch.randint(0, 9, (b,), device=x.device)
    j = torch.randint(0, 9, (b,), device=x.device)
    filas = (i[:, None] + torch.arange(32, device=x.device))  # [B,32]
    cols = (j[:, None] + torch.arange(32, device=x.device))
    x = x[torch.arange(b, device=x.device)[:, None, None, None],
          torch.arange(3, device=x.device)[None, :, None, None],
          filas[:, None, :, None], cols[:, None, None, :]]
    espejo = torch.rand(b, device=x.device) < 0.5
    return torch.where(espejo[:, None, None, None], x.flip(3), x)


def aumento_simclr(x):
    """Aumentos fuertes al estilo SimCLR: recorte con cambio de escala, espejo,
    variación de color y a veces grises."""
    b, dev = x.shape[0], x.device
    # recorte aleatorio de 20-100% del área, reescalado a 32x32 con grid_sample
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
