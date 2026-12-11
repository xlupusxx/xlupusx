"""Tres arquitecturas (CNN simple, ResNet pequeña y ViT pequeño) y las cabezas de cada objetivo.

Los anchos indicados son los de la escala chica (32x32); en la grande (64x64) se duplican los
canales (config.ANCHO) y el ViT usa parches de 8x8 para seguir teniendo 64 fichas.

Cada codificador expone 5 capas con los mismos nombres, a cuartos de su profundidad:
bloque1, bloque2, bloque3, bloque4 y global (vector final de 256 o 192 números).
`mapa` es la última capa espacial [C, H, W], de donde parte el decodificador.
"""
import math

import torch
import torch.nn as nn

from config import ANCHO, LADO, N_CLASES

MEDIA = torch.tensor([0.4914, 0.4822, 0.4465]).view(1, 3, 1, 1)
DESV = torch.tensor([0.2470, 0.2435, 0.2616]).view(1, 3, 1, 1)


class Base(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("media", MEDIA.clone())
        self.register_buffer("desv", DESV.clone())

    def forward(self, x, todas=False):
        capas, mapa = self.capas((x - self.media) / self.desv)
        return capas if todas else (mapa, capas["global"])


# ---------- CNN simple (la de la primera corrida) ----------

def bloque(c_ent, c_sal):
    return nn.Sequential(
        nn.Conv2d(c_ent, c_sal, 3, padding=1, bias=False), nn.BatchNorm2d(c_sal), nn.ReLU(inplace=True),
        nn.Conv2d(c_sal, c_sal, 3, padding=1, bias=False), nn.BatchNorm2d(c_sal), nn.ReLU(inplace=True),
    )


class CNN(Base):
    """4 bloques de 2 convoluciones: 32x32x32 -> 16x16x64 -> 8x8x128 -> 4x4x256. ~1.2 M parámetros."""

    def __init__(self):
        super().__init__()
        a = [c * ANCHO for c in (32, 64, 128, 256)]
        self.dim = self.canales_mapa = a[3]
        self.lado_mapa = LADO // 8
        self.bloque1 = bloque(3, a[0])
        self.bloque2 = nn.Sequential(nn.MaxPool2d(2), bloque(a[0], a[1]))
        self.bloque3 = nn.Sequential(nn.MaxPool2d(2), bloque(a[1], a[2]))
        self.bloque4 = nn.Sequential(nn.MaxPool2d(2), bloque(a[2], a[3]))

    def capas(self, x):
        b1 = self.bloque1(x)
        b2 = self.bloque2(b1)
        b3 = self.bloque3(b2)
        b4 = self.bloque4(b3)
        return {"bloque1": b1, "bloque2": b2, "bloque3": b3, "bloque4": b4, "global": b4.mean(dim=(2, 3))}, b4


# ---------- ResNet pequeña ----------

class Residual(nn.Module):
    def __init__(self, c_ent, c_sal, paso):
        super().__init__()
        self.a = nn.Sequential(nn.Conv2d(c_ent, c_sal, 3, stride=paso, padding=1, bias=False), nn.BatchNorm2d(c_sal),
                               nn.ReLU(inplace=True), nn.Conv2d(c_sal, c_sal, 3, padding=1, bias=False),
                               nn.BatchNorm2d(c_sal))
        self.atajo = nn.Identity() if paso == 1 and c_ent == c_sal else nn.Sequential(
            nn.Conv2d(c_ent, c_sal, 1, stride=paso, bias=False), nn.BatchNorm2d(c_sal))

    def forward(self, x):
        return torch.relu(self.a(x) + self.atajo(x))


class ResNet(Base):
    """ResNet de 4 etapas con 2 bloques residuales cada una (mismos anchos y resoluciones que la CNN,
    el doble de capas y con atajos). ~2.8 M parámetros."""

    def __init__(self):
        super().__init__()
        anchos = [c * ANCHO for c in (32, 64, 128, 256)]
        self.dim = self.canales_mapa = anchos[3]
        self.lado_mapa = LADO // 8
        ent, etapas = anchos[0], []
        self.tallo = nn.Sequential(nn.Conv2d(3, ent, 3, padding=1, bias=False), nn.BatchNorm2d(ent),
                                   nn.ReLU(inplace=True))
        for i, c in enumerate(anchos):
            etapas.append(nn.Sequential(Residual(ent, c, 1 if i == 0 else 2), Residual(c, c, 1)))
            ent = c
        self.etapas = nn.ModuleList(etapas)

    def capas(self, x):
        x, salida = self.tallo(x), {}
        for i, e in enumerate(self.etapas):
            x = e(x)
            salida[f"bloque{i + 1}"] = x
        salida["global"] = x.mean(dim=(2, 3))
        return salida, x


# ---------- ViT pequeño ----------

class ViT(Base):
    """Vision Transformer: parches de 4x4 (64 fichas), dimensión 192, 8 bloques de atención con 3 cabezas.
    Las capas bloque1..4 son las salidas de los bloques 2, 4, 6 y 8. ~3.6 M parámetros. Sin ficha [CLS]:
    `global` es el promedio de las fichas tras la normalización final."""

    def __init__(self, profundidad=8):
        super().__init__()
        dim, cabezas = 192 * ANCHO, 3 * ANCHO
        self.dim = self.canales_mapa = dim
        self.lado_mapa = 8
        self.parches = nn.Conv2d(3, dim, LADO // 8, stride=LADO // 8)
        self.posicion = nn.Parameter(torch.randn(1, 64, dim) * 0.02)
        self.bloques = nn.ModuleList([
            nn.TransformerEncoderLayer(dim, cabezas, dim_feedforward=4 * dim, dropout=0.0, activation="gelu",
                                       batch_first=True, norm_first=True) for _ in range(profundidad)])
        self.norma = nn.LayerNorm(dim)

    def capas(self, x):
        t = self.parches(x).flatten(2).transpose(1, 2) + self.posicion  # [B, 64, dim]
        salida = {}
        for i, b in enumerate(self.bloques):
            t = b(t)
            if (i + 1) % 2 == 0:
                salida[f"bloque{(i + 1) // 2}"] = t
        t = self.norma(t)
        salida["global"] = t.mean(1)
        mapa = t.transpose(1, 2).reshape(len(t), -1, 8, 8)
        return salida, mapa


CODIFICADORES = {"cnn": CNN, "resnet": ResNet, "vit": ViT}


# ---------- cabezas ----------

class Decodificador(nn.Module):
    """De la última capa espacial a la imagen, pasando por un cuello de botella de 1/6 de los números
    de la imagen (512 para 3x32x32), para que reconstruir no sea trivial. Igual para las tres arquitecturas."""

    def __init__(self, canales, lado):
        super().__init__()
        cuello = max(1, (3 * LADO * LADO // 6) // (lado * lado))
        def sube(c_ent, c_sal):
            return nn.Sequential(nn.ConvTranspose2d(c_ent, c_sal, 4, stride=2, padding=1),
                                 nn.BatchNorm2d(c_sal), nn.ReLU(inplace=True))
        c = 256 * ANCHO
        capas = [nn.Conv2d(canales, cuello, 1), nn.ReLU(inplace=True), nn.Conv2d(cuello, c, 1), nn.ReLU(inplace=True)]
        for _ in range(int(math.log2(LADO // lado))):
            capas.append(sube(c, c // 2))
            c //= 2
        capas += [nn.Conv2d(c, 3, 3, padding=1), nn.Sigmoid()]
        self.red = nn.Sequential(*capas)

    def forward(self, mapa):
        return self.red(mapa)


class Red(nn.Module):
    def __init__(self, objetivo, arquitectura="cnn"):
        super().__init__()
        self.objetivo = objetivo
        self.cod = CODIFICADORES[arquitectura]()
        d = self.cod.dim
        if objetivo == "clasificacion":
            self.cabeza = nn.Linear(d, N_CLASES)
        elif objetivo == "rotacion":
            self.cabeza = nn.Linear(d, 4)
        elif objetivo == "contrastivo":
            self.cabeza = nn.Sequential(nn.Linear(d, 256 * ANCHO), nn.ReLU(inplace=True), nn.Linear(256 * ANCHO, 128))
        elif objetivo in ("autoencoder", "denoising", "colorizacion"):
            self.cabeza = Decodificador(self.cod.canales_mapa, self.cod.lado_mapa)
        elif objetivo == "aleatoria":
            self.cabeza = nn.Identity()
        else:
            raise ValueError(objetivo)

    def forward(self, x):
        mapa, g = self.cod(x)
        if isinstance(self.cabeza, Decodificador):
            return self.cabeza(mapa)
        return self.cabeza(g)
