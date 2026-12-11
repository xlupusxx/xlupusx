"""Un mismo codificador convolucional para todos los objetivos; solo cambia la cabeza."""
import torch
import torch.nn as nn

MEDIA = torch.tensor([0.4914, 0.4822, 0.4465]).view(1, 3, 1, 1)
DESV = torch.tensor([0.2470, 0.2435, 0.2616]).view(1, 3, 1, 1)


def bloque(c_ent, c_sal):
    return nn.Sequential(
        nn.Conv2d(c_ent, c_sal, 3, padding=1, bias=False), nn.BatchNorm2d(c_sal), nn.ReLU(inplace=True),
        nn.Conv2d(c_sal, c_sal, 3, padding=1, bias=False), nn.BatchNorm2d(c_sal), nn.ReLU(inplace=True),
    )


class Codificador(nn.Module):
    """32x32 -> bloque1 (32 canales, 32x32) -> bloque2 (64, 16x16) -> bloque3 (128, 8x8)
    -> bloque4 (256, 4x4) -> global (256, promedio espacial). ~1.2 M parámetros."""

    def __init__(self):
        super().__init__()
        self.register_buffer("media", MEDIA.clone())
        self.register_buffer("desv", DESV.clone())
        self.bloque1 = bloque(3, 32)
        self.bloque2 = nn.Sequential(nn.MaxPool2d(2), bloque(32, 64))
        self.bloque3 = nn.Sequential(nn.MaxPool2d(2), bloque(64, 128))
        self.bloque4 = nn.Sequential(nn.MaxPool2d(2), bloque(128, 256))

    def forward(self, x, todas=False):
        x = (x - self.media) / self.desv
        b1 = self.bloque1(x)
        b2 = self.bloque2(b1)
        b3 = self.bloque3(b2)
        b4 = self.bloque4(b3)
        g = b4.mean(dim=(2, 3))
        if todas:
            return {"bloque1": b1, "bloque2": b2, "bloque3": b3, "bloque4": b4, "global": g}
        return b4, g


class Decodificador(nn.Module):
    """De bloque4 (256x4x4) a imagen 3x32x32, pasando por un cuello de botella de
    32x4x4 = 512 números (la imagen tiene 3072), para que reconstruir no sea trivial."""

    def __init__(self):
        super().__init__()
        def sube(c_ent, c_sal):
            return nn.Sequential(nn.ConvTranspose2d(c_ent, c_sal, 4, stride=2, padding=1),
                                 nn.BatchNorm2d(c_sal), nn.ReLU(inplace=True))
        self.red = nn.Sequential(
            nn.Conv2d(256, 32, 1), nn.ReLU(inplace=True),   # cuello de botella
            nn.Conv2d(32, 256, 1), nn.ReLU(inplace=True),
            sube(256, 128), sube(128, 64), sube(64, 32),
            nn.Conv2d(32, 3, 3, padding=1), nn.Sigmoid(),
        )

    def forward(self, b4):
        return self.red(b4)


class Red(nn.Module):
    def __init__(self, objetivo):
        super().__init__()
        self.objetivo = objetivo
        self.cod = Codificador()
        if objetivo == "clasificacion":
            self.cabeza = nn.Linear(256, 10)
        elif objetivo == "rotacion":
            self.cabeza = nn.Linear(256, 4)
        elif objetivo == "contrastivo":
            self.cabeza = nn.Sequential(nn.Linear(256, 256), nn.ReLU(inplace=True), nn.Linear(256, 128))
        elif objetivo in ("autoencoder", "denoising", "colorizacion"):
            self.cabeza = Decodificador()
        elif objetivo == "aleatoria":
            self.cabeza = nn.Identity()
        else:
            raise ValueError(objetivo)

    def forward(self, x):
        b4, g = self.cod(x)
        if isinstance(self.cabeza, Decodificador):
            return self.cabeza(b4)
        return self.cabeza(g)
