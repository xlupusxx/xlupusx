"""Configuración del experimento: qué redes se entrenan y cómo.

Hay dos escalas, que se eligen con la variable de entorno ESCALA:
  chica  (por omisión): CIFAR-10, 32x32, 10 clases.
  grande (ESCALA=grande): Tiny ImageNet, 64x64, 200 clases, redes con el doble de canales.
Cada escala guarda sus checkpoints, resultados y figuras en carpetas propias.
"""
import os
from pathlib import Path

ESCALA = os.environ.get("ESCALA", "chica")
assert ESCALA in ("chica", "grande"), "ESCALA debe ser 'chica' o 'grande'"
GRANDE = ESCALA == "grande"
SUFIJO = "_grande" if GRANDE else ""

DATASET = "tinyimagenet" if GRANDE else "cifar10"
LADO = 64 if GRANDE else 32         # lado de las imágenes en píxeles
ANCHO = 2 if GRANDE else 1          # multiplicador de canales de las redes
N_CLASES = 200 if GRANDE else 10

RAIZ = Path(__file__).resolve().parent
DATOS = RAIZ / "datos"                       # datasets descargados (fuera de git)
CHECKPOINTS = RAIZ / f"checkpoints{SUFIJO}"  # un .pt por red y por época (fuera de git)
MODELOS = RAIZ / f"modelos{SUFIJO}"          # pesos finales en float16 (fuera de git)
RESULTADOS = RAIZ / f"resultados{SUFIJO}"    # matrices CKA y sondas lineales (csv/npz, en git)
FIGS = RAIZ / f"figs{SUFIJO}"                # gráficas del reporte (en git)

# Arquitecturas. Dentro de cada una, todas las redes comparten el MISMO codificador;
# solo cambia la "cabeza" y la función de pérdida.
ARQUITECTURAS = ["cnn", "resnet", "vit"]

# Objetivos.
OBJETIVOS = [
    "clasificacion",   # supervisado: predecir la clase (10 clases)
    "autoencoder",     # reconstruir la imagen a través de un cuello de botella
    "denoising",       # reconstruir la imagen limpia a partir de una con ruido
    "colorizacion",    # ver la imagen en grises y predecir sus colores
    "rotacion",        # predecir cuánto se rotó la imagen (0/90/180/270°)
    "contrastivo",     # SimCLR: dos vistas de la misma imagen deben parecerse
]
SEMILLAS = [0, 1]          # dos semillas por objetivo: la semilla es la línea base
ALEATORIA = "aleatoria"    # red sin entrenar (otra línea base)

# cortas a propósito; cada época queda en un checkpoint. En la escala grande hay el doble de
# imágenes (100 000) y cada paso cuesta mucho más, así que se hacen menos épocas.
EPOCAS = 4 if GRANDE else 8
TAM_LOTE = 256
# tasa de aprendizaje y decaimiento por arquitectura (el ViT necesita más regularización)
LR = {"cnn": 2e-3, "resnet": 2e-3, "vit": 1e-3}
PESO_DECAY = {"cnn": 5e-4, "resnet": 5e-4, "vit": 0.05}

# Comparación
N_SONDA = 1000 if GRANDE else 2000  # imágenes de prueba con las que se miden las activaciones
N_SONDA_LINEAL = 20000 if GRANDE else 10000  # imágenes de entrenamiento para la sonda lineal
CAPAS = ["bloque1", "bloque2", "bloque3", "bloque4", "global"]


def nombres_redes(arquitecturas=None):
    """Todas las redes del experimento, como 'arquitectura-objetivo_s<semilla>'."""
    return [f"{a}-{o}_s{s}" for a in (arquitecturas or ARQUITECTURAS)
            for o in OBJETIVOS + [ALEATORIA] for s in SEMILLAS]


def separar(nombre):
    """'vit-rotacion_s1' -> ('vit', 'rotacion', 1)."""
    arq, resto = nombre.split("-", 1)
    objetivo, s = resto.rsplit("_s", 1)
    return arq, objetivo, int(s)
