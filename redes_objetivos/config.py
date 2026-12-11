"""Configuración del experimento: qué redes se entrenan y cómo."""
from pathlib import Path

RAIZ = Path(__file__).resolve().parent
DATOS = RAIZ / "datos"            # CIFAR-10 se descarga aquí (fuera de git)
CHECKPOINTS = RAIZ / "checkpoints"  # un .pt por red y por época (fuera de git)
RESULTADOS = RAIZ / "resultados"  # matrices CKA y sondas lineales (csv/npz, en git)
FIGS = RAIZ / "figs"              # gráficas del reporte (en git)

# Objetivos. Todas las redes comparten el MISMO codificador (modelos.Codificador);
# solo cambia la "cabeza" y la función de pérdida.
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

EPOCAS = 8                 # cortas a propósito; cada época queda en un checkpoint
TAM_LOTE = 256
LR = 2e-3
PESO_DECAY = 5e-4

# Comparación
N_SONDA = 2000             # imágenes de prueba con las que se miden las activaciones
N_SONDA_LINEAL = 10000     # imágenes de entrenamiento para la sonda lineal
CAPAS = ["bloque1", "bloque2", "bloque3", "bloque4", "global"]


def nombres_redes():
    """Todas las redes del experimento, como 'objetivo_s<semilla>'."""
    nombres = [f"{o}_s{s}" for o in OBJETIVOS for s in SEMILLAS]
    nombres += [f"{ALEATORIA}_s{s}" for s in SEMILLAS]
    return nombres


def separar(nombre):
    objetivo, s = nombre.rsplit("_s", 1)
    return objetivo, int(s)
