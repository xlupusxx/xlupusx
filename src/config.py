"""Ajustes y rutas que comparten todos los pasos. Lo que quieras cambiar, cámbialo aquí."""
from pathlib import Path

DATA, FIGS, CACHE = Path("data"), Path("figs"), Path("data/cache")
for carpeta in (DATA, FIGS, CACHE):
    carpeta.mkdir(parents=True, exist_ok=True)

DOCUMENTO = Path.home() / "Documents/Lupus/Thoughts on Persistence.rtf"   # tu documento de escritos

# primeras líneas de carta que son encabezado (destinatario); solo esas se quitan del texto.
# Viven en destinatarios.txt (uno por línea), fuera de git porque son nombres de personas reales.
# Si le escribes a alguien nuevo, agrega ahí cómo encabezas su carta.
_LISTA = Path("destinatarios.txt")
DESTINATARIOS = ({l.strip().lower() for l in _LISTA.read_text(encoding="utf-8").splitlines() if l.strip()}
                 if _LISTA.exists() else set())

EXCLUIR = {"cancion"}            # tipos de tus textos que quedan fuera del análisis
PESO_FORMA = 0.5                 # parecido = PESO_FORMA·forma + (1 - PESO_FORMA)·contenido
MIN_TEXTOS_TEMA = 3              # textos mínimos de un autor en un tema para compararlo en ese tema
MARGEN_DOBLE = 0.01              # si los dos temas más parecidos a un texto quedan a menos de esto,
                                 # el texto cuenta en los dos al comparar tema por tema (paso 5)
TEMAS_MANUAL = Path("temas_manual.csv")   # tus correcciones de tema (id,tema), fuera de git; ver paso 4
MIN_TEXTOS_PERIODO = 25          # paso 7: los meses se juntan en periodos de al menos tantos textos tuyos
BOOTSTRAP = 1000                 # remuestreos para el intervalo de confianza del parecido (paso 5)

MODELO_EMB = "BAAI/bge-m3"                              # significado (embeddings)
MODELO_LLM = "mlx-community/gemma-3-12b-it-4bit"        # traducción literaria
DISPOSITIVO = "mps"                                     # GPU del Mac

FRAGMENTOS_POR_AUTOR = 100      # muestra por autor
FRAGMENTOS_TRADUCIDOS = 60      # tope para lo que traduce el LLM (~10 s por fragmento en el Mac)
PALABRAS_FRAGMENTO = (60, 220)   # largo de cada fragmento de autor (parecido a tus textos)
SEMILLA = 42
