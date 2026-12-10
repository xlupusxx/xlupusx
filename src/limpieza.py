"""Limpieza de texto: todo lo que se quita para comparar SOLO contenido, y utilidades de idioma."""
import re
from collections import Counter

# ---------- forma -> fuera (para el contenido) ----------
_PERSONAJE = re.compile(r"(?m)^\s*[A-ZÁÉÍÓÚÑÄÖÜ][A-ZÁÉÍÓÚÑÄÖÜ'\- ]{1,30}[.:](?=\s)")   # "HAMLET."
_ENCABEZADO = re.compile(r"(?mi)^\s*(escena|acto|act|scene|szene|akt)\b[^\n]*$")
_ACOTACION = re.compile(r"_\([^)]*\)_|\[[^\]]*\]")                                    # _(Vase)_ [nota]
_ROMANO = re.compile(r"^\s*[IVXLC]+\.\s+")                                              # "XIV."
_ANTIGUO = [(r"\bá\b", "a"), (r"\bó\b", "o"), (r"\bé\b", "e"), (r"\bú\b", "u"), (r"\bfué\b", "fue"),
            (r"\bfuí\b", "fui"), (r"\bdió\b", "dio"), (r"\bvió\b", "vio"), (r"\bví\b", "vi")]


def normalizar(texto):
    """Quita teatro (personajes, acotaciones), notas, numeración y saltos de línea: verso = prosa."""
    t = _ACOTACION.sub(" ", texto)
    t = _PERSONAJE.sub(" ", _ENCABEZADO.sub(" ", t)).replace("_", "")
    t = re.sub(r"\s+", " ", t).strip()
    return _ROMANO.sub("", t)


def modernizar(texto):
    """Ortografía antigua -> actual ("fué" -> "fue", "á" -> "a")."""
    for viejo, nuevo in _ANTIGUO:
        texto = re.sub(viejo, nuevo, texto)
    return texto


def desenvolver(texto):
    """Gutenberg corta la prosa en renglones de ~70 caracteres; los une otra vez
    (si no, la prosa parecería verso). Las líneas cortas (verso) no se tocan."""
    lineas = []
    for l in texto.split("\n"):
        previa = lineas[-1].rstrip() if lineas else ""
        if previa and len(previa) >= 55 and not previa.endswith((".", "!", "?", ":", ";", "»", '"')) and l.strip():
            lineas[-1] = previa + " " + l.strip()
        else:
            lineas.append(l)
    return "\n".join(lineas)


# ---------- idioma ----------
_ES = set("el la los las que de y en un una no se su sus con por para mi me lo le al del es yo".split())
_EN = set("the and of to i you is it that my me in not what was be so but just".split())
_OTRAS = set("il che di non per gli della sono the and of to is le et les des qui dans".split())


def idioma(texto):
    """'es' o 'en' (para tus textos)."""
    pal = re.findall(r"[a-záéíóúñ']+", texto.lower())
    return "en" if sum(p in _EN for p in pal) > sum(p in _ES for p in pal) else "es"


def es_espanol(texto):
    """Descarta fragmentos en otro idioma metidos en un libro en español (prólogos, citas)."""
    pal = re.findall(r"[a-záéíóúñü]+", texto.lower())
    return sum(p in _ES for p in pal) > 2 * sum(p in _OTRAS for p in pal)


def verso_o_prosa(texto):
    lineas = [l for l in texto.split("\n") if l.strip()]
    cortas = lineas and sum(len(l) for l in lineas) / len(lineas) < 55
    return "poema" if cortas and len(lineas) >= 4 else "prosa"
