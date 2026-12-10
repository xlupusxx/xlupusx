"""Rasgos de FORMA (estilometría): cómo está escrito un texto, no de qué habla.

Solo rasgos que SOBREVIVEN a la traducción. Mayúsculas, comas, largo de palabra o palabras
funcionales dependen del traductor, no del autor (con ellos, Pessoa "se parecía" a ti solo
porque el traductor puso minúscula al inicio de cada verso, como haces tú).
"""
import re
import numpy as np

_PRONOMBRES = {
    "yo": "yo me mi mí mis conmigo mío mía míos mías",
    "tu": "tú te ti tu tus contigo tuyo tuya usted ustedes vos",
    "el": "él ella ellos ellas le les su sus suyo suya",          # sin "la"/"lo": casi siempre son artículos
    "nos": "nosotros nosotras nos nuestro nuestra nuestros nuestras",
    "neg": "no nunca nada nadie ni jamás tampoco ninguno ninguna",
}
_PRONOMBRES = {k: set(v.split()) for k, v in _PRONOMBRES.items()}
_PERSONAJE = re.compile(r"^\s*[A-ZÁÉÍÓÚÑÄÖÜ][A-ZÁÉÍÓÚÑÄÖÜ'\- .,]{1,40}[.:]?\s*$")   # líneas "HAMLET."


def rasgos(texto):
    t = re.sub(r"_\([^)]*\)_|\[[^\]]*\]", " ", texto).replace("_", "")
    lineas = [l.strip() for l in t.split("\n") if l.strip() and not _PERSONAJE.match(l)]
    plano = " ".join(lineas)
    palabras = re.findall(r"[a-záéíóúñü]+", plano.lower())
    n = max(len(palabras), 1)
    oraciones = [o for o in re.split(r"(?<=[.!?…])\s+", plano) if o.strip()] or [plano]
    largos = [len(o.split()) for o in oraciones]
    largo_linea = [min(len(l), 400) for l in lineas] or [len(plano)]
    inicio = [l.split()[0].lower() for l in lineas]
    f = {
        "largo_oracion": np.log1p(np.mean(largos)),               # ritmo
        "var_oracion": np.std(np.log1p(largos)),
        "largo_linea": np.log1p(np.mean(largo_linea)),             # verso o prosa
        "lineas_cortas": np.mean([x < 45 for x in largo_linea]),
        "anafora": np.mean([a == b for a, b in zip(inicio, inicio[1:])]) if len(inicio) > 1 else 0,
        "oraciones_pregunta": np.mean([o.strip().endswith("?") for o in oraciones]),
        "pregunta": 100 * plano.count("?") / n,
        "exclamacion": 100 * plano.count("!") / n,
    }
    for k, conjunto in _PRONOMBRES.items():                        # yo / tú / él / nosotros / negación
        f[f"pron_{k}"] = 100 * sum(w in conjunto for w in palabras) / n
    return f
