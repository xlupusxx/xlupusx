"""Qué autores entran al análisis y de dónde sale cada uno.

fuentes: (sitio, referencia, tipo de texto, nota)
  sitio "gutenberg" -> id del libro · "wikisource" -> página · "wikisource_indice" -> índice de páginas
  tipo "mixto" = el libro mezcla verso y prosa; se decide fragmento por fragmento
idioma: idioma de la fuente; si no es "es", los fragmentos se traducen con el LLM local
"""
HUMANA, ORIGINAL, AUTOMATICA = "humana (antigua)", "original en español", "automática (LLM)"

AUTORES = {
    # ---- traducciones humanas antiguas (dominio público) ----
    "Shakespeare": dict(categoria="drama", idioma="es", traduccion=HUMANA, fuentes=[
        ("gutenberg", 56454, "drama", "Hamlet, trad. Moratín"),
        ("gutenberg", 53207, "drama", "Macbeth, Otelo..., trad. Menéndez Pelayo 1881")]),
    "Goethe": dict(categoria="drama", idioma="es", traduccion=HUMANA, fuentes=[
        ("gutenberg", 68566, "drama", "Fausto I, trad. Teodoro Llorente 1905")]),
    "Dostoievski": dict(categoria="oscura", idioma="es", traduccion=HUMANA, fuentes=[
        ("gutenberg", 61851, "narrativa", "El crimen y el castigo, trad. Pedraza y Páez")]),
    "Poe": dict(categoria="oscura", idioma="es", traduccion=HUMANA, fuentes=[
        ("gutenberg", 25807, "poema", "Poemas, trad. Pérez Bonalde y Lasplaces 1919"),
        ("gutenberg", 46196, "narrativa", "Cuentos, trad. Carmen Torres Calderón 1919"),
        ("wikisource", "Ligeia (Olivera tr.)", "narrativa", "trad. Carlos Olivera 1884"),
        ("wikisource", "El pozo y el péndulo (Olivera tr.)", "narrativa", "Olivera 1884"),
        ("wikisource", "El retrato oval (Olivera tr.)", "narrativa", "Olivera 1884"),
        ("wikisource", "Cuatro bestias en una (Olivera tr.)", "narrativa", "Olivera 1884")]),
    "Baudelaire": dict(categoria="oscura", idioma="es", traduccion=HUMANA, fuentes=[
        ("wikisource_indice", "Las flores del mal", "poema", "trad. Eduardo Marquina 1905")]),
    "Leopardi": dict(categoria="oscura", idioma="es", traduccion=HUMANA, fuentes=[
        ("wikisource", "Cantos de Leopardi", "poema", "trad. Calixto Oyuela 1883")]),
    # ---- escritos en español ----
    "Unamuno": dict(categoria="filosofía", idioma="es", traduccion=ORIGINAL, fuentes=[
        ("gutenberg", 59852, "ensayo", "Del sentimiento trágico de la vida"),
        ("gutenberg", 49836, "narrativa", "Niebla")]),
    "Calderón": dict(categoria="drama", idioma="es", traduccion=ORIGINAL, fuentes=[
        ("gutenberg", 54436, "drama", "Teatro selecto I (La vida es sueño...)")]),
    "Bécquer": dict(categoria="oscura", idioma="es", traduccion=ORIGINAL, fuentes=[
        ("gutenberg", 53552, "mixto", "Obras escogidas: rimas y leyendas")]),
    "Quiroga": dict(categoria="oscura", idioma="es", traduccion=ORIGINAL, fuentes=[
        ("gutenberg", 13507, "narrativa", "Cuentos de amor de locura y de muerte")]),
    "Darío": dict(categoria="poesía", idioma="es", traduccion=ORIGINAL, fuentes=[
        ("gutenberg", 47650, "poema", "Prosas profanas")]),
    "Martí": dict(categoria="poesía", idioma="es", traduccion=ORIGINAL, fuentes=[
        ("gutenberg", 43861, "aforismo", "Granos de oro")]),
    # ---- sin traducción libre: se traducen con el LLM local ----
    "Pessoa": dict(categoria="oscura", idioma="inglés", traduccion=AUTOMATICA, fuentes=[
        ("gutenberg", 19978, "poema", "35 Sonnets (escritos en inglés)")]),
    "Nietzsche": dict(categoria="filosofía", idioma="alemán", traduccion=AUTOMATICA, fuentes=[
        ("gutenberg", 7205, "prosa poética", "Also sprach Zarathustra"),
        ("gutenberg", 7204, "ensayo", "Jenseits von Gut und Böse"),
        ("gutenberg", 7203, "ensayo", "Götzen-Dämmerung")]),
    "Kafka": dict(categoria="oscura", idioma="alemán", traduccion=AUTOMATICA, fuentes=[
        ("gutenberg", 22367, "narrativa", "Die Verwandlung"),
        ("gutenberg", 69327, "narrativa", "Der Prozess"),
        ("gutenberg", 21989, "narrativa", "Ein Landarzt")]),
}
