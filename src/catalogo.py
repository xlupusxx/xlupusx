"""Qué autores entran al análisis y de dónde sale cada uno.

fuentes: (sitio, referencia, tipo de texto, nota[, idioma])
  el idioma de la fuente es opcional: si falta, vale el del autor
  sitio "gutenberg" -> id del libro · "wikisource" -> página · "wikisource_indice" -> índice de páginas
        "wikisource_autor" -> (página de autor, títulos excluidos): sus obras enlazadas, menos las excluidas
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
        ("wikisource_indice", "Las flores del mal", "poema", "trad. Eduardo Marquina 1905"),
        ("gutenberg", 13792, "aforismo", "Journaux intimes: Fusées, Mon cœur mis à nu", "francés")]),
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
    # ---- poetas en español afines (dominio público, en Wikisource; solo su poesía) ----
    # ("Autor:...", (excluidos)): entran sus obras enlazadas menos prosa, cartas de otros, países, editoriales...
    "Vallejo": dict(categoria="poesía", idioma="es", traduccion=ORIGINAL, fuentes=[
        ("wikisource_autor", ("Autor:César Vallejo", (
            "Perú", "José María Eguren", "Carta de*", "Colacho hermanos o Presidentes de América",
            "La piedra cansada", "Escalas (melografiadas)", "Fabla Salvaje", "Sabiduría (cuento)",
            "Hacia el reino de los Sciris", "El tungsteno", "Paco Yunque", "Viaje alrededor del porvenir",
            "El vencedor", "El niño del carrizo", "Los dos soras")),
         "poema", "Los heraldos negros, Trilce, Poemas humanos, España, aparta de mí este cáliz")]),
    "Storni": dict(categoria="poesía", idioma="es", traduccion=ORIGINAL, fuentes=[
        ("wikisource_autor", ("Autor:Alfonsina Storni", (
            "Suiza", "Argentina", "Mundo de siete pozos", 'Cooperativa Editorial "Buenos Aires"',
            "Ediciones selectas América", "José Enrique Rodó")), "poema", "libros de 1916 a 1925")]),
    "Agustini": dict(categoria="poesía", idioma="es", traduccion=ORIGINAL, fuentes=[
        ("wikisource_autor", ("Autor:Delmira Agustini", ("Los Poetas", "Editorial Claridad")),
         "poema", "poemas sueltos")]),
    "Silva": dict(categoria="poesía", idioma="es", traduccion=ORIGINAL, fuentes=[
        ("wikisource_autor", ("Autor:José Asunción Silva", ("Colombia", "De sobremesa")), "poema", "Poesías")]),
    "López Velarde": dict(categoria="poesía", idioma="es", traduccion=ORIGINAL, fuentes=[
        ("wikisource_autor", ("Autor:Ramón López Velarde", ("Suiza",)), "poema", "La sangre devota, Zozobra...")]),
    "Nervo": dict(categoria="poesía", idioma="es", traduccion=ORIGINAL, fuentes=[
        ("wikisource_autor", ("Autor:Amado Nervo", (
            "Antonio Palomino", "La mujer moderna y su papel en la evolución actual del mundo")),
         "mixto", "Perlas negras, Místicas, Los jardines interiores, Plenitud, La amada inmóvil...")]),
    "Rosalía de Castro": dict(categoria="poesía", idioma="es", traduccion=ORIGINAL, fuentes=[
        ("gutenberg", 70984, "poema", "En las orillas del Sar, 1884")]),
    # ---- sin traducción libre: se traducen con el LLM local ----
    "Pessoa": dict(categoria="oscura", idioma="inglés", traduccion=AUTOMATICA, fuentes=[
        ("gutenberg", 19978, "poema", "35 Sonnets (escritos en inglés)"),
        ("gutenberg", 66039, "poema", "English Poems I"),
        ("gutenberg", 66040, "poema", "English Poems II")]),
    "Nietzsche": dict(categoria="filosofía", idioma="alemán", traduccion=AUTOMATICA, fuentes=[
        ("gutenberg", 7205, "prosa poética", "Also sprach Zarathustra"),
        ("gutenberg", 7204, "ensayo", "Jenseits von Gut und Böse"),
        ("gutenberg", 7203, "ensayo", "Götzen-Dämmerung")]),
    "Kafka": dict(categoria="oscura", idioma="alemán", traduccion=AUTOMATICA, fuentes=[
        ("gutenberg", 22367, "narrativa", "Die Verwandlung"),
        ("gutenberg", 69327, "narrativa", "Der Prozess"),
        ("gutenberg", 21989, "narrativa", "Ein Landarzt")]),
    "Rilke": dict(categoria="oscura", idioma="alemán", traduccion=AUTOMATICA, fuentes=[
        ("gutenberg", 2188, "narrativa", "Die Aufzeichnungen des Malte Laurids Brigge")]),
    "Schopenhauer": dict(categoria="filosofía", idioma="alemán", traduccion=AUTOMATICA, fuentes=[
        ("gutenberg", 47406, "ensayo", "Aphorismen zur Lebensweisheit")]),
}


def idioma_de(info, fuente):
    """Idioma de una fuente: el suyo propio si lo trae, si no el del autor."""
    return fuente[4] if len(fuente) > 4 else info["idioma"]


def traduccion_de(info, fuente):
    return info["traduccion"] if idioma_de(info, fuente) == "es" else AUTOMATICA
