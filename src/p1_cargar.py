"""Paso 1 · Lee tu documento de escritos y lo convierte en una tabla.

Entrada: tu RTF (config.DOCUMENTO) -> data/corpus.txt (se regenera si el RTF cambió)
Salida:  data/corpus.parquet  (id, tipo, creado, destinatario, texto)
"""
import re
import subprocess
import pandas as pd
from config import DATA, DESTINATARIOS, DOCUMENTO

SEP = "—" * 90
PATRON = re.compile(
    r"---\ntipo:\s*(?P<tipo>[^\n]*)\n"
    r"creado:[ \t]*(?:(?P<fecha>\d{2}/\d{2}/\d{4}) — (?P<hora>\d{2}:\d{2}))?\n"   # fecha opcional
    r"---\n(?P<texto>.*?)\n" + SEP,
    re.S,
)


def separar_destinatario(texto):
    """Si la primera línea es un destinatario conocido (config.DESTINATARIOS), la separa del texto
    y devuelve el nombre de la persona (los alias, como "s.", cuentan como su nombre).
    Cualquier otra primera línea, aunque sea una sola palabra, se queda en el texto."""
    primera, _, resto = texto.partition("\n")
    persona = DESTINATARIOS.get(primera.strip().rstrip(",:").lower())
    if persona:
        return persona, resto.strip()
    return None, texto


def cargar_corpus(ruta):
    crudo = ruta.read_text(encoding="utf-8")
    df = pd.DataFrame([m.groupdict() for m in PATRON.finditer(crudo)])
    assert len(df) == crudo.count(SEP), "hay entradas que el patrón no reconoció"
    df["creado"] = pd.to_datetime(df["fecha"].str.cat(df["hora"], sep=" "),     # sin fecha -> NaT
                                  format="%d/%m/%Y %H:%M", errors="coerce")
    df["tipo"] = df["tipo"].str.strip()
    df["texto"] = df["texto"].str.strip()
    cartas = df["tipo"] == "carta"
    partes = df.loc[cartas, "texto"].map(separar_destinatario)
    df["destinatario"] = None
    df.loc[cartas, "destinatario"] = partes.str[0].str.capitalize()              # "ana" = "Ana"
    df.loc[cartas, "texto"] = partes.str[1]
    df.insert(0, "id", range(len(df)))                                          # identificador estable
    return df.drop(columns=["fecha", "hora"])


if __name__ == "__main__":
    txt = DATA / "corpus.txt"
    if not txt.exists() or DOCUMENTO.stat().st_mtime > txt.stat().st_mtime:
        subprocess.run(["textutil", "-convert", "txt", str(DOCUMENTO), "-output", str(txt)], check=True)
    df = cargar_corpus(txt)
    df.to_parquet(DATA / "corpus.parquet")
    print(f"{len(df)} textos · {df['creado'].notna().sum()} con fecha · "
          f"{df['creado'].min():%d/%m/%Y} → {df['creado'].max():%d/%m/%Y}")
    print(df["tipo"].value_counts().to_dict())
