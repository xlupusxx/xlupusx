"""Paso 2 · Primera mirada: cuándo escribes y qué tan largos son tus textos (sin IA).

Entrada: data/corpus.parquet
Salidas: figs/1_dia_hora.png, 2_hora_por_tipo.png, 3_por_mes.png, 4_longitud.png
"""
import numpy as np
import pandas as pd
from config import DATA, EXCLUIR, FIGS
from utiles import AZUL, TINTA, SECUENCIAL, estilo, rampa

plt = estilo()
df = pd.read_parquet(DATA / "corpus.parquet")
df = df[~df["tipo"].isin(EXCLUIR)].reset_index(drop=True)
df["palabras"] = df["texto"].str.split().str.len()
fechados = df.dropna(subset=["creado"]).assign(hora=lambda d: d["creado"].dt.hour,
                                               dia=lambda d: d["creado"].dt.day_of_week)  # 0 = lunes
tipos = df["tipo"].value_counts().index.tolist()

# 1. ¿Qué día y a qué hora escribes?
tabla = pd.crosstab(fechados["dia"], fechados["hora"]).reindex(index=range(7), columns=range(24), fill_value=0)
fig, ax = plt.subplots(figsize=(10, 3.2))
cmap = rampa(SECUENCIAL[1:]); cmap.set_bad("white")
im = ax.imshow(np.ma.masked_equal(tabla.to_numpy(), 0), cmap=cmap, aspect="auto")
for (i, j), v in np.ndenumerate(tabla.to_numpy()):
    if v:
        ax.text(j, i, v, ha="center", va="center", fontsize=7, color="white" if v > tabla.max().max() / 2 else TINTA)
ax.set(yticks=range(7), yticklabels=["lun", "mar", "mié", "jue", "vie", "sáb", "dom"],
       xticks=range(24), xlabel="hora del día", title="Textos por día y hora de creación")
ax.grid(False); fig.colorbar(im, ax=ax, label="textos", shrink=0.8)
fig.tight_layout(); fig.savefig(FIGS / "1_dia_hora.png")

# 2. ¿Cada tipo tiene su propia hora?
con_fecha = [t for t in tipos if (fechados["tipo"] == t).any()]
fig, axes = plt.subplots(len(con_fecha), 1, sharex=True, figsize=(8, 7))
for ax, tipo in zip(axes, con_fecha):
    horas = fechados.loc[fechados["tipo"] == tipo, "hora"].value_counts().reindex(range(24), fill_value=0)
    ax.bar(horas.index, horas.to_numpy(), width=0.8, color=AZUL)
    ax.set_title(f"{tipo} (n={horas.sum()})")
axes[-1].set(xticks=range(24), xlabel="hora del día")
fig.tight_layout(); fig.savefig(FIGS / "2_hora_por_tipo.png")

# 3. ¿Cómo se reparte tu escritura a lo largo de los años?
por_mes = fechados.set_index("creado").resample("MS").size()
fig, ax = plt.subplots(figsize=(10, 3))
ax.bar(por_mes.index, por_mes.to_numpy(), width=20, color=AZUL)
ax.set(ylabel="textos", title="Textos por mes")
fig.tight_layout(); fig.savefig(FIGS / "3_por_mes.png")

# 4. ¿Qué tan largos son, según el tipo?
rng = np.random.default_rng(0)
fig, ax = plt.subplots(figsize=(8, 3.5))
for i, tipo in enumerate(tipos):
    p = df.loc[df["tipo"] == tipo, "palabras"]
    ax.scatter(p, i + rng.uniform(-0.15, 0.15, len(p)), s=10, alpha=0.6, color=AZUL)
    ax.plot([p.median()] * 2, [i - 0.3, i + 0.3], color=TINTA, lw=2)
ax.set(xscale="log", yticks=range(len(tipos)), yticklabels=tipos,
       xlabel="palabras (escala logarítmica) · raya = mediana", title="Longitud por tipo")
fig.tight_layout(); fig.savefig(FIGS / "4_longitud.png")

print(f"{len(df)} textos ({len(fechados)} con fecha) · "
      f"{fechados['hora'].between(0, 5).mean():.0%} de los fechados entre 00:00 y 05:59")
print("horas más frecuentes:", fechados["hora"].value_counts().head(3).to_dict())
print("mediana de palabras:", df.groupby("tipo")["palabras"].median().to_dict())
