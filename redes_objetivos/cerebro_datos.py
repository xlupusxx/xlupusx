"""Descarga y resume los registros neuronales con los que se comparan las redes.

    python cerebro_datos.py            # ratón y mono
    python cerebro_datos.py --solo mono

Ratón: Allen Brain Observatory, Visual Coding Neuropixels (de Vries/Siegle et al. 2021). Neuronas
registradas en el tálamo visual (LGd) y seis áreas de la corteza visual mientras el ratón ve 118
fotos naturales, ~50 veces cada una. Se usan 4 sesiones (~2.8 GB cada una) y se juntan sus neuronas.
Respuesta = número de espigas de 0 a 250 ms después de que aparece la foto.

Mono: Majaj, Hong et al. 2015 (versión pública de Brain-Score). 256 sitios de V4 e IT de dos macacos
viendo 3 200 imágenes de objetos sobre fondos, con respuesta promedio de 70 a 170 ms.

Para cada fuente guarda datos/cerebro/<fuente>.npz con:
  imagenes  uint8 [N, 128, 128]  (en grises; las redes las reescalan a su tamaño)
  areas     nombres de las áreas
  <area>    respuesta media por imagen [N, neuronas]
  <area>_a, <area>_b  medias de las repeticiones pares e impares (para el techo de ruido)
"""
import argparse
import io
import urllib.request
import zipfile

import numpy as np
from PIL import Image

from config import DATOS

DESTINO = DATOS / "cerebro"
ALLEN = "https://allen-brain-observatory.s3.us-west-2.amazonaws.com/visual-coding-neuropixels/ecephys-cache"
SESIONES = [755434585, 756029989, 750749662, 791319847]  # las 4 con más neuronas en las 7 áreas
AREAS_RATON = ["LGd", "VISp", "VISl", "VISrl", "VISal", "VISpm", "VISam"]
BRAINIO = "https://brainio-brainscore.s3.amazonaws.com"
LADO_GUARDADO = 128


def bajar(url, destino):
    if not destino.exists():
        print(f"Descargando {url.rsplit('/', 1)[-1]}...", flush=True)
        destino.parent.mkdir(parents=True, exist_ok=True)
        tmp = destino.with_suffix(destino.suffix + ".part")
        urllib.request.urlretrieve(url, tmp)
        tmp.rename(destino)
    return destino


def a_cuadro(im):
    """Recorte central cuadrado y reescalado a LADO_GUARDADO, en grises."""
    im = im.convert("L")
    w, h = im.size
    m = min(w, h)
    im = im.crop(((w - m) // 2, (h - m) // 2, (w - m) // 2 + m, (h - m) // 2 + m))
    return np.asarray(im.resize((LADO_GUARDADO, LADO_GUARDADO), Image.BILINEAR), dtype=np.uint8)


def mitades(resp, grupos):
    """resp [presentaciones, neuronas], grupos = índice de imagen por presentación.
    Devuelve media total, media de repeticiones pares e impares, por imagen."""
    n = grupos.max() + 1
    total, a, b = (np.zeros((n, resp.shape[1]), np.float32) for _ in range(3))
    for i in range(n):
        r = resp[grupos == i]
        total[i], a[i], b[i] = r.mean(0), r[0::2].mean(0), r[1::2].mean(0)
    return total, a, b


def raton():
    import h5py
    import pandas as pd

    crudos = DATOS / "allen"
    for t in ("units.csv", "channels.csv", "probes.csv"):
        bajar(f"{ALLEN}/{t}", crudos / t)
    u = pd.read_csv(crudos / "units.csv")
    ch = pd.read_csv(crudos / "channels.csv")[["id", "ecephys_structure_acronym"]]
    u = u.merge(ch, left_on="ecephys_channel_id", right_on="id", suffixes=("", "_canal"))
    # mismos criterios de calidad que recomienda el Allen Institute
    u = u[(u.quality == "good") & (u.isi_violations < 0.5) & (u.amplitude_cutoff < 0.1) & (u.presence_ratio > 0.9)]
    area_de = dict(zip(u.id, u.ecephys_structure_acronym))

    imagenes = np.stack([a_cuadro(Image.open(bajar(f"{ALLEN}/natural_scene_templates/natural_scene_{i}.tiff",
                                                   crudos / "fotos" / f"natural_scene_{i}.tiff")))
                         for i in range(118)])

    por_area = {a: ([], [], []) for a in AREAS_RATON}
    for s in SESIONES:
        ruta = bajar(f"{ALLEN}/session_{s}/session_{s}.nwb", crudos / f"session_{s}.nwb")
        with h5py.File(ruta, "r") as f:
            pres = f["intervals/natural_scenes_presentations"]
            inicio = pres["start_time"][:]
            cuadro = pres["frame"][:].astype(int)
            ok = cuadro >= 0  # -1 = pantalla gris
            inicio, cuadro = inicio[ok], cuadro[ok]
            ids = f["units/id"][:]
            tiempos = f["units/spike_times"]
            fin_idx = f["units/spike_times_index"][:]
            ini_idx = np.concatenate([[0], fin_idx[:-1]])
            elegidas = [(k, area_de[i]) for k, i in enumerate(ids) if area_de.get(i) in por_area]
            resp = np.zeros((len(inicio), len(elegidas)), np.float32)
            for j, (k, _) in enumerate(elegidas):
                t = tiempos[ini_idx[k]:fin_idx[k]]
                resp[:, j] = np.searchsorted(t, inicio + 0.25) - np.searchsorted(t, inicio)
        orden = np.argsort(cuadro, kind="stable")
        total, a, b = mitades(resp[orden], cuadro[orden])
        for j, (_, area) in enumerate(elegidas):
            for lista, m in zip(por_area[area], (total, a, b)):
                lista.append(m[:, j])
        print(f"sesión {s}: {len(elegidas)} neuronas", flush=True)

    salida = {"imagenes": imagenes, "areas": np.array(AREAS_RATON)}
    for area, (t, a, b) in por_area.items():
        salida[area], salida[area + "_a"], salida[area + "_b"] = (np.stack(x, 1) for x in (t, a, b))
        print(f"  {area}: {salida[area].shape[1]} neuronas")
    DESTINO.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(DESTINO / "raton.npz", **salida)


def mono():
    import pandas as pd
    import xarray as xr

    crudos = DATOS / "dicarlo"
    nc = bajar(f"{BRAINIO}/assy_dicarlo_MajajHong2015_public.nc", crudos / "MajajHong2015_public.nc")
    zp = bajar(f"{BRAINIO}/image_dicarlo_hvm-public.zip", crudos / "hvm-public.zip")
    meta = pd.read_csv(bajar(f"{BRAINIO}/image_dicarlo_hvm-public.csv", crudos / "hvm-public.csv"))

    d = xr.open_dataset(nc)
    datos = d["dicarlo.MajajHong2015.public"].values[:, :, 0]  # [neuroid, presentación]
    region = d["region"].values
    id_pres = d["image_id"].values
    orden_ids = list(meta.image_id)
    indice = {i: k for k, i in enumerate(orden_ids)}
    grupos = np.array([indice[i] for i in id_pres])

    z = zipfile.ZipFile(zp)
    imagenes = np.stack([a_cuadro(Image.open(io.BytesIO(z.read(n)))) for n in meta.filename])
    salida = {"imagenes": imagenes, "areas": np.array(["V4", "IT"]),
              "categoria": np.array(meta.category_name.tolist(), dtype=str),
              "variacion": np.array(meta.variation.tolist(), dtype=int)}
    orden = np.argsort(grupos, kind="stable")
    for area in ("V4", "IT"):
        resp = datos[region == area].T[orden]  # [presentaciones, sitios]
        salida[area], salida[area + "_a"], salida[area + "_b"] = mitades(resp, grupos[orden])
        print(f"  {area}: {resp.shape[1]} sitios, {len(orden_ids)} imágenes")
    DESTINO.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(DESTINO / "mono.npz", **salida)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--solo", choices=["raton", "mono"])
    a = ap.parse_args()
    if a.solo in (None, "mono"):
        mono()
    if a.solo in (None, "raton"):
        raton()


if __name__ == "__main__":
    main()
