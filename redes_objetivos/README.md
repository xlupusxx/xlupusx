# Redes con objetivos distintos: ¿aprenden lo mismo por dentro?

Proyecto aparte del mapa de escritos (no usa nada de `src/`). Se entrenan varias redes
neuronales que ven **las mismas imágenes** (CIFAR-10) y tienen **la misma arquitectura**,
pero cada una persigue un **objetivo distinto**. Luego se mide, capa por capa, qué tanto se
parecen sus representaciones internas con CKA.

| Objetivo | Qué aprende a hacer | ¿Usa etiquetas? |
|---|---|---|
| Clasificación | decir qué objeto es (10 clases) | sí |
| Autoencoder | reconstruir la imagen pasando por un cuello de botella | no |
| Quitar ruido | reconstruir la imagen limpia a partir de una con ruido | no |
| Colorización | ver la imagen en grises y devolverle el color | no |
| Rotación | adivinar si la imagen se giró 0, 90, 180 o 270° | no |
| Contrastivo (SimCLR) | reconocer que dos recortes distorsionados vienen de la misma foto | no |

Líneas base: cada objetivo se entrena con **dos semillas** (mismo objetivo, distinta
inicialización: es el techo de parecido razonable) y hay dos **redes sin entrenar**.

La red es un codificador convolucional de 4 bloques (~1.2 M parámetros): `bloque1`
(32×32), `bloque2` (16×16), `bloque3` (8×8), `bloque4` (4×4) y `global` (promedio
espacial). Lo que cambia entre objetivos es solo la cabeza que va encima.

## Cómo correrlo

```bash
cd redes_objetivos
python -m venv .venv && source .venv/bin/activate     # o usa el .venv del repo
pip install -r requirements.txt

python entrenar.py --max-minutos 20   # repítelo hasta que diga que no falta nada
python comparar.py                    # CKA + sondas lineales -> resultados/
python graficas.py                    # figuras -> figs/
```

* **Entrenamientos cortos y con checkpoint.** Cada red se guarda al final de cada época en
  `checkpoints/`. Si el proceso se corta, vuelve a correr `entrenar.py` y sigue donde se quedó.
  `--max-minutos` lo detiene limpio al terminar una época. `--red rotacion_s0` entrena solo una.
* Usa la GPU si hay: `mps` en Mac con Apple Silicon, `cuda` en Colab, y si no, CPU.
* Por omisión, 8 épocas por red (`EPOCAS` en `config.py`); son 12 redes.
* En **Colab gratis**: sube la carpeta (o clona el repo), `pip install scipy` y corre los mismos
  tres comandos con el entorno en GPU. Guarda `checkpoints/` en Drive si quieres retomar.
* `--sinteticos` en los tres scripts usa imágenes al azar: sirve solo para probar que el código corre.

## Qué se mide

* **CKA lineal sin sesgo** (Kornblith et al. 2019; estimador de Song et al. 2012) entre todos los
  pares (red, capa), con las mismas 2 000 imágenes de prueba. 1 = la misma representación salvo
  rotaciones y escala; 0 = nada en común. Cada red ve las imágenes en su formato natural: la de
  colorización en grises, las demás en color, sin ruido ni rotación.
* **Sonda lineal**: una regresión logística sobre cada capa (promediada espacialmente) para ver
  cuánta información de la clase hay ahí, aunque la red nunca haya visto etiquetas.

Las figuras y conclusiones están en [`REPORTE.md`](REPORTE.md).
