# ¿Se parecen por dentro redes entrenadas con objetivos distintos?

Corrida del 10 de diciembre de 2026 en una MacBook (GPU `mps`): 12 redes entrenadas, 8 épocas cada
una, unos 20 minutos en total, más 2 redes sin entrenar. Todas tienen la misma arquitectura, ven las mismas
imágenes de CIFAR-10 y solo cambia el objetivo (ver [README](README.md)). El parecido se mide con CKA
lineal sin sesgo sobre las mismas 2 000 imágenes de prueba: 1 significa la misma representación salvo
rotaciones y escala, y 0 significa nada en común.

## Qué tan bien aprendió cada red su tarea

| Objetivo | Métrica en prueba (semilla 0 / 1) |
|---|---|
| Clasificación | exactitud 86.4 % / 85.8 % |
| Rotación | exactitud 79.2 % / 79.5 % (azar: 25 %) |
| Contrastivo | encuentra a su pareja entre 999 vistas el 76.8 % / 78.2 % de las veces |
| Autoencoder | error cuadrático 0.0037 / 0.0039 |
| Quitar ruido | error cuadrático 0.0055 / 0.0055 |
| Colorización | error cuadrático 0.0080 / 0.0078 |

Todas aprendieron su tarea, y las dos semillas de cada objetivo quedaron casi igual de bien.

## 1. Las primeras capas se parecen aunque el objetivo sea otro

![objetivo vs objetivo](figs/1_objetivo_vs_objetivo.png)

En el **bloque 1** cualquier par de objetivos tiene CKA de 0.70 a 0.98. Las primeras capas aprenden
detectores de bordes, colores y texturas que sirven para casi cualquier tarea visual, así que convergen
a algo parecido aunque nadie se los pida.

Con la profundidad, el objetivo pesa cada vez más:

![parecido por capa](figs/3_parecido_por_capa.png)

| Capa | Mismo objetivo, otra semilla | Objetivos distintos (promedio) | Entrenada vs. sin entrenar |
|---|---|---|---|
| bloque 1 | 0.97 | 0.81 | 0.78 |
| bloque 2 | 0.97 | 0.68 | 0.55 |
| bloque 3 | 0.96 | 0.59 | 0.45 |
| bloque 4 | 0.96 | 0.42 | 0.36 |
| global | 0.96 | 0.37 | 0.32 |

La misma red entrenada dos veces llega casi a la misma representación en todas las capas (0.96).
Dos objetivos distintos se separan poco a poco: en la última capa se parecen, en promedio, apenas un poco
más que una red entrenada frente a una sin entrenar. Pero ese promedio esconde dos familias muy marcadas.

## 2. Los objetivos se agrupan en dos familias

![árbol](figs/5_arbol_redes.png)

**Familia "reconstruir píxeles"**: autoencoder, quitar ruido y colorización. Son tres tareas distintas,
pero en la capa global se parecen entre sí 0.92 a 0.94, casi como dos semillas del mismo objetivo. Las tres
terminan en el mismo tipo de pérdida: acertar cada píxel. Eso basta para que su codificador aprenda lo mismo.

**Familia "distinguir"**: clasificación, rotación y contrastivo. Ninguna reconstruye la imagen: tienen
que separar unas imágenes (o unas versiones) de otras. Rotación y contrastivo nunca vieron una etiqueta, y aun
así se parecen a la red supervisada 0.43 y 0.45 en la capa global, y 0.81 y 0.75 en el bloque 2.

Entre familias el parecido se derrumba: clasificación frente a cualquiera de las de reconstrucción da 0.10
a 0.12 en la capa global, igual que contra una red sin entrenar (0.10). Rotación frente a reconstrucción
baja a 0.06 a 0.08.

## 3. Capa contra capa: dónde coinciden

![capa vs capa](figs/2_capa_vs_capa.png)

Aquí se compara cada capa de cada red (filas) con cada capa de la red de clasificación (columnas). Sale
algo que el mapa de la misma capa no mostraba:

* **Las redes de reconstrucción nunca "se hacen profundas".** Todas sus capas, de la 1 a la 4, se parecen
  más al **bloque 1** de la red de clasificación (0.70 a 0.80) que a cualquier otra capa suya. Su capa más
  profunda sigue siendo, para efectos prácticos, una capa de bordes y colores: para rehacer los píxeles no
  necesitan abstraer más.
* **Rotación y contrastivo sí avanzan en profundidad**, aunque un poco más despacio: su bloque 2 coincide con
  el bloque 2 de la supervisada (0.81 y 0.75), y su bloque 3 se parece más al bloque 2 supervisado que al 3.
  Llegan a una abstracción parecida, pero un escalón atrás.

## 4. ¿Cuánto saben de "qué objeto es"?

![sonda lineal](figs/4_sonda_lineal.png)

Una regresión logística sobre la capa global, que intenta adivinar la clase (avión, gato, barco...), acierta:

| Red | Capa global |
|---|---|
| Clasificación | 86 % |
| Contrastivo | 63 % |
| Rotación | 55 % (62 % en el bloque 3) |
| Autoencoder, quitar ruido, colorización | 48–49 % |
| Sin entrenar | 44 % |

Concuerda con el CKA: las redes que aprendieron a distinguir guardan información sobre qué objeto es sin
haber visto una etiqueta. Las de reconstrucción apenas superan a una red al azar: para rehacer los píxeles no
hace falta saber si es un gato o un perro.

## Conclusiones

1. **El objetivo importa menos de lo que parece en las primeras capas y mucho en las últimas.** En el
   bloque 1, cualquier objetivo produce representaciones bastante parecidas.
2. **Lo que agrupa a los objetivos es el tipo de tarea, no su nombre.** Tres tareas distintas de
   reconstrucción terminan casi idénticas por dentro. Tres tareas de "distinguir" (una supervisada y dos sin
   etiquetas) también se parecen entre sí, aunque menos.
3. **Reconstruir no obliga a abstraer.** Las capas profundas de las redes de reconstrucción se parecen a
   las capas iniciales de la red supervisada, no a sus capas profundas.
4. **Sin etiquetas también se llega cerca.** El aprendizaje contrastivo y la predicción de rotación
   reproducen una parte importante de la representación supervisada.

## Límites y siguientes pasos

* Son redes chicas (1.2 M de parámetros), 8 épocas, una sola arquitectura y un solo conjunto de datos. Las
  conclusiones son sobre este experimento, no sobre todas las redes.
* Solo hay dos semillas por objetivo, así que no hay barras de error sobre la diagonal.
* El CKA lineal pesa sobre todo las direcciones de mayor varianza. El 0.99 entre semillas de las redes de
  reconstrucción probablemente refleja que su capa final codifica sobre todo brillo y color promedio, algo
  muy estable entre entrenamientos. No es un error del cálculo: dos redes sin entrenar solo se parecen 0.43
  en esa capa, así que la medida no está saturada.
* Pruebas naturales a continuación: más semillas, entrenar más épocas, otra medida (SVCCA o RSA), o cambiar
  la arquitectura entre objetivos para ver si el parecido sobrevive.

Los números completos están en [`resultados/`](resultados/): `cka.csv` (todos los pares red×capa),
`sonda_lineal.csv` y `entrenamiento.csv`.
