# ¿Se parecen por dentro redes entrenadas con objetivos distintos?

Corridas del 10 y 11 de diciembre de 2026 en una MacBook (GPU `mps`), con imágenes de CIFAR-10 (32×32).
Seis objetivos, dos semillas por objetivo, más dos redes sin entrenar, en tres arquitecturas: 42 redes, 8 épocas
cada una (ver [README](README.md)).

* **Parte 1**: la CNN sola. ¿Qué tanto se parecen los objetivos entre sí?
* **Parte 2**: CNN, ResNet y ViT. ¿Pesa más el objetivo o la arquitectura?
* **Parte 3**: las redes frente a neuronas reales de ratón y de mono.

# Parte 1: una sola arquitectura (CNN)

Las 12 redes de la CNN tardaron unos 20 minutos. El parecido se mide con CKA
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

![objetivo vs objetivo](figs/1_objetivo_vs_objetivo_cnn.png)

En el **bloque 1** cualquier par de objetivos tiene CKA de 0.70 a 0.98. Las primeras capas aprenden
detectores de bordes, colores y texturas que sirven para casi cualquier tarea visual, así que convergen
a algo parecido aunque nadie se los pida.

Con la profundidad, el objetivo pesa cada vez más:

![parecido por capa](figs/3_parecido_por_capa.png)

(La CNN es el panel de la izquierda.)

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

![capa vs capa](figs/2_capa_vs_capa_cnn.png)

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

(Números de la CNN; los de las otras arquitecturas están en la Parte 2.)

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

## Conclusiones de la Parte 1

1. **El objetivo importa menos de lo que parece en las primeras capas y mucho en las últimas.** En el
   bloque 1, cualquier objetivo produce representaciones bastante parecidas.
2. **Lo que agrupa a los objetivos es el tipo de tarea, no su nombre.** Tres tareas distintas de
   reconstrucción terminan casi idénticas por dentro. Tres tareas de "distinguir" (una supervisada y dos sin
   etiquetas) también se parecen entre sí, aunque menos.
3. **Reconstruir no obliga a abstraer.** Las capas profundas de las redes de reconstrucción se parecen a
   las capas iniciales de la red supervisada, no a sus capas profundas.
4. **Sin etiquetas también se llega cerca.** El aprendizaje contrastivo y la predicción de rotación
   reproducen una parte importante de la representación supervisada.

# Parte 2: tres arquitecturas

Las mismas 14 redes se entrenaron también en una **ResNet** (2.8 M parámetros: mismos anchos que la CNN, el
doble de capas y atajos residuales) y en un **ViT** (Vision Transformer, 3.6 M parámetros: la imagen se corta
en 64 parches y pasa por 8 bloques de atención, sin convoluciones). Las capas se comparan a la misma
profundidad relativa: los bloques 1 a 4 son cuartos de cada red.

| Objetivo | CNN | ResNet | ViT |
|---|---|---|---|
| Clasificación (exactitud) | 86 % | 88 % | 71 % |
| Rotación (exactitud) | 79 % | 78 % | 65 % |
| Contrastivo (encuentra su pareja) | 77 % | 80 % | 66 % |
| Autoencoder (error) | 0.0038 | 0.0026 | 0.0022 |

El ViT clasifica peor, como es de esperar: sin convoluciones necesita muchos más datos o épocas. Aun así
aprendió las seis tareas.

## 5. Pesa más el objetivo que la arquitectura

![resumen](figs/8_resumen.png)

| Capa | Mismo objetivo, misma arq. (otra semilla) | Mismo objetivo, otra arq. | Otro objetivo, misma arq. | Otro objetivo, otra arq. |
|---|---|---|---|---|
| bloque 1 | 0.96 | 0.86 | 0.74 | 0.71 |
| bloque 2 | 0.95 | 0.84 | 0.63 | 0.61 |
| bloque 3 | 0.93 | 0.81 | 0.55 | 0.52 |
| bloque 4 | 0.92 | 0.70 | 0.40 | 0.34 |
| global | 0.93 | 0.68 | 0.36 | 0.29 |

Esta es la respuesta más clara del experimento. **Dos redes con el mismo objetivo y arquitecturas distintas se
parecen mucho más (0.68 en la última capa) que dos redes con la misma arquitectura y objetivos distintos
(0.36).** Una CNN y un ViT entrenados para clasificar se parecen más entre sí que una CNN que clasifica y
una CNN que reconstruye. Lo que una red aprende por dentro depende sobre todo de para qué la entrenaste, y
mucho menos de cómo está construida.

Cambiar de arquitectura sí cuesta algo (0.93 → 0.68 con el mismo objetivo), pero cambiar de objetivo cuesta
más del doble (0.93 → 0.36).

## 6. El árbol se ordena por objetivo, no por arquitectura

![árbol](figs/5_arbol_redes.png)

Agrupando las 21 redes (semilla 0) por parecido en la última capa, las ramas se forman por objetivo:
clasificación de CNN, ResNet y ViT juntas; contrastivo de las tres juntas; rotación de CNN y ResNet juntas.
Las dos familias de la Parte 1 se mantienen: arriba las que **distinguen** y abajo las que **reconstruyen**,
que quedan cerca de las redes sin entrenar.

![objetivo o arquitectura](figs/7_objetivo_o_arquitectura.png)

![entre arquitecturas](figs/6_entre_arquitecturas.png)

Mismo objetivo, distinta arquitectura, en la capa global:

| Objetivo | CNN–ResNet | CNN–ViT | ResNet–ViT |
|---|---|---|---|
| Clasificación | 0.93 | 0.73 | 0.76 |
| Contrastivo | 0.93 | 0.67 | 0.63 |
| Rotación | 0.84 | 0.42 | 0.41 |
| Colorización | 0.78 | 0.87 | 0.70 |
| Autoencoder | 0.51 | 0.90 | 0.44 |

CNN y ResNet son primas (las dos convolucionales) y se parecen casi tanto como dos semillas cuando el objetivo
es clasificar o contrastivo. El ViT es la arquitectura más distinta, pero en clasificación sigue a 0.73–0.76 de
las otras dos. La rotación es la tarea que el ViT resuelve de forma más propia (0.41–0.42).

## 7. Detalles por arquitectura

![objetivo vs objetivo ResNet](figs/1_objetivo_vs_objetivo_resnet.png)

![objetivo vs objetivo ViT](figs/1_objetivo_vs_objetivo_vit.png)

* **ResNet**: el mismo patrón que la CNN, más marcado. Clasificación frente a reconstrucción baja a 0.03–0.08
  en la capa global.
* **ViT**: las redes de reconstrucción quedan muy cerca del ViT sin entrenar (0.63–0.81 en la capa global).
  Para rehacer los píxeles, el transformer casi no necesita cambiar su representación inicial. Además, el ViT
  que quita ruido es el menos estable entre semillas (0.67).
* **Sonda lineal** en la capa global (cuánto de la clase se lee linealmente):

| Objetivo | CNN | ResNet | ViT |
|---|---|---|---|
| Clasificación | 86 % | 87 % | 71 % |
| Contrastivo | 63 % | 65 % | 59 % |
| Rotación | 55 % | 57 % | 46 % |
| Reconstrucción (las tres) | 48–49 % | 42–44 % | 42–43 % |
| Sin entrenar | 44 % | 40 % | 38 % |

En las tres arquitecturas, el orden es el mismo: clasificación > contrastivo > rotación > reconstrucción ≈ sin
entrenar.

## Conclusiones generales

1. **El objetivo pesa más que la arquitectura.** Con el mismo objetivo, una CNN, una ResNet y un ViT llegan a
   representaciones parecidas (0.68). Con objetivos distintos, la misma arquitectura no (0.36).
2. **Las dos familias se repiten en las tres arquitecturas**: tareas de distinguir y tareas de reconstruir. Las de
   reconstruir apenas se alejan de una red sin entrenar en las capas profundas.
3. **Las primeras capas se parecen en todo**: objetivo y arquitectura importan poco en el bloque 1 (0.71 a 0.96).
4. **Sin etiquetas también se llega cerca**: el contrastivo es, en las tres arquitecturas, lo más parecido a la
   red supervisada sin haber visto una sola etiqueta.

# Parte 3: las redes frente al cerebro

A las 42 redes se les mostraron las mismas imágenes que vieron dos animales mientras se registraban sus
neuronas (en grises y reducidas a 32×32), y se comparó cada capa con cada área cerebral:

* **Ratón**: [Allen Brain Observatory, Neuropixels](https://portal.brain-map.org/explore/circuits/visual-coding-neuropixels).
  4 sesiones, 1 548 neuronas del tálamo visual (LGN) y de seis áreas de la corteza visual (V1, LM, RL, AL, PM y
  AM), viendo 118 fotos naturales unas 50 veces cada una.
* **Mono**: Majaj, Hong et al. 2015 (datos públicos de [Brain-Score](https://github.com/brain-score/vision)).
  88 sitios de V4 y 168 de IT, el área que reconoce objetos. Se usaron 1 280 imágenes de 8 categorías de
  objetos sobre fondos.

La medida principal es **RSA**: se compara cómo ordena cada uno qué imágenes se parecen a cuáles. El resultado se
divide entre el **techo de ruido**, es decir, cuánto se parece el cerebro a sí mismo entre dos mitades de las
repeticiones. Los techos son altos (0.74 a 0.94), así que los datos son confiables. 1 sería una red tan parecida
al cerebro como el cerebro a sí mismo.

![mejor capa](figs/9_cerebro_mejor_capa_rsa.png)

RSA dividido entre el techo, en la mejor capa de cada red (promedio de semillas y de las tres arquitecturas):

| Objetivo | Ratón LGN | Ratón V1 | Ratón AM (área alta) | Mono V4 | Mono IT |
|---|---|---|---|---|---|
| Clasificación | 0.28 | 0.28 | **0.41** | 0.12 | 0.17 |
| Contrastivo | 0.29 | **0.29** | 0.36 | **0.14** | **0.19** |
| Rotación | 0.28 | 0.25 | 0.35 | 0.10 | 0.14 |
| Autoencoder | 0.36 | 0.23 | 0.28 | 0.10 | 0.11 |
| Quitar ruido | 0.35 | 0.25 | 0.30 | 0.10 | 0.12 |
| Colorización | 0.36 | 0.25 | 0.31 | 0.11 | 0.12 |
| Sin entrenar | **0.41** | 0.25 | 0.30 | 0.10 | 0.12 |

## 8. Lo que sale

1. **En las áreas altas ganan los objetivos de "distinguir".** En IT del mono, el contrastivo (0.19) y la
   clasificación (0.17) superan a todas las redes de reconstrucción y a las sin entrenar (0.11–0.12). En AM, el
   área más alta del ratón, gana la clasificación (0.41). Es la misma frontera entre familias que separaba a las
   redes entre sí, y aparece también frente al cerebro.
2. **El contrastivo es el que más se parece al mono**, en V4 y en IT, aunque nunca vio una etiqueta. Coincide
   con lo que se ha publicado con redes grandes: los objetivos auto-supervisados igualan o superan a la
   clasificación como modelos de la corteza visual.
3. **En el tálamo del ratón (LGN) gana la red sin entrenar** (0.41), seguida de las de reconstrucción. Lo que
   llega del ojo se parece más a filtros sencillos de bordes y contraste que a cualquier cosa aprendida.
4. **La jerarquía se respeta.** La capa de la red que mejor coincide va subiendo con el área: LGN casi siempre
   con el bloque 1, las áreas corticales del ratón entre los bloques 2 y 3, V4 alrededor del bloque 3, e IT
   entre los bloques 3 y 4, la más profunda de todas.

![jerarquía](figs/11_cerebro_jerarquia.png)

![por capa](figs/10_cerebro_por_capa.png)

## Cuidado con estos números

* **Los valores absolutos son bajos**, sobre todo en el mono (0.10–0.20 del techo). Es lo esperado: las redes son
  chicas y ven imágenes de 32×32, y las del mono se grabaron a 256×256 con objetos pequeños dentro. La escala
  grande (64×64 y redes del doble de ancho) va justamente a eso.
* **Las diferencias entre objetivos son pequeñas en el ratón** (0.25–0.41) y una red sin entrenar ya llega
  bastante lejos. El ratón tiene visión de baja resolución y menos jerárquica que la del mono, así que esto
  también es lo esperado.
* La red de colorización vio en entrenamiento imágenes en grises y las demás en color, pero aquí todas ven grises.
* En el ViT, las redes de reconstrucción y rotación quedan muy por debajo de las convolucionales en casi todas
  las áreas. Con clasificación y contrastivo queda a la par.

Los números completos están en `resultados/cerebro.csv` y los techos en `resultados/cerebro_techo.csv`. La
versión con CKA en lugar de RSA está en `figs/9_cerebro_mejor_capa_cka.png`.

## Límites y siguientes pasos

* Son redes chicas (1.2 a 3.6 M de parámetros), de 8 épocas, y un solo conjunto de datos de 32×32. Las conclusiones
  son sobre este experimento, no sobre todas las redes. La escala grande (64×64, Tiny ImageNet, redes del doble de
  ancho) está en camino.
* Algunas ResNet tardaron 20 a 65 minutos en vez de 3 a 5, porque la GPU del Mac se frenaba cuando se apagaba la
  pantalla. No cambia los resultados, solo el tiempo.
* Solo hay dos semillas por objetivo, así que no hay barras de error sobre la diagonal.
* El CKA lineal pesa sobre todo las direcciones de mayor varianza. El 0.99 entre semillas de las redes de
  reconstrucción probablemente refleja que su capa final codifica sobre todo brillo y color promedio, algo
  muy estable entre entrenamientos. No es un error del cálculo: dos redes sin entrenar solo se parecen 0.43
  en esa capa, así que la medida no está saturada.
* Pruebas naturales a continuación: más semillas, entrenar más épocas u otra medida (SVCCA o RSA).

Los números completos están en [`resultados/`](resultados/): `cka.csv` (todos los pares red×capa),
`resumen.csv`, `sonda_lineal.csv` y `entrenamiento.csv`.
