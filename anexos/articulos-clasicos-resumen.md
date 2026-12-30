# Anexo · Lectura Narrativa de los Tres Artículos Clásicos Fundacionales

> Este anexo sintetiza los **3 artículos originales** incluidos en el material de la asignatura para enriquecer con rigor histórico y teórico cualquier pregunta de desarrollo del Bloque 1 (y el origen de BPTT en el Bloque 3).

---

## 1. McCulloch & Pitts (1943) — El cálculo lógico de la actividad nerviosa

* **Referencia:** W. S. McCulloch y W. Pitts (1943), *A Logical Calculus of the Ideas Immanent in Nervous Activity*, Bulletin of Mathematical Biophysics, 5, 115–133 *(reimpresión en Bull. Math. Biol., 1990)*.

### Idea central y propósito del artículo
En 1943, mucho antes de que existieran ordenadores comerciales modernos, Warren McCulloch y Walter Pitts se plantearon una pregunta filosófica y matemática fascinante: dado que las neuronas biológicas se disparan bajo un principio binario «todo o nada», ¿puede describirse el pensamiento nervioso mediante las leyes exactas de la **lógica proposicional**? Su gran tesis demuestra una doble correspondencia: cualquier red formada por sus neuronas formales puede analizarse como una expresión lógica, y recíprocamente, cualquier especificación lógica realizable puede sintetizarse construyendo una red neuronal apropiada.

### Las 5 suposiciones físicas de partida
Para hacer tratable el problema matemáticamente, el artículo fija cinco axiomas muy concretos sobre el comportamiento de las neuronas:
1. **Actividad «todo o nada»:** en cada instante discreto, cada neurona dispara ($1$) o calla ($0$).
2. **Umbral fijo y suma espacial uniforme:** una neurona dispara si se excita un número fijo $\theta_i$ de sus sinapsis excitatorias dentro del periodo de sumación, sin importar dónde estén ubicadas ni qué hizo la neurona en el pasado.
3. **Retardo sináptico único:** el único retraso temporal del sistema es el paso de una sinapsis a otra, lo que permite discretizar el tiempo en pasos $t = 0, 1, 2, \dots$ con un operador de retardo $S(P)(t) \equiv P(t-1)$.
4. **Inhibición absoluta (veto):** basta con que se active **una sola sinapsis inhibitoria** para impedir por completo el disparo en ese instante.
5. **Estructura fija en el tiempo:** las conexiones y los umbrales no cambian nunca; el modelo **no incorpora aprendizaje nativo**.

### Los grandes resultados teóricos (10 teoremas en 3 ideas)
* **Redes sin ciclos (Teoremas 1–3):** las redes acíclicas equivalen exactamente a las **Expresiones Proposicionales Temporales** construidas con retardo ($S$), OR, AND y AND-NOT (inhibición). Una proposición es realizable sin neuronas espontáneas si y solo si resulta falsa cuando todas sus entradas son falsas.
* **Equivalencia formal de otros mecanismos biológicos (Teoremas 4–7):** los autores demuestran que mecanismos más complejos —como la inhibición relativa, la fatiga o incluso sinapsis alterables que simulan aprendizaje— son *lógicamente equivalentes* (salvo retardos) a redes con los cinco postulados básicos y bucles reverberantes, aunque aclaran honestamente que esto es una equivalencia lógica, no una explicación fisiológica.
* **Redes con ciclos y Máquinas de Turing (Teoremas 8–10):** al introducir bucles cerrados la actividad puede reverberar indefinidamente, dotando a la red de memoria temporal. Si además se conecta la red a una cinta externa mediante sensores y efectores, alcanza exactamente la misma potencia de cálculo que una **Máquina de Turing** (sin cinta externa equivale a un autómata finito).

**Puente hacia el siguiente hito:** la rigidez de la quinta suposición —tener que cablear y fijar umbrales a mano sin pesos continuos ni capacidad de aprender— motivó directamente la propuesta radicalmente opuesta de Frank Rosenblatt quince años más tarde.

---

## 2. Frank Rosenblatt (1958) — El Perceptrón como modelo probabilístico

* **Referencia:** F. Rosenblatt (1958), *The Perceptron: A Probabilistic Model for Information Storage and Organization in the Brain*, Psychological Review, 65(6), 386–408.

### Idea central: del determinismo lógico a la separabilidad estadística
Frente al enfoque determinista y rígido de McCulloch y Pitts, Frank Rosenblatt argumentó que el cerebro biológico no puede depender de un cableado lógico exacto donde un solo fallo lo arruine todo. En su lugar inauguró el paradigma **conexionista probabilístico**, basado en la **teoría de la separabilidad estadística**: demostró que una red con conexiones inicialmente aleatorias y plasticidad sináptica local es capaz de aprender a reconocer estímulos, discriminar clases y **generalizar a ejemplos nunca vistos**, prediciendo matemáticamente sus curvas de aprendizaje a partir de solo seis parámetros físicos medibles del sistema ($x, y, \theta, \omega, N_A, N_R$).

### Arquitectura S–A–R y dinámica de refuerzo
En su modelo original (el **foto-perceptrón**), las señales atraviesan una cadena de etapas biológicamente inspiradas: entran por una **retina sensorial ($S$)**, pasan opcionalmente por un **área de proyección ($A_I$)** con conexiones locales sensibles a contornos (un sorprendente precursor remoto de los campos receptivos de las CNN), alimentan un **área de asociación ($A_{II}$)** formada por unidades de umbral con conexiones aleatorias y una eficacia o **valor modificable $V$**, y culminan en **unidades de respuesta ($R_1, \dots, R_n$)** que retroalimentan sus conjuntos de neuronas fuente.

Rosenblatt analizó tres reglas de actualización para esos valores $V$: el **$\alpha$-system** (las unidades activas ganan $+1$, pero los valores crecen sin tope y se sesgan hacia las clases más frecuentes), el **$\beta$-system** (reparte una ganancia fija $K$, amplificando el ruido con mal desempeño) y el **$\gamma$-system (*ganancia parasitaria*)**, que mantiene constante el valor total recompensando a las unidades activas a costa de restar a las inactivas; este último elimina los sesgos de frecuencia y obtiene el mejor rendimiento.

Su resultado teórico más profundo distingue entre **reconocimiento** ($P_r$, acertar estímulos ya vistos) y **generalización** ($P_g$, acertar estímulos nuevos de la misma clase). En un entorno completamente aleatorio sin estructura de clases, el perceptrón no puede generalizar ($P_g \le 0{,}5$). En cambio, en un **entorno diferenciado** donde los estímulos de una misma clase se parecen entre sí más que a los de otra clase —condición expresada por $P_{c_{11}} > P_a > P_{c_{12}}$—, tanto el reconocimiento como la generalización convergen hacia la misma asíntota y pueden acercarse arbitrariamente a $1$ aumentando el número de unidades de asociación $N_A$.

El artículo incluye además avances visionarios: sistemas **bivalentes** con refuerzo positivo y negativo ($\pm \Delta V$), **codificación binaria** donde $k$ bits de respuesta representan $2^k$ clases, **formación espontánea de conceptos** sin supervisión verificada en un ordenador IBM 704, y **memoria distribuida** resistente a daños locales (las lesiones degradan suavemente el rendimiento en vez de destruirlo de golpe). Con todo, el propio Rosenblatt reconoció con lucidez su límite: al ser fija la capa $S \to A$, el modelo fallaba en **relaciones espacio-temporales complejas**, anticipando el debate abierto por Minsky y Papert en 1969.

---

## 3. Rumelhart, Hinton & Williams (1986) — Backpropagation en *Nature*

* **Referencia:** D. E. Rumelhart, G. E. Hinton y R. J. Williams (1986), *Learning representations by back-propagating errors*, Nature, 323(6088), 533–536.

### Idea central: aprender representaciones internas en capas ocultas
El problema histórico del perceptrón era que sus «analizadores de características» previos a la salida venían fijados a mano o al azar: la red solo ajustaba la última capa. Este artículo breve pero trascendental presenta el procedimiento de **backpropagation**, capaz de ajustar automáticamente los pesos de **unidades ocultas internas** en redes multicapa para que la propia red invente **representaciones internas distribuidas** adaptadas al problema.

### Aportes metodológicos y experimentos emblemáticos
Partiendo de neuronas con activación sigmoide diferenciable y error cuadrático global $E = \frac{1}{2}\sum_c \sum_j (y_{j,c} - d_{j,c})^2$, los autores derivan la propagación recursiva del error mediante la regla de la cadena hacia atrás y añaden tres ingredientes técnicos que hoy siguen siendo estándar:
1. **Inicialización aleatoria pequeña** de los pesos para romper la simetría entre neuronas ocultas.
2. **Aceleración por momento (*momentum*):** $\Delta w(t) = -\varepsilon \frac{\partial E}{\partial w(t)} + \alpha \Delta w(t-1)$, suavizando oscilaciones y acelerando el aprendizaje en direcciones consistentes.
3. **Caída de pesos (*weight decay*):** encoger ligeramente cada peso en cada paso ($0{,}2\%$) para limpiar conexiones irrelevantes y volver más interpretables las representaciones internas.

Para demostrar que las capas ocultas realmente descubren estructura abstracta y no meras correlaciones superficiales, el artículo presenta **tres experimentos clásicos**:
* **Detección de simetría especular:** imposible para una sola capa; Backpropagation descubre de manera autónoma una solución extraordinariamente elegante con solo **2 unidades ocultas** cuyos pesos son opuestos a izquierda y derecha del eje y guardan la proporción exacta $1:2:4$.
* **Árboles genealógicos isomorfos:** entrenaron una red de 5 capas con 100 de las 104 tripletas `(persona1, relación, persona2)` de dos familias paralelas (una inglesa y otra italiana), codificadas en formato *one-hot* sin ninguna información semántica previa. Al inspeccionar las neuronas ocultas, descubrieron que la red había inventado por sí sola **rasgos distribuidos** de nacionalidad, generación y rama familiar, generalizando correctamente a las 4 tripletas jamás vistas.
* **Puente hacia las redes recurrentes (BPTT):** demostraron que cualquier red recurrente síncrona ejecutada durante $T$ pasos equivale matemáticamente a una red multicapa desplegada de $T$ capas que **comparte los mismos pesos** entre capas sucesivas (sumando los gradientes de todas las copias), sentando la base exacta de *Backpropagation Through Time* (Módulo 09).

Finalmente, observaron empíricamente que las redes rara vez quedan atrapadas en malos mínimos locales —añadir unas pocas neuronas extra abre caminos en el espacio de pesos para rodear barreras— y concluyeron con honestidad que, aunque la retropropagación exacta no es biológicamente plausible tal cual en el cerebro, demuestra la potencia del descenso por gradiente para construir representaciones internas.

---

## 4. Tabla puente de los tres artículos clásicos

| Dimensión | McCulloch & Pitts (1943) | Rosenblatt (1958) | Rumelhart, Hinton & Williams (1986) |
|---|---|---|---|
| **Base matemática** | Lógica proposicional y autómatas | Probabilidad y separabilidad estadística | Cálculo diferencial y descenso por gradiente |
| **Aprendizaje** | Ninguno (estructura fija) | Ajuste de valores $V$ en la salida ($A \to R$) | **Backpropagation** en todas las capas (ocultas incluidas) |
| **Representaciones internas** | Cableadas manualmente | Fijas / aleatorias en la capa $A$ | **Aprendidas y distribuidas** automáticamente |
| **Hito emblemático** | Puertas lógicas y equivalencia Turing (con cinta) | Generalización estadística, memoria distribuida y aprendizaje espontáneo | Simetría especular, árboles genealógicos, momento y puente a BPTT |
