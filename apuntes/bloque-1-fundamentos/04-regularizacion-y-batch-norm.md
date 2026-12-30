# Módulo 04 · Regularización en Aprendizaje Profundo y Batch Normalization

> **Fuente integrada:** *Regularización en Aprendizaje Profundo — Tema 4-14* (77 págs.).

---

## 1. El dilema de la capacidad: por qué memorizar no es aprender

Una red neuronal profunda tiene millones de pesos ajustables. Esa enorme capacidad expresiva es su gran superpoder, pero también su mayor peligro: si la dejamos entrenar sin restricciones sobre un conjunto finito de ejemplos, puede acabar **memorizando los detalles irrelevantes y el ruido particular de los datos de entrenamiento** en lugar de descubrir las reglas generales del problema. Cuando eso ocurre, el modelo saca una nota casi perfecta sobre las muestras vistas, pero falla estrepitosamente ante datos nuevos: es el fenómeno del **sobreajuste (*overfitting*)**.

Para combatirlo existe la **regularización**, que el temario recoge mediante la definición precisa de **Ian Goodfellow**:

> **Regularización:** *«Cualquier modificación que hacemos a un algoritmo de aprendizaje con el objetivo de reducir su error de generalización, sin pretender reducir (o sin modificar directamente) su error de entrenamiento.»*

En este módulo estudiamos primero cómo diagnosticar si nuestra red sufre subajuste o sobreajuste; después recorremos las herramientas prácticas de regularización y preprocesamiento (**penalizaciones L1/L2, Dropout y sus variantes especializadas, Data Augmentation y Early Stopping**); y cerramos con **Batch Normalization**, una técnica arquitectónica clave que estabiliza, acelera y regulariza el entrenamiento profundo.

---

## 2. Diagnóstico de generalización: Sesgo, Varianza y Matriz de Errores

Observa el panel izquierdo de la figura siguiente para visualizar el **compromiso sesgo–varianza (*bias–variance trade-off*)** a medida que aumenta la complejidad del modelo, y el panel derecho para ver cómo se detecta el momento exacto del sobreajuste durante las épocas de entrenamiento.

![Sesgo-Varianza y Early Stopping](../../assets/img/04_sesgo_varianza_y_early_stopping.png)

* Cuando un modelo es demasiado simple para capturar la estructura real del problema, presenta **alto sesgo (*high bias*)** y cae en **subajuste (*underfitting*)**: el error es elevado tanto en entrenamiento como en prueba.
* Cuando el modelo es excesivamente complejo y flexible para la cantidad de datos disponible, presenta **alta varianza (*high variance*)** y cae en **sobreajuste (*overfitting*)**: el error de entrenamiento se acerca a cero, pero el error en prueba se dispara al no generalizar.
* El objetivo de todo ingeniero de aprendizaje automático es situarse en el **valle óptimo** donde se equilibran bajo sesgo y baja varianza.

En un examen, conviene saber leer al instante la **matriz de diagnóstico** que cruza el error en entrenamiento y el error en prueba:

| Error en Entrenamiento | Error en Prueba (Test) | Diagnóstico | Qué medidas tomar |
|---|---|---|---|
| **Bajo** | **Bajo** | **Buen ajuste** (generaliza bien) | Mantener el diseño y validar en producción |
| **Bajo** | **Alto** | **Sobreajuste (Alta varianza)** | Regularizar: Dropout, Data Augmentation, Early Stopping, L2/L1, conseguir más datos |
| **Alto** | **Alto (similar a train)** | **Subajuste (Alto sesgo)** | Aumentar capacidad (más capas/neuronas), entrenar más épocas, mejorar arquitectura |
| **Alto** | **Muy alto (mucho mayor)** | **Alto sesgo y alta varianza** | Revisar arquitectura, calidad de datos y regularización conjuntamente |

---

## 3. Estrategias de regularización y preprocesamiento

### 3.1 Penalización sobre los pesos: L2 (Ridge) y L1 (Lasso)

Retomando un concepto fundamental de Aprendizaje Automático I, la regularización por normas añade a la función de pérdida original $J(\boldsymbol{\theta})$ un término de castigo proporcional al tamaño de los pesos, controlado por un hiperparámetro $\lambda > 0$:

* **Regularización L2 (Ridge o *Weight Decay*):** suma $\lambda \sum_j w_j^2$. Al elevar los pesos al cuadrado, castiga con dureza los pesos grandes y obliga a la red a repartir el esfuerzo entre muchas conexiones con valores pequeños y suaves, sin llegar a anularlos exactamente a cero.
* **Regularización L1 (Lasso):** suma $\lambda \sum_j \lvert w_j \rvert$. Su efecto geométrico es muy distinto: empuja muchos pesos poco relevantes **exactamente hasta cero**, generando modelos **dispersos (*sparse*)** que actúan como una selección automática de características.
* **ElasticNet:** combina ambos castigos ($\lambda_1 \|\mathbf{w}\|_1 + \lambda_2 \|\mathbf{w}\|_2^2$) para beneficiarse a la vez de la suavidad de L2 y la dispersión de L1.

### 3.2 Dropout, Drop-Weights y sus variantes modernas

![Dropout y Batch Normalization](../../assets/img/04_dropout_y_batchnorm.png)

El panel izquierdo de la figura ilustra **Dropout (*Abandono*)**, una de las técnicas de regularización más célebres e influyentes del Deep Learning. Su mecánica consiste en **inyectar ruido estructural durante el entrenamiento**: en cada paso de iteración, cada neurona de las capas donde se aplica (ocultas y, opcionalmente, entrada) se apaga aleatoriamente con una probabilidad $p$, desactivando temporalmente todas sus conexiones entrantes y salientes.

¿Por qué «romper» la red al azar mientras entrena consigue que luego generalice mucho mejor? Hay tres explicaciones complementarias muy fáciles de recordar y explicar en el examen:

1. **Rompe la co-adaptación entre neuronas:** sin Dropout, unas neuronas pueden volverse «perezosas» o dependientes de otras específicas para compensar sus errores. Si cualquier compañera puede desaparecer de repente en el siguiente lote, cada neurona se ve obligada a aprender características útiles y robustas por sí misma.
2. **Aproxima un comité (*ensemble*) masivo de subredes:** como en cada iteración se entrena una subred distinta pero todas comparten los mismos pesos, al final del entrenamiento haber aplicado Dropout equivale a promediar las predicciones de un número exponencial de modelos distintos con un coste computacional muy reducido.
3. **Favorece representaciones dispersas (*sparse*):** reduce la redundancia extrema y evita que la red memorice patrones aislados.

Un matiz **obligatorio** al explicar Dropout es la diferencia entre **entrenamiento e inferencia**: mientras entrenamos solo sobrevive en media una fracción $(1 - p)$ de las neuronas, pero en **test (inferencia)** queremos aprovechar la red completa con **todas** las neuronas encendidas. Si no hiciéramos nada, las sumas de activaciones en test serían más grandes de lo que la red vio durante el entrenamiento. Para mantener idéntica la escala esperada existen dos formas equivalentes: multiplicar los pesos/salidas por $(1 - p)$ en test, o emplear **Inverted Dropout**, que es el estándar actual en PyTorch y Keras.

Conviene conocer también las **variantes especializadas de Dropout**, ya que aparecen frecuentemente como preguntas de comparación:

* **Inverted Dropout (*Dropout invertido*):** durante el **entrenamiento**, divide las activaciones de las neuronas que permanecen activas entre $(1 - p)$. De este modo la escala esperada ya queda compensada y **en fase de inferencia no hay que modificar ni reescalar nada**.
* **Drop-Weights (o *DropConnect*):** en lugar de apagar neuronas enteras, aplica una máscara aleatoria directamente sobre **pesos individuales** de la matriz de conexiones $W$, logrando una regularización más fina.
* **Gaussian Dropout:** en vez de multiplicar por una máscara binaria $\{0, 1\}$, multiplica las activaciones por ruido gaussiano de media $1$, lo que añade suavidad y elimina el reescalado en test.
* **DropBlock (diseñado para CNNs):** en mapas de características de imágenes, los píxeles vecinos están fuertemente correlacionados; apagar un píxel aislado apenas molesta a la red porque los píxeles contiguos contienen casi la misma información. DropBlock soluciona esto anulando **bloques o regiones espaciales completas** de píxeles contiguos.
* **Variational Dropout (diseñado para RNNs):** aplicar una máscara aleatoria distinta en cada paso de tiempo de una secuencia destruiría la memoria temporal de la red recurrente; Variational Dropout congela exactamente la **misma máscara a lo largo de todos los instantes temporales** de una secuencia.
* **Attention Dropout** (en Transformers, aplicado sobre los pesos de atención) y **Adaptive Dropout** (que aprende automáticamente una probabilidad de abandono diferente para cada unidad).

### 3.3 Data Augmentation frente a Preprocesamiento de datos

Esta distinción metodológica es crucial porque confundirlas invalida cualquier experimento:

* **Data Augmentation (*Aumento de datos*):** busca fabricar nuevas muestras sintéticas realistas a partir de las existentes aplicando transformaciones que no cambian la etiqueta (por ejemplo, en imágenes: rotaciones, volteos horizontales, recortes aleatorios, traslaciones, escalados, cizallamiento o cambios de brillo/contraste). Resulta vital cuando tenemos pocos datos (como en diagnóstico médico por imagen), actúa como un regularizador potentísimo y enseña invarianzas geométricas a la red. **Regla de oro:** *Data Augmentation* se aplica **EXCLUSIVAMENTE al conjunto de entrenamiento**, jamás a validación ni a test.
* **Preprocesamiento de datos:** transforma el formato y la escala numérica de los atributos para facilitar la optimización; por ello se aplica de manera uniforme a **entrenamiento, validación y prueba** (calculando la media y desviación estándar únicamente sobre el conjunto de entrenamiento para no provocar fuga de datos). Las dos transformaciones clásicas son el **centrado en cero** (restar la media $x^* = \frac{1}{N}\sum_{i=1}^N x_i$ para obtener $X' = X - x^*$) y la **normalización o estandarización**, que divide $X'$ entre su desviación estándar para igualar la escala de todas las variables:

$$X'' = \frac{X - x^*}{\sqrt{\frac{1}{N - 1}\sum_{i=1}^{N}(x_i - x^*)^2}}$$

### 3.4 Early Stopping (*Detención anticipada*)

Volviendo al panel derecho de la primera figura de este módulo, **Early Stopping** es una forma elegante y gratuita de regularización temporal. Reservamos un conjunto de **validación** y monitorizamos época tras época su error junto al de entrenamiento. Al principio ambas curvas descienden en paralelo: la red está aprendiendo patrones generales. Pero llega un punto de inflexión a partir del cual el error de entrenamiento sigue cayendo mientras **el error de validación empieza a repuntar**: la red acaba de entrar en sobreajuste.

En lugar de detenernos al primer pequeño rebote (que podría ser un simple ruido de un mini-lote), fijamos un hiperparámetro de **paciencia (*patience*)**: el número de épocas consecutivas sin mejora en validación que toleramos antes de parar definitivamente. Al cumplirse esa ventana de paciencia, detenemos el entrenamiento y **recuperamos los pesos del mejor instante guardado** (la estrella verde en la figura).

---

## 4. Batch Normalization (Ioffe & Szegedy, 2015)

### 4.1 El problema del *Internal Covariate Shift*

Aunque preprocesemos perfectamente los datos de entrada antes de la primera capa, dentro de una red profunda ocurre un fenómeno perturbador durante el entrenamiento: cada vez que Backpropagation actualiza los pesos de una capa inicial, **cambia la distribución estadística (media y varianza) de las activaciones que llegan como entrada a la capa siguiente**. Imagina intentar aprender a disparar a una diana que se mueve de sitio después de cada intento: las capas superiores tienen que readaptarse constantemente a una distribución cambiante.

A este fenómeno se le denomina **Internal Covariate Shift (*desplazamiento interno de covariables*)**, y se agrava cuanto más profunda es la red, obligando a usar tasas de aprendizaje diminutas y ralentizando enormemente la convergencia. *(Investigaciones posteriores demostraron además que Batch Normalization produce otro beneficio decisivo: suaviza considerablemente el paisaje de la función de pérdida, haciendo los gradientes mucho más predecibles).*

### 4.2 Cómo funciona en entrenamiento (los 4 pasos) y el papel de $\gamma$ y $\beta$

La idea de **Batch Normalization (BN)**, esquematizada en el panel derecho de la figura de Dropout y BN, consiste en insertar una capa normalizadora entre capas neuronales que estandarice **cada característica o canal $k$ de forma independiente a lo largo del mini-lote actual $B = \{x_1, \dots, x_m\}$** en cuatro pasos ordenados:

1. **Calcular la media del mini-lote** para la dimensión $k$: $\mu_B^{(k)} = \frac{1}{m}\sum_{i=1}^{m} x_i^{(k)}$.
2. **Calcular la varianza del mini-lote** para esa misma dimensión: $\bigl(\sigma_B^{(k)}\bigr)^2 = \frac{1}{m}\sum_{i=1}^{m}\bigl(x_i^{(k)} - \mu_B^{(k)}\bigr)^2$.
3. **Normalizar** cada valor para dejarlo con media $0$ y varianza aproximadamente $1$ (sumando un $\epsilon > 0$ pequeño por estabilidad numérica):
   $$\hat{x}_i^{(k)} = \frac{x_i^{(k)} - \mu_B^{(k)}}{\sqrt{\left(\sigma_B^{(k)}\right)^2 + \epsilon}}$$
4. **Reescalar y desplazar con dos parámetros aprendibles ($\gamma^{(k)}$ y $\beta^{(k)}$):**
   $$y_i^{(k)} = \gamma^{(k)} \hat{x}_i^{(k)} + \beta^{(k)}$$

> **Pregunta clásica de examen — ¿Por qué NO basta con normalizar (paso 3) y hacen falta $\gamma^{(k)}$ y $\beta^{(k)}$?**
> Porque forzar rígidamente a que todas las activaciones tengan media $0$ y varianza $1$ podría **destruir la capacidad representativa de la red**. Piensa, por ejemplo, en una capa seguida de una función sigmoide: si encerramos casi todos sus valores cerca de cero, la sigmoide solo operará en su tramo central casi lineal y perderá su no linealidad. Al añadir $\gamma^{(k)}$ y $\beta^{(k)}$ como parámetros entrenables, damos a la red total libertad para elegir la escala y el desplazamiento óptimos; en el caso extremo, si la red necesitase recuperar intacta la distribución original, le bastaría aprender $\gamma^{(k)} = \sqrt{(\sigma_B^{(k)})^2 + \epsilon}$ y $\beta^{(k)} = \mu_B^{(k)}$.

¿Y cómo se entrena una red que contiene capas de Batch Normalization? Dado que las cuatro operaciones anteriores son sumas, restas, multiplicaciones y raíces suaves, **BN es completamente diferenciable**. Durante Backpropagation, el gradiente que llega desde la capa superior ($\frac{\partial l}{\partial y_i^{(k)}}$) se reparte mediante la regla de la cadena hacia los parámetros $\gamma^{(k)}$ y $\beta^{(k)}$ para actualizarlos, y retrocede hacia la entrada $x_i^{(k)}$ teniendo en cuenta tres caminos: la influencia directa sobre $\hat{x}_i^{(k)}$ y su influencia indirecta al formar parte de la media $\mu_B^{(k)}$ y la varianza $(\sigma_B^{(k)})^2$ del mini-lote. *(Si necesitas consultar o memorizar las 6 derivadas parciales desarrolladas de BN, las tienes recopiladas paso a paso en el [Formulario Maestro](../../repaso-examen/formulario-maestro.md)).*

### 4.3 Inferencia determinista y las cinco grandes ventajas de BN

Cuando terminamos de entrenar y desplegamos la red en **inferencia (test)**, aparece un problema práctico obvio: la predicción para una foto o cliente individual **no puede depender de qué otras muestras vengan en el mismo lote**, y además muchas veces evaluamos de una en una ($m = 1$, donde la varianza del lote sería cero).

Por eso, en fase de inferencia **se congelan las estadísticas globales de la población** estimadas a lo largo del entrenamiento (promediando las medias y varianzas de los mini-lotes, aplicando la **corrección insesgada de Bessel $\frac{m}{m - 1}$** a la varianza):

$$\mathbb{E}\!\left[x^{(k)}\right] = \mathbb{E}_B\!\left[\mu_B^{(k)}\right], \qquad \operatorname{Var}\!\left[x^{(k)}\right] = \frac{m}{m - 1}\,\mathbb{E}_B\!\left[\left(\sigma_B^{(k)}\right)^2\right]$$

$$y^{(k)} = \gamma^{(k)}\frac{x^{(k)} - \mathbb{E}\!\left[x^{(k)}\right]}{\sqrt{\operatorname{Var}\!\left[x^{(k)}\right] + \epsilon}} + \beta^{(k)}$$

De esta forma, durante la inferencia la capa BN se vuelve **totalmente determinista** y se reduce a una simple transformación lineal fija (que incluso puede fusionarse matemáticamente dentro de los pesos de la capa anterior para ahorrar cómputo).

Para cerrar una pregunta de desarrollo sobre Batch Normalization, enumera siempre sus **cinco beneficios consolidados**:
1. **Estabiliza los gradientes** (mitiga *vanishing* y *exploding*) y permite entrenar con **tasas de aprendizaje mucho mayores**.
2. **Reduce drásticamente la sensibilidad** a una inicialización imperfecta de pesos o a la elección de hiperparámetros.
3. **Acelera de forma muy notable la convergencia** del entrenamiento en conjuntos de datos grandes.
4. **Actúa como regularizador intrínseco**, porque calcular estadísticas distintas en cada mini-lote introduce un ligero ruido estocástico similar al de Dropout (reduciendo en muchos casos la necesidad de usar Dropout adicional).
5. **Preserva íntegra la expresividad** de la red gracias a los parámetros aprendibles $\gamma$ y $\beta$.

---

## 5. ⚠️ Alertas de examen y erratas de las diapositivas

* **¡ERRATA GRAVE EN LAS DIAPOSITIVAS! (`Tema 4-14`, pp. 12 y 52):** las presentaciones escriben literalmente *«Ridge L1»* y *«Lasso L2»*. **Están invertidas.** En toda la literatura científica y en AA1/AA2 la correspondencia real es: **Ridge = regularización L2** (cuadrados) y **Lasso = regularización L1** (valores absolutos, genera esparsidad).
* **Inverted Dropout (`Tema 4-14`, p. 27):** la redacción de la diapositiva resulta confusa e invierte su propósito. Quédate con la idea clara: *Inverted Dropout* divide por $(1 - p)$ **durante el entrenamiento** precisamente para **no tener que tocar ni reescalar la red en test**.
* **Early Stopping (`Tema 4-14`, p. 51):** el texto de la gráfica habla de «5 épocas después con paciencia igual a 3»; por definición, una paciencia $p = 3$ detiene el entrenamiento exactamente tras **3 épocas consecutivas** sin mejora en validación.
* **Notación de varianza en BN (`Tema 4-14`, p. 63):** omite el exponente al cuadrado en $\sigma_B^{(k)}$ al definir la varianza, aunque en las ecuaciones siguientes sí escribe $(\sigma_B^{(k)})^2$.

---

## 6. Autoevaluación rápida (estilo desarrollo)

1. Enuncia la definición de **regularización** de Goodfellow y explica cómo diagnosticar **subajuste** y **sobreajuste** mediante el compromiso sesgo–varianza y la matriz Error Train vs. Error Test.
2. Explica con tus palabras cómo funciona **Dropout**, por qué mejora la generalización (co-adaptación y *ensemble*), qué aporta **Inverted Dropout** y por qué necesitamos variantes como **DropBlock** en CNN y **Variational Dropout** en RNN.
3. Contrasta **Data Augmentation** y **Preprocesamiento de datos** indicando sus objetivos, ejemplos de transformaciones y sobre qué particiones del dataset se aplica cada uno.
4. Desarrolla de forma completa **Batch Normalization**: el problema del *Internal Covariate Shift*, los 4 pasos de entrenamiento, por qué son indispensables $\gamma$ y $\beta$, cómo cambia su comportamiento en **inferencia** (con el factor $\frac{m}{m-1}$) y sus cinco grandes ventajas.
