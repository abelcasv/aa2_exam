# Módulo 03 · Optimización, Inicialización y Dinámica del Gradiente

> **Fuentes integradas:** *Optimización en el Aprendizaje de Redes Neuronales — Tema 3* (94 págs.), integrando además las secciones de **inicialización de pesos** y **análisis matemático de gradientes** de *Tema 5* (pp. 71–80) y *Tema 9* (pp. 8–29) para estudiar toda la dinámica del entrenamiento de forma unificada.

---

## 1. La intuición del entrenamiento: el excursionista en la niebla

Entrenar una red neuronal consiste en encontrar el conjunto de pesos y sesgos $\boldsymbol{\theta}$ que haga lo más pequeña posible la función de coste $J(\boldsymbol{\theta})$. Si imaginamos esa función de coste como un paisaje montañoso, entrenar la red equivale a buscar el fondo del valle más bajo.

Para entender la dificultad real del Deep Learning, las diapositivas proponen una metáfora perfecta: **el excursionista perdido en una montaña cubierta por una niebla densa**. El excursionista no tiene un mapa global del terreno; lo único que puede sentir es la inclinación del suelo justo bajo sus pies (el **gradiente** $\nabla_{\boldsymbol{\theta}} J(\boldsymbol{\theta})$), y por eso da pasos en la dirección opuesta a la subida para descender. En problemas clásicos sencillos la montaña es un único cuenco convexo donde bajar siempre lleva al mínimo global. Sin embargo, en una red profunda con millones de parámetros la superficie es altamente **no convexa** y está llena de trampas: barrancos muy estrechos donde las paredes tienen una pendiente enorme pero el fondo avanza despacio, mesetas casi planas, mínimos locales y, sobre todo, **puntos de silla (*saddle points*)**.

Toda la evolución de los optimizadores que veremos en este tema responde de forma lógica a tres problemas sucesivos de ese excursionista:

1. **Coste y ruido al medir la pendiente:** decidir si calculamos el gradiente con todos los datos (**Batch GD**), con una sola muestra (**SGD**) o con un pequeño grupo equilibrado (**Mini-Batch GD**).
2. **Rebotes en barrancos estrechos y frenazos en mesetas:** dotar al descenso de inercia física (**Momentum**) y de capacidad de mirar hacia adelante antes de girar (**Nesterov / NAG**).
3. **Parámetros con escalas muy distintas y datos dispersos:** adaptar automáticamente el tamaño del paso de forma individual para cada parámetro (**AdaGrad**, corregido por **RMSprop** y **AdaDelta**), culminando en la síntesis moderna más utilizada: **Adam**.

---

## 2. Tasa de aprendizaje y variantes base del Descenso por Gradiente

Sea un conjunto de entrenamiento con $m$ muestras, vector de parámetros $\boldsymbol{\theta}$ y tasa de aprendizaje $\eta > 0$ *(unificamos aquí la notación a $\eta$ y paso $t$; recuerda que en la primera mitad del Tema 3 el profesor escribe $\rho$ y paso $k$)*.

Antes de comparar variantes, conviene tener muy claro el papel crítico de la **tasa de aprendizaje ($\eta$)**, que controla la longitud de cada zancada del excursionista:
* Si **$\eta$ es demasiado grande**, los pasos saltan de una pared a otra del valle sin asentarse en el fondo; la pérdida oscila violentamente e incluso puede **divergir** hacia infinito.
* Si **$\eta$ es demasiado pequeña**, el descenso es muy estable y fiel a la pendiente, pero la convergencia resulta **desesperantemente lenta** y el entrenamiento corre mayor riesgo de quedarse atascado en zonas casi planas o mínimos mediocres.

### Batch GD frente a SGD y Mini-Batch GD

Las tres variantes básicas solo se diferencian en **cuántas muestras usan para estimar el gradiente antes de actualizar los pesos**:

* **Descenso por Gradiente por Lotes (*Batch GD* o *Vanilla GD*):** calcula el gradiente sobre **todo el conjunto de entrenamiento completo** antes de dar un único paso al final de cada época:
  $$\boldsymbol{\theta}_{t+1} = \boldsymbol{\theta}_t - \eta \sum_{i=1}^{m} \nabla_{\boldsymbol{\theta}} J(\boldsymbol{\theta}_t; x_i, y_i) \qquad \text{(o su promedio } \tfrac{1}{m}\sum\text{)}$$
  Al usar todos los datos, la dirección de descenso es exacta y la curva de pérdida baja de forma limpia y sin ruido. Su problema es práctico: exige mantener enormes volúmenes de cálculo en memoria y resulta inviablemente lento en datasets modernos con cientos de miles o millones de ejemplos.
* **Descenso por Gradiente Estocástico (*SGD*):** se va al extremo opuesto y actualiza los pesos **tras cada muestra individual** ($m$ actualizaciones por época):
  $$\boldsymbol{\theta}_{t+1} = \boldsymbol{\theta}_t - \eta \nabla_{\boldsymbol{\theta}} J(\boldsymbol{\theta}_t; x_i, y_i)$$
  Su consumo de memoria es mínimo y reacciona al instante; además, las fluctuaciones aleatorias al pasar de una muestra a otra pueden ayudarle a saltar fuera de mínimos locales poco profundos. Sin embargo, esa misma **alta varianza** hace que la trayectoria zigzaguee ruidosamente alrededor del mínimo sin estabilizarse del todo (a menos que reduzcamos gradualmente $\eta$), impide aprovechar bien el paralelismo matricial de las GPUs y **tiende a atascarse en puntos de silla**.
* **Descenso por Mini-Lotes (*Mini-Batch GD*):** es el **estándar universal en Deep Learning** porque captura lo mejor de ambos mundos. Divide los datos en pequeños paquetes (minilotes $MB_i$ de tamaño típico potencia de 2, como 32, 64 o 128) y actualiza los pesos tras cada minilote:
  $$\boldsymbol{\theta}_{t+1} = \boldsymbol{\theta}_t - \eta \nabla_{\boldsymbol{\theta}} J(\boldsymbol{\theta}_t; MB_i)$$
  Reduce drásticamente la varianza respecto a SGD puro, permite vectorizar las operaciones matriciales a máxima velocidad en GPU y converge mucho más rápido que Batch GD. Sus únicos inconvenientes son que introduce un hiperparámetro nuevo (el tamaño del lote) y que, sin mecanismos de aceleración, sigue sufriendo en valles alargados y puntos de silla.

---

## 3. Optimizadores avanzados: inercia física y tasas adaptativas

Para visualizar por qué los optimizadores avanzados superan de forma tan contundente al descenso simple, observa los dos paneles de la siguiente figura: a la izquierda vemos un valle muy alargado (curvatura suave en $\theta_1$ y paredes muy empinadas en $\theta_2$) donde GD/SGD rebota en zig-zag mientras Momentum, Nesterov y Adam se deslizan directos al mínimo; a la derecha vemos un punto de silla donde SGD se queda frenado mientras los métodos con inercia o adaptación escapan rápidamente por la dirección descendente.

![Trayectorias de optimizadores y punto de silla](../../assets/img/03_optimizadores_y_silla.png)

### 3.1 Métodos basados en impulso: Momentum y Nesterov (NAG)

1. **SGD con Impulso (*Momentum*):** sustituye la imagen del excursionista sin memoria por la de **una bola pesada rodando colina abajo a través de un medio viscoso**. En vez de obedecer ciegamente solo a la pendiente actual, la bola mantiene un vector de velocidad $\mathbf{v}_t$ que acumula una media ponderada de los gradientes pasados, atenuada por un coeficiente de fricción o inercia $\gamma$ (habitualmente $\gamma \approx 0{,}9$):

$$\mathbf{v}_t = \gamma \mathbf{v}_{t-1} + \eta \nabla_{\boldsymbol{\theta}} J(\boldsymbol{\theta}_t), \qquad \boldsymbol{\theta}_{t+1} = \boldsymbol{\theta}_t - \mathbf{v}_t$$

   ¿Por qué funciona tan bien en los valles estrechos de la figura? En la dirección a lo largo del fondo del valle ($\theta_1$), el gradiente apunta siempre en el mismo sentido, por lo que las contribuciones sucesivas **se suman y aceleran el avance**. En cambio, en la dirección perpendicular a las paredes ($\theta_2$), el gradiente cambia de signo en cada rebote, de modo que las fuerzas opuestas **se cancelan entre sí y amortiguan el zig-zag**. Sus pequeños inconvenientes son que requiere almacenar un vector extra $\mathbf{v}_t$ del tamaño de los parámetros y que, si la inercia $\gamma$ es demasiado alta, la bola puede **pasarse de largo (*overshoot*)** al llegar al fondo del valle.

2. **Gradiente Acelerado de Nesterov (*NAG*):** perfecciona la bola de Momentum dándole capacidad de **anticipación (*look-ahead*)**. Como ya sabemos que la inercia nos va a desplazar aproximadamente hasta el punto futuro $\boldsymbol{\theta}_t - \gamma \mathbf{v}_{t-1}$, en lugar de medir la pendiente donde estamos ahora, **Nesterov da primero el salto de inercia y evalúa el gradiente en esa posición futura**:

$$\mathbf{v}_t = \gamma \mathbf{v}_{t-1} + \eta \nabla_{\boldsymbol{\theta}} J\!\left(\boldsymbol{\theta}_t - \gamma \mathbf{v}_{t-1}\right), \qquad \boldsymbol{\theta}_{t+1} = \boldsymbol{\theta}_t - \mathbf{v}_t$$

   La ventaja intuitiva es muy clara: si la inercia está a punto de hacer que la bola suba por la ladera opuesta del valle, Nesterov detecta la subida antes de tiempo y **frena anticipadamente**, reduciendo drásticamente el *overshooting*. En la práctica destaca especialmente en el entrenamiento de **redes recurrentes (RNN)**.

### 3.2 Métodos de tasa de aprendizaje adaptativa: AdaGrad, AdaDelta, RMSprop y Adam

Todos los métodos anteriores aplican la **misma tasa de aprendizaje $\eta$ a todos los parámetros de la red**. Sin embargo, en muchos problemas reales —por ejemplo, en procesamiento de lenguaje natural con palabras muy frecuentes y otras rarísimas (**datos dispersos o *sparse***)— algunos parámetros reciben gradientes enormes en casi todos los lotes y otros apenas se actualizan de vez en cuando. Lo lógico sería dar pasos pequeños y cuidadosos en los parámetros muy frecuentes, y pasos más grandes en los parámetros poco frecuentes cuando por fin aparecen. Esa es la idea de los **optimizadores adaptativos**.

3. **AdaGrad (*Adaptive Gradient*):** lleva un contador histórico $G_{t,ii} = \sum_{\tau=1}^{t} g_{\tau,i}^2$ que suma los cuadrados de todos los gradientes pasados de cada parámetro individual $\theta_i$, y divide su tasa de aprendizaje entre la raíz cuadrada de ese acumulador (añadiendo un $\epsilon$ minúsculo para evitar divisiones por cero):

$$\theta_{t+1,i} = \theta_{t,i} - \frac{\eta}{\sqrt{G_{t,ii} + \epsilon}}\, g_{t,i}$$

   *Qué dice la fórmula:* cuanto más grandes y frecuentes hayan sido los gradientes pasados de un parámetro $\theta_i$, mayor será $G_{t,ii}$ en el denominador y **más pequeño será su paso efectivo**; al revés, un parámetro asociado a una característica rara tendrá un denominador pequeño y recibirá un paso generoso cuando aparezca. Por eso AdaGrad brilla en datos dispersos. Sin embargo, arrastra un **defecto fatal**: como $G_{t,ii}$ suma términos positivos (cuadrados) de forma acumulativa desde el principio del entrenamiento, el denominador crece sin parar y la tasa de aprendizaje efectiva acaba **encogiéndose hacia cero**, provocando que la red deje de aprender antes de terminar de entrenarse.

4. **RMSprop (Geoffrey Hinton) y AdaDelta:** ambos fueron propuestos de manera independiente para resolver exactamente el estancamiento de AdaGrad. Su solución es brillante y sencilla: en vez de sumar todos los cuadrados desde el inicio de los tiempos, mantienen una **media móvil exponencial** $E[g^2]_t$ que solo recuerda una ventana reciente de gradientes (con factor de decaimiento $\gamma \approx 0{,}9$):

$$E[g^2]_t = \gamma E[g^2]_{t-1} + (1 - \gamma)\, g_t^2$$

   Con esa media reciente, **RMSprop** simplemente sustituye $G_{t,ii}$ por $E[g^2]_t$ manteniendo una tasa fija pequeña (típico $\eta = 0{,}001$): $\theta_{t+1} = \theta_t - \frac{\eta}{\sqrt{E[g^2]_t + \epsilon}} g_t$. Por su parte, **AdaDelta** añade un segundo promedio móvil exponencial de los cuadrados de las propias actualizaciones pasadas ($\mathrm{RMS}[\Delta\theta]_{t-1}$) y lo coloca en el numerador en lugar de $\eta$:

$$\Delta \theta_t = -\frac{\mathrm{RMS}[\Delta \theta]_{t-1}}{\mathrm{RMS}[g]_t}\, g_t, \qquad \theta_{t+1} = \theta_t + \Delta \theta_t$$

   Gracias a este cociente, AdaDelta mantiene las unidades físicas coherentes, sigue aprendiendo en entrenamientos largos y **elimina por completo la necesidad de elegir una tasa de aprendizaje inicial $\eta$**.

5. **Adam (*Adaptive Moment Estimation*):** es el **optimizador rey por defecto en Deep Learning**, porque fusiona en un solo algoritmo las dos mejores ideas anteriores: el **primer momento** $m_t$ (media exponencial de los gradientes, es decir, **Momentum**) y el **segundo momento** $v_t$ (media exponencial de los gradientes al cuadrado, es decir, **RMSprop**):

$$m_t = \beta_1 m_{t-1} + (1 - \beta_1) g_t, \qquad v_t = \beta_2 v_{t-1} + (1 - \beta_2) g_t^2$$

   Como ambos vectores arrancan inicializados a cero ($m_0 = 0, v_0 = 0$) y los factores de decaimiento por defecto son cercanos a uno ($\beta_1 = 0{,}9$, $\beta_2 = 0{,}999$), en las primeras iteraciones tanto $m_t$ como $v_t$ quedan artificialmente **sesgados hacia cero** (piensa en $t=1$: $v_1 = 0{,}001\, g_1^2$, mil veces más pequeño de lo que debería). Para evitar pasos erráticos al arranque, Adam introduce una **corrección de sesgo** dividiendo entre $1 - \beta^t$, que compensa el inicio y se vuelve $1$ automáticamente cuando $t$ crece:

$$\hat{m}_t = \frac{m_t}{1 - \beta_1^t}, \qquad \hat{v}_t = \frac{v_t}{1 - \beta_2^t}, \qquad \theta_{t+1} = \theta_t - \frac{\eta}{\sqrt{\hat{v}_t} + \epsilon}\, \hat{m}_t$$

   Con sus valores estándar ($\beta_1 = 0{,}9$, $\beta_2 = 0{,}999$, $\epsilon = 10^{-8}$), Adam se comporta intuitivamente como una bola pesada con fricción que tiende a asentarse en **mínimos planos** (los que mejor generalizan) y ofrece excelente convergencia en la gran mayoría de arquitecturas profundas.

### 3.3 Puntos de silla y guía práctica de elección

En espacios de millones de dimensiones, el obstáculo geométrico más frecuente no son los mínimos locales profundos, sino los **puntos de silla (*saddle points*)**: lugares donde el gradiente se anula ($\nabla J = \mathbf{0}$) porque la superficie es un mínimo en unas direcciones pero un máximo en las perpendiculares (como la silla de montar de un caballo, representada en el panel derecho de la figura). **SGD puro queda fácilmente atrapado** al llegar cerca de un punto de silla porque la pendiente casi desaparece; en cambio, **Momentum** (gracias a la velocidad acumulada) y los **métodos adaptativos como RMSprop, AdaDelta y Adam** (al reescalar las direcciones con gradiente minúsculo) logran escapar con rapidez.

En la práctica: para redes muy pequeñas puede bastar Mini-Batch SGD; si hay **datos dispersos**, convienen optimizadores adaptativos; y como **regla general en Deep Learning**, **Adam** es el punto de partida más sólido, con **RMSprop** y **NAG** como excelentes alternativas (en particular en RNNs).

---

## 4. Inicialización de pesos y origen matemático de la explosión o desvanecimiento

Incluso con el mejor optimizador del mundo, una red profunda puede fracasar antes de empezar si **inicializamos mal sus pesos**. Para entenderlo sin rodeos, basta imaginar una red lineal muy profunda de $L$ capas sin sesgo donde todas las capas comparten una misma matriz de pesos $W$:

$$\hat{\mathbf{y}} = \mathbf{a}^{[L]} = W^{[L]} W^{[L-1]} \cdots W^{[1]} \mathbf{x} = W^{[L]} W^{L-1} \mathbf{x}$$

Observa qué ocurre con esa potencia $W^{L-1}$ cuando $L$ es grande (por ejemplo, 50 o 100 capas):
* Si los pesos son ligeramente mayores que $1$ (digamos $W = 1{,}5\,I$), la señal y los gradientes se multiplican por **$1{,}5^{L-1}$** y crecen exponencialmente hasta desbordarse (**explosión del gradiente**, divergencia y valores `NaN`).
* Si los pesos son ligeramente menores que $1$ (digamos $W = 0{,}5\,I$), se multiplican por **$0{,}5^{L-1}$** y se extinguen exponencialmente (**desvanecimiento del gradiente**, parálisis total de las primeras capas).

¿Cómo debemos inicializar entonces los pesos? Repasemos las cuatro estrategias vistas en el temario:

1. **Inicialización a cero o a una constante ($W^{[l]} = 0$ o $c$):** es un **error fatal** por el **problema de simetría**. Si todas las neuronas de una capa arrancan exactamente con los mismos pesos, todas calcularán la misma activación, recibirán idéntico gradiente en Backpropagation y se actualizarán de forma idéntica época tras época: la capa entera se comportará como si tuviera una sola neurona clonada cien veces. *(Los sesgos $b^{[l]}$, en cambio, sí suelen inicializarse a $0$ sin problema una vez rota la simetría en los pesos).*
2. **Inicialización aleatoria ingenua (gaussiana con $\sigma$ fija):** rompe la simetría, pero obliga a acertar a ojo con la escala: si $\sigma$ es grande las señales explotan; si es pequeña se desvanecen.
3. **Inicialización de Xavier / Glorot (2010):** elige la varianza en función del número de entradas de la capa anterior, $W^{[l]} \sim \mathcal{N}\!\left(0,\; \sigma^2 = \frac{1}{n^{[l-1]}}\right)$ (o su versión simétrica $\frac{2}{n^{[l-1]} + n^{[l]}}$). De este modo la varianza de las activaciones y de los gradientes se mantiene estable capa tras capa ($\operatorname{Var}(a^{[l]}) \approx \operatorname{Var}(a^{[l-1]})$). Es la opción ideal para activaciones simétricas como **sigmoide y $\tanh$**.
4. **Inicialización de Kaiming He (2015):** cuando usamos **ReLU**, la mitad de las entradas (las negativas) se anulan a cero, lo que reduce la varianza a la mitad en cada capa. Kaiming He compensa exactamente ese factor duplicando la varianza inicial: $W^{[l]} \sim \mathcal{N}\!\left(0,\; \sigma^2 = \frac{2}{n^{[l-1]}}\right)$. Es el estándar absoluto para **CNN y ResNet con ReLU**.

Como resumen transversal para el examen, recuerda siempre distinguir los remedios de ambos males del gradiente: contra el **desvanecimiento** actúan **ReLU/Leaky ReLU, inicialización Xavier/He, Batch Normalization, conexiones residuales (ResNet) y celdas LSTM/GRU**; contra la **explosión** actúan el **recorte de gradiente (*Gradient Clipping*, Módulo 09)**, reducir la tasa de aprendizaje, regularizar, BatchNorm y una buena inicialización.

---

## 5. ⚠️ Alertas de examen y erratas de las diapositivas

* **Cambio de notación en `Tema 3`:** hasta NAG se usa tasa $\rho$ y paso $k$, mientras que desde AdaGrad (p. 65) se cambia a $\eta$ y paso $t$. En el examen usa una única notación coherente y declárala al principio.
* **AdaGrad (`Tema 3`, p. 66):** las diapositivas dicen que $G_{t,ii}$ acumula cuadrados «respecto a todos los parámetros $\theta$»; en realidad acumula el historial de cuadrados de **un mismo parámetro individual $\theta_i$ a lo largo de todos los pasos de tiempo pasados** ($\tau \le t$).
* **AdaDelta (`Tema 3`, pp. 71–73):** el texto afirma correctamente que AdaDelta elimina $\eta$, pero en las fórmulas solo muestra el paso intermedio con $E[g^2]_t$ (idéntico a RMSprop, donde aún aparece $\eta$) y omite el numerador $\mathrm{RMS}[\Delta\theta]_{t-1}$ que sí hemos incluido arriba.
* **Diagrama de NAG (`Tema 3`, p. 61):** la leyenda textual intercambia los colores del vector gradiente y del paso combinado. Memoriza la lógica física, no los colores: **1.º paso de inercia $\to$ 2.º gradiente en el punto anticipado $\to$ 3.º desplazamiento final**.
* **Posición de $\epsilon$:** en AdaGrad/RMSprop suele escribirse dentro de la raíz ($\sqrt{E[g^2]+\epsilon}$) y en Adam fuera ($\sqrt{\hat{v}_t}+\epsilon$); en ambos casos su único fin es evitar divisiones por cero.

---

## 6. Autoevaluación rápida (estilo desarrollo)

1. Explica la metáfora del **excursionista en la niebla**, el efecto de elegir $\eta$ demasiado alta o demasiado baja y compara **Batch GD**, **SGD** y **Mini-Batch GD**.
2. Describe intuitivamente y matemáticamente cómo **Momentum** elimina el zig-zag en valles alargados, y en qué mejora **Nesterov (NAG)** respecto a Momentum clásico.
3. ¿Por qué destaca **AdaGrad** en datos dispersos, cuál es su defecto fatal en entrenamientos largos y cómo lo corrigen **RMSprop** y **AdaDelta**?
4. Escribe y traduce a palabras todas las ecuaciones de **Adam**, explicando por qué es imprescindible la **corrección de sesgo** en los primeros pasos y qué ventajas ofrece frente a puntos de silla.
5. Demuestra con una red lineal de $L$ capas cómo una mala inicialización genera explosión o desvanecimiento del gradiente, por qué **nunca se inicializan los pesos a cero** y cuándo usar **Xavier** frente a **Kaiming He**.
