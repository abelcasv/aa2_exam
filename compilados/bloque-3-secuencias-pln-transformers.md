# Bloque 3 · Secuencias, Lenguaje Natural y Transformers

> Compilación automática por bloque — Aprendizaje Automático II (ULPGC).

---


---

# Módulo 08 · Word Embeddings y Modelos de Lenguaje

> **Fuente integrada:** *Word Embeddings-10-12* (150 págs.; `Word Embeddings-10-12 (1).pdf` es una copia idéntica).

---

## 1. El gran problema del PLN: convertir palabras en vectores con significado

Las redes neuronales solo saben operar con números reales; no entienden letras ni palabras. Por tanto, el primer gran desafío del **Procesamiento del Lenguaje Natural (PLN)** consiste en traducir texto a representaciones numéricas sin perder por el camino su significado semántico ni su función sintáctica.

La historia que vertebra este módulo avanza en **cinco peldaños muy claros**:
1. La **codificación *One-Hot***: simple, pero gigantesca y completamente ciega al significado.
2. Los **modelos de lenguaje estadísticos ($N$-gramas)**: predicen palabras por conteos locales, pero chocan contra el problema de la escasez de datos.
3. Los **modelos de lenguaje neuronales (NNLM de Bengio, 2003)**: descubren que podemos aprender vectores densos con significado como subproducto de predecir la siguiente palabra.
4. Los ***embeddings* estáticos eficientes**: **Word2Vec** (CBOW y Skip-gram acelerado con *Negative Sampling*) y **GloVe** (aprovechando la matriz global de co-ocurrencia).
5. Los ***embeddings* contextuales**: **ELMo (Bi-LSTM)**, donde una misma palabra cambia de vector según la frase en la que aparece, abriendo la puerta a **BERT y GPT** (Módulo 10).

---

## 2. Hipótesis Distributiva, Preprocesamiento y fracaso de *One-Hot*

### 2.1 De Zellig Harris al concepto de *Word Embedding*
Toda la teoría moderna de representaciones del lenguaje descansa sobre la célebre **Hipótesis Distributiva de Zellig Harris (1954)**: *«Las palabras que aparecen en contextos similares tienden a tener significados similares»*. Si en millones de textos leemos frases como *«el gato duerme en el sofá»* y *«el perro duerme en el sofá»*, un algoritmo puede deducir que *gato* y *perro* están estrechamente emparentados simplemente observando sus vecinos, sin necesidad de ningún diccionario humano.

Un **Word Embedding (o incrustación)** materializa esta idea traduciendo cada palabra de un vocabulario gigante de tamaño $V$ a un **vector numérico continuo, denso y de baja dimensión** ($d \ll V$, típicamente entre 50 y 300 números) donde **la cercanía geométrica refleja similitud semántica y sintáctica**. Antes de construirlos, a partir de un **corpus** (colección de textos), la **tokenización** divide las frases en **tokens** (ocurrencias) y extrae el **vocabulario** (palabras únicas), fijando criterios sobre puntuación, mayúsculas, errores tipográficos, flexión (género/plural) y marcas de inicio o fin de oración.

### 2.2 Por qué la codificación *One-Hot* no basta en lenguaje natural
La forma más ingenua de codificar un vocabulario de $N$ palabras es el vector ***One-Hot*** (conocido en estadística como *variables dummy*, cuyo opuesto se llama *one-cold*): un vector de longitud $N$ lleno de ceros excepto un único `1` en la posición que corresponde a la palabra. En datos tabulares resulta útil para variables **nominales** sin orden natural (como `Apple, Chicken, Broccoli`), a diferencia de las variables **ordinales** donde sí hay jerarquía (como notas `A..F` $\to$ `6..1`).

Sin embargo, en PLN la codificación *One-Hot* presenta **dos defectos fatales**:
1. **Dimensionalidad explosiva y dispersión:** un idioma real tiene fácilmente decenas o cientos de miles de palabras; representar cada palabra con un vector de 100.000 posiciones casi vacío desperdicia memoria y cómputo.
2. **Ceguera semántica total (ortogonalidad):** el producto escalar entre dos vectores *One-Hot* distintos es **siempre exactamente cero**. En ese espacio, la palabra *perro* está geométricamente a la misma distancia de *gato* que de *camión* o *democracia*; no hay ninguna noción de similitud.

---

## 3. Modelos de Lenguaje: de los $N$-gramas al NNLM de Bengio (2003)

Un **Modelo de Lenguaje (LM)** asigna una probabilidad a cualquier secuencia de palabras para predecir cuál es la siguiente palabra más probable dado el contexto previo. Por la regla del producto de la probabilidad, la probabilidad conjunta de una frase se factoriza palabra a palabra:

$$P(w_1, w_2, \dots, w_n) = P(w_1)\, P(w_2 \mid w_1)\, P(w_3 \mid w_1, w_2) \cdots P(w_n \mid w_1, \dots, w_{n-1})$$

Como estimar condicionamientos sobre frases arbitrariamente largas es inviable por conteo directo, los **modelos de $N$-gramas** (unigramas, bigramas, trigramas) aplican el **supuesto de Markov**: truncan la memoria a las últimas $n - 1$ palabras y calculan probabilidades contando frecuencias en el corpus. Aunque son rápidos y sencillos, sufren **tres límites graves**: son incapaces de capturar dependencias a largo plazo, chocan contra el **problema de la escasez (*sparsity*)** (infinidad de frases perfectamente válidas jamás han aparecido tal cual en el corpus, recibiendo probabilidad cero) y no generalizan entre sinónimos (saber la probabilidad de *«el perro corre»* no les ayuda a estimar *«el gato corre»*).

El salto histórico llegó con el ***Neural Network Language Model* (NNLM) de Bengio et al. (2003)**. En lugar de contar combinaciones rígidas, Bengio propuso una **red neuronal *feedforward* de tres etapas**: primero proyecta las $n - 1$ palabras de contexto a vectores densos aprendibles $\mathbf{e}(w)$ y los concatena en un vector $\mathbf{x}$; después los procesa mediante una capa oculta con activación $\tanh$, $\mathbf{h} = \tanh(\mathbf{b}^{(1)} + H\mathbf{x})$; y finalmente emite una distribución `softmax` sobre todo el vocabulario para predecir la siguiente palabra $w_i$ (con una conexión lineal directa opcional $W\mathbf{x}$). Al entrenarse para acertar la palabra siguiente, **los vectores de proyección $\mathbf{e}(w)$ aprenden automáticamente representaciones distribuidas ricas**, permitiendo generalizar a frases nunca vistas siempre que contengan palabras semánticamente parecidas.

---

## 4. Word2Vec (Mikolov et al., 2013): CBOW, Skip-gram y *Negative Sampling*

Aunque el NNLM fue visionario, su capa oculta no lineal lo hacía muy lento para corpus masivos. Diez años después, **Mikolov y su equipo en Google** revolucionaron el PLN con **Word2Vec**: eliminaron la costosa capa oculta no lineal y aprovecharon el **contexto bidireccional** (palabras a izquierda y derecha dentro de una ventana deslizante de radio $c$) mediante dos arquitecturas espejadas que puedes comparar en la figura siguiente.

![Word2Vec CBOW, Skip-gram, Negative Sampling y Analogías](../assets/img/08_word2vec_cbow_skipgram_sgns.png)

### 4.1 CBOW frente a Skip-gram
Como ilustran los dos paneles superiores de la figura, **CBOW (*Continuous Bag of Words*)** y **Skip-gram** resuelven exactamente el problema inverso uno del otro:
* **CBOW** toma las palabras del contexto que rodean un hueco (promediando o sumando sus vectores) e intenta predecir la **palabra central $w_t$**. Es más rápido de entrenar y rinde muy bien con palabras frecuentes.
* **Skip-gram** hace lo contrario: recibe únicamente la **palabra central $w_t$** e intenta predecir **todas las palabras de su contexto cercano $w_{t+j}$** ($-c \le j \le c,\; j \neq 0$). Aunque es computacionalmente más lento, genera múltiples ejemplos de entrenamiento por cada palabra central y ofrece **mejor calidad general**, especialmente para **palabras poco frecuentes**.

En su formulación teórica inicial, Skip-gram maximiza la log-verosimilitud de predecir el contexto mediante un **Softmax completo** sobre todo el vocabulario $V$:

$$p(w_{t+j} \mid w_t) = \frac{\exp(\vec{w}_{t+j} \cdot \vec{w}_t)}{\sum_{w' \in V}\exp(\vec{w}' \cdot \vec{w}_t)}$$

### 4.2 El cuello de botella del Softmax y cómo lo resuelve *Negative Sampling* (SGNS)

Aquí surge el gran obstáculo práctico: para calcular ese denominador $\sum_{w' \in V} \exp(\cdot)$ hay que evaluar un producto escalar contra **todas las palabras del vocabulario** (por ejemplo, $V = 100.000$) y actualizar todos sus pesos en cada único paso de un corpus con millones de palabras. Es computacionalmente inviable. (Aunque existe una primera solución llamada *Hierarchical Softmax*, la técnica estrella detallada en el curso es ***Negative Sampling***, inspirada en *Noise Contrastive Estimation*).

¿En qué consiste **Negative Sampling**? Da un giro brillante: **convierte un problema gigantesco de clasificación multiclase sobre $V$ clases en un sencillo problema de clasificación binaria (regresión logística)**. En vez de preguntar *«¿cuál de las 100.000 palabras es la vecina?»*, pregunta simplemente a una pareja `(palabra_central, palabra_candidata)`: **¿son estas dos palabras vecinas reales (`1`) o no (`0`)?**

Ahora bien, surge una trampa muy intuitiva que las diapositivas bautizan como el **«modelo listillo» (*Smartass Model*)**: si solo alimentáramos al clasificador con pares de vecinos reales del texto (todos con etiqueta `1`), una red tramposa que ignorase por completo los vectores y devolviera siempre `return 1.0` acertaría el 100 % de los ejemplos sin aprender nada útil. Para obligar a la red a aprender verdadera semántica, **por cada par positivo real añadimos $k$ palabras aleatorias negativas** sacadas del vocabulario con etiqueta `0` (ej. `(thou, aaron) → 0`).

Observa en el panel inferior izquierdo de la figura cómo opera paso a paso **Skip-gram con Negative Sampling (SGNS)**:
1. Se inicializan aleatoriamente **dos matrices** de tamaño $V \times d$ (por ejemplo $10.000 \times 300$): la matriz **Embedding** (para consultar la palabra de entrada) y la matriz **Context** (para consultar las palabras candidatas de salida).
2. Para cada ejemplo, buscamos (*lookup*) la fila de la palabra central en **Embedding** y las $1 + k$ filas (el vecino positivo más los $k$ negativos) en **Context**.
3. Calculamos sus productos escalares y aplicamos la función **sigmoide** $\sigma(\cdot) \in (0, 1)$ para obtener la probabilidad de que sean vecinas.
4. Medimos el error `target - sigmoid()` y **actualizamos únicamente esas $1 + k$ filas implicadas** (por ejemplo 6 filas en lugar de 100.000, logrando una aceleración descomunal).
5. Una vez finalizado el entrenamiento, **descartamos la matriz Context** y nos quedamos con la matriz **Embedding** como tabla final de *word embeddings*.

Dos hiperparámetros moldean profundamente lo que aprende SGNS:
* **Tamaño de la ventana ($c$):** ventanas **pequeñas (2–15 palabras)** acercan términos **sintácticamente intercambiables** que caben en el mismo hueco de la frase —incluyendo **antónimos** como *bueno* y *malo*—; ventanas **grandes (15–50+ palabras)** capturan **afinidad temática amplia** (palabras que pertenecen al mismo tema o dominio).
* **Número de muestras negativas ($k$):** se recomienda usar **$k = 5\text{–}20$** en corpus pequeños o medianos, y **$k = 2\text{–}5$** cuando el corpus es muy grande.

---

## 5. Similitud Coseno, Analogías, GloVe y el salto contextual de ELMo

### 5.1 Similitud Coseno y aritmética semántica
Para medir cuán parecidas son dos palabras representadas por los vectores $\mathbf{u}$ y $\mathbf{v}$, empleamos la **similitud coseno**:

$$\operatorname{sim}_{\cos}(\mathbf{u}, \mathbf{v}) = \frac{\mathbf{u} \cdot \mathbf{v}}{\|\mathbf{u}\|\,\|\mathbf{v}\|} \in [-1, 1]$$

Fíjate en su interpretación geométrica: al dividir entre las normas $\|\mathbf{u}\|$ y $\|\mathbf{v}\|$, la similitud coseno **depende exclusivamente del ángulo entre los dos vectores** (es completamente invariante a su longitud). Vale $+1$ si apuntan en la misma dirección, $0$ si son ortogonales y $-1$ si son opuestos. Lo fascinante es que en el espacio de embeddings las relaciones lingüísticas emergen como desplazamientos lineales consistentes (panel inferior derecho de la figura): en *Gensim* con GloVe 50D entrenado en Wikipedia, la operación `king - man + woman` devuelve **`queen`** con similitud `0,852`, y se capturan igualmente ejes de juventud o tiempo verbal (`drinking → drank`, `swimming → swam`).

### 5.2 GloVe — *Global Vectors* (Pennington, Socher & Manning, 2014)
Word2Vec aprende muy bien, pero tiene una limitación conceptual: recorre el texto a través de ventanas locales individuales sin aprovechar de golpe las estadísticas globales del corpus. **GloVe** (Stanford) une ambos mundos: primero construye la **matriz global de co-ocurrencia $X$**, donde cada celda $X_{ij}$ cuenta cuántas veces co-ocurren las palabras $w_i$ y $w_j$ en todo el corpus, y luego entrena los embeddings mediante mínimos cuadrados ponderados para que el producto escalar entre sus vectores aproxime el logaritmo de su co-ocurrencia ($w_i^T \tilde{w}_j + b_i + \tilde{b}_j \approx \log X_{ij}$):

$$J = \sum_{i,j=1}^{V} f(X_{ij})\left(w_i^T \tilde{w}_j + b_i + \tilde{b}_j - \log(X_{ij})\right)^2, \qquad f(x) = \begin{cases} (x / x_{\max})^{0{,}75} & \text{si } x < x_{\max} \\ 1 & \text{si } x \ge x_{\max} \end{cases}$$

¿Para qué sirve esa función de ponderación $f(X_{ij})$ delante del error cuadrático? Cumple dos tareas críticas: primero, vale $0$ cuando $X_{ij} = 0$, evitando que $\log(0)$ explote; segundo, se satura en $1$ a partir de $x_{\max}$, impidiendo que pares hiper-frecuentes pero poco informativos (como *«de la»* o *«en el»*) acaparen por completo la función de coste.

### 5.3 El límite de la polisemia y el salto a ELMo (Peters et al., 2018)
Tanto Word2Vec como GloVe producen ***embeddings* estáticos**: cada palabra del diccionario tiene **un único vector congelado**. Pero el lenguaje humano está lleno de **polisemia**: la palabra *banco* significa cosas completamente distintas en *«me senté en un banco del parque»*, *«ingresé dinero en el banco»* o *«un banco de peces»*.

**ELMo (*Embeddings from Language Models*)** resolvió esta barrera generando ***embeddings* contextuales dinámicos**: en vez de consultar una fila fija, pasa la oración completa por un **modelo de lenguaje Bi-LSTM profundo de $L$ capas** que lee el texto simultáneamente de izquierda a derecha y de derecha a izquierda (optimizando la suma de ambas log-verosimilitudes):

$$\sum_{k=1}^{N}\Bigl(\log p(w_k \mid w_1, \dots, w_{k-1}) + \log p(w_k \mid w_{k+1}, \dots, w_N)\Bigr)$$

Para cada palabra $k$ de la frase, ELMo recopila las representaciones de todas las capas —el embedding léxico inicial más los estados ocultos *forward* y *backward* de cada una de las $L$ capas— y los combina linealmente según la tarea destino. Así, el vector de *banco* cambia automáticamente según las palabras que lo rodean. El único coste de ELMo era su lentitud secuencial (por basarse en Bi-LSTM), lo que enseguida dio paso a los modelos contextuales paralelos basados en **Transformers** (Módulo 10).

---

## 6. ⚠️ Alertas de examen y erratas de las diapositivas

* **NNLM de Bengio (2003) (`Word Embeddings`, p. 33):** el texto de las diapositivas la llama por error «red recurrente de tres capas», cuando tanto su diagrama (p. 32) como sus ecuaciones (pp. 33–34) corresponden a una **red *feedforward*** sobre una ventana fija de $n - 1$ palabras.
* **Similitud coseno (`Word Embeddings`, p. 64):** las diapositivas afirman que «el módulo y el ángulo juegan ambos su papel»; matemáticamente es incorrecto, pues al dividir por $\|\mathbf{u}\|\|\mathbf{v}\|$ el resultado depende **exclusivamente del ángulo** entre los vectores.
* **Signo suelto en el objetivo de CBOW (`Word Embeddings`, p. 43):** aparece un signo `−` delante del promedio; recuerda que con `−` se **minimiza** la log-verosimilitud negativa y sin `−` se **maximiza** la log-verosimilitud.
* **Archivo duplicado en el material:** `Word Embeddings-10-12 (1).pdf` es una copia idéntica byte a byte de `Word Embeddings-10-12.pdf`.

---

## 7. Autoevaluación rápida (estilo desarrollo)

1. Enuncia la **hipótesis distributiva** y explica las dos limitaciones fundamentales de la codificación **One-Hot** frente a los *word embeddings* densos.
2. Compara un modelo estadístico de **$N$-gramas** con el **NNLM de Bengio (2003)** explicando qué problemas supera el enfoque neuronal.
3. Contrasta **CBOW** y **Skip-gram**, justifica por qué el Softmax completo es inviable en vocabularios grandes y narra paso a paso cómo funciona **Negative Sampling** (incluyendo el «modelo listillo», las matrices *Embedding* y *Context*, el tamaño de ventana y $k$).
4. Compara **Word2Vec**, **GloVe** (explicando su función de coste y el papel de $f(X_{ij})$) y **ELMo** (explicando cómo resuelve la polisemia).

---

# Módulo 09 · Redes Neuronales Recurrentes (RNN), BPTT, GRU, LSTM y Bi-LSTM

> **Fuentes integradas:** *Redes Neuronales Recurrentes — Tema 12-21* (109 págs.) y *Bi-LSTM-6* (26 págs.).

---

## 1. Por qué las redes *feedforward* no bastan para secuencias

Tanto el Perceptrón Multicapa (MLP) como las CNN clásicas trabajan bajo dos suposiciones rígidas: que **cada entrada es independiente de la anterior** y que todas las entradas y salidas tienen un **tamaño fijo**. Pero gran parte de los datos del mundo real son **secuencias con autocorrelación temporal y longitud variable**: una frase puede tener 4 o 60 palabras, un audio puede durar 2 segundos o una hora, y el valor bursátil o meteorológico de hoy depende fuertemente de lo que ocurrió ayer y la semana pasada.

Las **Redes Neuronales Recurrentes (RNN)** resuelven este reto añadiendo un **bucle de retroalimentación en su capa oculta**: la red mantiene un **estado oculto $\mathbf{h}^t$ que actúa como memoria interna**, actualizándolo en cada paso de tiempo $t$ al combinar lo nuevo que entra ($\mathbf{x}^t$) con el recuerdo acumulado del instante anterior ($\mathbf{h}^{t-1}$). Y lo más ingenioso: **reutiliza exactamente las mismas matrices de pesos en todos los instantes de tiempo**, de modo que puede procesar secuencias de longitud arbitraria sin que crezca el número de parámetros.

Este módulo cuenta el arco completo de la familia recurrente:
1. Cómo funciona y se entrena una **RNN básica** mediante **despliegue (*unfolding*) y BPTT**, y por qué su gradiente se desvanece o explota en secuencias largas.
2. Cómo las **RNN con puertas** (**LSTM** y su simplificación **GRU**) inventaron un mecanismo de memoria controlada que permite recordar información lejana.
3. Cómo **Bi-LSTM** incorpora además el contexto futuro leyendo la secuencia en ambos sentidos, y cuáles son las **cinco topologías de secuencia de Karpathy**.

---

## 2. RNN Básica, Despliegue (*Unfolding*) y BPTT

Observa la figura siguiente antes de pasar a las ecuaciones: a la izquierda ves cómo el bucle compacto de una RNN se despliega en el tiempo convirtiéndose en una cadena de copias con pesos compartidos (base del algoritmo BPTT), y a la derecha tienes el mapa de las cinco topologías de entrada/salida de Karpathy.

![RNN Unfolding, BPTT y Topologías de Karpathy](../assets/img/09_rnn_unfolding_y_karpathy.png)

### 2.1 Funcionamiento paso a paso y pesos compartidos
En cada instante $t = 1, \dots, T$, una RNN básica toma el vector de entrada actual $\mathbf{x}^t$ y su estado oculto previo $\mathbf{h}^{t-1}$, los mezcla mediante dos matrices de pesos compartidos ($W_{hx}$ y $W_{hh}$) y aplica una activación no lineal $g_1$ (normalmente **$\tanh$**, aunque a veces ReLU). A partir de ese nuevo estado oculto genera, si corresponde, la salida $\mathbf{y}^t$:

$$\mathbf{h}^t = g_1\!\left(W_{hh}\,\mathbf{h}^{t-1} + W_{hx}\,\mathbf{x}^t + \mathbf{b}_h\right), \qquad \mathbf{y}^t = g_2\!\left(W_{yh}\,\mathbf{h}^t + \mathbf{b}_y\right)$$

*Traducción a palabras:* piensa en $\mathbf{h}^t$ como un resumen en evolución constante de todo lo que la red ha leído hasta el momento $t$. Al compartir $W_{hh}$, $W_{hx}$ y $W_{yh}$ en todos los pasos, un patrón aprendido al principio de una frase sirve igualmente si aparece al final, y el modelo admite frases de cualquier longitud con un número constante de parámetros.

### 2.2 Entrenamiento por *Backpropagation Through Time* (BPTT) y por qué falla la memoria larga
Para entrenar la red aplicamos la idea que ya anticiparon Rumelhart, Hinton y Williams en 1986: **desplegamos (*unfold*) la recurrencia durante los $T$ pasos de la secuencia**, obteniendo una red *feedforward* profunda de $T$ capas con pesos repetidos cuya pérdida total es la suma (o promedio) de los errores en cada paso temporal, $\mathcal{L} = \sum_{t=1}^{T} \mathcal{L}(\hat{\mathbf{y}}^t, \mathbf{y}^t)$. El algoritmo **BPTT** consiste en recorrer la secuencia hacia adelante acumulando los errores, y luego retropropagar hacia atrás desde $t = T$ hasta $t = 1$ sumando las contribuciones al gradiente de todas las apariciones temporales de los pesos compartidos.

Aquí emerge el talón de Aquiles matemático de las RNN simples. Al derivar el estado oculto $h_t = f(x_t, h_{t-1}, w_h)$ respecto a los pesos recurrentes $w_h$, como $h_{t-1}$ también depende de $w_h$, la regla de la cadena produce una suma donde cada paso lejano $i$ llega multiplicado por un **producto largo de derivadas intermedias**:

$$\frac{\partial h_t}{\partial w_h} = \frac{\partial f_t}{\partial w_h} + \sum_{i=1}^{t-1}\left(\prod_{j=i+1}^{t}\frac{\partial f_j}{\partial h_{j-1}}\right)\frac{\partial f_i}{\partial w_h}$$

¿Qué ocurre cuando intentamos conectar información separada por muchas palabras ($t - i$ grande), como en el famoso ejemplo *«Crecí en **Francia**... [varias frases sobre mi vida] ...hablo **francés** con fluidez»*?
* Si los factores $\frac{\partial f_j}{\partial h_{j-1}}$ dentro del producto son menores que $1$ (algo habitual al usar $\tanh$ o pesos pequeños), al multiplicarlos decenas de veces el gradiente **se desvanece exponencialmente hacia cero (*Vanishing Gradient*)**. La red solo recibe señal de las últimas palabras y **olvida por completo el contexto lejano** (*Francia*).
* Si esos factores son mayores que $1$, el producto **explota exponencialmente (*Exploding Gradient*)**, desestabilizando por completo los pesos con valores `NaN`.

Un punto muy valorado en el examen es **no mezclar los remedios de ambos fenómenos**, ya que tienen soluciones específicas distintas:

| Problema en RNN | Remedios específicos |
|---|---|
| **Explosión del gradiente (*Exploding*)** | 1. ***Gradient Clipping*:** si la norma del gradiente supera un umbral $C$, se reescala para acotar $\|\nabla \mathcal{L}\| \le C$ (mantiene la dirección pero frena el salto).<br>2. ***Truncated BPTT* (TBPTT):** limita hacia atrás cuántos pasos temporales se retropropaga el error.<br>3. **Inicialización identidad** de la matriz recurrente $W_{hh}$. |
| **Desvanecimiento del gradiente (*Vanishing*)** | 1. **Arquitecturas con puertas: LSTM y GRU** *(la solución principal)*.<br>2. Elección cuidadosa de activaciones.<br>3. Inicialización adecuada de pesos. |

---

## 3. RNN con Puertas (*Gated RNNs*): LSTM y GRU

Para curar la amnesia a largo plazo de las RNN simples nacieron las arquitecturas con **puertas (*gates*)**. Una puerta no es más que una pequeña capa con activación **sigmoide** $\Gamma = \sigma(W x_t + U h_{t-1} + b)$ que produce un vector de números entre **$0$ y $1$** y se aplica mediante el **producto elemento a elemento de Hadamard ($\odot$)** sobre la información: un `0` cierra la compuerta bloqueando por completo esa coordenada; un `1` la deja abierta dejando pasar el recuerdo intacto.

Observa con atención los tres paneles de la siguiente figura para ver cara a cara el interior de **LSTM**, el interior simplificado de **GRU** y el doble recorrido de **Bi-LSTM**.

![Celdas LSTM, GRU y arquitectura Bi-LSTM](../assets/img/09_lstm_gru_bilstm.png)

### 3.1 LSTM — *Long Short-Term Memory* (Hochreiter & Schmidhuber, 1997)

La genialidad de **LSTM** consiste en separar la memoria de trabajo a corto plazo (el estado oculto $h_t$) de una **memoria a largo plazo independiente llamada estado de celda (*cell state*, $c_t$)**. Imagina $c_t$ como una **cinta transportadora** (la línea horizontal superior en el panel 1 de la figura) que recorre toda la secuencia con interacciones casi lineales: en vez de machacar la memoria con una matriz y una $\tanh$ en cada instante, la celda solo borra lo que ya no sirve y suma información nueva. Esto crea un **«carrusel de errores constante» (*Constant Error Carousel*)** que actúa como una autopista limpia —muy análoga a la de ResNet— para que los gradientes viajen decenas o cientos de pasos atrás sin desvanecerse.

Veamos cómo colaboran sus **tres puertas** siguiendo una frase real (*«**Juan** salió de casa muy temprano. Más tarde, **María** llegó y **ella**...»*):

1. **Puerta de olvido ($f_t$):** mira la palabra nueva ($x_t$, por ejemplo *«María»*) y el estado previo ($h_{t-1}$) para decidir **qué información antigua de la cinta $c_{t-1}$ debemos borrar** (por ejemplo, olvidar que el sujeto anterior era masculino porque acaba de aparecer un sujeto femenino nuevo):
   $$f_t = \sigma\!\left(W_f x_t + U_f h_{t-1} + b_f\right)$$
2. **Puerta de entrada o actualización ($i_t$) y estado candidato ($\tilde{c}_t$):** la red propone nueva información candidata con $\tanh$ ($\tilde{c}_t$, p. ej. «nuevo sujeto femenino») y la puerta $i_t$ decide **qué fracción de esa novedad merece guardarse** en la memoria larga:
   $$i_t = \sigma\!\left(W_i x_t + U_i h_{t-1} + b_i\right), \qquad \tilde{c}_t = \tanh\!\left(W_c x_t + U_c h_{t-1} + b_c\right)$$
3. **Actualización aditiva de la cinta transportadora ($c_t$):** multiplica la memoria vieja por la puerta de olvido y le suma la memoria nueva filtrada por la puerta de entrada:
   $$c_t = f_t \odot c_{t-1} + i_t \odot \tilde{c}_t$$
4. **Puerta de salida ($o_t$) y nuevo estado oculto ($h_t$):** no toda la memoria a largo plazo hace falta en este instante exacto; la puerta de salida $o_t$ filtra una versión suavizada de la celda ($\tanh(c_t)$) para exponer solo lo relevante en la predicción actual (por ejemplo, elegir el pronombre *«ella»*):
   $$o_t = \sigma\!\left(W_o x_t + U_o h_{t-1} + b_o\right), \qquad h_t = o_t \odot \tanh(c_t)$$

*(Nota de equivalencia de notación: en el PDF de Bi-LSTM con notación de Andrew Ng, las puertas se llaman $\Gamma_f, \Gamma_u, \Gamma_o$ y el estado oculto $a^{\langle t \rangle}$, pero las ecuaciones son exactamente las mismas).*

El curso destaca además **dos variantes clásicas de LSTM**:
* **Conexiones de mirilla (*Peephole connections*, Gers & Schmidhuber 2000):** permiten a las puertas echar un vistazo directo al propio estado de celda ($C_{t-1}$ dentro de $f_t$ e $i_t$, y $C_t$ dentro de $o_t$), afinando decisiones que dependen del contenido interno acumulado.
* **Puertas de olvido y entrada acopladas:** en lugar de decidir por separado qué borrar y qué añadir, una sola puerta regula el equilibrio: solo se añade nueva información en los huecos que se acaban de olvidar ($c_t = f_t \odot c_{t-1} + (1 - f_t) \odot \tilde{c}_t$).

### 3.2 GRU — *Gated Recurrent Unit* (Cho et al., 2014)

Diecisiete años después, **GRU** demostró que se podía conservar casi toda la eficacia de LSTM con una arquitectura más ligera: **fusiona el estado de celda y el estado oculto en un único vector $h_t$**, elimina la puerta de salida y emplea únicamente **dos puertas** (panel 2 de la figura):

* **Puerta de actualización ($z_t$):** decide simultáneamente cuánto conservar del pasado y cuánto aceptar del candidato nuevo (como una puerta de olvido y entrada acoplada).
* **Puerta de reinicio ($r_t$):** decide cuánto del estado pasado $h_{t-1}$ debe tenerse en cuenta al calcular el nuevo estado candidato $\hat{h}_t$:

$$\begin{aligned}
z_t &= \sigma\!\left(W_z x_t + U_z h_{t-1} + b_z\right), & r_t &= \sigma\!\left(W_r x_t + U_r h_{t-1} + b_r\right) \\
\hat{h}_t &= \tanh\!\left(W_h x_t + U_h (r_t \odot h_{t-1}) + b_h\right), & h_t &= z_t \odot \hat{h}_t + (1 - z_t) \odot h_{t-1}
\end{aligned}$$

**¿Cuándo elegir GRU frente a LSTM?** Como GRU tiene **menos parámetros** (2 puertas y 1 estado frente a 3 puertas y 2 estados), se entrena más rápido y suele rendir igual o incluso mejor cuando trabajamos con **conjuntos de datos pequeños**; LSTM, al ser más expresiva y flexible, conserva cierta ventaja en secuencias muy largas y complejas con grandes volúmenes de datos.

---

## 4. Bi-LSTM, Deep RNN y las 5 Topologías de Karpathy

### 4.1 Redes Recurrentes Bidireccionales (Bi-RNN / Bi-LSTM)
Una RNN o LSTM normal es **causal**: al leer la palabra $t$, solo conoce el pasado ($1 \dots t$). Sin embargo, en el lenguaje humano a menudo **necesitamos leer lo que viene después para entender lo que acabamos de leer**. Fíjate en los dos ejemplos clásicos del curso:
* *«He said, 'Teddy **bears** are on sale!'»* frente a *«He said, 'Teddy **Roosevelt** was a great president!'»*: mirando solo las tres primeras palabras es imposible saber si `Teddy` es un peluche o un presidente; la pista está en el futuro.
* *«**Rodilla** es algo que aparece en traumatología»* frente a *«**Rodilla** es un local donde comer»*: el significado de la primera palabra solo se desambigua al leer el final de la frase.

La solución (**Schuster y Paliwal, 1997/1999**, panel 3 de la figura) es la **Bi-LSTM** (esquema genérico aplicable a RNN, LSTM o GRU): ejecuta **dos redes independientes en paralelo**, una que recorre la secuencia de izquierda a derecha (**pasado $\to$ futuro**, $A$) y otra que la recorre de derecha a izquierda (**futuro $\to$ pasado**, $A'$). En cada paso temporal $t$, sus dos salidas se combinan mediante **concatenación** (la opción más habitual), **suma**, **promedio** o **multiplicación**.

Las Bi-LSTM brillan en reconocimiento de entidades nombradas (NER), análisis de sentimientos, clasificación de texto, traducción, voz, predicción de estructura de proteínas y embeddings contextuales como **ELMo**. Su **gran contrapartida práctica** es que resultan **mucho más lentas y costosas** en cómputo y memoria (duplican las operaciones y exigen disponer de la secuencia completa antes de emitir una salida), por lo que solo conviene usarlas cuando el contexto futuro aporte valor real.

### 4.2 Deep RNN (DRNN) y las 5 Topologías de Secuencia (Karpathy)
Igual que apilamos capas en una CNN, podemos apilar varias capas recurrentes una encima de otra formando una **Deep RNN (DRNN)** para aprender representaciones temporales jerárquicas. Además, gracias a su flexibilidad, las RNN soportan **cinco topologías entrada–salida** (panel derecho de la primera figura):
1. **One-to-one ($1 \to 1$):** entrada fija a salida fija (equivalente a una red *feedforward* clásica).
2. **One-to-many ($1 \to N$):** una entrada única produce una secuencia (ej. *Image Captioning*: generar una frase describiendo una foto, o generación de música).
3. **Many-to-one ($N \to 1$):** una secuencia completa produce una sola etiqueta (ej. análisis de sentimientos o clasificación de reseñas).
4. **Many-to-many sincronizada ($N \to N$):** una etiqueta en cada instante temporal (ej. etiquetado gramatical POS, NER o etiquetado de vídeo fotograma a fotograma).
5. **Many-to-many asíncrona ($N \to M$):** lee primero toda la secuencia de entrada y después genera una salida de longitud distinta (ej. traducción automática *Encoder–Decoder*).

### 4.3 El límite estructural que conduce al Transformer
Aunque LSTM, GRU y Bi-LSTM supusieron un avance colosal, arrastraban **una limitación estructural imposible de eliminar**: son **estrictamente secuenciales**. Para calcular $\mathbf{h}^{50}$ hay que haber calculado antes $\mathbf{h}^{49}, \mathbf{h}^{48}, \dots, \mathbf{h}^1$, lo que impide paralelizar el entrenamiento a lo largo del tiempo en GPU y hace lentísimo y frágil entrenar modelos gigantes sobre textos muy largos. Romper esta barrera secuencial fue el motivo exacto del nacimiento del **Transformer** (Módulo 10).

---

## 5. ⚠️ Alertas de examen y erratas de las diapositivas

* **Regla de la cadena en BPTT (`Tema 12-21`, pp. 31–32):** las diapositivas escriben erróneamente $\frac{\partial l}{\partial o_t}\frac{\partial l}{\partial h_t}\frac{\partial l}{\partial w_h}$ (repitiendo $l$ en los tres numeradores). La regla de la cadena correcta es **$\frac{\partial l}{\partial y_t}\frac{\partial y_t}{\partial h_t}\frac{\partial h_t}{\partial w_h}$**.
* **Omisión de $\tanh(c_t)$ en la tabla rápida CS230 (`Tema 12-21`, p. 58):** la tabla resumen escribe $a^{\langle t \rangle} = \Gamma_o \star c^{\langle t \rangle}$, olvidando el $\tanh$. Las ecuaciones formales del propio Tema 12 (pp. 73, 85) y de Bi-LSTM (p. 9) confirman la fórmula exacta: **$h_t = o_t \odot \tanh(c_t)$**.
* **Etiquetas intercambiadas en el dibujo de `Bi-LSTM-6` (p. 9):** el diagrama importado rotula $c^{\langle t \rangle}$ a la izquierda y $c^{\langle t-1 \rangle}$ a la derecha; recuerda que el flujo temporal entra siempre por $c^{\langle t-1 \rangle}$ y sale por $c^{\langle t \rangle}$.

---

## 6. Autoevaluación rápida (estilo desarrollo)

1. Explica cómo procesa secuencias una **RNN simple**, en qué consisten el **despliegue (*unfolding*)** y **BPTT**, y justifica matemáticamente por qué aparecen el **desvanecimiento** y la **explosión del gradiente**.
2. Diferencia con claridad qué técnicas corrigen la **explosión del gradiente** frente a cuáles corrigen el **desvanecimiento del gradiente** en RNN.
3. Explica con tus palabras —apoyándote en una frase de ejemplo y en sus 6 ecuaciones— el funcionamiento interno de una celda **LSTM** (estado de celda, carrusel de errores y sus 3 puertas), y describe las variantes de *peephole* y puertas acopladas.
4. Compara **GRU** frente a **LSTM** en estructura, ecuaciones, complejidad de parámetros y escenarios recomendados.
5. Explica cómo trabaja una **Bi-LSTM**, ilustra con un ejemplo por qué resulta imprescindible el contexto futuro, indica los modos de combinar ambas direcciones y resume las **5 topologías de Karpathy**.

---

# Módulo 10 · Arquitectura Transformer y Evolución hacia LLMs Modernos

> **Fuente integrada:** *Transformer 29* (172 págs., actualizado al curso 2026-2027).

---

## 1. La revolución de 2017: por qué el Transformer reemplazó a RNN y LSTM

En 2017, Vaswani y su equipo en Google publicaron el artículo más influyente de la década en IA: ***«Attention Is All You Need»***. Su propuesta, la arquitectura **Transformer**, dio un golpe de timón radical: **eliminó por completo la recurrencia y las convoluciones** para modelar secuencias basándose únicamente en un mecanismo llamado **atención (*Self-Attention*)**.

¿Por qué arrasó tan rápido sobre las RNN y LSTM que acabamos de estudiar? Porque pulverizó de una sola vez sus **dos grandes cuellos de botella históricos**:

1. **Fin del cuello de botella secuencial:** mientras RNN y LSTM están condenadas a leer una palabra detrás de otra (desaprovechando la capacidad masiva de cálculo paralelo de las GPUs), el Transformer ingiere y procesa **todas las palabras de la secuencia a la vez en paralelo**.
2. **Fin del olvido en contextos largos:** en una RNN, para que la palabra 100 recuerde la palabra 1, la información debe sobrevivir a 99 pasos secuenciales; en un Transformer, **cada palabra se conecta directamente con cualquier otra palabra de la frase en un solo salto ($O(1)$)**, sin importar cuán separadas estén.

| Aspecto | RNN | LSTM | **Transformer** |
|---|---|---|---|
| **Lectura de la secuencia** | Secuencial (palabra a palabra) | Secuencial (palabra a palabra) | **Todas las palabras en paralelo** |
| **Entrenamiento en GPU** | Lento (no paralelizable en $t$) | Lento (no paralelizable en $t$) | **Altamente paralelizable y rápido** |
| **Memoria a largo plazo** | Muy limitada | Buena (gracias a puertas) | **Excelente (atención directa global)** |
| **Papel actual** | Prácticamente en desuso | Algunas series temporales | **Base universal de LLMs, ViT y IA multimodal** |

---

## 2. Arquitectura global: el «lector», el «escritor» y las tres familias

Para orientarte dentro del Transformer antes de ver sus piezas internas, observa la figura siguiente: a la izquierda se despliega la arquitectura clásica **Encoder–Decoder** de 2017, y a la derecha cómo ha evolucionado hoy hacia el bloque **Pre-Norm moderno** usado en Llama, Gemma o Mistral.

![Arquitectura Transformer y evolución hacia LLMs modernos](../assets/img/10_transformer_arquitectura.png)

### 2.1 Codificador (*Encoder*) y Decodificador (*Decoder*)
En el diseño original pensado para traducción automática ($N = 6$ bloques apilados en cada pila; hoy los LLMs apilan $N = 32, 64$ o $96$ bloques **sin compartir pesos entre capas**):

* **El Codificador (*Encoder*) — «el lector que toma notas»:** lee toda la secuencia de entrada a la vez de forma bidireccional y construye una representación profunda de su significado. Cada bloque contiene **dos subcapas**, rodeadas siempre por una conexión residual y normalización (`Add & Norm`):
  1. **Multi-Head Self-Attention** (bidireccional): permite que todas las palabras de la entrada conversen entre sí para enriquecer su significado con el contexto.
  2. **Red Feed-Forward (FFN):** se aplica de manera idéntica pero **independiente a cada posición** (mientras la atención comunica palabras horizontalmente, la FFN procesa verticalmente cada token por separado).
* **El Decodificador (*Decoder*) — «el escritor autorregresivo»:** genera la secuencia de salida token a token apoyándose tanto en lo que ya ha escrito como en las notas del lector. Cada bloque añade una tercera subcapa:
  1. **Masked Multi-Head Self-Attention (atención causal):** permite consultar solo las palabras ya generadas, bloqueando estrictamente las futuras para no hacer trampas durante el entrenamiento.
  2. **Cross-Attention (atención Encoder–Decoder):** es el puente entre ambas pilas. El escritor formula las preguntas (**Queries $Q$**) desde el decodificador y busca las respuestas en las notas (**Keys $K$ y Values $V$**) producidas por la última capa del codificador.
  3. **Red Feed-Forward (FFN)** independiente por posición.

Un matiz conceptual importante para el examen es no confundir **Multi-Head** con **apilar capas**: *Multi-Head* coloca varias cabezas **en paralelo dentro de una misma capa** para observar distintos tipos de relaciones a la vez (sujeto-verbo, adjetivo-sustantivo, pronombres), mientras que *apilar capas* coloca bloques completos **en serie** para refinar abstracciones de orden cada vez superior.

### 2.2 Las tres familias derivadas del Transformer (y más allá del texto)
La enorme modularidad del Transformer permitió especializar sus mitades en **tres grandes familias** que dominan la IA actual:
1. **Solo Codificador (*Encoder-only* — BERT, RoBERTa):** aprovecha la atención bidireccional completa. Son excelentes para **comprender texto** (clasificación, detección de spam, NER, extracción de respuestas), pero no están diseñados para generar texto libre.
2. **Solo Decodificador (*Decoder-only* — GPT, Claude, Gemini, Llama):** emplea únicamente atención causal autorregresiva prediciendo el siguiente token. Es el estándar absoluto de los **Grandes Modelos de Lenguaje (LLMs)** modernos.
3. **Codificador–Decodificador (*Encoder–Decoder* — Transformer 2017, T5, Whisper):** ideal para transformar una secuencia completa en otra distinta (traducción automática, resumen, transcripción de audio a texto).
4. **Extensión multimodal:** la arquitectura funciona igual de bien fuera del lenguaje; por ejemplo, los **Vision Transformers (ViT)** trocean una imagen en pequeños parches (*patches*) tratados exactamente igual que tokens de texto, y el mismo esquema se aplica en audio o predicción de proteínas.

---

## 3. Cómo sabe el orden de las palabras: *Positional Encoding* y *RoPE*

Al eliminar la recurrencia y leer todas las palabras en paralelo surge un problema inmediato: **la atención por sí sola es ciega al orden**. Sin información de posición, para un Transformer las frases *«El perro muerde al hombre»* y *«El hombre muerde al perro»* contienen exactamente las mismas palabras y producirían el mismo resultado.

### 3.1 Codificación Posicional Sinusoidal (2017) y Aprendida
En el Transformer original, tras tokenizar el texto y proyectar cada token a su vector *embedding* $E$ (de dimensión $d_{\text{model}} = 512$), inyectamos la posición **sumando directamente** un vector de codificación posicional $PE$ del mismo tamaño antes de la primera capa:

$$X = E + PE$$

¿Por qué **sumamos** $E + PE$ en lugar de concatenarlos? Por dos razones muy prácticas: primero, **eficiencia**, pues concatenar duplicaría la dimensión y cuadruplicaría el tamaño de las matrices de pesos; segundo, porque en **espacios de alta dimensión** (512 a 4096 dimensiones) existe sitio de sobra para que el significado léxico y la señal de posición convivan en subespacios distintos sin estorbarse.

Para fabricar $PE$ sin añadir parámetros entrenables, Vaswani et al. utilizaron ondas de **seno** en las dimensiones pares y **coseno** en las impares, con longitudes de onda crecientes:

$$PE_{(pos,\, 2i)} = \sin\!\left(\frac{pos}{10000^{2i / d_{\text{model}}}}\right), \qquad PE_{(pos,\, 2i+1)} = \cos\!\left(\frac{pos}{10000^{2i / d_{\text{model}}}}\right)$$

Esta fórmula ofrece **tres ventajas matemáticas**: asigna a cada posición una **huella única** (como un reloj binario continuo con frecuencias rápidas y lentas), mantiene todos los valores **acotados en $[-1, 1]$** para no desestabilizar los gradientes en textos largos, y garantiza que cualquier desplazamiento $PE_{pos + k}$ sea una **transformación lineal fija** de $PE_{pos}$, facilitando que la red aprenda distancias relativas. *(Modelos como BERT o GPT-2/3 simplificaron esto aprendiendo una tabla `nn.Embedding` de posiciones, aunque eso impide extrapolar más allá de la longitud máxima vista en entrenamiento).*

### 3.2 La evolución moderna: RoPE (*Rotary Position Embedding*, 2021)
Los LLMs actuales (**Llama, Mistral, Gemma, Qwen**) superan la suma inicial mediante **RoPE** (ilustrado en el panel derecho de la figura siguiente). En lugar de sumar un vector al principio, RoPE deja limpios los embeddings y **rota geométricamente los vectores $Q$ y $K$ dentro de cada capa de atención** (pero **nunca rota $V$**, para no deformar el contenido semántico). Divide las dimensiones en parejas 2D $(x_1, x_2)$ y gira cada pareja un ángulo proporcional a su posición $m$ mediante una matriz de rotación estándar:

$$R_m \begin{bmatrix} x_1 \\ x_2 \end{bmatrix} = \begin{bmatrix} \cos(m\theta) & -\sin(m\theta) \\ \sin(m\theta) & \cos(m\theta) \end{bmatrix} \begin{bmatrix} x_1 \\ x_2 \end{bmatrix}$$

Su propiedad mágica aparece al calcular el producto escalar de atención $Q_m \cdot K_n^T$: gracias a las identidades trigonométricas de las rotaciones, el resultado **depende únicamente de la distancia relativa $(n - m)$ entre ambos tokens**, conserva intacta la norma de los vectores y permite generalizar de forma extraordinaria a **contextos muchísimo más largos**.

---

## 4. El corazón del modelo: Atención ($Q, K, V$), Multi-Head y Máscara Causal

![Scaled Dot-Product Attention, Máscara Causal y RoPE](../assets/img/10_atencion_mascara_y_rope.png)

### 4.1 Intuición de *Queries* ($Q$), *Keys* ($K$) y *Values* ($V$)
¿Cómo entiende una máquina a qué se refiere la palabra *«it»* en *«The animal didn't cross the street because **it** was too tired»*, o qué significa *«banco»* en *«El **banco** estaba cerrado porque el río subió»*? Lo logra haciendo que cada palabra **pregunte al resto de palabras de la frase cuánta atención debe prestarles**.

Para ello, a partir de la matriz de entrada $X$, el Transformer proyecta cada token mediante tres matrices de pesos entrenables ($W_Q, W_K, W_V$) en **tres roles distintos** (como buscar un libro en una biblioteca):
* **Query ($Q = X W_Q$):** *«¿qué estoy buscando?»* (por ejemplo, el pronombre *it* busca un sustantivo capaz de estar cansado).
* **Key ($K = X W_K$):** *«¿qué etiqueta o información ofrezco?»* (por ejemplo, *animal* anuncia ser un ser vivo; *street* anuncia ser un objeto).
* **Value ($V = X W_V$):** *«este es mi contenido semántico real»* que entregaré a quien me preste atención.

Con estos tres ingredientes se calcula la célebre **Atención por Producto Escalar Escalado (*Scaled Dot-Product Attention*)**, esquematizada en el panel izquierdo de la figura:

$$\operatorname{Attention}(Q, K, V) = \operatorname{softmax}\!\left(\frac{Q K^T}{\sqrt{d_k}}\right) V$$

Leamos los cuatro pasos exactos en español llano (que se traducen en apenas 3 líneas de PyTorch: `scores = Q @ K.transpose(-2, -1) / math.sqrt(d_k)`, `weights = scores.softmax(dim=-1)`, `out = weights @ V`):
1. **$Q K^T$** mide la afinidad (producto escalar) entre la pregunta de cada palabra y la etiqueta de todas las demás.
2. **Dividir por $\sqrt{d_k}$** (en 2017, con $d_{\text{model}} = 512$ y $h = 8$ cabezas, $d_k = 64 \implies \sqrt{d_k} = 8$): **paso indispensable** porque cuando la dimensión $d_k$ es grande, los productos escalares crecen mucho en magnitud y empujan a la función **softmax hacia sus zonas saturadas** (una probabilidad casi $1$ y las demás casi $0$), haciendo que los gradientes se desvanezcan y el entrenamiento se vuelva inestable.
3. **$\operatorname{softmax}(\cdot)$** convierte las afinidades escaladas en pesos de atención positivos que suman $1$ para cada palabra.
4. **Multiplicar por $V$** calcula una suma ponderada de los contenidos reales: cada palabra absorbe principalmente el significado de las palabras a las que prestó mayor atención.

### 4.2 Multi-Head Attention y Máscara Causal
Una sola atención solo puede enfocarse en una relación a la vez. **Multi-Head Attention** ejecuta $h$ cabezas de atención independientes en paralelo con sus propias matrices $(W_Q^i, W_K^i, W_V^i)$, de modo que una cabeza se especializa en pronombres, otra en concordancia verbal y otra en contexto temático; luego **concatena** todas las salidas y las combina de vuelta a $d_{\text{model}}$ mediante una matriz de salida $W_O$:

$$\operatorname{MultiHead}(Q, K, V) = \operatorname{Concat}(\operatorname{head}_1, \dots, \operatorname{head}_h)\, W_O$$

En el **Decodificador**, durante el entrenamiento le entregamos la frase completa para aprovechar el paralelismo de la GPU, pero **la palabra en la posición $i$ NO puede espiar a las palabras futuras ($j > i$)**. Como muestra el panel central de la figura con la frase `"El gato bebe"`, esto se impone sumando una **matriz de máscara $M$** antes del softmax que contiene $0$ en la diagonal y debajo, y **$-\infty$ en el triángulo superior**:

$$\operatorname{MaskedAttention}(Q, K, V) = \operatorname{softmax}\!\left(\frac{Q K^T}{\sqrt{d_k}} + M\right) V$$

Como $e^{-\infty} = 0$, el softmax asigna exactamente probabilidad **`0,00`** a cualquier token futuro, permitiendo entrenar todas las predicciones de la frase en una sola operación matricial paralela sin ninguna fuga de información.

---

## 5. `Add & Norm`, FFN y el bloque Pre-Norm de los LLMs modernos

Dos mecanismos adicionales permiten que un Transformer tenga decenas de capas sin colapsar:

* **Conexiones residuales (`Add`):** heredadas directamente de **ResNet** (Módulo 06), suman la entrada original a la salida de cada subcapa ($X + \operatorname{Subcapa}(X)$), garantizando autopistas limpias de gradiente y preservando la identidad de cada token mientras cada subcapa aporta refinamientos incrementales.
* **Normalización por Capa (`LayerNorm` frente a `RMSNorm`):** a diferencia de BatchNorm (que promedia entre muestras de un lote y funciona mal con secuencias de longitudes distintas), **LayerNorm** normaliza **cada vector de token por separado** a lo largo de sus dimensiones $d_{\text{model}}$: $\frac{x - \mu}{\sqrt{\sigma^2 + \epsilon}}\gamma + \beta$. Los LLMs actuales (**Llama, Gemma**) la agilizan con **RMSNorm**, que omite el cálculo y resta de la media $\mu$ y divide solo por la raíz cuadrática media, logrando la misma estabilidad con menor coste.
* **Red Feed-Forward (FFN) frente a SwiGLU:** tras mezclar información entre tokens en la atención, cada posición pasa por una MLP de dos capas con expansión interna habitual $\times 4$ (p. ej. $512 \to 2048 \to 512$, usando **ReLU** en 2017 o **GELU** en BERT/GPT), lugar donde los modelos almacenan buena parte de su conocimiento factual. Los LLMs modernos reemplazan esta FFN por **SwiGLU**, un bloque con compuerta multiplicativa que combina **Swish** con una proyección paralela: $\operatorname{SwiGLU}(x) = (\operatorname{Swish}(x W_1) \otimes (x W_3)) W_2$.
* **De Post-Norm (2017) a Pre-Norm (LLMs actuales):** el Transformer clásico normalizaba *después* de sumar el atajo (*Post-Norm*). Los modelos actuales de 32 a 96+ capas aplican la normalización **antes** de cada subcapa (*Pre-Norm*), dejando intacta la autopista residual (idéntica filosofía a Pre-activación ResNet):

$$X_1 = X + \operatorname{Attention}\bigl(\operatorname{RMSNorm}(X)\bigr), \qquad X_{\text{out}} = X_1 + \operatorname{FFN}\bigl(\operatorname{RMSNorm}(X_1)\bigr)$$

---

## 6. Salida, entrenamiento y estrategias de decodificación de texto

Al salir del último bloque del decodificador, una **capa Lineal** proyecta el vector oculto al tamaño total del vocabulario (`vocab_size`) generando *logits*, y **Softmax** los convierte en probabilidades para cada posible palabra siguiente. Durante el entrenamiento, comparamos esa distribución contra la palabra correcta (*one-hot*) mediante **Entropía Cruzada** (o divergencia KL) y actualizamos toda la red con Backpropagation.

En fase de **generación (inferencia autorregresiva)**, arrancamos con un token de inicio (`*start*`), elegimos la siguiente palabra, la añadimos a la entrada y repetimos el bucle hasta emitir el token de fin (`<eos>`). ¿Cómo elegimos qué palabra tomar en cada paso a partir de la distribución Softmax? Existen tres grandes estrategias:
* **Búsqueda codiciosa (*Greedy*):** elige siempre el token de máxima probabilidad (`argmax`). Es rapidísima y determinista, pero miope: elegir una palabra ligeramente más probable hoy puede conducir a una frase globalmente mediocre o repetitiva mañana.
* **Búsqueda en haz (*Beam Search*):** mantiene vivas en paralelo las `beam_size` mejores secuencias parciales (por ejemplo, las 2 mejores hipótesis), expande sus continuaciones posibles y conserva las que logran mayor **probabilidad conjunta acumulada**, produciendo traducciones y textos mucho más coherentes.
* **Muestreo estocástico en LLMs modernos:** para ganar naturalidad y creatividad en conversación, se regula la aleatoriedad mediante **temperatura** (suaviza o afila la distribución), **top-k** (restringe el sorteo a las $k$ palabras más probables) y **top-p (*nucleus sampling*)** (sortea dentro del conjunto mínimo de palabras cuya probabilidad acumulada alcanza $p$).

---

## 7. Ejemplos numéricos oficiales resueltos

### Ejemplo A — Positional Encoding sinusoidal ($d_{\text{model}} = 4$, posición $pos = 2$)
* Dim 0 ($i=0$, par): $\sin(2 / 10000^0) = \sin(2) \approx 0{,}909$
* Dim 1 ($i=0$, impar): $\cos(2 / 10000^0) = \cos(2) \approx -0{,}416$
* Dim 2 ($i=1$, par): $\sin(2 / 10000^{2/4}) = \sin(0{,}02) \approx 0{,}020$
* Dim 3 ($i=1$, impar): $\cos(0{,}02) \approx 0{,}999$
* Vector final: $PE_2 \approx [0{,}909,\; -0{,}416,\; 0{,}020,\; 0{,}999]$.

### Ejemplo B — Atención escalada (`Thinking Machines`, $d_k = 64 \Rightarrow \sqrt{d_k} = 8$)
Si $q_1 \cdot k_1 = 112$ y $q_1 \cdot k_2 = 96$, primero dividimos por $8$ obteniendo $[14,\; 12]$; al aplicar softmax resultan los pesos $[0{,}88,\; 0{,}12]$, de modo que la salida de la primera palabra combina un $88\%$ de su propio valor y un $12\%$ de la segunda: $z_1 = 0{,}88\,v_1 + 0{,}12\,v_2$.

### Ejemplo C — Máscara causal sobre `"El gato bebe"`
$$\begin{bmatrix} 1{,}2 & 0{,}8 & 0{,}5 \\ 0{,}9 & 1{,}5 & 1{,}1 \\ 0{,}4 & 1{,}3 & 1{,}8 \end{bmatrix} + \begin{bmatrix} 0 & -\infty & -\infty \\ 0 & 0 & -\infty \\ 0 & 0 & 0 \end{bmatrix} \xrightarrow{\text{softmax por fila}} \begin{bmatrix} 1{,}00 & 0{,}00 & 0{,}00 \\ 0{,}35 & 0{,}65 & 0{,}00 \\ 0{,}13 & 0{,}33 & 0{,}54 \end{bmatrix}$$

La primera palabra (`El`) solo se atiende a sí misma ($100\%$); la segunda (`gato`) reparte su atención entre `El` y `gato`; y solo la tercera (`bebe`) puede mirar toda la frase completa.

---

## 8. ⚠️ Alertas de examen y notas sobre el PDF original

* **Cuidado al estudiar `Transformer 29.pdf`:** el documento incluye una diapositiva con el texto `FIN` en p. 124 y repite pp. 34–64 en pp. 126–146, pero **contiene contenido clave detrás**: p. 125 (implementación PyTorch de atención) y pp. 147–171 (Linear + Softmax, entrenamiento por Entropía Cruzada y Greedy vs. Beam Search), todo ya integrado aquí.
* **Trampa clásica de Cross-Attention:** nunca intercambies de dónde salen $Q, K$ y $V$. Recuerda siempre la metáfora: el **escritor (Decoder)** formula las preguntas (**$Q$**), mientras que las notas del **lector (Encoder)** aportan las claves y los valores (**$K$ y $V$**).

---

## 9. Autoevaluación rápida (estilo desarrollo)

1. Explica los **dos problemas estructurales de RNN/LSTM** que supera el Transformer y describe el flujo completo de un bloque **Encoder** y un bloque **Decoder** (diferenciando *Self-Attention*, *Masked Self-Attention* y *Cross-Attention*).
2. Explica la intuición de **$Q, K, V$**, escribe la ecuación de **Scaled Dot-Product Attention** y justifica tanto **por qué se divide por $\sqrt{d_k}$** como **por qué se suma $-\infty$** en la máscara causal.
3. Compara **Positional Encoding sinusoidal** (por qué se suma a $E$ y sus tres propiedades matemáticas) frente a **RoPE** (por qué rota solo $Q$ y $K$ y cómo mejora contextos largos).
4. Contrasta el bloque clásico de 2017 (**Post-Norm, LayerNorm, ReLU**) con el bloque de un LLM actual (**Pre-Norm, RMSNorm, SwiGLU, RoPE**).
5. Compara las **tres familias** (BERT, GPT, T5/Whisper + ViT) y las estrategias de decodificación (**Greedy, Beam Search, temperatura, top-k y top-p**).
