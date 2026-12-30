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

![Word2Vec CBOW, Skip-gram, Negative Sampling y Analogías](../../assets/img/08_word2vec_cbow_skipgram_sgns.png)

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
