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

![Arquitectura Transformer y evolución hacia LLMs modernos](../../assets/img/10_transformer_arquitectura.png)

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

![Scaled Dot-Product Attention, Máscara Causal y RoPE](../../assets/img/10_atencion_mascara_y_rope.png)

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
