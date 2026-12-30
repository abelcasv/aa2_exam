# Bloque 4 · Modelos Generativos Profundos

> Compilación automática por bloque — Aprendizaje Automático II (ULPGC).

---


---

# Módulo 11 · Fundamentos del Modelado Generativo y Divergencia de Kullback-Leibler

> **Fuentes unificadas:** *Modelos Generativos* (24 págs.) junto con las secciones comunes repetidas en *Autoencoder Variacional 16* (pp. 5–20, 53–62), *Autoencoder Variacional-4* (pp. 13–22) y *GAN tema 13* (pp. 3–7, 22–25, 91–96).

---

## 1. De clasificar a crear: el espíritu del modelado generativo

Hasta este punto de la asignatura, casi todos los modelos que hemos estudiado (Perceptrón, MLP, CNN clasificadora, RNN de sentimientos) tenían un mismo objetivo: dada una entrada $x$, **predecir una etiqueta $y$**. Son modelos que aprenden a *distinguir*. Sin embargo, comprender de verdad datos ricos y complejos —imágenes, voz, texto, escenas 3D— exige dar un paso mucho más ambicioso, condensado en la célebre cita del físico **Richard Feynman** que abre el bloque:

> *«Lo que no puedo crear, no lo entiendo»* (*What I cannot create, I do not understand*) $\longleftrightarrow$ **Modelado Generativo:** *«Lo que entiendo, puedo crearlo.»*

¿Qué hace exactamente un **modelo generativo estadístico**? Parte de un conjunto de ejemplos reales extraídos de una distribución desconocida $p_{\text{data}}(x)$ y elige una familia paramétrica de distribuciones $p_\theta$ ajustando sus parámetros para minimizar alguna medida de discrepancia $\min_{\theta \in \mathcal{M}} d(p_{\text{data}}, p_\theta)$. Si logra aproximar fielmente esa distribución subyacente, entonces **muestrear $p_\theta$ genera datos completamente nuevos pero realistas** que nunca existieron en el conjunto de entrenamiento.

En este módulo consolidamos las **tres piezas conceptuales comunes** sobre las que se apoyan VAE, GAN y Difusión:
1. La diferencia profunda entre **Modelos Discriminativos (MD)** y **Modelos Generativos (MG)**.
2. Los **problemas mal planteados (*ill-posed*)** y el reto de la dimensionalidad masiva.
3. La **Entropía** y la **Divergencia de Kullback-Leibler (KL)**, herramienta clave para medir cuán lejos está nuestro modelo de la realidad.

---

## 2. Modelos Discriminativos (MD) frente a Modelos Generativos (MG)

Antes de comparar ambos enfoques en detalle, observa la figura siguiente: en el panel izquierdo se aprecia geométricamente que un modelo discriminativo solo traza la **frontera** roja que separa dos clases, mientras un modelo generativo estima los **contornos completos de densidad** de cada clase (pudiendo así generar nuevos puntos dentro de ellas); en el panel derecho se visualiza la asimetría de la Divergencia KL.

![Modelos Discriminativos vs. Generativos y Divergencia KL](../assets/img/11_discriminativo_vs_generativo_y_kl.png)

### 2.1 La analogía del Zoo (Juan y Pedro) y el Teorema de Bayes
Para entender sin ninguna confusión la diferencia entre ambos paradigmas, recuerda la historia de **Juan y Pedro visitando un zoológico** (y su versión equivalente aprendiendo idiomas):

* **Pedro (Modelo Discriminativo — MD):** cuando ve un león y un elefante, Pedro se fija únicamente en **qué rasgos los diferencian** (trompa larga, melena, color) para poder separarlos si vuelve a ver una foto. No sabría dibujarte un elefante desde cero, pero clasifica con rapidez y precisión. Matemáticamente, un MD estima directamente la **probabilidad condicional $p(Y \mid X)$** o la **frontera de decisión** $f: X \to Y$.
* **Juan (Modelo Generativo — MG):** Juan estudia con todo detalle cómo es cada animal por dentro y por fuera hasta ser capaz de **dibujar un león o un elefante completamente nuevos de memoria**. Cuando le enseñan una foto para clasificarla, compara esa foto con lo que sabe de cómo se generan los leones y los elefantes para decidir a cuál corresponde. Matemáticamente, un MG modela la **distribución conjunta $p(X, Y)$** (o la marginal **$p(X)$** en aprendizaje no supervisado) y, si desea clasificar, aplica el **Teorema de Bayes** para deducir la condicional:

$$p(x, y) = p(y \mid x)\, p(x) = p(x \mid y)\, p(y) \qquad \Longrightarrow \qquad p(y \mid x) = \frac{p(x, y)}{p(x)} = \frac{p(x \mid y)\, p(y)}{p(x)}$$

### 2.2 Comparativa sistemática para preguntas de desarrollo

| Dimensión | Modelos Discriminativos (MD) | Modelos Generativos (MG) |
|---|---|---|
| **Qué estiman** | $p(Y \mid X)$ — **la frontera de decisión** | $p(X, Y)$ o $p(X)$ — **la estructura completa de los datos** |
| **Capacidad de crear datos** | No pueden generar muestras nuevas | **Sí:** muestrean $p_\theta(x)$ y habilitan *inpainting*, *denoising* o *data augmentation* |
| **Clasificación pura** | Suelen ser **más precisos y fáciles de entrenar** (resuelven una tarea más simple sin exigir supuestos rígidos sobre $p(X)$) | Pueden clasificar vía Bayes, pero sufren si fallan sus supuestos de distribución (p. ej. independencia en Naïve Bayes) |
| **Datos faltantes** | Difícil de manejar de manera nativa | **Natural:** basta **marginar** (sumar/integrar) las variables no observadas |
| **Sensibilidad a *outliers*** | **Más robustos** (solo importan los puntos cerca de la frontera) | **Más sensibles** (los valores atípicos distorsionan la densidad estimada) |
| **Coste computacional** | Menor | Mayor |
| **Ejemplos clave** | Regresión Logística, SVM, Perceptrón, MLP, CNN, k-NN, CRF | Naïve Bayes, Redes Bayesianas, HMM, GMM, **VAE**, **GAN**, **Difusión**, LLMs autorregresivos |

### 2.3 Ejemplo numérico oficial (`Modelos Generativos`, pp. 19–20)
Imagina un pequeño conjunto con solo cuatro pares observados: $S = \{(1, 0),\; (1, 0),\; (2, 0),\; (2, 1)\}$.
* Un **modelo generativo** cuenta frecuencias relativas de cada pareja para obtener la **distribución conjunta $p(x, y)$**: $p(1, 0) = \frac{2}{4} = \frac{1}{2}$, $\; p(1, 1) = 0$, $\; p(2, 0) = \frac{1}{4}$ y $p(2, 1) = \frac{1}{4}$ (las cuatro probabilidades suman $1$).
* Un **modelo discriminativo** solo estima la **condicional $p(y \mid x)$**: dado $x = 1$, $p(y=0 \mid x=1) = 1$ y $p(y=1 \mid x=1) = 0$; dado $x = 2$, $p(y=0 \mid x=2) = \frac{1}{2}$ y $p(y=1 \mid x=2) = \frac{1}{2}$.

La conclusión conceptual es inmediata: con $p(x, y)$ siempre podemos recuperar $p(y \mid x)$ por Bayes **y además** sabemos cuán probable es observar $x=1$ o $x=2$ para generar nuevos pares; con $p(y \mid x)$ a solas, esa información se ha perdido para siempre.

---

## 3. Problemas mal planteados (*Ill-posed*) y el reto de la dimensionalidad

Para motivar por qué necesitamos modelos generativos sofisticados, el curso contrapone **Gráficos por Computador frente a Visión Artificial**. Si te entrego una descripción geométrica exacta de una escena (`Cubo(azul, posición, tamaño, luz)`), renderizar la imagen 2D es un problema directo y bien definido (*gráficos*). Pero el camino inverso —mirar una foto de píxeles ruidosos y reconstruir la escena 3D real (*visión*)— es un **problema mal planteado (*ill-posed*)**.

Según el matemático **Jacques Hadamard**, un problema está **bien planteado (*well-posed*)** únicamente si cumple **tres condiciones**: (1) **existencia y unicidad** de la solución, (2) **dependencia continua** respecto a los datos de entrada y (3) **estabilidad** frente a pequeñas perturbaciones. Un problema *ill-posed* viola alguna de ellas —casi siempre la unicidad, como al intentar colorear una fotografía en blanco y negro o rellenar una zona tapada de un rostro, donde existen infinitas soluciones plausibles—. Los modelos generativos son esenciales aquí porque permiten aprender la distribución completa de soluciones realistas.

A esto se suma un **reto dimensional colosal** (`GAN`, pp. 93–95): una simple fotografía de móvil de $700 \times 1400$ píxeles RGB con 256 niveles de intensidad vive en un espacio con $256^{700 \times 1400 \times 3} \approx 10^{8\,000\,000}$ imágenes posibles, una cifra inimaginablemente superior a los $\sim 1{,}5 \times 10^7$ ejemplos de todo ImageNet. ¿Por qué no resulta imposible aprender $p_{\text{data}}$? Porque casi todas esas combinaciones aleatorias son pura estática sin sentido: las imágenes naturales habitan en **variedades (*manifolds*) estructuradas de dimensión mucho menor**. Todo modelo generativo se define tomando **tres decisiones de diseño**: qué familia paramétrica $\mathcal{M}$ representa $p_\theta$, qué divergencia $d(p_{\text{data}}, p_\theta)$ optimiza y qué algoritmo emplea para minimizarla.

---

## 4. Entropía y Divergencia de Kullback-Leibler (KL)

Cuando entrenamos un modelo generativo necesitamos una brújula matemática que nos diga **cuán lejos está nuestra distribución aproximada $Q$ de la distribución verdadera $P$**. Esa brújula es la **Divergencia de Kullback-Leibler (KL)** (también llamada *entropía relativa* o *ganancia de información*).

Partiendo de la **Entropía de Shannon** —que mide la incertidumbre media o sorpresa esperada de una distribución $P$, $H(P) = -\sum_i P(i)\ln P(i)$ en el caso discreto y $H(p) = -\int p(x)\ln p(x)\,dx$ en el continuo—, la **Divergencia KL** mide cuánta **información adicional se pierde** (en **nats** cuando se usa el logaritmo natural $\ln$) al aproximar $P$ mediante $Q$:

$$D_{\mathrm{KL}}(P \,\|\, Q) = \sum_{i} P(i)\ln\frac{P(i)}{Q(i)} \qquad \text{(discreta)}, \qquad D_{\mathrm{KL}}(P \,\|\, Q) = \int_{-\infty}^{\infty} p(x)\ln\frac{p(x)}{q(x)}\,dx \qquad \text{(continua)}$$

Para que esté bien definida, tanto $P$ como $Q$ deben ser distribuciones válidas que sumen o integren $1$, y siempre que $P(i) > 0$ debe cumplirse $Q(i) > 0$ (con el convenio $0 \ln 0 = 0$). Memoriza y entiende bien sus **dos propiedades matemáticas fundamentales**, pregunta fija en exámenes:

1. **No negatividad (Desigualdad de Gibbs / consecuencia de Jensen):** la divergencia KL nunca puede ser negativa, y vale exactamente cero si y solo si ambas distribuciones coinciden:
   $$D_{\mathrm{KL}}(P \,\|\, Q) \ge 0, \qquad D_{\mathrm{KL}}(P \,\|\, Q) = 0 \iff P = Q \text{ en casi todo punto}$$
2. **Asimetría — NO es una distancia (métrica) matemática:** como muestra claramente el panel derecho de la figura inicial ($D_{\mathrm{KL}}(P\|Q) = 1{,}02 \neq D_{\mathrm{KL}}(Q\|P) = 2{,}14$), el orden importa profundamente:
   $$D_{\mathrm{KL}}(P \,\|\, Q) \neq D_{\mathrm{KL}}(Q \,\|\, P)$$
   *¿Por qué ocurre esto intuitivamente?* Porque la fórmula pondera el error logarítmico $\ln\frac{P(x)}{Q(x)}$ multiplicándolo por **$P(x)$**. Por tanto, castiga con enorme severidad que $Q$ se equivoque en eventos que son muy frecuentes bajo la distribución de referencia $P$, pero apenas le importa lo que haga $Q$ en regiones donde $P$ es casi cero (justo como ilustra el ejemplo del filtro de spam en las diapositivas).

La Divergencia KL es un hilo transversal de toda AA2: en **VAE (Módulo 12)** obliga al espacio latente a parecerse a $\mathcal{N}(0, I)$ dentro del ELBO; en **Difusión (Módulo 14)** fundamenta la cota variacional $L_{\text{VLB}}$; y en **clasificación y Transformers (Módulos 02 y 10)** minimizar la entropía cruzada contra una distribución objetivo fija equivale exactamente a minimizar $D_{\mathrm{KL}}(P_{\text{real}} \| P_{\text{modelo}})$.

---

## 5. Mapa de las familias generativas del Bloque 4

| Familia | Cómo genera y aprende | Gran punto fuerte | Principal limitación |
|---|---|---|---|
| **VAE** *(Módulo 12)* | Inferencia variacional + maximización del **ELBO** (latente continuo gaussiano) | Entrenamiento muy estable; espacio latente suave e interpolable | Muestras a menudo ligeramente borrosas |
| **GAN** *(Módulo 13)* | Juego adversarial **minimax** entre Generador $G$ y Discriminador $D$ | Muestras muy nítidas y generación instantánea en 1 paso | Entrenamiento inestable, **colapso de modo**, sin verosimilitud explícita |
| **Flow-based** *(mención)* | Transformaciones **estrictamente invertibles** ($f, f^{-1}$) | Evalúa la verosimilitud exacta | Fuerte restricción arquitectónica por invertibilidad |
| **Difusión (DDPM / LDM)** *(Módulo 14)* | Cadena de Markov fija de ruido + *denoising* aprendido con **U-Net** | **Máxima calidad visual**, entrenamiento estable, **sin colapso de modo** | Lento en píxeles (acelerado con **Difusión Latente / Stable Diffusion**) |

---

## 6. Autoevaluación rápida (estilo desarrollo)

1. Explica mediante la analogía del zoológico y el Teorema de Bayes la diferencia entre **Modelos Discriminativos** y **Modelos Generativos**, comparando capacidad generativa, clasificación pura, manejo de datos faltantes y robustez frente a *outliers*.
2. A partir del conjunto $S = \{(1,0), (1,0), (2,0), (2,1)\}$, calcula $p(x,y)$ y $p(y\mid x)$ y explica qué puede hacer un modelo generativo que un modelo discriminativo no puede.
3. Enuncia las **3 condiciones de Hadamard** de un problema bien planteado y explica por qué el modelado generativo es crucial en problemas *ill-posed* de alta dimensionalidad.
4. Escribe las definiciones discreta y continua de la **Divergencia KL** y explica sus propiedades de **no negatividad** y **asimetría**. ¿Por qué no cumple los axiomas de una métrica matemática?

---

# Módulo 12 · Autoencoders (AE) y Autoencoders Variacionales (VAE)

> **Fuentes integradas:** *Autoencoders 16* (60 págs.), *Autoencoder Variacional 16* (120 págs.) y la ficha terminológica única de la pág. 6 de *Autoencoder Variacional-4* (24 págs.).

---

## 1. El hilo conductor: de comprimir datos a crear datos nuevos

Este módulo cuenta una evolución natural en dos actos que conviene tener cristalina para el examen:

1. **Primer acto — Autoencoders clásicos (AE):** ¿cómo puede una red neuronal aprender representaciones comprimidas y ricas de los datos **sin etiquetas**? Entrenándose para reconstruir su propia entrada a través de un estrecho **cuello de botella (*bottleneck*)**.
2. **Segundo acto — Autoencoders Variacionales (VAE):** ¿por qué un AE clásico **fracasa como modelo generativo**, y qué cambia radicalmente el VAE? Como veremos, un AE determinista agrupa los datos en islas aisladas dejando grandes **huecos vacíos** en su espacio latente: si elegimos un punto al azar dentro de un hueco y se lo damos al decodificador, produce pura basura sin sentido. El **VAE** resuelve el problema convirtiendo el cuello de botella en un **espacio probabilístico continuo**: en vez de mapear cada foto a un punto rígido, la mapea a una **distribución gaussiana** $q_\theta(z \mid x)$ y la empuja hacia $\mathcal{N}(0, I)$ mediante la **Divergencia KL** (maximizando el **ELBO**), consiguiendo un espacio latente suave, sin huecos y perfectamente interpolable.

---

## 2. Autoencoders Clásicos (AE): compresión no lineal sin etiquetas

Observa primero la figura siguiente: a la izquierda se muestra la clásica forma de **reloj de arena** de un autoencoder, y a la derecha las cuatro familias principales diseñadas para obligar a la red a aprender características útiles en lugar de limitarse a copiar la entrada.

![Arquitectura de Autoencoder y variantes principales](../assets/img/12_autoencoder_arquitectura_y_variantes.png)

### 2.1 Arquitectura, hiperparámetros y relación con PCA y JPEG
Un **Autoencoder** es una red *feedforward* de aprendizaje no supervisado (autosupervisado) formada por **tres partes**: el **Codificador (*Encoder*)** $f_\theta(x)$ comprime la entrada $x \in \mathbb{R}^d$ en un vector compacto llamado **código o cuello de botella (*bottleneck*)** $h$; a continuación, el **Decodificador (*Decoder*)** $g_\phi(h)$ intenta reconstruir una aproximación $\hat{x} \approx x$ tan fiel como sea posible.

Al diseñar un AE ajustamos **cuatro hiperparámetros clave**: el **tamaño del código** (cuanto menor, mayor compresión), el **número de capas**, el **número de neuronas por capa** (habitualmente simétrico en reloj de arena, aunque no es obligatorio) y la **función de pérdida de reconstrucción**:
* Si las entradas están normalizadas en **$[0, 1]$** (como intensidades de píxeles), suele usarse **Entropía Cruzada Binaria (BCE)**, que castiga con fuerza las desviaciones cerca de los extremos $0$ y $1$.
* Si las entradas son valores reales sin acotar en $[0, 1]$, se emplea el **Error Cuadrático Medio (MSE)**: $\frac{1}{2}\|x - \hat{x}\|_2^2$.

Dos comparaciones clásicas muy preguntables sitúan exactamente qué es (y qué no es) un autoencoder:
* **Frente a PCA:** si todas las capas del Encoder y del Decoder son estrictamente **lineales**, el autoencoder aprende exactamente el mismo subespacio plano que el Análisis de Componentes Principales (**PCA**). En cuanto introducimos **activaciones no lineales**, el AE supera a PCA porque aprende **variedades (*manifolds*) curvas no lineales**, admite capas convolutivas y escala en profundidad.
* **Frente a compresores generales (JPEG, MP3):** los autoencoders **no** reemplazan a JPEG porque son **específicos del dominio de datos** (*data-specific*: un AE entrenado con fotos de gatos comprimirá fatal un bosque de árboles), son **con pérdidas (*lossy*)** (la reconstrucción es aproximada, nunca exacta bit a bit) y se **aprenden automáticamente desde ejemplos** en lugar de programar algoritmos manuales.

### 2.2 Cómo evitar la función identidad trivial: variantes de Autoencoder
Existe un peligro evidente al entrenar un autoencoder: si el modelo tiene demasiada capacidad, puede hacer «trampa» y aprender simplemente la **función identidad trivial** $g(f(x)) = x$, copiando la entrada sin entender nada de su estructura. Para impedirlo existen cuatro estrategias, resumidas en los cuatro paneles derechos de la figura anterior:

1. **Autoencoder Subcompleto (*Undercomplete*):** impone un **cuello de botella físico** haciendo $\dim(h) < \dim(x)$. La red está forzada a conservar solo las regularidades más importantes; no obstante, si el codificador y el decodificador son demasiado potentes, todavía podrían memorizar un índice arbitrario del dataset.
2. **Autoencoder Sobrecompleto (*Overcomplete*) + Regularización:** permite $\dim(h) \ge \dim(x)$ para obtener representaciones más ricas, pero **exige obligatoriamente una penalización explícita** (de lo contrario aprendería la identidad al instante).
3. **Autoencoder Disperso (*Sparse AE*):** añade a la pérdida de reconstrucción una **penalización L1 sobre el código oculto**: $\mathcal{L}_{\text{sparse}} = \sum_i \frac{1}{2}\|g(f(x_i)) - x_i\|_2^2 + \lambda\|f(x_i)\|_1$. Obliga a que solo se enciendan unas pocas neuronas latentes por cada muestra, logrando representaciones especializadas incluso sin encoger $\dim(h)$ (a cambio de ser sensible a $\lambda$).
4. **Autoencoder de Eliminación de Ruido (*Denoising AE*, DAE):** corrompe deliberadamente la entrada $x_i$ (añadiendo ruido gaussiano o apagando píxeles al azar) para crear $\tilde{x}_i$, pero exige al decodificador reconstruir la **entrada limpia original $x_i$**: $\mathcal{L}_{\text{DAE}} = \sum_i \frac{1}{2}\|g(f(\tilde{x}_i)) - x_i\|_2^2$. Al verse forzado a deshacer el ruido, el modelo aprende a **proyectar puntos perturbados de vuelta sobre la variedad real de los datos**, extrayendo rasgos sumamente robustos.
5. **Autoencoder Convolutivo (CAE) y Profundo (*Deep / Stacked AE*):** el CAE sustituye las capas densas por convoluciones y convoluciones transpuestas para respetar la estructura 2D de imágenes (útil en reconstrucción, coloreado y super-resolución), mientras que los AE profundos apilan varias capas para capturar jerarquías abstractas.

Entre sus aplicaciones prácticas destacan la reducción de dimensionalidad, la limpieza de ruido (*denoising*), la extracción de características y la **detección de anomalías** (si una muestra anómala nunca vista produce un error de reconstrucción muy alto, salta la alarma).

### 2.3 Por qué el AE estándar falla al generar datos nuevos
Imagina que entrenas un AE clásico con imágenes de personas, perros y muebles. Como su única misión es reconstruir sin equivocarse, el codificador empuja cada categoría a **islas o clústeres muy separados** en el espacio latente, dejando enormes **huecos vacíos** entre medias (mira la mitad superior del panel 1 de la figura siguiente). Si ahora queremos usar el decodificador para crear una imagen nueva eligiendo un vector $z$ al azar, lo más probable es que caiga en uno de esos huecos jamás entrenados y genere una imagen absurda e irreal (el famoso ejemplo del «orangután» deforme de las diapositivas). Necesitamos llenar y ordenar ese espacio latente: ahí entra el **VAE**.

---

## 3. Autoencoder Variacional (VAE)

Observa atentamente los tres paneles de la figura siguiente, que condensan el corazón completo del VAE: (1) la transformación del espacio latente discontinuo en una nube continua $\mathcal{N}(0, I)$, (2) la arquitectura probabilística del VAE con su función de pérdida y (3) el truco de la reparametrización que desbloquea Backpropagation.

![AE vs. VAE, Arquitectura y Truco de la Reparametrización](../assets/img/12_ae_vs_vae_latente_y_reparam.png)

### 3.1 De atributos deterministas a distribuciones: la sonrisa de la Mona Lisa
Un autoencoder clásico describe cada atributo latente con un único número fijo (por ejemplo, `sonrisa = 0,7`). Pero muchos atributos reales son inherentemente **ambiguos o continuos** —como ilustra la célebre **sonrisa ambigua de la Mona Lisa**: ¿está sonriendo o está seria?—. El **VAE** propone una idea mucho más natural: en lugar de asignar a cada imagen $x$ un punto fijo, el **Codificador** (llamado también **red de inferencia** o **modelo de reconocimiento**, con parámetros $\theta$ en la notación del profesor) asigna una **distribución de probabilidad gaussiana** $q_\theta(z \mid x) = \mathcal{N}\bigl(\boldsymbol{\mu}(x; \theta),\, \operatorname{diag}(\boldsymbol{\sigma}^2(x; \theta))\bigr)$, devolviendo mediante un tronco neuronal compartido dos vectores: las medias $\boldsymbol{\mu}$ y las desviaciones $\boldsymbol{\sigma}$ (asumiendo matriz de covarianza diagonal para independencia condicional entre dimensiones latentes).

Por su parte, el **Decodificador** (o **red generativa**, con parámetros $\phi$) recibe una muestra $z$ del espacio latente y produce los parámetros de la distribución de salida $p_\phi(x \mid z)$:
* Para **datos binarios** (como MNIST 784D), emite 784 probabilidades de **Bernoulli**, cuya log-verosimilitud negativa equivale a la **entropía cruzada binaria** (medida en *nats*).
* Para **datos continuos con ruido gaussiano** ($x = D(z;\phi) + e$), emite la media de una gaussiana $p_\phi(x \mid z) = \mathcal{N}(x; D(z;\phi), \sigma^2 I)$, cuya log-verosimilitud negativa equivale al **MSE ponderado**.

El modelo generativo completo asume un **prior gaussiano estándar isótropo** $p(z) = \mathcal{N}(\mathbf{0}, I)$ (totalmente simétrico frente a rotaciones y con coordenadas independientes) y asigna una **variable latente local $z_i$ a cada dato $x_i$ sin variables latentes globales**. Este detalle arquitectónico es clave: al ser locales, la función objetivo total se descompone como una suma independiente sobre cada dato, lo que permite entrenar el VAE de forma escalable mediante **SGD y mini-lotes**.

### 3.2 Por qué Bayes es intratable y cómo nace el ELBO
Idealmente, para inferir qué código latente $z$ generó una imagen $x$, aplicaríamos el Teorema de Bayes:

$$p(z \mid x) = \frac{p(x \mid z)p(z)}{p(x)}, \qquad \text{donde} \quad p(x) = \int p(x \mid z)p(z)\,dz$$

Sin embargo, como señala **David Blei et al. (2018)** (referencia citada en las diapositivas), esa integral del denominador $p(x)$ es **doblemente intratable**: no tiene solución analítica en forma cerrada y calcularla numéricamente exige un coste exponencial en la dimensión latente.

La **Inferencia Variacional** rodea este muro aproximando el posterior verdadero intratable $p(z \mid x)$ mediante nuestra gaussiana manejable del encoder $q_\theta(z \mid x)$, buscando minimizar $D_{\mathrm{KL}}\bigl(q_\theta(z \mid x) \,\|\, p(z \mid x)\bigr)$. Desarrollando esa divergencia KL y sustituyendo el Teorema de Bayes se llega a la **identidad fundamental del VAE**:

$$\log p(x) = \underbrace{\mathbb{E}_{z \sim q_\theta(z \mid x)}\!\left[\log p_\phi(x \mid z)\right] - D_{\mathrm{KL}}\!\left(q_\theta(z \mid x) \,\|\, p(z)\right)}_{\mathrm{ELBO}(\theta, \phi)} + \underbrace{D_{\mathrm{KL}}\!\left(q_\theta(z \mid x) \,\|\, p(z \mid x)\right)}_{\ge 0}$$

Mira qué elegante es esta igualdad: como la divergencia KL final es siempre mayor o igual que cero, el **ELBO (*Evidence Lower Bound*)** es siempre una **cota inferior de la log-verosimilitud $\log p(x)$**, y además **maximizar el ELBO logra dos objetivos a la vez**: acerca nuestro encoder $q_\theta(z \mid x)$ al posterior verdadero intratable y maximiza la verosimilitud de los datos reales. En el entrenamiento minimizamos el negativo del ELBO (`optimizador.minimize(-elbo)`), obteniendo la **pérdida por dato $x_i$** formada por dos términos opuestos:

$$l_i(\theta, \phi) = -\mathrm{ELBO}_i(\theta, \phi) = \underbrace{-\mathbb{E}_{z \sim q_\theta(z \mid x_i)}\!\left[\log p_\phi(x_i \mid z)\right]}_{\text{1. Error de reconstrucción (BCE o MSE)}} + \underbrace{D_{\mathrm{KL}}\!\left(q_\theta(z \mid x_i) \,\|\, \mathcal{N}(\mathbf{0}, I)\right)}_{\text{2. Regularización del espacio latente}}$$

### 3.3 El tira y afloja entre Reconstrucción y KL (y $\beta$-VAE)
Una enorme ventaja de usar gaussianas es que el segundo término (la divergencia KL contra $\mathcal{N}(\mathbf{0}, I)$) **no requiere aproximación ni muestreo**, pues tiene una **fórmula analítica cerrada exacta**. Para el caso diagonal estándar con dimensión latente $d_z$:

$$D_{\mathrm{KL}}\!\bigl(\mathcal{N}(\boldsymbol{\mu}, \operatorname{diag}(\boldsymbol{\sigma}^2)) \,\|\, \mathcal{N}(\mathbf{0}, I)\bigr) = \frac{1}{2}\sum_{j=1}^{d_z}\left(\sigma_j^2 + \mu_j^2 - 1 - \log\sigma_j^2\right)$$

*(Nota: la expresión matricial general con traza y determinante, $\frac{1}{2}(\operatorname{tr}(\Sigma) + \boldsymbol{\mu}^T\boldsymbol{\mu} - d_z - \log\lvert\Sigma\rvert)$, figura también en el [Formulario Maestro](../repaso-examen/formulario-maestro.md)).*

Para entender por qué el VAE necesita **ambos términos a la vez** (experimento clásico sobre MNIST en 2D), analiza los dos extremos:
* **Si entrenamos solo con reconstrucción (sin KL):** el encoder hace **«trampa»** encogiendo las varianzas hasta $\sigma \to 0$ (colapsando las nubes en puntos rígidos, idéntico a un AE determinista) y separando las clases en islas con huecos vacíos donde no se puede muestrear. *(Añadir una penalización determinista L2 tampoco resuelve esto porque no modela incertidumbre ni garantiza que el espacio siga una distribución $\mathcal{N}(0, I)$).*
* **Si entrenamos solo con KL (sin reconstrucción):** todas las imágenes del dataset colapsan exactamente sobre $\mathcal{N}(0, I)$, mezclando todos los dígitos unos encima de otros y destruyendo por completo la información de entrada.
* **Con ambos términos en equilibrio:** la reconstrucción obliga a mantener regiones distinguibles para cada dato, mientras que la KL atrae todas las nubes hacia el origen con varianza suficiente para que **se solapen suavemente y cierren los huecos** (mitad inferior del panel 1 de la figura). Al terminar el entrenamiento, basta muestrear un punto $z \sim \mathcal{N}(0, I)$ y pasarlo por el Decoder para generar dígitos o rostros completamente nuevos, e incluso recorrer el espacio latente logrando transiciones continuas y suaves.

Si además multiplicamos la KL por un coeficiente **$\beta > 1$** obtenemos el **$\beta$-VAE (*Disentangled VAE*)**: $\mathcal{L}_{\beta\text{-VAE}} = \mathcal{L}_{\text{rec}} + \beta \cdot D_{\mathrm{KL}}$. Penalizar con mayor fuerza la KL junto con la covarianza diagonal empuja a cada coordenada latente a especializarse en un único factor independiente y **desenredado** (una coordenada controla la sonrisa, otra las gafas, otra el ángulo de la cara), sacrificando a cambio algo de nitidez en la reconstrucción.

### 3.4 El Truco de la Reparametrización (*Reparameterization Trick*)
Al intentar entrenar esta arquitectura surge un bloqueo crítico mostrado en el panel derecho de la figura: para pasar del encoder al decoder debemos **muestrear** $z \sim \mathcal{N}(\boldsymbol{\mu}, \boldsymbol{\sigma}^2)$. Pero un nodo de muestreo aleatorio **no es diferenciable respecto a $\boldsymbol{\mu}$ y $\boldsymbol{\sigma}$**: Backpropagation choca contra ese bloque estocástico y **no puede actualizar los pesos del encoder**.

La solución —el **truco de la reparametrización**— es una de las ideas más limpias del Deep Learning: **sacamos la aleatoriedad fuera del camino de los gradientes** generando un ruido auxiliar estándar totalmente independiente $\boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, I)$, y construimos $z$ mediante una operación determinista y perfectamente diferenciable:

$$\mathbf{z} = \boldsymbol{\mu} + \boldsymbol{\sigma} \odot \boldsymbol{\epsilon}, \qquad \boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, I)$$

La variable resultante $\mathbf{z}$ tiene **exactamente la misma distribución** $\mathcal{N}(\boldsymbol{\mu}, \operatorname{diag}(\boldsymbol{\sigma}^2))$, pero ahora los gradientes atraviesan el nodo limpiamente gracias a $\frac{\partial z_j}{\partial \mu_j} = 1$ y $\frac{\partial z_j}{\partial \sigma_j} = \epsilon_j$. Como detalle práctico final, para garantizar que la desviación estándar sea siempre estrictamente positiva, el encoder predice en realidad **$\log\sigma$** (o $\log\sigma^2$) y aplica la función exponencial antes de reparametrizar.

---

## 4. ⚠️ Alertas de examen y erratas de las diapositivas

* **Errata de paréntesis en la KL matricial (`VAE 16`, pp. 111–112):** la diapositiva imprime `tr(Σ) + μ^T(μ - d - log|Σ|)`, lo cual es dimensionalmente imposible. La expresión correcta es **$\frac{1}{2}\bigl(\operatorname{tr}(\Sigma) + \boldsymbol{\mu}^T\boldsymbol{\mu} - d_z - \log\lvert\Sigma\rvert\bigr)$**; además distingue siempre $d_z$ (dimensión latente) de $d_x$ (dimensión de entrada).
* **Errata de signo en pérdida (`VAE 16`, p. 109):** la caja verde pone un signo `-` delante del término cuadrático de reconstrucción en vez de **`+`** (corregido en pp. 110–112).
* **Confusión $\sigma$ frente a $\sigma^2$ (`VAE 16`, pp. 22, 37, 70, 73):** en pp. 22 y 37 ambas salidas del encoder salen rotuladas como $\mu(x)$ (la segunda es $\sigma(x)$), y p. 73 dice «exponenciar $\log\sigma$ para obtener la varianza» (en rigor $\exp(\log\sigma) = \sigma$, desviación estándar; $\sigma^2 = \exp(\log\sigma^2)$).
* **Erratas en `Autoencoders 16`:** en p. 52 (Denoising AE) un párrafo dice «entre salida y entrada corrupta», pero se compara contra la **entrada limpia $x_i$** (correcto en la fórmula de p. 53); en p. 55 (*overcomplete*) contradice su propia figura diciendo que no hay más dimensiones en medio ($\dim(h) > \dim(x)$).
* **Notación $\theta / \phi$:** recuerda que las diapositivas del curso asignan $\theta$ al encoder y $\phi$ al decoder (al revés que Kingma & Welling 2013); indícalo brevemente al escribir las fórmulas en el examen.

---

## 5. Autoevaluación rápida (estilo desarrollo)

1. Compara un **Autoencoder** con **PCA** y con algoritmos de compresión general (JPEG/MP3), y explica cómo evitan aprender la función identidad los modelos **Undercomplete**, **Sparse AE** y **Denoising AE**.
2. Explica con claridad **por qué un Autoencoder clásico falla como modelo generativo** y cómo soluciona ese defecto el **VAE**.
3. Partiendo del Teorema de Bayes, explica por qué $p(z\mid x)$ es **intratable** (Blei 2018), cómo se obtiene el **ELBO** y por qué la existencia de **variables latentes locales** permite entrenar con SGD.
4. Analiza el **compromiso entre reconstrucción y Divergencia KL** (qué sucede si eliminamos uno u otro término), escribe la forma cerrada de la KL diagonal y explica el papel de $\beta > 1$ en **$\beta$-VAE**.
5. Explica por qué Backpropagation queda bloqueado al muestrear $z$ directamente en un VAE y cómo lo desbloquea el **truco de la reparametrización** (incluyendo el uso de $\log\sigma$).

---

# Módulo 13 · Redes Generativas Adversarias (GAN) y Convolución Transpuesta

> **Fuente integrada:** *Redes Generativas Adversarias — GAN tema 13-13-2* (99 págs.).

---

## 1. La analogía del falsificador y el perito de arte

Mientras los Autoencoders Variacionales aprenden a generar intentando maximizar explícitamente una cota de la verosimilitud (ELBO), **Ian Goodfellow y sus colaboradores (2014)** propusieron una alternativa radicalmente distinta que prescinde por completo de estimar densidades explícitas: las **Redes Generativas Adversarias (GAN)**. Su idea consiste en enfrentar a **dos redes neuronales en un juego competitivo de suma cero** donde el progreso de una obliga a mejorar a la otra.

La metáfora clásica de las diapositivas lo hace inolvidable: piensa en un **falsificador de cuadros de Vermeer** compitiendo contra un **perito tasador de arte**:

* **El Generador ($G_\alpha$, «el falsificador»):** recibe un vector de ruido aleatorio $\mathbf{z}$ sacado de una distribución simple (como $\mathcal{N}(\mathbf{0}, I)$ o $U(-1, 1)$, típicamente de dimensión 100) y lo transforma en una imagen sintética $\tilde{\mathbf{x}} = G_\alpha(\mathbf{z})$ con el mismo formato que las imágenes reales ($h \times w \times c$). Un detalle fascinante es que **$G$ jamás ve las imágenes reales directamente**: solo aprende a pintar mejor a partir de la señal de corrección (los gradientes) que le devuelve el perito al descubrir sus fallos.
* **El Discriminador ($D_\theta$, «el perito tasador»):** es un clasificador binario con salida **sigmoide** $D_\theta(\mathbf{x}) \in [0, 1]$ que recibe mezcladas fotografías reales $\mathbf{x} \sim p_{\text{data}}$ y falsificaciones $G_\alpha(\mathbf{z})$, y estima la probabilidad de que cada una sea auténtica (`1` = real, `0` = falsa).

Al comienzo el falsificador produce manchas aleatorias y el perito las descarta al instante. Pero en cada ronda el perito afina su ojo detectando defectos sutiles y el falsificador corrige sus pinceladas para engañarlo. Si el juego alcanzara el **equilibrio teórico ideal**, las falsificaciones serían indistinguibles de la realidad ($p_g = p_{\text{data}}$) y el mejor perito del mundo solo podría acertar lanzando una moneda al aire: **$D^*(\mathbf{x}) = 0{,}5$**.

---

## 2. El juego Minimax, la pérdida no saturante y el bucle de entrenamiento

Observa los dos paneles de la figura siguiente: a la izquierda se traza el flujo completo de una GAN junto con su objetivo minimax; a la derecha veremos la demostración gráfica de por qué optimizar un juego de dos jugadores es muchísimo más inestable que entrenar una red convencional.

![Arquitectura GAN Minimax y contraejemplo de Nash V=xy](../assets/img/13_gan_minimax_y_nash.png)

### 2.1 Traducción de la función Minimax a palabras claras
Goodfellow formalizó la competición entre $D$ y $G$ mediante la siguiente **función de valor Minimax**:

$$\min_{G} \max_{D} V(D, G) = \mathbb{E}_{\mathbf{x} \sim p_{\text{data}}(\mathbf{x})}\bigl[\log D(\mathbf{x})\bigr] + \mathbb{E}_{\mathbf{z} \sim p_{\mathbf{z}}(\mathbf{z})}\bigl[\log\bigl(1 - D(G(\mathbf{z}))\bigr)\bigr]$$

Leamos ambos sumandos en español llano para no memorizar símbolos vacíos:
* **Qué quiere el Discriminador $D$ (maximizar la suma completa):**
  * En el primer término llegan **imágenes reales $\mathbf{x}$**: $D$ quiere responder $D(\mathbf{x}) \to 1$, lo que hace $\log(1) = 0$ (máximo posible; si se equivoca respondiendo $0{,}2$, el logaritmo se vuelve muy negativo).
  * En el segundo término llegan **imágenes falsas $G(\mathbf{z})$**: $D$ quiere responder $D(G(\mathbf{z})) \to 0$, de modo que $1 - D(G(\mathbf{z})) \to 1$ y $\log(1) = 0$ (si se deja engañar respondiendo $0{,}99$, $\log(0{,}01)$ lo castiga severamente).
* **Qué quiere el Generador $G$ (engañar a $D$):** solo interviene en el segundo término. En la fórmula minimax estricta intentaría **minimizar $\log(1 - D(G(\mathbf{z})))$**. Sin embargo, esto provoca un problema práctico grave al inicio del entrenamiento: como $G$ todavía genera malas imágenes, $D$ las detecta fácilmente dando $D(G(\mathbf{z})) \approx 0$, y cerca de $0$ la curva $\log(1 - u)$ es casi plana, lo que **anula el gradiente y paraliza el aprendizaje de $G$**.
  * **Solución práctica (pérdida no saturante):** en vez de minimizar $\log(1 - D(G(\mathbf{z})))$, **$G$ maximiza $\log D(G(\mathbf{z}))$**. Mantiene exactamente el mismo punto óptimo ($D(G(\mathbf{z})) \to 1$), pero ofrece gradientes muy fuertes precisamente cuando $G$ todavía es malo y más necesita aprender.

### 2.2 Cómo se entrena paso a paso por mini-lotes
A diferencia de las redes convencionales, en una GAN la pérdida de cada jugador depende de los pesos de **ambas** redes, pero cada una solo puede actualizar sus propios parámetros. El bucle de entrenamiento combina dos pasos:
1. **Entrenar a $D$ (con $G$ congelado):** tomamos un mini-lote de datos reales (etiqueta `1`) y generamos un mini-lote de falsificaciones $G(\mathbf{z})$ (etiqueta `0`), evaluamos ambos en $D$ y actualizamos **únicamente los pesos $\theta$ de $D$** para maximizar su acierto.
2. **Entrenar a $G$ (con $D$ congelado):** muestreamos nuevo ruido $\mathbf{z}$, generamos imágenes $G(\mathbf{z})$, las pasamos por $D$ pidiendo la etiqueta «real» (`1`) y retropropagamos el gradiente a través de $D$ hacia atrás **actualizando únicamente los pesos $\alpha$ de $G$**.

Esta actualización puede hacerse de forma **alternada** (primero se actualiza un jugador y con sus nuevos pesos se actualiza el otro) o **simultánea** (se calculan ambos gradientes en el mismo punto y se aplican a la vez).

---

## 3. Equilibrio de Nash, contraejemplo $V = xy$ y los 5 problemas de las GAN

### 3.1 Por qué SGD no garantiza converger en una GAN
Cuando entrenamos un MLP o una CNN, minimizamos una única función de pérdida: con una tasa de aprendizaje razonable, el descenso por gradiente garantiza bajar hacia un mínimo. Una GAN, en cambio, es un **juego no cooperativo de dos jugadores** cuyo objetivo no es un mínimo, sino un **Equilibrio de Nash**: un estado donde a ninguno de los dos jugadores le compensa cambiar unilateralmente su estrategia dada la del rival.

Las diapositivas demuestran de manera brillante y elemental por qué el descenso/ascenso por gradiente falla en juegos minimax mediante el **contraejemplo $V(x, y) = xy$** (panel derecho de la figura), donde el jugador $A$ controla $x$ intentando **maximizar** $xy$ y el jugador $B$ controla $y$ intentando **minimizar** $xy$:
* Su único **Equilibrio de Nash** es el origen $(x^*, y^*) = (0, 0)$.
* Si aplicamos gradiente simultáneo con paso $\alpha > 0$, las reglas de actualización son:
  $$\Delta x = +\alpha \frac{\partial(xy)}{\partial x} = +\alpha y, \qquad \Delta y = -\alpha \frac{\partial(xy)}{\partial y} = -\alpha x$$
* **Resultado sorprendente:** en vez de acercarse a $(0, 0)$, ambos parámetros empiezan a girar persiguiéndose uno al otro en una **oscilación de amplitud creciente que diverge** (cuanto mayor es $\alpha$, antes explota), como muestra la curva azul y naranja de la figura. Esto explica de raíz la famosa inestabilidad de las GAN.

### 3.2 Los cinco grandes problemas prácticos de las GAN
En cualquier pregunta de examen sobre las dificultades de entrenar GANs conviene enumerar y explicar estos cinco fallos:
1. **No-convergencia:** los parámetros de $G$ y $D$ oscilan indefinidamente sin estabilizarse jamás.
2. **Colapso de modo (*Mode Collapse*):** es el defecto más icónico de las GAN. Las distribuciones reales tienen múltiples modos (por ejemplo, MNIST tiene 10 modos correspondientes a los dígitos del `0` al `9`), pero el generador descubre un único tipo de imagen que engaña bien al discriminador y **colapsa produciendo siempre la misma clase de salida** con nula variedad (en el ejemplo de las diapositivas, tras 50k–100k iteraciones la red genera prácticamente solo el dígito **`6`**).
3. **Gradiente desvanecido / disminuido:** si el discriminador aprende demasiado rápido y distingue reales de falsas con confianza perfecta, deja de devolver señales útiles y el generador se bloquea sin saber cómo mejorar.
4. **Sobreajuste por desequilibrio:** si una red supera ampliamente en capacidad o pasos de entrenamiento a la otra, el juego se rompe.
5. **Alta sensibilidad a hiperparámetros:** exigen ajustes finos y numerosos trucos arquitectónicos para estabilizarse.

---

## 4. Patrón convolucional (DCGAN) y Convolución Transpuesta

### 4.1 Cómo se construyen $D$ y $G$ para imágenes
Para generar fotografías (por ejemplo de $32 \times 32 \times 3$), las GAN modernas utilizan arquitecturas convolutivas asimétricas (patrón tipo DCGAN):
* El **Discriminador $D$** es una CNN reductora clásica que va achicando la imagen mediante convoluciones con **stride 2**, **BatchNorm** (omitido en la primera capa) y **LeakyReLU** ($32^2 \to 16^2 \to 8^2 \to 4^2$), rematada por `Flatten → Dense(1) → Sigmoid` (en la variante Keras del curso también se usa Dropout).
* El **Generador $G$** recorre el camino inverso: proyecta el vector de ruido $\mathbf{z}$ (dim. 100) a un bloque compacto `4×4×512` y lo expande progresivamente hasta `32×32×3` usando **capas convolutivas transpuestas**, BatchNorm, ReLU y una activación final **$\tanh$**. Además de crear imágenes desde ruido, esta arquitectura se aplica con éxito a la **reconstrucción o *inpainting* de imágenes** tapadas combinando una pérdida de reconstrucción con la pérdida adversarial para rellenar los huecos con texturas nítidas y creíbles.

### 4.2 La Capa Convolutiva Transpuesta (*ConvTranspose2d*)

![Capa Convolutiva Transpuesta paso a paso](../assets/img/13_convolucion_transpuesta.png)

Si una convolución normal reduce el tamaño espacial de una imagen para extraer rasgos, el Generador necesita la operación contraria: **sobremuestreo (*upsampling*) aprendible** para pasar de un vector pequeño a una imagen grande. Para ello se utiliza la **Convolución Transpuesta (*Transposed Convolution*)**, ilustrada paso a paso en la figura anterior.

> **Matiz clave de examen — NO la confundas con «deconvolución»:** una *deconvolución* matemática exacta intenta recuperar los **valores numéricos originales** que había antes de aplicar una convolución; la **convolución transpuesta NO invierte los valores**, sino que únicamente invierte la transformación de **dimensiones espaciales**, multiplicando cada píxel de entrada por el kernel completo $K$ y sumando las ventanas resultantes en sus posiciones desplazadas (como muestra el ejemplo `2×2 → 3×3` de la figura, donde el píxel central `16` suma las cuatro contribuciones solapadas $0\cdot 3 + 1\cdot 2 + 2\cdot 1 + 3\cdot 4$).

Para una entrada de tamaño $I_h \times I_w$, kernel $K_h \times K_w$, paso $(s_h, s_w)$ y relleno $p$, la **fórmula exacta de las dimensiones de salida** es:

$$O_h = (I_h - 1)\cdot s_h + K_h - 2p, \qquad O_w = (I_w - 1)\cdot s_w + K_w - 2p$$

Comprobemos los **tres casos oficiales de las diapositivas**:
1. **PyTorch (`s=1, p=0`):** entrada $2 \times 2$ `[[0,1],[2,3]]` con kernel $2 \times 2$ `[[4,1],[2,3]]` $\implies O = (2 - 1)\cdot 1 + 2 = 3 \implies$ salida $3 \times 3$ `[[0,4,1],[8,16,6],[4,12,9]]`.
2. **Paso 2 sin solapamiento (`s=2, p=0`):** entrada $2 \times 2$ `[[0,1],[2,3]]` con kernel $2 \times 2$ `[[1,4],[2,3]]` $\implies O = (2 - 1)\cdot 2 + 2 = 4 \implies$ salida $4 \times 4$ formada por los cuatro bloques escalados yuxtapuestos.
3. **TensorFlow / Keras sobre entrada $4 \times 4 \times 3$ con kernel $3 \times 3$ y stride $2$:** con `padding='valid'` ($p=0$) produce $O = (4-1)\cdot 2 + 3 = \mathbf{9 \times 9}$; con `padding='same'` duplica limpiamente las dimensiones a $O = I \cdot s = \mathbf{8 \times 8}$.

---

## 5. ⚠️ Alertas de examen y erratas de las diapositivas

* **Equilibrio óptimo (`GAN tema 13`, p. 31):** la diapositiva escribe erróneamente $p(x) = \hat{p}(x) = 0{,}5$. Las densidades de probabilidad no valen $0{,}5$: en el equilibrio óptimo coinciden las distribuciones (**$p_g(\mathbf{x}) = p_{\text{data}}(\mathbf{x})$**) y lo que vale exactamente $0{,}5$ es la salida del discriminador (**$D^*(\mathbf{x}) = 0{,}5$**).
* **Etiquetas del entrenamiento de $D$ (pp. 30 y 35):** la p. 30 invierte verbalmente el objetivo de $D$, y la p. 35 etiqueta el primer término como `D training` y el segundo como `G training`. Recuerda siempre que **$D$ se entrena maximizando la suma de AMBOS términos** (reales y falsas), mientras $G$ actúa únicamente sobre el segundo.
* **Logaritmos y erratas menores (pp. 46–47 y 60):** los ejemplos numéricos usan $\log_{10}$ en vez de $\ln$, p. 47 escribe «imágenes reales» donde quiere decir «imágenes falsas», y la fórmula de $O_w$ en p. 60 tiene el typo `K_h` en lugar de `K_w` (corregido arriba).
* **Alcance real del curso:** las diapositivas no desarrollan matemáticamente WGAN, cGAN, CycleGAN, StyleGAN ni métricas IS/FID; concentra tu preparación en Goodfellow (2014), equilibrio de Nash ($V = xy$), los 5 problemas, diseño convolucional y `ConvTranspose2d`.

---

## 6. Autoevaluación rápida (estilo desarrollo)

1. Explica con la analogía del falsificador y el perito cómo funciona una **GAN**, traduce a palabras los dos términos de la función **minimax $V(D, G)$**, indica cuál es el equilibrio óptimo y justifica por qué en la práctica $G$ maximiza **$\log D(G(\mathbf{z}))$**.
2. Explica por qué el descenso por gradiente estándar no garantiza alcanzar un **Equilibrio de Nash**, demostrándolo con el contraejemplo **$V(x, y) = xy$**.
3. Enumera y desarrolla los **5 problemas fundamentales** de las GAN, detallando especialmente qué es el **colapso de modo (*mode collapse*)**.
4. Diferencia **convolución transpuesta** y **deconvolución**, escribe su fórmula de salida y calcula paso a paso la salida para entrada `[[0,1],[2,3]]` con kernel `[[4,1],[2,3]]`, $s=1, p=0$.

---

# Módulo 14 · Modelos de Difusión (DDPM) y Difusión Latente (Stable Diffusion)

> **Fuente integrada:** *Modelos de difusión 6* (45 págs.).

---

## 1. De la física de la difusión a la generación fotorrealista

Imagina que dejas caer una gota de tinta azul en un vaso de agua transparente: paso a paso, las moléculas se dispersan hasta que todo el vaso se convierte en un líquido uniforme y desordenado. Inspirados directamente en la **termodinámica de no equilibrio** (hitos fundacionales: **DPM** de Sohl-Dickstein et al. 2015, **NCSN** de Song & Ermon 2019 y **DDPM** de **Ho, Jain y Abbeel 2020**), los **Modelos de Difusión** aplican exactamente esa idea a las imágenes mediante una **Cadena de Markov** en dos direcciones simétricas:

1. **Proceso directo (*forward*) — FIJO (sin pesos entrenables):** toma una fotografía real $\mathbf{x}_0$ y la corrompe muy poco a poco añadiendo pequeñas dosis de ruido gaussiano a lo largo de $T$ pasos (típicamente $T = 1000$) hasta borrar por completo su contenido y convertirla en ruido puro isotrópico $\mathbf{x}_T \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$.
2. **Proceso inverso (*reverse*) — APRENDIDO (red neuronal U-Net):** entrena una red neuronal para hacer la película al revés: partiendo de puro ruido aleatorio $\mathbf{x}_T$, aprende a predecir y restar el ruido paso tras paso hasta esculpir una fotografía completamente nueva y fotorrealista $\mathbf{x}_0$.

### Por qué los Modelos de Difusión lideran hoy la generación visual
En una pregunta de comparación entre familias generativas, destaca cómo DDPM supera las debilidades clave de sus predecesores:
* **Frente a los VAE:** el codificador hacia el espacio ruidoso es **fijo** (no hay que entrenarlo), la variable latente conserva la **misma alta dimensionalidad** que la imagen original en DDPM y las muestras resultantes son enormemente más nítidas.
* **Frente a las GAN:** su entrenamiento se reduce a una regresión MSE muy estable (predecir ruido), evitando las oscilaciones minimax y **eliminando por completo el colapso de modo**.
* **Frente a los *Flow-based models*:** no impone la rígida restricción arquitectónica de utilizar capas estrictamente invertibles ($f, f^{-1}$).
* **Su gran punto débil original:** ejecutar $T = 1000$ pasos secuenciales de limpieza directamente sobre imágenes de alta resolución en espacio de píxeles resulta **muy lento y costoso**, problema que revolucionaron los **Modelos de Difusión Latente (*Stable Diffusion*, Rombach et al. 2022)**.

---

## 2. Cómo funciona DDPM paso a paso (Ho et al., 2020)

Observa la figura siguiente para tener ante los ojos el panorama completo: la mitad superior esquematiza la cadena directa e inversa de DDPM junto con el salto en un solo paso que acelera el entrenamiento, y la mitad inferior muestra cómo *Stable Diffusion* traslada todo ese mecanismo a un espacio latente compacto con condicionamiento multimodal.

![Difusión DDPM y Difusión Latente / Stable Diffusion](../assets/img/14_difusion_ddpm_y_ldm.png)

### 2.1 El proceso directo (*forward*) y el salto mágico en 1 paso
En el proceso directo definimos un **plan de varianza (*variance schedule*)** estrictamente creciente de pequeños pasos de ruido $0 < \beta_1 < \beta_2 < \dots < \beta_T < 1$. Gracias a la **propiedad de Markov** (el estado $\mathbf{x}_t$ solo depende del estado inmediatamente anterior $\mathbf{x}_{t-1}$), en cada paso encogemos ligeramente la imagen anterior y sumamos ruido gaussiano:

$$q(\mathbf{x}_t \mid \mathbf{x}_{t-1}) = \mathcal{N}\!\left(\mathbf{x}_t;\; \sqrt{1 - \beta_t}\,\mathbf{x}_{t-1},\; \beta_t \mathbf{I}\right)$$

Si durante el entrenamiento tuviéramos que simular 700 pasos secuenciales cada vez que queremos fabricar una imagen ruidosa $\mathbf{x}_{700}$, entrenar sería eterno. Afortunadamente, definiendo $\alpha_t = 1 - \beta_t$ (la fracción de señal conservada en el paso $t$) y su producto acumulado $\bar{\alpha}_t = \prod_{i=1}^{t} \alpha_i$ (estrictamente decreciente hacia $0$), al aplicar reiteradamente el **truco de reparametrización** y la propiedad de suma de gaussianas independientes surge una **fórmula cerrada en un solo paso** (flecha morada superior en la figura):

$$\mathbf{x}_t = \sqrt{\bar{\alpha}_t}\,\mathbf{x}_0 + \sqrt{1 - \bar{\alpha}_t}\,\boldsymbol{\epsilon}, \qquad \boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$$

*Traducción a palabras:* podemos saltar directamente desde la imagen limpia $\mathbf{x}_0$ hasta cualquier instante de ruido $t$ mezclando una proporción $\sqrt{\bar{\alpha}_t}$ de la imagen real con una proporción $\sqrt{1 - \bar{\alpha}_t}$ de ruido gaussiano puro $\boldsymbol{\epsilon}$. Cuando $t$ es pequeño, $\bar{\alpha}_t \approx 1$ y la foto está casi intacta; cuando $t \to T$, $\bar{\alpha}_T \to 0$ y la foto se ha disuelto completamente en ruido puro $\mathcal{N}(\mathbf{0}, \mathbf{I})$.

### 2.2 El proceso inverso (*reverse*): por qué basta con predecir el ruido
Invertir directamente la cadena calculando $q(\mathbf{x}_{t-1} \mid \mathbf{x}_t)$ es **intratable**, porque requeriría conocer la distribución completa de todas las imágenes del mundo. Sin embargo, si los pasos de ruido $\beta_t$ son **suficientemente pequeños**, la física demuestra que cada pequeño paso hacia atrás también sigue una distribución gaussiana. Por eso lo aproximamos con una red neuronal $p_\theta(\mathbf{x}_{t-1} \mid \mathbf{x}_t) = \mathcal{N}\bigl(\boldsymbol{\mu}_\theta(\mathbf{x}_t, t),\, \boldsymbol{\Sigma}_\theta(\mathbf{x}_t, t)\bigr)$.

¿Cómo entrenamos esa red si $q(\mathbf{x}_{t-1} \mid \mathbf{x}_t)$ es intratable? Aquí entra una clave matemática bellísima: **aunque $q(\mathbf{x}_{t-1} \mid \mathbf{x}_t)$ es intratable, si condicionamos además en la imagen original limpia $\mathbf{x}_0$** (que **sí** conocemos durante el entrenamiento), aplicando Bayes el posterior $q(\mathbf{x}_{t-1} \mid \mathbf{x}_t, \mathbf{x}_0)$ se vuelve **exactamente tratable en forma cerrada**, con varianza $\tilde{\beta}_t = \frac{1 - \bar{\alpha}_{t-1}}{1 - \bar{\alpha}_t}\beta_t$ y una media $\tilde{\boldsymbol{\mu}}_t$ que —al sustituir $\mathbf{x}_0$ mediante la fórmula del salto directo— queda expresada únicamente en función de la entrada actual $\mathbf{x}_t$ y del ruido $\boldsymbol{\epsilon}_t$ añadido:

$$\tilde{\boldsymbol{\mu}}_t = \frac{1}{\sqrt{\alpha_t}}\left(\mathbf{x}_t - \frac{1 - \alpha_t}{\sqrt{1 - \bar{\alpha}_t}}\,\boldsymbol{\epsilon}_t\right)$$

**Consecuencia práctica brillante:** puesto que $\mathbf{x}_t$ ya nos viene dado, aprender la media inversa $\boldsymbol{\mu}_\theta(\mathbf{x}_t, t)$ equivale sencillamente a entrenar una red neuronal $\boldsymbol{\epsilon}_\theta(\mathbf{x}_t, t)$ que mire la imagen ruidosa y el paso $t$, y **adivine exactamente qué ruido $\boldsymbol{\epsilon}$ se había añadido**. Al igual que el ELBO en los VAE, la teoría variacional construye una cota superior $L_{\text{VLB}}$ sobre $-\mathbb{E}[\log p_\theta(\mathbf{x}_0)]$, pero Ho et al. (2020) demostraron que en la práctica basta con minimizar el error cuadrático simple del ruido predicho!

### 2.3 Los algoritmos de Entrenamiento y Muestreo (y el *manifold* natural)
* **Entrenamiento DDPM (muy rápido y simple):** (1) elegimos una imagen real $\mathbf{x}_0$; (2) sorteamos un paso temporal al azar $t \in \{1, \dots, T\}$ (codificado mediante un *time step embedding*); (3) sorteamos ruido $\boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ y fabricamos $\mathbf{x}_t$ en un solo paso; (4) pasamos $(\mathbf{x}_t, t)$ por nuestra **U-Net** $\boldsymbol{\epsilon}_\theta$ y actualizamos los pesos mediante **descenso de gradiente** (con signo **menos**):
  $$\boldsymbol{\theta} \leftarrow \boldsymbol{\theta} - \eta \nabla_{\boldsymbol{\theta}}\,\bigl\|\boldsymbol{\epsilon} - \boldsymbol{\epsilon}_\theta(\mathbf{x}_t, t)\bigr\|_2^2$$
* **Generación o Muestreo (*Sampling*):** partimos de ruido puro $\mathbf{x}_T \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ y recorremos hacia atrás todos los pasos $t = T, T-1, \dots, 1$, restando en cada paso la fracción de ruido predicho por la red y añadiendo una pizca de aleatoriedad $\sigma_t \mathbf{z}$ (excepto en el último paso $t = 1$, donde $\mathbf{z} = \mathbf{0}$):
  $$\mathbf{x}_{t-1} = \frac{1}{\sqrt{\alpha_t}}\left(\mathbf{x}_t - \frac{1 - \alpha_t}{\sqrt{1 - \bar{\alpha}_t}}\,\boldsymbol{\epsilon}_\theta(\mathbf{x}_t, t)\right) + \sigma_t\,\mathbf{z}$$

Un resultado espectacular (mostrado sobre rostros de **CelebA-HQ**) es la **interpolación sobre el *manifold***: si mezclamos dos fotos directamente en espacio de píxeles obtenemos un fantasma doble irreal; en cambio, si añadimos ruido a ambas fotos hasta un paso intermedio, interpolamos sus estados ruidosos y aplicamos el proceso inverso de *denoising*, el modelo proyecta la mezcla de vuelta sobre la variedad natural de rostros produciendo transiciones perfectamente fotorrealistas.

---

## 3. La arquitectura columna vertebral: U-Net

Para predecir el mapa de ruido $\boldsymbol{\epsilon}_\theta(\mathbf{x}_t, t)$, la red neuronal debe recibir una imagen ruidosa (junto con el instante de tiempo $t$) y devolver un mapa de ruido **exactamente con la misma resolución espacial píxel a píxel**. La arquitectura elegida por excelencia es la **U-Net** (nacida en la Universidad de Friburgo a partir de las FCN de Long et al. 2014 para segmentación biomédica), representada paso a paso en la figura siguiente.

![Arquitectura U-Net en Modelos de Difusión](../assets/img/14_unet_arquitectura.png)

Como muestra claramente la silueta en forma de «U» de la figura, U-Net combina **tres piezas complementarias**:
1. **Ruta de contracción (*contracting path* — codificador izquierdo):** encadena bloques de `Conv 3×3 + BN + ReLU` seguidos de `MaxPooling 2×2` que reducen progresivamente el alto y el ancho de la imagen mientras duplican el número de canales ($64 \to 128 \to 256 \to 512$ en el cuello de botella). Esta bajada captura el **contexto semántico global** (el «qué» hay en la imagen).
2. **Ruta expansiva (*expansive path* — decodificador derecho):** sube de forma simétrica recuperando la resolución original mediante operaciones de *upsampling* o convoluciones transpuestas, rematando con una convolución $1 \times 1$ que ajusta los canales finales de salida.
3. **Conexiones de salto (*Skip Connections* horizontales por concatenación):** son el secreto de U-Net. Al comprimir hasta el cuello de botella se pierden los detalles finos y los bordes exactos; las conexiones horizontales copian y concatenan directamente los mapas de alta resolución de cada nivel izquierdo con su nivel espejo derecho, fusionando el **«qué»** (semántica profunda) con el **«dónde»** (detalles locales). Además, en difusión cada bloque recibe el ***Time Embedding* $t$** para saber si debe eliminar ruido grueso o afinar detalles minúsculos. Al carecer de capas densas (*fully connected*), U-Net acepta imágenes de tamaños variados (utilizando una estrategia *overlap-tile* por reflexión en bordes cuando segmenta imágenes biomédicas enormes).

---

## 4. Modelos de Difusión Latente (*Stable Diffusion*, Rombach et al., 2022)

Aunque DDPM logra imágenes asombrosas, ejecutar cientos o miles de pasadas de una U-Net directamente sobre imágenes de alta resolución en espacio de píxeles consume enormes cantidades de tiempo y GPU. **Stable Diffusion** (nombre popular de los **Modelos de Difusión Latente, LDM**) resolvió este cuello de botella e inauguró la generación moderna texto-a-imagen mediante **dos innovaciones decisivas**, ilustradas en la mitad inferior de la primera figura de este módulo:

1. **Difusión acelerada en espacio latente comprimido:** en lugar de difundir y limpiar píxeles en bruto, se entrena primero un **Autoencoder perceptual $(E, D)$** que comprime cualquier imagen $\mathbf{x}_0$ en un tensor latente mucho más pequeño $\mathbf{z}_0 = E(\mathbf{x}_0)$ eliminando detalles imperceptibles de alta frecuencia. Todo el proceso de difusión directa ($\mathbf{z}_0 \to \mathbf{z}_T$) y todo el bucle iterativo inverso con la U-Net ($\mathbf{z}_T \to \dots \to \mathbf{z}_0$) ocurre enteramente en ese espacio latente compacto, multiplicando drásticamente la velocidad de entrenamiento e inferencia. Solo al finalizar los $T$ pasos, el **Decodificador $D$** traduce $\mathbf{z}_0$ una única vez de vuelta a píxeles de alta resolución $\hat{\mathbf{x}}_0 = D(\mathbf{z}_0)$.
2. **Generación condicional multimodal:** para guiar qué imagen debe crear la U-Net (a partir de un **texto o *prompt***, un mapa semántico o una imagen de referencia), un **codificador específico de dominio $\tau_\theta$** convierte esa condición en una representación vectorial y la inyecta en la U-Net mediante dos mecanismos:
   * **Atención Cruzada (*Cross-Attention* con $Q, K, V$)** dentro de las capas internas de la U-Net (puente directo con el Módulo 10, ideal para guiar la generación a partir de texto libre).
   * **Concatenación directa (`Concat`)** junto al tensor latente ruidoso de entrada (ideal cuando la condición ya tiene estructura espacial, como mapas de segmentación o imágenes de referencia).

---

## 5. ⚠️ Alertas de examen y erratas de las diapositivas

* **¡ERRATA CRÍTICA DE SIGNO EN DDPM! (`Difusión 6`, p. 31):** el pseudocódigo de entrenamiento escribe la actualización con signo **`+`**: $\boldsymbol{\theta} \leftarrow \boldsymbol{\theta} + \eta \nabla_{\boldsymbol{\theta}}\|\boldsymbol{\epsilon} - \boldsymbol{\epsilon}_\theta(\mathbf{x}_t, t)\|_2^2$, lo cual haría ascenso de gradiente y **maximizaría** el error. Para minimizar el MSE el descenso lleva obligatoriamente signo **`-`**.
* **Límite superior de $\bar{\alpha}_t$ (`Difusión 6`, p. 20):** escribe por errata $\prod_{i=1}^T \alpha_i$ en vez de **$\prod_{i=1}^t \alpha_i$** (en pp. 15, 27 y 32 está correcto).
* **Justificación de la gaussianidad inversa (`Difusión 6`, p. 28):** afirma que «la conjunta es gaussiana»; en realidad $q(\mathbf{x}_0)$ es una distribución de imágenes arbitraria, y la razón por la que $q(\mathbf{x}_{t-1} \mid \mathbf{x}_t)$ es aproximadamente gaussiana es que **los pasos de varianza $\beta_t$ son suficientemente pequeños** (como aclara p. 29).
* **Notación de $\sigma_t$ en muestreo (p. 39):** escribe $+\sqrt{\sigma_t}\boldsymbol{\epsilon}$ (usando $\sigma_t$ como varianza en vez de desviación estándar $\sigma_t \mathbf{z}$); aclara brevemente tu convenio al escribir la ecuación.
* **Traducción automática en U-Net (pp. 35–36):** las diapositivas traducen *contracting path* como «ruta de contratación»; en español correcto di siempre **ruta de contracción**.

---

## 6. Autoevaluación rápida (estilo desarrollo)

1. Compara los **Modelos de Difusión** frente a **VAE**, **GAN** y **Flow-based models** en mecanismo, estabilidad, colapso de modo, nitidez y coste computacional.
2. Explica el proceso directo de **DDPM**, define $\alpha_t$ y $\bar{\alpha}_t$, y justifica por qué la **forma cerrada en 1 paso** $\mathbf{x}_t = \sqrt{\bar{\alpha}_t}\mathbf{x}_0 + \sqrt{1 - \bar{\alpha}_t}\boldsymbol{\epsilon}$ hace viable el entrenamiento.
3. Explica por qué $q(\mathbf{x}_{t-1} \mid \mathbf{x}_t)$ es intratable pero $q(\mathbf{x}_{t-1} \mid \mathbf{x}_t, \mathbf{x}_0)$ tiene forma cerrada, y cómo eso simplifica el objetivo hasta predecir simplemente el ruido $\boldsymbol{\epsilon}_\theta(\mathbf{x}_t, t)$.
4. Describe paso a paso la arquitectura **U-Net** (ruta de contracción, cuello de botella, ruta expansiva, *skip connections* y *time embedding*) y los algoritmos de entrenamiento y muestreo de DDPM.
5. Explica las **dos grandes innovaciones de los Modelos de Difusión Latente (*Stable Diffusion*)** frente a DDPM en píxeles, detallando el rol del Autoencoder $(E, D)$, del codificador $\tau_\theta$ y de la **Atención Cruzada** frente a la **Concatenación**.
