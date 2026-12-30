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

![Modelos Discriminativos vs. Generativos y Divergencia KL](../../assets/img/11_discriminativo_vs_generativo_y_kl.png)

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
