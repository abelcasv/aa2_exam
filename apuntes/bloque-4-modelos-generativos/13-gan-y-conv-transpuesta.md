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

![Arquitectura GAN Minimax y contraejemplo de Nash V=xy](../../assets/img/13_gan_minimax_y_nash.png)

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

![Capa Convolutiva Transpuesta paso a paso](../../assets/img/13_convolucion_transpuesta.png)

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
