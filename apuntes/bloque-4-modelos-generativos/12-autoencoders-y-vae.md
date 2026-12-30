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

![Arquitectura de Autoencoder y variantes principales](../../assets/img/12_autoencoder_arquitectura_y_variantes.png)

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

![AE vs. VAE, Arquitectura y Truco de la Reparametrización](../../assets/img/12_ae_vs_vae_latente_y_reparam.png)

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

*(Nota: la expresión matricial general con traza y determinante, $\frac{1}{2}(\operatorname{tr}(\Sigma) + \boldsymbol{\mu}^T\boldsymbol{\mu} - d_z - \log\lvert\Sigma\rvert)$, figura también en el [Formulario Maestro](../../repaso-examen/formulario-maestro.md)).*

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
