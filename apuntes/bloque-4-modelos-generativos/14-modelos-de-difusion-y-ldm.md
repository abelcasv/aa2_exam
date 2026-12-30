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

![Difusión DDPM y Difusión Latente / Stable Diffusion](../../assets/img/14_difusion_ddpm_y_ldm.png)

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

![Arquitectura U-Net en Modelos de Difusión](../../assets/img/14_unet_arquitectura.png)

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
