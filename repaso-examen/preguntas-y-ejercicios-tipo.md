# Banco de Preguntas de Desarrollo, Simulacros y Ejercicios Tipo Examen — AA2

> Diseñado específicamente para **examen de desarrollar del profesor Mario Hernández (EII-ULPGC)**: incluye primero **dos simulacros completos** fieles al formato real de convocatoria (6–7 epígrafes breves para explicar con tus palabras), seguidos de **12 preguntas extensas de integración** y **4 ejercicios numéricos resueltos paso a paso**.

---

## Parte A · Dos Simulacros de Examen Realistas (Formato Convocatoria ULPGC)

Siguiendo el formato real de los exámenes del profesor en AA1 (donde se proponen entre 6 y 8 modelos o conceptos concretos para desarrollar de forma clara y estructurada con tus palabras), practica primero explicando en voz alta o por escrito cada uno de estos dos simulacros sin mirar los apuntes.

### Simulacro 1 · Convocatoria Ordinaria (7 epígrafes de desarrollo)

1. **Perceptrón, problema XOR y Backpropagation en MLP**
   * *Qué contar para el 10:* explica cómo el Perceptrón (1958) introduce entradas reales, pesos ajustables y regla premio-castigo, por qué fracasa con XOR (no separable linealmente, Minsky & Papert 1969), cómo 1 capa oculta resuelve XOR combinando OR y NAND, y cómo Backpropagation reparte la responsabilidad hacia atrás por la regla de la cadena (cuidando el signo de actualización).
2. **Optimizador Adam y puntos de silla**
   * *Qué contar para el 10:* explica la metáfora del excursionista en la niebla, por qué SGD puro oscila en valles estrechos y se atasca en puntos de silla, cómo Adam fusiona primer momento (Momentum) y segundo momento (RMSprop), y por qué es imprescindible la **corrección de sesgo** ($1 - \beta^t$) al arranque con $\beta_1 = 0{,}9, \beta_2 = 0{,}999$.
3. **Batch Normalization**
   * *Qué contar para el 10:* define el *Internal Covariate Shift*, describe en orden los 4 pasos de entrenamiento (media, varianza, normalización y transformación afín $\gamma\hat{x} + \beta$), justifica por qué sin $\gamma$ y $\beta$ se pierde capacidad representativa, explica cómo cambia en **inferencia** (estadísticas poblacionales fijas con factor $\frac{m}{m-1}$) y enumera sus 5 ventajas.
4. **Problema de degradación y Redes Residuales (ResNet)**
   * *Qué contar para el 10:* demuestra por qué una red plana de 56 capas rindiendo peor que una de 20 **en train y test** no es sobreajuste sino dificultad de optimizar la identidad; explica el bloque de identidad $H(x) = F(x) + x$, el bloque convolutivo ($1 \times 1$ stride 2 sin ReLU), la autopista aditiva del gradiente (el término `1`), Pre-activación ResNet y la interpretación como ensamble.
5. **Word2Vec y Negative Sampling**
   * *Qué contar para el 10:* enlaza con la hipótesis distributiva y los fallos de One-Hot; contrasta CBOW frente a Skip-gram; explica por qué el Softmax sobre todo el vocabulario es inviable; narra paso a paso Negative Sampling (clasificación binaria, por qué sin negativos surge el «modelo listillo», matrices *Embedding* y *Context* descartando *Context*, efecto de la ventana y de $k$).
6. **Arquitectura Transformer y Atención Escalada ($Q, K, V$)**
   * *Qué contar para el 10:* señala los dos límites de RNN/LSTM que elimina (secuencialidad y olvido), explica el papel del Encoder («lector») y Decoder («escritor»), traduce la intuición de $Q, K, V$ y de $\operatorname{softmax}(QK^T/\sqrt{d_k})V$ justificando la división por $\sqrt{d_k}$, y diferencia Self-Attention, Masked Self-Attention ($-\infty$) y Cross-Attention.
7. **Autoencoder Variacional (VAE) y Truco de la Reparametrización**
   * *Qué contar para el 10:* explica por qué un AE clásico falla generando (huecos vacíos en el espacio latente), cómo el VAE codifica distribuciones gaussianas ($\mu, \sigma$) maximizando el **ELBO** (tira y afloja entre reconstrucción y KL hacia $\mathcal{N}(0, I)$, trampa $\sigma \to 0$) y cómo el truco $z = \mu + \sigma \odot \epsilon$ desbloquea Backpropagation.

### Simulacro 2 · Convocatoria Extraordinaria (7 epígrafes de desarrollo)

1. **Funciones de activación: saturación, *Dying ReLU* y Softmax + Entropía Cruzada**
   * *Qué contar para el 10:* justifica el colapso lineal si quitamos activaciones no lineales; contrasta Sigmoide frente a Tanh (centrado, derivada máx. $0{,}25$ vs. $1$); explica *Dying ReLU* y las variantes Leaky/PReLU/ELU más Swish y GELU; demuestra por qué Softmax + Entropía Cruzada rescata gradientes dando $y_i - t_i$.
2. **Dropout y sus variantes especializadas**
   * *Qué contar para el 10:* define regularización (Goodfellow) y compromiso sesgo–varianza; explica cómo Dropout rompe la co-adaptación y aproxima un *ensemble*; aclara el reescalado entrenamiento vs. test y qué hace **Inverted Dropout**; justifica **DropBlock** (correlación espacial en CNN) y **Variational Dropout** (misma máscara temporal en RNN).
3. **Evolución de LeNet-5 a VGG-16 y Aprendizaje por Transferencia**
   * *Qué contar para el 10:* resume LeNet-5 (conectividad parcial S2→C3, C5 convolutiva) y VGG-16 (filosofía uniforme $3 \times 3$, 13 Conv + 3 FC = 16 capas con pesos, cuello de botella de 138 M parámetros); explica Transfer Learning (3 beneficios), diferencia *Feature Extraction* frente a *Fine-Tuning* y detalla el corte en $7 \times 7 \times 512$ de VGG-16 para un problema binario.
4. **Redes Recurrentes: BPTT, LSTM, GRU y Bi-LSTM**
   * *Qué contar para el 10:* explica el despliegue temporal (BPTT) y por qué el producto de derivadas provoca explosión (resuelta con *Gradient Clipping*/TBPTT) o desvanecimiento (resuelto con LSTM/GRU); narra la cinta transportadora $c_t$ y las 3 puertas de LSTM en una frase real; compara con GRU (2 puertas, menos parámetros) y explica Bi-LSTM con un ejemplo de desambiguación (*Teddy* o *Rodilla*).
5. **Codificación posicional (Sinusoidal vs. RoPE) y bloque moderno de LLM**
   * *Qué contar para el 10:* explica por qué el Transformer necesita señal de posición, por qué se suma $X = E + PE$ en vez de concatenar, las 3 propiedades de senos y cosenos, cómo **RoPE** rota solo $Q$ y $K$ codificando distancia relativa $n - m$, y el paso del bloque clásico (Post-Norm, LayerNorm, ReLU) al moderno (**Pre-Norm, RMSNorm, SwiGLU**) junto con BERT vs. GPT vs. T5.
6. **Modelos Generativos vs. Discriminativos y Divergencia KL**
   * *Qué contar para el 10:* contrapone $p(Y\mid X)$ frente a $p(X, Y)$ con la analogía de Juan y Pedro en el zoológico y el Teorema de Bayes; compara clasificación pura, generación, datos faltantes y *outliers*; explica qué es un problema *ill-posed* (Hadamard) y desarrolla la **Divergencia KL** destacando su no negatividad y su **asimetría** (no es métrica).
7. **GAN (equilibrio de Nash y fallos) frente a Modelos de Difusión y Stable Diffusion**
   * *Qué contar para el 10:* narra la analogía falsificador/perito, la función minimax y la pérdida no saturante de $G$, el contraejemplo $V = xy$ que explica la no-convergencia y los 5 fallos (especialmente colapso de modo); contrasta con DDPM (cadena de Markov fija + salto en 1 paso + predicción de ruido con **U-Net** sin colapso de modo) y explica las dos innovaciones de **Stable Diffusion** (espacio latente $E/D$ y condicionamiento $\tau_\theta$ con Cross-Attention).

---

## Parte B · 12 Preguntas de Desarrollo Extenso (Cobertura Completa por Bloques)

### Bloque 1 · Fundamentos, Activaciones, Optimización y Regularización

1. **Del modelo de McCulloch-Pitts al Perceptrón Multicapa: explica el salto teórico de cada etapa, el problema XOR y cómo Backpropagation permite entrenar capas ocultas.**
   * *Guion de 10:* (a) M-P (1943): 5 suposiciones, binario, veto inhibitorio, umbral manual, 4 limitaciones; (b) Rosenblatt (1958): entradas reales, pesos/sesgo aprendibles, criterio $J(\mathbf{a},\mathbf{Y})$, regla premio-castigo, no convergencia si no es linealmente separable (Minsky & Papert 1969); (c) MLP: regiones de decisión para 1, 2 (resuelve XOR combinando OR y NAND) y 3 capas; (d) Backpropagation (Rumelhart et al. 1986): derivación por regla de la cadena de $\delta^{(L)}$ y $\delta^{(c)}$ con signo correcto, online vs. batch.
2. **¿Por qué son imprescindibles las funciones de activación no lineales? Analiza el desvanecimiento del gradiente y *Dying ReLU*, y justifica cómo elegir la activación en capas ocultas y de salida (incluyendo Softmax + Entropía Cruzada).**
   * *Guion de 10:* Colapso de capas lineales $\to$ comparación Sigmoide vs. Tanh (centrado, derivada máx. $0{,}25$ vs. $1$, saturación) $\to$ ReLU y *Dying ReLU* $\to$ mitigación con Leaky ReLU, PReLU, ELU, Swish ($>40$ capas), GELU (NLP/BERT) y SELU $\to$ por qué Softmax + Cross-Entropy da $\frac{\partial C}{\partial z_i} = y_i - t_i$ y supera a Sigmoide + MSE $\to$ guía de capas de salida.
3. **Evolución de los optimizadores en Deep Learning: de Batch GD / SGD / Mini-Batch GD hasta Momentum, Nesterov, AdaGrad, RMSprop, AdaDelta y Adam. Incluye puntos de silla e inicialización de pesos.**
   * *Guion de 10:* Trade-off memoria/ruido/GPU (GD vs. SGD vs. MB-GD) $\to$ valles estrechos y zig-zag $\to$ Momentum vs. NAG (*look-ahead*) $\to$ datos dispersos con AdaGrad y su estancamiento por crecimiento monótono de $G_{t,ii}$ $\to$ media exponencial en RMSprop y eliminación de $\eta$ en AdaDelta $\to$ ecuaciones completas de Adam + corrección de sesgo ($1-\beta^t$) + defaults $\to$ puntos de silla + demostración $1{,}5^{L-1}$/$0{,}5^{L-1}$ y Xavier/He.
4. **Explica en profundidad las estrategias de regularización en redes profundas (L1/L2, Dropout y variantes, Data Augmentation vs. Preprocesamiento, Early Stopping) y desarrolla Batch Normalization en entrenamiento e inferencia.**
   * *Guion de 10:* Definición de Goodfellow + sesgo–varianza + L1 (Lasso) vs. L2 (Ridge) $\to$ Dropout (*co-adaptación*, *ensemble*, *Inverted Dropout*, *DropBlock* en CNN, *Variational Dropout* en RNN) $\to$ Augmentation (solo train) vs. Preprocesamiento (train/val/test) $\to$ Early Stopping (*patience*) $\to$ BN: *Internal Covariate Shift*, 4 pasos en train, necesidad de $\gamma$ y $\beta$, diferenciabilidad, estadísticas poblacionales con $\frac{m}{m-1}$ en inferencia y 5 ventajas.

### Bloque 2 · Visión Artificial y CNNs

5. **Fundamentos de las CNN frente a MLP: conectividad local, pesos compartidos, convolución 2D (padding, stride), pooling y flujo completo de una CNN.**
   * *Guion de 10:* Inviabilidad del MLP sobre imágenes $\to$ volúmenes 3D y jerarquía de rasgos $\to$ correlación cruzada vs. convolución $\to$ fórmula $\lfloor(I-K+2p)/s\rfloor+1$ y propósito de *padding* y *stride* $\to$ conteo de parámetros independiente de $I_h \times I_w$ $\to$ Max/Avg/Global Pooling (invarianza a traslación vs. pérdida de posición exacta) $\to$ Flatten + FC + Softmax.
6. **Evolución arquitectónica CNN: compara LeNet-5, VGG-16 y ResNet explicando qué problema histórico resuelve cada una, con foco en el Problema de Degradación y Pre-activación ResNet.**
   * *Guion de 10:* Progresión ILSVRC (AlexNet 16,4 % $\to$ VGG 7,32 % $\to$ GoogLeNet 6,66 % $\to$ ResNet 3,57 %) $\to$ LeNet-5 (capa a capa, conectividad parcial S2→C3, C5) $\to$ VGG-16 (uniformidad $3\times 3$, 13 Conv + 3 FC = 16 capas con pesos, 138 M parámetros / 528 MB, localización) $\to$ Problema de degradación (20 vs. 56 capas peor en *train* y *test*, **no es overfitting**) $\to$ Bloque Identidad $F(x)+x$ y Convolutivo $F(x)+W_s x$ (1×1 s=2 sin ReLU) $\to$ gradiente aditivo $\frac{\partial E}{\partial x_l} = \frac{\partial E}{\partial x_L}(1 + \frac{\partial}{\partial x_l}\sum F)$ $\to$ Pre-activación (`BN → ReLU → Conv`) e interpretación como ensamble ($2^{i-1}$ rutas).
7. **Transfer Learning en visión por computador: concepto, ventajas frente al entrenamiento desde cero, modalidades (*Feature Extraction* vs. *Fine-Tuning*) y pipeline práctico con VGG-16.**
   * *Guion de 10:* ML tradicional vs. transferencia (mismo/distinto dominio y tarea) $\to$ 3 beneficios (velocidad, ~20 % más precisión, menos datos) $\to$ corte tras el extractor $7\times 7\times 512$ de VGG-16 y sustitución de cabeza FC de 1.000 a $C$ clases $\to$ pasos del pipeline (preprocesamiento uniforme, `ImageFolder` + *batch*, verificación visual, congelación vs. ajuste con LR moderado y scheduler, Cross-Entropy).

### Bloque 3 · Secuencias, PLN y Transformers

8. **Representación vectorial del lenguaje: de One-Hot y N-gramas a Word2Vec (CBOW, Skip-gram y Negative Sampling), GloVe y ELMo.**
   * *Guion de 10:* Hipótesis distributiva (Harris 1954) $\to$ fallos de One-Hot y N-gramas (Markov, escasez) $\to$ NNLM (Bengio 2003) $\to$ Word2Vec: CBOW vs. Skip-gram $\to$ inviabilidad del Softmax completo y mecánica exacta de **Negative Sampling** (regresión logística binaria, matrices *Embedding* y *Context*, hiperparámetros ventana y $k$) $\to$ Similitud coseno y analogías $\to$ GloVe (matriz global $X_{ij}$ y ponderación $f(X_{ij})$) $\to$ ELMo (Bi-LSTM contextual frente a polisemia).
9. **Redes Neuronales Recurrentes: despliegue (BPTT), origen matemático del desvanecimiento/explosión del gradiente y soluciones LSTM, GRU y Bi-LSTM.**
   * *Guion de 10:* Feedforward vs. RNN (pesos compartidos, longitudes variables) $\to$ ecuación de recurrencia de BPTT con producto $\prod_{j=i+1}^t \frac{\partial f}{\partial h_{j-1}}$ $\to$ soluciones diferenciadas para explosión (*Gradient Clipping*, TBPTT) vs. desvanecimiento (LSTM/GRU) $\to$ celda LSTM (3 puertas, 6 ecuaciones, estado de celda / carrusel de errores, *peephole*, puertas acopladas) $\to$ comparación con GRU (2 puertas, menos parámetros) $\to$ Bi-LSTM (dos sentidos + 4 modos de combinación + desambiguación + coste) $\to$ 5 topologías de Karpathy.
10. **Arquitectura Transformer al completo: por qué reemplaza a RNN/LSTM, atención escalada, codificación posicional (Sinusoidal vs. RoPE), Encoder vs. Decoder y evolución hacia los LLMs modernos.**
    * *Guion de 10:* Dos límites de RNN (secuencialidad y olvido) $\to$ Scaled Dot-Product Attention ($Q,K,V$, por qué $\div \sqrt{d_k}$) + Multi-Head ($W_O$) $\to$ diferencias entre Self-Attention, Masked Self-Attention ($+M$ con $-\infty$) y Cross-Attention ($Q$ decoder; $K,V$ encoder) $\to$ Positional Encoding ($X = E+PE$, por qué suma, 3 ventajas senos/cosenos) vs. **RoPE** (rotación 2D de $Q,K$, distancia relativa $n-m$) $\to$ Bloque clásico (Post-Norm, LayerNorm, ReLU/GELU) vs. moderno (**Pre-Norm, RMSNorm, SwiGLU**) $\to$ 3 familias (BERT, GPT, T5/Whisper + ViT) y Greedy vs. Beam Search / top-p.

### Bloque 4 · Modelos Generativos Profundos

11. **Modelado generativo y Autoencoders Variacionales (VAE): diferencia MD vs. MG, por qué falla un Autoencoder clásico para generar y derivación completa del VAE (ELBO, KL, reparametrización y $\beta$-VAE).**
    * *Guion de 10:* MD $p(Y\mid X)$ vs. MG $p(X,Y)$ + *ill-posed* + Divergencia KL (no negatividad y asimetría) $\to$ AE clásico (PCA no lineal, Sparse, Denoising, discontinuidad/huecos en el espacio latente) $\to$ VAE: intratabilidad de $p(x)$ (Blei 2018), derivación $\log p(x) = \mathrm{ELBO} + D_{\mathrm{KL}}(q\|p)$, variables latentes locales (SGD), forma cerrada de KL gaussiana, equilibrio reconstrucción vs. KL (trampa $\sigma \to 0$ vs. colapso), **truco de la reparametrización** ($z = \mu + \sigma \odot \epsilon$, $\log\sigma$) y $\beta$-VAE.
12. **Compara GAN y Modelos de Difusión (DDPM y Stable Diffusion): formulación matemática, estabilidad de entrenamiento, modos de fallo y arquitectura.**
    * *Guion de 10:* **GAN:** juego minimax $V(D,G)$, pérdida no saturante de $G$, equilibrio $D^*=0{,}5$, por qué SGD no converge (contraejemplo $V=xy$), 5 fallos (colapso de modo, etc.), patrón DCGAN y `ConvTranspose2d` (fórmula y diferencia con deconvolución) $\to$ **Difusión:** cadena de Markov fija $q$ y salto en 1 paso ($\bar{\alpha}_t$), posterior tratable $q(\mathbf{x}_{t-1}\mid\mathbf{x}_t,\mathbf{x}_0)$ y predicción de ruido $\boldsymbol{\epsilon}_\theta$ con **U-Net**, algoritmos DDPM de train/sampling, ventajas frente a GAN/VAE/Flows, y **Difusión Latente (*Stable Diffusion*)** (autoencoder $E/D$ + $\tau_\theta$ + Cross-Attention / Concat).

---

## Parte C · Ejercicios Numéricos Tipo Examen (Resueltos Paso a Paso)

### Ejercicio 1 — Dimensiones y parámetros de CNN + Pooling
**Enunciado:** Dada una imagen RGB de $32 \times 32 \times 3$, aplica: (1) `Conv2D` con 16 filtros $5 \times 5$, $s=1, p=2$; (2) `MaxPool2D` $2 \times 2$, $s=2$; (3) `Conv2D` con 32 filtros $3 \times 3$, $s=2, p=0$. Calcula las dimensiones de salida y los parámetros entrenables de cada capa.
* **Resolución:**
  1. `Conv2D 1`: $O = \lfloor(32 - 5 + 2\cdot 2)/1\rfloor + 1 = 32 \implies \mathbf{32 \times 32 \times 16}$. Parámetros: $(5\cdot 5\cdot 3 + 1)\cdot 16 = 76 \cdot 16 = \mathbf{1.216}$.
  2. `MaxPool2D`: $O = \lfloor(32 - 2)/2\rfloor + 1 = 16 \implies \mathbf{16 \times 16 \times 16}$. Parámetros: **0**.
  3. `Conv2D 2`: $O = \lfloor(16 - 3 + 0)/2\rfloor + 1 = \lfloor 6{,}5 \rfloor + 1 = 7 \implies \mathbf{7 \times 7 \times 32}$. Parámetros: $(3\cdot 3\cdot 16 + 1)\cdot 32 = 145 \cdot 32 = \mathbf{4.640}$.

### Ejercicio 2 — Convolución Transpuesta (GAN / Generador)
**Enunciado:** Calcula la dimensión de salida de `ConvTranspose2d` para una entrada $4 \times 4 \times 128$ con kernel $3 \times 3$ y stride $s = 2$: (a) con $p = 0$ (`valid`), (b) con $p = 1$, (c) con `padding='same'` en Keras.
* **Resolución:** Usando $O = (I - 1)s + K - 2p$:
  * (a) $p = 0$: $O = (4 - 1)\cdot 2 + 3 - 0 = \mathbf{9 \times 9}$.
  * (b) $p = 1$: $O = (4 - 1)\cdot 2 + 3 - 2 = \mathbf{7 \times 7}$.
  * (c) Keras `'same'`: $O = I \cdot s = 4 \cdot 2 = \mathbf{8 \times 8}$.

### Ejercicio 3 — Atención Escalada y Máscara Causal (Transformer)
**Enunciado:** Para 2 tokens con $d_k = 4$, si $Q = \begin{bmatrix} 2 & 1 \\ 0 & 2 \end{bmatrix}$, $K = \begin{bmatrix} 1 & 2 \\ 2 & 0 \end{bmatrix}$ y $V = \begin{bmatrix} 2 & 2 \\ 0 & 2 \end{bmatrix}$, calcula los pesos de atención **bidireccional** y **causal**.
* **Resolución:**
  1. $Q K^T = \begin{bmatrix} 2\cdot 1 + 1\cdot 2 & 2\cdot 2 + 1\cdot 0 \\ 0\cdot 1 + 2\cdot 2 & 0\cdot 2 + 2\cdot 0 \end{bmatrix} = \begin{bmatrix} 4 & 4 \\ 4 & 0 \end{bmatrix}$.
  2. Escalado por $\sqrt{d_k} = \sqrt{4} = 2$: $S = \begin{bmatrix} 2 & 2 \\ 2 & 0 \end{bmatrix}$.
  3. **Bidireccional:** $\operatorname{softmax}([2, 2]) = [0{,}5,\; 0{,}5]$; $\operatorname{softmax}([2, 0]) = \left[\frac{e^2}{e^2+1}, \frac{1}{e^2+1}\right] \approx [0{,}88,\; 0{,}12]$.
     * Salida $Z = \begin{bmatrix} 0{,}5 & 0{,}5 \\ 0{,}88 & 0{,}12 \end{bmatrix} \begin{bmatrix} 2 & 2 \\ 0 & 2 \end{bmatrix} = \begin{bmatrix} 1{,}00 & 2{,}00 \\ 1{,}76 & 2{,}00 \end{bmatrix}$.
  4. **Causal** ($+M$ con $M_{0,1} = -\infty$): fila 1 pasa a $[2, -\infty] \xrightarrow{\text{softmax}} [1{,}00,\; 0{,}00]$; fila 2 no cambia ($[0{,}88,\; 0{,}12]$).

### Ejercicio 4 — Divergencia KL Gaussiana Diagonal (VAE)
**Enunciado:** Un encoder VAE en espacio latente 2D produce $\boldsymbol{\mu} = [1,\; 0]$ y desviaciones $\boldsymbol{\sigma} = [1,\; 2]$ (varianzas $\sigma_1^2 = 1,\; \sigma_2^2 = 4$). Calcula $D_{\mathrm{KL}}\bigl(\mathcal{N}(\boldsymbol{\mu}, \operatorname{diag}(\boldsymbol{\sigma}^2)) \,\|\, \mathcal{N}(\mathbf{0}, I)\bigr)$.
* **Resolución:** Usando $D_{\mathrm{KL}} = \frac{1}{2}\sum_{j=1}^{2}(\sigma_j^2 + \mu_j^2 - 1 - \ln\sigma_j^2)$:
  * Dim 1: $1 + 1^2 - 1 - \ln(1) = 1$.
  * Dim 2: $4 + 0^2 - 1 - \ln(4) \approx 3 - 1{,}386 = 1{,}614$.
  * Total: $D_{\mathrm{KL}} = \frac{1}{2}(1 + 1{,}614) \approx \mathbf{1{,}307\text{ nats}}$.
