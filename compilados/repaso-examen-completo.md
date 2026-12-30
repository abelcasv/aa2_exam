# Dossier de Repaso Final — Aprendizaje Automático II

> Formulario maestro unificado, tablas comparativas de decisión rápida, registro de erratas de las diapositivas y banco de preguntas de desarrollo resueltas.

---

---

# Formulario Maestro Unificado — Aprendizaje Automático II

> **Todas las ecuaciones esenciales de la asignatura en notación limpia, corregida y homogénea**, listas para el repaso rápido previo al examen.

---

## Bloque 1 · Fundamentos, Activaciones, Optimización y Regularización

### 1.1 Neurona M-P, Perceptrón, MLP y Backpropagation
* **McCulloch-Pitts (1943)** (si ninguna entrada inhibitoria vale $1$):

$$g(\mathbf{x}) = \sum_{i=1}^{n} x_i, \qquad y = \begin{cases} 1 & g(\mathbf{x}) \ge \theta \\ 0 & g(\mathbf{x}) < \theta \end{cases}$$

* **Perceptrón de Rosenblatt (premio-castigo)** (con muestras normalizadas $\mathbf{Y}$):

$$J(\mathbf{a}, \mathbf{Y}) = \frac{1}{2}\bigl(\lvert \mathbf{a}^T \mathbf{Y} \rvert - \mathbf{a}^T \mathbf{Y}\bigr), \qquad \mathbf{a}(k+1) = \mathbf{a}(k) + \rho \begin{cases} \mathbf{0} & \mathbf{a}^T \mathbf{Y} > 0 \\ \mathbf{Y} & \mathbf{a}^T \mathbf{Y} \le 0 \end{cases}$$

* **MLP (propagación *forward* y *backpropagation* con error cuadrático $J = \frac{1}{2}\sum_k (o_k - y_k)^2$):**

$$v_l^{(c)} = \sum_{j=0}^{m_{c-1}} w_{jl}^{(c)} h_j^{(c-1)}, \qquad h_l^{(c)} = g_l^{(c)}\bigl(v_l^{(c)}\bigr)$$

$$\delta_k^{(L)} = (o_k - y_k)\, g_k'^{(L)}\bigl(v_k^{(L)}\bigr), \qquad \delta_l^{(c)} = \left(\sum_{k=1}^{m_{c+1}} \delta_k^{(c+1)} w_{lk}^{(c+1)}\right) g_l'^{(c)}\bigl(v_l^{(c)}\bigr)$$

$$\frac{\partial J}{\partial w_{jl}^{(c)}} = \delta_l^{(c)}\, h_j^{(c-1)}, \qquad w_{jl}^{(c)} \leftarrow w_{jl}^{(c)} - \eta \frac{\partial J}{\partial w_{jl}^{(c)}}$$

* **Conteo de parámetros en capa densa:** $(n_{\text{in}} + 1) \cdot n_{\text{out}}$.

### 1.2 Funciones de Activación y Derivadas
* **Sigmoide:** $\sigma(x) = \dfrac{1}{1+e^{-x}}, \quad \sigma'(x) = \sigma(x)(1-\sigma(x))$
* **Tanh:** $\tanh(x) = \dfrac{e^x - e^{-x}}{e^x + e^{-x}}, \quad \tanh'(x) = 1 - \tanh^2(x)$
* **ReLU / Leaky ReLU / PReLU:** $\max(0, x)$; $\;\max(\alpha x, x)$; $\;\max(ax, x)$
* **ELU:** $x$ ($x\ge 0$) o $\alpha(e^x-1)$ ($x<0$); derivada $1$ o $f(x)+\alpha = \alpha e^x$
* **Swish:** $x\cdot\sigma(x)$; **GELU:** $x\Phi(x) \approx 0{,}5x\!\left(1 + \tanh\!\left[\sqrt{2/\pi}(x + 0{,}044715x^3)\right]\right)$; **SELU:** $\lambda\cdot\text{ELU}_\alpha(x)$
* **Softmax + Entropía Cruzada:**

$$y_i = \frac{e^{z_i}}{\sum_j e^{z_j}}, \qquad C = -\sum_j t_j \log y_j \implies \frac{\partial C}{\partial z_i} = y_i - t_i$$

### 1.3 Optimizadores e Inicialización
* **SGD + Momentum:** $\mathbf{v}_t = \gamma \mathbf{v}_{t-1} + \eta \nabla J(\boldsymbol{\theta}_t), \quad \boldsymbol{\theta}_{t+1} = \boldsymbol{\theta}_t - \mathbf{v}_t$
* **NAG:** $\mathbf{v}_t = \gamma \mathbf{v}_{t-1} + \eta \nabla J(\boldsymbol{\theta}_t - \gamma \mathbf{v}_{t-1}), \quad \boldsymbol{\theta}_{t+1} = \boldsymbol{\theta}_t - \mathbf{v}_t$
* **AdaGrad:** $\theta_{t+1,i} = \theta_{t,i} - \dfrac{\eta}{\sqrt{G_{t,ii} + \epsilon}}\,g_{t,i}$
* **RMSprop:** $E[g^2]_t = 0{,}9\,E[g^2]_{t-1} + 0{,}1\,g_t^2, \quad \theta_{t+1} = \theta_t - \dfrac{\eta}{\sqrt{E[g^2]_t + \epsilon}}\,g_t$
* **AdaDelta:** $\Delta\theta_t = -\dfrac{\mathrm{RMS}[\Delta\theta]_{t-1}}{\mathrm{RMS}[g]_t}\,g_t$
* **Adam** ($\beta_1=0{,}9, \beta_2=0{,}999, \epsilon=10^{-8}$):

$$m_t = \beta_1 m_{t-1} + (1-\beta_1)g_t, \quad v_t = \beta_2 v_{t-1} + (1-\beta_2)g_t^2, \quad \hat{m}_t = \frac{m_t}{1-\beta_1^t}, \quad \hat{v}_t = \frac{v_t}{1-\beta_2^t}, \quad \theta_{t+1} = \theta_t - \frac{\eta}{\sqrt{\hat{v}_t}+\epsilon}\hat{m}_t$$

* **Xavier (sigmoide/tanh):** $W^{[l]} \sim \mathcal{N}\!\left(0, \frac{1}{n^{[l-1]}}\right)$; **Kaiming He (ReLU):** $W^{[l]} \sim \mathcal{N}\!\left(0, \frac{2}{n^{[l-1]}}\right)$.

### 1.4 Regularización y Batch Normalization
* **L2 (Ridge):** $+\lambda\sum w_j^2$; **L1 (Lasso):** $+\lambda\sum \lvert w_j \rvert$.
* **Batch Normalization (entrenamiento sobre mini-lote $B$ de tamaño $m$):**

$$\mu_B^{(k)} = \frac{1}{m}\sum_{i=1}^{m} x_i^{(k)}, \qquad \bigl(\sigma_B^{(k)}\bigr)^2 = \frac{1}{m}\sum_{i=1}^{m}\bigl(x_i^{(k)} - \mu_B^{(k)}\bigr)^2, \qquad \hat{x}_i^{(k)} = \frac{x_i^{(k)} - \mu_B^{(k)}}{\sqrt{(\sigma_B^{(k)})^2 + \epsilon}}, \qquad y_i^{(k)} = \gamma^{(k)}\hat{x}_i^{(k)} + \beta^{(k)}$$

* **Batch Normalization (inferencia poblacional):** $\mathbb{E}[x^{(k)}] = \mathbb{E}_B[\mu_B^{(k)}]$, $\;\operatorname{Var}[x^{(k)}] = \frac{m}{m-1}\mathbb{E}_B[(\sigma_B^{(k)})^2]$.
* **Backpropagation completo de Batch Normalization (6 ecuaciones de la regla de la cadena, consolidado desde Módulo 04):**

$$\frac{\partial l}{\partial \hat{x}_i^{(k)}} = \frac{\partial l}{\partial y_i^{(k)}}\,\gamma^{(k)}, \qquad \frac{\partial l}{\partial \gamma^{(k)}} = \sum_{i=1}^{m}\frac{\partial l}{\partial y_i^{(k)}}\,\hat{x}_i^{(k)}, \qquad \frac{\partial l}{\partial \beta^{(k)}} = \sum_{i=1}^{m}\frac{\partial l}{\partial y_i^{(k)}}$$

$$\frac{\partial l}{\partial {\sigma_B^{(k)}}^2} = \sum_{i=1}^{m}\frac{\partial l}{\partial y_i^{(k)}}\left(x_i^{(k)} - \mu_B^{(k)}\right)\left(-\frac{\gamma^{(k)}}{2}\left({\sigma_B^{(k)}}^2 + \epsilon\right)^{-3/2}\right)$$

$$\frac{\partial l}{\partial \mu_B^{(k)}} = \sum_{i=1}^{m}\frac{\partial l}{\partial y_i^{(k)}}\frac{-\gamma^{(k)}}{\sqrt{{\sigma_B^{(k)}}^2 + \epsilon}} + \frac{\partial l}{\partial {\sigma_B^{(k)}}^2}\cdot\frac{1}{m}\sum_{i=1}^{m}(-2)\left(x_i^{(k)} - \mu_B^{(k)}\right)$$

$$\frac{\partial l}{\partial x_i^{(k)}} = \frac{\partial l}{\partial \hat{x}_i^{(k)}}\frac{1}{\sqrt{{\sigma_B^{(k)}}^2 + \epsilon}} + \frac{\partial l}{\partial {\sigma_B^{(k)}}^2}\frac{2\left(x_i^{(k)} - \mu_B^{(k)}\right)}{m} + \frac{\partial l}{\partial \mu_B^{(k)}}\frac{1}{m}$$

---

## Bloque 2 · Visión Artificial y CNNs

* **Salida de Convolución 2D:** $O = \left\lfloor \dfrac{I - K + 2p}{s} \right\rfloor + 1$
* **Salida de Pooling 2D:** $O_h = \left\lfloor \dfrac{n_h - f}{s} \right\rfloor + 1, \quad O_w = \left\lfloor \dfrac{n_w - f}{s} \right\rfloor + 1, \quad O_c = n_c$
* **Parámetros capa Conv2D:** $(K_h \cdot K_w \cdot C_{\text{in}} + 1)\cdot C_{\text{out}}$
* **ResNet (Bloque Identidad y Bloque Convolutivo):**

$$H(x) = F(x, \{W_i\}) + x, \qquad H(x) = F(x, \{W_i\}) + W_s x$$

* **ResNet (Propagación aditiva y gradiente en Pre-activación):**

$$x_L = x_l + \sum_{i=l}^{L-1} F(x_i), \qquad \frac{\partial E}{\partial x_l} = \frac{\partial E}{\partial x_L}\left(1 + \frac{\partial}{\partial x_l}\sum_{i=l}^{L-1} F(x_i)\right)$$

---

## Bloque 3 · Embeddings, Secuencias y Transformers

* **Similitud coseno:** $\operatorname{sim}_{\cos}(\mathbf{u}, \mathbf{v}) = \dfrac{\mathbf{u}\cdot \mathbf{v}}{\|\mathbf{u}\|\,\|\mathbf{v}\|}$
* **GloVe:** $J = \sum_{i,j=1}^{V} f(X_{ij})\bigl(w_i^T \tilde{w}_j + b_i + \tilde{b}_j - \log X_{ij}\bigr)^2$, $\; f(x) = \min\!\bigl(1, (x/x_{\max})^{0{,}75}\bigr)$
* **RNN básica y BPTT:**

$$\mathbf{h}^t = g_1(W_{hh}\mathbf{h}^{t-1} + W_{hx}\mathbf{x}^t + \mathbf{b}_h), \qquad \frac{\partial h_t}{\partial w_h} = \frac{\partial f_t}{\partial w_h} + \sum_{i=1}^{t-1}\left(\prod_{j=i+1}^{t}\frac{\partial f_j}{\partial h_{j-1}}\right)\frac{\partial f_i}{\partial w_h}$$

* **LSTM:** $f_t = \sigma(\dots), \; i_t = \sigma(\dots), \; \tilde{c}_t = \tanh(\dots), \; c_t = f_t \odot c_{t-1} + i_t \odot \tilde{c}_t, \; o_t = \sigma(\dots), \; h_t = o_t \odot \tanh(c_t)$
* **GRU:** $z_t = \sigma(\dots), \; r_t = \sigma(\dots), \; \hat{h}_t = \tanh(W_h x_t + U_h(r_t \odot h_{t-1}) + b_h), \; h_t = z_t \odot \hat{h}_t + (1-z_t)\odot h_{t-1}$
* **Transformer (Atención, Máscara Causal, Multi-Head, PE, RoPE, LayerNorm y SwiGLU):**

$$\operatorname{Attention}(Q, K, V) = \operatorname{softmax}\!\left(\frac{QK^T}{\sqrt{d_k}} \;[+ M]\right)V, \qquad \operatorname{MultiHead}(Q,K,V) = \operatorname{Concat}(\operatorname{head}_1,\dots,\operatorname{head}_h)\,W_O$$

$$PE_{(pos, 2i)} = \sin\!\left(\frac{pos}{10000^{2i/d_{\text{model}}}}\right), \qquad PE_{(pos, 2i+1)} = \cos\!\left(\frac{pos}{10000^{2i/d_{\text{model}}}}\right), \qquad X = E + PE$$

$$\operatorname{LayerNorm}(x) = \frac{x-\mu}{\sqrt{\sigma^2+\epsilon}}\gamma + \beta, \qquad \operatorname{SwiGLU}(x) = \bigl(\operatorname{Swish}(x W_1) \otimes (x W_3)\bigr)W_2$$

---

## Bloque 4 · Modelos Generativos Profundos

* **Bayes y Divergencia KL:**

$$p(y \mid x) = \frac{p(x, y)}{p(x)} = \frac{p(x \mid y)p(y)}{p(x)}, \qquad D_{\mathrm{KL}}(P \| Q) = \sum_i P(i)\ln\frac{P(i)}{Q(i)} = \int p(x)\ln\frac{p(x)}{q(x)}\,dx \ge 0$$

* **Autoencoders (Sparse y Denoising):**

$$\mathcal{L}_{\text{sparse}} = \sum_i \frac{1}{2}\|g(f(x_i)) - x_i\|_2^2 + \lambda\|f(x_i)\|_1, \qquad \mathcal{L}_{\text{DAE}} = \sum_i \frac{1}{2}\|g(f(\tilde{x}_i)) - x_i\|_2^2$$

* **VAE (ELBO, pérdida, KL cerrada gaussiana y reparametrización):**

$$\log p(x) = \mathrm{ELBO}(\theta, \phi) + D_{\mathrm{KL}}\bigl(q_\theta(z \mid x) \| p(z \mid x)\bigr)$$

$$l_i(\theta, \phi) = -\mathbb{E}_{q_\theta(z\mid x_i)}[\log p_\phi(x_i \mid z)] + \beta\cdot D_{\mathrm{KL}}\bigl(q_\theta(z \mid x_i) \| \mathcal{N}(0, I)\bigr), \qquad \mathbf{z} = \boldsymbol{\mu} + \boldsymbol{\sigma} \odot \boldsymbol{\epsilon}$$

$$D_{\mathrm{KL}}\bigl(\mathcal{N}(\boldsymbol{\mu}, \Sigma) \| \mathcal{N}(0, I)\bigr) = \frac{1}{2}\Bigl(\operatorname{tr}(\Sigma) + \boldsymbol{\mu}^T\boldsymbol{\mu} - d_z - \log\lvert\Sigma\rvert\Bigr) \;\xrightarrow{\text{diagonal}}\; -\frac{1}{2}\sum_{j=1}^{d_z}\bigl(1 + \log\sigma_j^2 - \mu_j^2 - \sigma_j^2\bigr)$$

* **GAN (Minimax, no saturante y Convolución Transpuesta):**

$$\min_G \max_D V(D, G) = \mathbb{E}_{\mathbf{x}\sim p_{\text{data}}}[\log D(\mathbf{x})] + \mathbb{E}_{\mathbf{z}\sim p_{\mathbf{z}}}[\log(1 - D(G(\mathbf{z})))], \qquad G_{\text{práctico}}: \max_G \mathbb{E}_{\mathbf{z}}[\log D(G(\mathbf{z}))]$$

$$O_h = (I_h - 1)\cdot s_h + K_h - 2p, \qquad O_w = (I_w - 1)\cdot s_w + K_w - 2p$$

* **Difusión DDPM (Directa, Forma cerrada, Posterior tratable, Entrenamiento y Muestreo):**

$$q(\mathbf{x}_t \mid \mathbf{x}_{t-1}) = \mathcal{N}\!\left(\sqrt{1-\beta_t}\mathbf{x}_{t-1},\; \beta_t\mathbf{I}\right), \qquad \alpha_t = 1-\beta_t, \quad \bar{\alpha}_t = \prod_{i=1}^{t}\alpha_i, \qquad \mathbf{x}_t = \sqrt{\bar{\alpha}_t}\mathbf{x}_0 + \sqrt{1-\bar{\alpha}_t}\boldsymbol{\epsilon}$$

$$\tilde{\beta}_t = \frac{1-\bar{\alpha}_{t-1}}{1-\bar{\alpha}_t}\beta_t, \qquad \tilde{\boldsymbol{\mu}}_t = \frac{1}{\sqrt{\alpha_t}}\left(\mathbf{x}_t - \frac{1-\alpha_t}{\sqrt{1-\bar{\alpha}_t}}\boldsymbol{\epsilon}_t\right)$$

$$\boldsymbol{\theta} \leftarrow \boldsymbol{\theta} - \eta \nabla_{\boldsymbol{\theta}}\|\boldsymbol{\epsilon} - \boldsymbol{\epsilon}_\theta(\mathbf{x}_t, t)\|_2^2, \qquad \mathbf{x}_{t-1} = \frac{1}{\sqrt{\alpha_t}}\left(\mathbf{x}_t - \frac{1-\alpha_t}{\sqrt{1-\bar{\alpha}_t}}\boldsymbol{\epsilon}_\theta(\mathbf{x}_t, t)\right) + \sigma_t \mathbf{z}$$

---

# Tablas Comparativas de Decisión Rápida — AA2

> Referencia de consulta inmediata para responder preguntas de comparación y justificación arquitectónica en examen de desarrollo.

---

## 1. Funciones de Activación

| Función | Rango | Centrada en 0 | Riesgo principal | Uso recomendado |
|---|---|---:|---|---|
| **Escalón binario** | $\{0, 1\}$ | No | Gradiente nulo (sin backprop) | Solo valor histórico (M-P / Perceptrón) |
| **Lineal** | $(-\infty, +\infty)$ | Sí | Colapsa capas profundas | Capa de salida en **regresión** |
| **Sigmoide** | $(0, 1)$ | No | *Vanishing gradient* fuerte | Salida **binaria / multietiqueta**; puertas LSTM/GRU |
| **Tanh** | $(-1, 1)$ | **Sí** | *Vanishing gradient* en redes muy profundas | Estados en **RNN/LSTM/GRU** (mejor que sigmoide) |
| **ReLU** | $[0, +\infty)$ | No | **Dying ReLU** (neuronas muertas en $x<0$) | **Estándar en capas ocultas (MLP / CNN)** |
| **Leaky / PReLU** | $(-\infty, +\infty)$ | Casi | Pendiente negativa lenta / hiperparámetro | Alternativa directa si aparece *Dying ReLU* |
| **ELU** | $(-\alpha, +\infty)$ | Casi | Exponencial más lenta; posible *exploding* | Capas ocultas cuando se busca suavidad y media $\approx 0$ |
| **Swish** | $(-0{,}28, +\infty)$ | No | Coste de sigmoide | Redes muy profundas (**$> 40$ capas**); base de SwiGLU |
| **GELU** | $(-0{,}17, +\infty)$ | No | Más costosa que ReLU | **Estándar en Transformers / NLP** (BERT, GPT) |
| **SELU** | $(-\lambda\alpha, +\infty)$ | Sí | Requisitos estrictos de arquitectura | Redes **autonormalizantes** sin BN externa |
| **Softmax** | $(0, 1)^K$, suma $1$ | No | Saturación si *logits* enormes | Salida **clasificación multiclase** (+ Cross-Entropy) |

---

## 2. Optimizadores

| Optimizador | Memoria extra | Tasa adaptativa | Escapa puntos de silla | Punto fuerte | Debilidad principal |
|---|---:|---:|---:|---|---|
| **Batch GD** | Alta (todo dataset) | No | Mal | Trayectoria exacta sin ruido | Lentísimo y exige demasiada RAM |
| **SGD** | Mínima | No | **Mal (se atasca)** | Rápido por paso | Fuerte zig-zag; solo redes poco profundas |
| **Mini-Batch GD** | Moderada | No | Regular | Aprovecha GPU; base de Deep Learning | Requiere inercia o adaptación en redes profundas |
| **Momentum** | 1 vector ($v_t$) | No | **Bien** | Amortigua zig-zag en valles estrechos | Puede pasarse (*overshoot*) si $\gamma$ es alto |
| **NAG** | 1 vector ($v_t$) | No | **Bien** | Frena antes (*look-ahead*); brillante en RNN | Igual memoria que Momentum |
| **AdaGrad** | 1 acumulador ($G_t$) | **Sí** | Bien | Ideal para **datos dispersos (*sparse*)** | **Tasa decae a 0** (estancamiento prematuro) |
| **AdaDelta** | 2 medias móviles | **Sí** | **Muy bien** | Corrige AdaGrad y **elimina $\eta$ inicial** | Algo más complejo de implementar |
| **RMSprop** | 1 media móvil | **Sí** | **Muy bien** | Corrige AdaGrad con media exponencial | Sin primer momento (impulso) |
| **Adam** | 2 momentos ($m_t, v_t$) | **Sí** | **Excelente** | **Mejor opción general**; corrige sesgo inicial; mínimos planos | Mayor uso de memoria que SGD puro |

---

## 3. Arquitecturas CNN de Visión

| Arquitectura | Año | Capas con pesos | Entrada | Kernel / Pooling | Parámetros | Innovación clave |
|---|---:|---:|---|---|---:|---|
| **LeNet-5** | 1998 | 5 *(7 orig.)* | $32\times 32\times 1$ | Conv $5\times 5$ + AvgPool $2\times 2$ | ~60k | Primera CNN moderna; conectividad parcial S2→C3 |
| **AlexNet** *(ref.)* | 2012 | 8 | $227/224^2\times 3$ | $11\times 11, 5\times 5, 3\times 3$ | ~60M | ReLU, Dropout, entrenamiento en GPU (16,4 % Top-5) |
| **VGG-16 (D)** | 2014 | **16** (13C+3FC) | $224\times 224\times 3$ | **Solo $3\times 3$** + MaxPool $2\times 2$ | **138 M** (528 MB) | Profundidad con bloques uniformes; 7,32 % Top-5 / 1.º localiz. |
| **GoogLeNet** *(ref.)* | 2014 | 22 | $224\times 224\times 3$ | Multiescala | ~5–7M | Ganadora ILSVRC 2014 (6,66 % Top-5) |
| **ResNet-152 / 200** | 2015–16 | **152–1001** | $224^2 / 320^2$ | Bloques residuales + BN | ~60M (152) | **Skip connections** ($F(x)+x$) + Pre-activación; **3,57 % Top-5** |

---

## 4. Modelos de Secuencias, Embeddings y Transformers

| Modelo | Tipo | Paralelizable en $t$ | Contexto largo | Contexto futuro | Uso ideal |
|---|---|---:|---:|---:|---|
| **Word2Vec / GloVe** | Embedding estático | Sí | No (solo léxico) | Ventana local / global | Representación léxica rápida (sin polisemia) |
| **ELMo** | Embedding contextual | No (Bi-LSTM) | Moderado | **Sí** | Desambiguación léxica pre-Transformer |
| **RNN simple** | Recurrente | No | **Muy pobre** | No | Solo secuencias muy cortas / base teórica |
| **GRU** | Recurrente (2 puertas) | No | Bueno | No | Secuencias con **datasets pequeños** (menos parámetros) |
| **LSTM** | Recurrente (3 puertas + $c_t$) | No | **Bueno** | No | Series temporales y dependencias largas secuenciales |
| **Bi-LSTM** | Doble LSTM | No (2× más lenta) | Bueno | **Sí** | NER, clasificación de frases, etiquetado completo |
| **Transformer (Encoder)** | Atención bidireccional | **Sí** | **Excelente ($O(1)$)** | **Sí** | BERT/RoBERTa: clasificación, QA extractivo, comprensión |
| **Transformer (Decoder)** | Atención causal ($+M$) | **Sí (en train)** | **Excelente** | No (causal) | GPT/Llama/Claude/Gemini: generación de texto (LLMs) |
| **Transformer (Enc–Dec)** | Self + Cross-Attention | **Sí (en train)** | **Excelente** | En Encoder | Traducción, resumen, transcripción (T5, Whisper) |

---

## 5. Modelos Generativos Profundos

| Familia | Probabilidad / Objetivo | Latente | Estabilidad | Colapso de modo | Calidad / Velocidad generación |
|---|---|---|---|---|---|
| **AE clásico** | Solo reconstrucción (MSE / BCE) | Determinista (**huecos**) | Alta | No | **No apto para generación** (espacio discontinuo) |
| **VAE / $\beta$-VAE** | Maximiza **ELBO** (Recon. + $\beta\cdot$KL) | Estocástico continuo $\mathcal{N}(0, I)$ | **Alta** | No | Rápido (1 paso); muestras suaves/algo borrosas |
| **GAN** | Juego **Minimax** $V(D,G)$ (Nash) | Ruido $\mathbf{z} \to G(\mathbf{z})$ | **Difícil / oscila** | **Sí (grave)** | Rápido (1 paso); muestras muy nítidas |
| **Flow-based** | Verosimilitud exacta (biyección $f, f^{-1}$) | Igual dim. que $\mathbf{x}$ | Alta | No | Restringido por invertibilidad |
| **Difusión (DDPM)** | $L_{\text{VLB}} \to$ MSE ruido $\boldsymbol{\epsilon}_\theta(\mathbf{x}_t, t)$ | Igual dim. (Markov fijo) | **Alta** | **No** | **Altísima calidad**; muestreo iterativo lento ($T \approx 1000$) |
| **Difusión Latente (LDM)** | Difusión en espacio latente de $(E, D)$ + $\tau_\theta$ | Comprimido ($\mathbf{z}_0 = E(\mathbf{x}_0)$) | **Alta** | **No** | **Altísima calidad + mucho más rápido + multimodal (texto→img)** |

---

# Registro de Erratas y Trampas Detectadas en las Diapositivas Originales

> Este documento recopila las **erratas matemáticas, tipográficas y conceptuales verificadas página a página** en los PDFs de `Ordinaria/`. Conocerlas te evita memorizar fórmulas incorrectas o caer en confusiones al desarrollar el examen.

| Módulo | PDF y página(s) | Qué dice la diapositiva original | Forma correcta verificada |
|---|---|---|---|
| **01** | `Tema I-13`, pp. 78, 80–82, 91–93 | Escribe $\delta_k^{(3)} = (y_k - o_k) g_k'$ y actualiza con signo **menos**: $w \leftarrow w - \rho \frac{\partial J}{\partial w}$ (daría ascenso por gradiente). Además intercambia índices y superíndices. | Con $J = \frac{1}{2}\sum(y_k - o_k)^2$: o bien $\delta_k^{(L)} = (o_k - y_k)g_k'$ con **resta**, o bien $(y_k - o_k)g_k'$ con **suma**. |
| **01** | `Tema I-13`, p. 74 | Cuenta $m_1 \times m_2$ y $m_2 \times c$ pesos en capas 2 y 3 (omitiendo sesgos). | Con sesgos (como en sus propios sumatorios desde 0 en pp. 70–71): $(m_1+1)m_2$ y $(m_2+1)c$. |
| **02** | `Tema 2-7`, pp. 32, 39, 43–45, 51, 65 | Tanh': `1=tanh^2(x)` (pico 1.5); ReLU' dibujada en `0.5`; Leaky ReLU mezcla `0.1` y `0.01`; llama a ELU «curva logarítmica»; confunde salida Softmax con one-hot. | Tanh': $1 - \tanh^2(x)$ (pico **1.0**); ReLU': **$1$** para $x>0$; ELU es **exponencial**; Softmax devuelve **probabilidades** que suman 1. |
| **03** | `Tema 3`, pp. 61, 66, 71–73 | Cambia notación $\rho, k \to \eta, t$; en AdaGrad dice que $G_{t,ii}$ suma sobre todos los parámetros; en AdaDelta omite la ecuación final que elimina $\eta$. | $G_{t,ii}$ acumula $g_{\tau,i}^2$ del **mismo parámetro $\theta_i$** en pasos $\tau \le t$; AdaDelta sustituye $\eta$ por $\mathrm{RMS}[\Delta\theta]_{t-1}$. |
| **04** | `Tema 4-14`, **pp. 12 y 52** | **⚠️ ERRATA GRAVE:** escribe literalmente **«Ridge L1»** y **«Lasso L2»**. | **Ridge = L2** (suma de cuadrados) y **Lasso = L1** (suma de valores absolutos). |
| **04** | `Tema 4-14`, pp. 27, 51, 63 | Redacta *Inverted Dropout* al revés; en Early Stopping dice «5 épocas tras paciencia 3»; omite el cuadrado $^2$ en la varianza de BN (p. 63). | *Inverted Dropout* divide por $(1-p)$ en **train** para no tocar **test**; paciencia 3 detiene tras **3** épocas sin mejora; varianza es $(\sigma_B^{(k)})^2$. |
| **05** | `Tema 5-9-5`, pp. 12, 33, 41, 48 | Omite paréntesis: `[i-k+2p/s]+1`; fórmula de pooling `(nh - f + 1)/s`; suma `755`. | Conv: $\lfloor(i - k + 2p)/s\rfloor + 1$; Pooling: $\lfloor(n_h - f)/s\rfloor + 1$; suma `255×3 = 765`. |
| **06** | `Tema 6-6` y `Tema 8` | LeNet-5 alterna `sigmoide` (p. 7) y `tanh` (p. 17); VGG-16 pone `224x244`, «16 conv», «2 FC» y «ganó clasificación» en slides iniciales. | LeNet-5 usa **tanh**; VGG-16 es **$224\times 224\times 3$**, **13 Conv + 5 Pool + 3 FC** (16 con pesos, 138M params), **2.ª en clasificación** (7,32 %) y **1.ª en localización**. |
| **06** | `Tema 9`, p. 56 | Define Top-1 error como porcentaje de aciertos (eso es *Top-1 accuracy*). | **Top-1 error** = % de veces que la predicción más probable **NO** coincide con la clase real. |
| **08** | `Word Embeddings`, pp. 33, 43, 64 | Llama «recurrente» a la NNLM de Bengio (2003); afirma que el módulo influye en la similitud coseno. | NNLM es **feedforward**; la similitud coseno depende **solo del ángulo** (es invariante a la norma). |
| **09** | `Tema 12-21`, pp. 31–32, 58 | Regla de la cadena BPTT repite $l(y_t,o_t)$ en los 3 numeradores; tabla CS230 omite $\tanh(c_t)$ en $h_t$. | Regla de la cadena: $\frac{\partial l}{\partial y_t}\frac{\partial y_t}{\partial h_t}\frac{\partial h_t}{\partial w_h}$; en LSTM: **$h_t = o_t \odot \tanh(c_t)$**. |
| **12** | `VAE 16`, pp. 109, 111–112, 73 | Imprime `tr(Σ) + μ^T(μ - d - log det Σ)` con paréntesis imposible (`μ^T(μ - d - log\|Σ\|)`); signo `-` en p. 109; confunde $\sigma$ con $\sigma^2$; promete derivar el ELBO y no lo deriva. | KL correcta: $\frac{1}{2}(\operatorname{tr}\Sigma + \boldsymbol{\mu}^T\boldsymbol{\mu} - d_z - \log\lvert\Sigma\rvert)$; signo **`+`** en MSE; $\sigma = \exp(\log\sigma) = \exp(\frac{1}{2}\log\sigma^2)$. |
| **13** | `GAN tema 13`, pp. 30, 31, 35, 46–47, 60 | Escribe $p(x) = \hat{p}(x) = 0{,}5$; etiqueta mal $D$/$G$ en la suma; usa $\log_{10}$; typo `K_h` en $O_w$. | Óptimo: $p_g = p_{\text{data}}$ y **$D^*(x) = 0{,}5$**; $D$ maximiza **ambos** términos; $O_w = (I_w-1)s_w + K_w - 2p$. |
| **14** | `Difusión 6`, **pp. 20, 28, 31**, 35 | **⚠️ ERRATA CRÍTICA:** algoritmo DDPM p. 31 lleva signo **`+`** al actualizar $\theta$; p. 20 escribe $\prod_{i=1}^T \alpha_i$; traduce *contracting path* como «contratación». | Descenso de gradiente lleva signo **`-`** ($\theta \leftarrow \theta - \eta \nabla \|\epsilon - \epsilon_\theta\|^2$); $\bar{\alpha}_t = \prod_{i=1}^t \alpha_i$; **ruta de contracción**. |

---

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
