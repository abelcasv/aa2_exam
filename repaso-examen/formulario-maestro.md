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
