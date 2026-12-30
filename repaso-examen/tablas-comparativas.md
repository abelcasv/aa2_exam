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
