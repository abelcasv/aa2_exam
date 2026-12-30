# Módulo 02 · Funciones de Activación

> **Fuente integrada:** *Funciones de Activación — Tema 2-7* (83 págs.).

---

## 1. Por qué existen las funciones de activación y cuál es el problema central

En el módulo anterior vimos que cada neurona artificial realiza primero una suma ponderada de sus entradas más un sesgo: $z = \sum_i w_i x_i + b$. Esta operación es estrictamente **lineal**. Inmediatamente después, aplicamos sobre $z$ una **función de activación** $a = f(z)$ que actúa como un interruptor suave encargado de decidir si la neurona debe activarse y con qué intensidad transmite información a la capa siguiente.

La pregunta más importante que debemos saber responder con claridad en un examen es: **¿qué ocurriría si quitáramos las funciones de activación no lineales (o usáramos simplemente la función identidad $f(z)=z$) en una red neuronal profunda?** La respuesta matemática es demoledora: **la composición de funciones lineales es siempre otra función lineal**. Si apilamos dos capas lineales $W_2(W_1 \mathbf{x} + \mathbf{b}_1) + \mathbf{b}_2$, podemos reagrupar los productos en una sola matriz equivalente $W_{\text{eq}} = W_2 W_1$ y un único vector $\mathbf{b}_{\text{eq}} = W_2 \mathbf{b}_1 + \mathbf{b}_2$. Dicho de otro modo, una red de 100 capas sin activaciones no lineales **colapsa matemáticamente a una sola capa lineal**, exactamente igual de limitada que una regresión lineal o un perceptrón simple: sería totalmente incapaz de resolver XOR, reconocer imágenes o modelar el lenguaje natural.

Ahora bien, no sirve cualquier función no lineal. Como entrenamos las redes mediante **Backpropagation**, necesitamos funciones que sean **diferenciables** y cuyas derivadas permitan que la señal de error viaje sin destruirse desde la última capa hasta la primera. Todo el catálogo de activaciones que estudiaremos a continuación responde a la lucha histórica contra los **dos grandes enemigos del gradiente en redes profundas**:

1. **Desvanecimiento del gradiente (*Vanishing Gradient*):** cuando la derivada de la activación es muy pequeña (cercana a $0$), al multiplicarse capa tras capa por la regla de la cadena el gradiente decrece exponencialmente hasta desaparecer. Las capas iniciales dejan de recibir señal de corrección y la red se estanca sin aprender.
2. **Explosión del gradiente (*Exploding Gradient*) y neuronas muertas (*Dying ReLU*):** en el extremo opuesto, derivadas o pesos excesivos multiplicados repetidamente hacen crecer los gradientes sin control hasta provocar divergencias y desbordamientos numéricos (**NaN**); por otro lado, las funciones que anulan por completo su derivada en la mitad negativa pueden dejar neuronas permanentemente bloqueadas.

---

## 2. Recorrido narrativo por las 12 funciones de activación

Antes de analizar cada familia, observa con calma las ocho curvas y sus derivadas exactas en la figura siguiente: fíjate especialmente en dónde se aplana la curva azul $f(x)$ (en esas zonas la curva roja discontinua $f'(x)$ cae a cero y el aprendizaje se frena).

![Funciones de activación y derivadas exactas](../../assets/img/02_activaciones_y_derivadas.png)

### 2.1 Funciones básicas: por qué no sirven para capas ocultas

1. **Escalón binario (*Binary Step*):** devuelve $0$ si $x < 0$ y $1$ si $x \ge 0$, exactamente como en las neuronas clásicas de umbral. Aunque es no lineal, presenta un defecto insalvable para el aprendizaje profundo: es plana en todas partes excepto en el salto de $x = 0$, de modo que su derivada vale **$f'(x) = 0$ casi en todo punto**. Al multiplicar por $0$ en Backpropagation, los pesos jamás se actualizan. Además, al emitir solo $0$ o $1$, tampoco permite distinguir cómodamente múltiples clases.
2. **Función Lineal o Identidad ($f(x) = x$):** su derivada es constante ($f'(x) = 1$) y no depende del valor de entrada $x$. Como ya demostramos, usarla en capas ocultas hace que toda la profundidad de la red colapse en una sola transformación lineal. Sin embargo, cumple un papel insustituible en un lugar muy concreto: la **capa de salida en problemas de regresión**, donde necesitamos que la red pueda predecir cualquier número real sin acotarlo a un intervalo cerrado (por ejemplo, el precio de una vivienda o una temperatura).

### 2.2 La familia sigmoidal: suaves, acotadas… pero saturadas

3. **Sigmoide o Logística:** transforma cualquier número real en una curva suave con forma de «S» comprendida estrictamente entre $0$ y $1$:

$$f(x) = \sigma(x) = \frac{1}{1 + e^{-x}}, \qquad f'(x) = \sigma(x)\bigl(1 - \sigma(x)\bigr)$$

   Su lectura intuitiva es muy atractiva porque cualquier salida en $(0, 1)$ puede interpretarse directamente como una **probabilidad**. Sin embargo, en las capas ocultas de redes profundas sufre dos problemas graves que se aprecian claramente en el primer panel de la figura anterior:
   * **Saturación y desvanecimiento del gradiente:** la curva solo tiene pendiente apreciable en una franja central estrecha ($x \in [-3, 3]$), y aun en su punto más favorable ($x = 0$) su derivada máxima vale apenas **$0{,}25$**. Para valores grandes (positivos o negativos) la curva se vuelve casi horizontal y $f'(x) \approx 0$. Si apilamos varias capas con sigmoide, multiplicar repetidamente factores menores o iguales a $0{,}25$ aplasta el gradiente hacia cero en muy pocas capas.
   * **Salidas no centradas en cero:** como $\sigma(x)$ es siempre positiva, todas las activaciones que llegan a la capa siguiente tienen el mismo signo; esto fuerza a que los gradientes de los pesos de una misma neurona sean todos positivos o todos negativos a la vez, obligando al optimizador a avanzar en un lento y molesto zig-zag.

   Por todo ello, hoy **se evita la sigmoide en capas ocultas** (con la notable excepción de las compuertas de LSTM y GRU, que justamente necesitan filtros en $[0, 1]$) y se reserva para la **capa de salida en clasificación binaria y en clasificación multietiqueta**.

4. **Tangente hiperbólica ($\tanh$):** puede verse como una versión reescalada y desplazada de la sigmoide cuyo rango pasa a ser $(-1, 1)$:

$$f(x) = \tanh(x) = \frac{e^x - e^{-x}}{e^x + e^{-x}}, \qquad f'(x) = 1 - \tanh^2(x)$$

   Como vemos en el segundo panel de la figura, $\tanh$ aporta **dos mejoras claras respecto a la sigmoide**: primero, está **centrada en cero**, por lo que sus salidas mezclan valores positivos y negativos con media cercana a cero, facilitando enormemente el entrenamiento de la capa posterior; segundo, su pendiente en el origen alcanza exactamente **$f'(0) = 1$** (cuatro veces más fuerte que el $0{,}25$ de la sigmoide). Por esta razón, en capas ocultas **siempre se prefiere $\tanh$ antes que sigmoide**. No obstante, sigue aplanándose en ambos extremos, así que en redes feedforward o CNN muy profundas continúa sufriendo *vanishing gradient*; su territorio natural hoy son las **redes recurrentes (RNN, LSTM, GRU)**.

### 2.3 La familia rectificada: la revolución de ReLU y sus variantes

5. **ReLU (*Rectified Linear Unit*):** cambió la historia del Deep Learning con una idea sorprendentemente simple: dejar pasar intactos los valores positivos y apagar en cero todos los negativos:

$$f(x) = \max(0, x), \qquad f'(x) = \begin{cases} 1 & \text{si } x \ge 0 \\ 0 & \text{si } x < 0 \end{cases}$$

   ¿Por qué se convirtió en la **activación por defecto para capas ocultas** (MLP y CNN)? Por tres motivos claros: es **computacionalmente baratísima** (solo compara con cero, sin costosas exponenciales), produce **activaciones dispersas** (muchas neuronas se apagan a la vez, haciendo la representación más eficiente) y, sobre todo, **no se satura jamás en la zona positiva** porque su derivada vale constantemente $1$ para todo $x > 0$, evitando el desvanecimiento del gradiente y acelerando drásticamente la convergencia.

   Su punto débil tiene nombre propio: el **problema de extinción de ReLU (*Dying ReLU*)**. Si durante el entrenamiento una actualización brusca de pesos (por ejemplo, con una tasa de aprendizaje alta) hace que una neurona reciba entradas negativas para todos los datos del conjunto, su salida es siempre $0$ y su derivada es exactamente $0$. Al multiplicarse el gradiente por $0$, sus pesos nunca volverán a cambiar: esa neurona ha «muerto» de forma irreversible y deja de contribuir a la red.

6. **Leaky ReLU (*ReLU con fugas*):** nace específicamente para curar el *Dying ReLU*. En lugar de aplastar a cero los valores negativos, mantiene una pequeña pendiente constante $\alpha$ (típicamente $\alpha = 0{,}01$ o $0{,}1$):

$$f(x) = \max(\alpha x, x), \qquad f'(x) = \begin{cases} 1 & \text{si } x \ge 0 \\ \alpha & \text{si } x < 0 \end{cases}$$

   Al no anularse nunca la derivada, las neuronas siempre conservan una «vía de escape» para recuperarse. Sus inconvenientes son que $\alpha$ debe elegirse manualmente como hiperparámetro y que el aprendizaje en la región negativa es lento y a veces menos consistente.

7. **Parametric ReLU (PReLU):** lleva Leaky ReLU un paso más allá convirtiendo la pendiente negativa $a$ en un **parámetro entrenable más**, ajustado por Backpropagation junto con los pesos de la red: $f(x) = \max(a x, x)$. Se adapta automáticamente a cada problema cuando Leaky ReLU no rinde bien, aunque añade parámetros extra que pueden incrementar el riesgo de sobreajuste si el conjunto de datos es pequeño.

8. **ELU (*Exponential Linear Unit*):** sustituye el quiebro brusco de Leaky ReLU por una curva **exponencial suave** en la zona negativa que satura hacia $-\alpha$:

$$f(x) = \begin{cases} x & \text{si } x \ge 0 \\ \alpha(e^x - 1) & \text{si } x < 0 \end{cases}, \qquad f'(x) = \begin{cases} 1 & \text{si } x \ge 0 \\ f(x) + \alpha = \alpha e^x & \text{si } x < 0 \end{cases}$$

   Como muestra el quinto panel de la figura, ELU evita las neuronas muertas, es diferenciable con suavidad en $x = 0$ y, al generar salidas negativas acotadas, empuja la media de las activaciones más cerca de cero que ReLU. A cambio, resulta más lenta de calcular por la función exponencial, $\alpha$ no se aprende y puede favorecer gradientes explosivos si no se controla bien el entrenamiento.

### 2.4 Activaciones modernas y redes autonormalizantes

La fila inferior de la figura recoge tres activaciones diseñadas para arquitecturas profundas contemporáneas:

9. **Swish (Google, *self-gated*):** multiplica la entrada por su propia sigmoide, $f(x) = x \cdot \sigma(x) = \frac{x}{1 + e^{-x}}$. Observa en su gráfica un rasgo geométrico llamativo: es suave, ilimitada por arriba, acotada por abajo y **no monótona**, pues presenta un pequeño «valle» negativo justo antes del cero. Eso le permite conservar pequeños valores negativos que aún aportan información mientras suprime los muy negativos. Empíricamente iguala o supera a ReLU en redes muy profundas (**más de 40 capas**) y hoy es la pieza base de **SwiGLU** en los LLMs modernos (Módulo 10).
10. **GELU (*Gaussian Error Linear Unit*):** parte de una intuición probabilística elegante que combina el espíritu de **ReLU**, **Dropout** y **Zoneout**. En lugar de decidir de forma tajante si dejar pasar o anular una entrada (0 o 1 como ReLU) o hacerlo completamente al azar (como Dropout), GELU pondera la entrada $x$ según la probabilidad de que una variable normal estándar $X \sim \mathcal{N}(0, 1)$ sea menor o igual que $x$, es decir, su función de distribución acumulada $\Phi(x)$:

$$f(x) = x\,\Phi(x) \approx 0{,}5\,x\left(1 + \tanh\!\left[\sqrt{\frac{2}{\pi}}\left(x + 0{,}044715\,x^3\right)\right]\right)$$

    La motivación es que las activaciones internas de una red (especialmente con normalización) tienden a distribuirse de forma aproximadamente gaussiana: cuanto más positiva es $x$, más probable es conservarla intacta; cuanto más negativa, más suavemente se atenúa hacia cero. Es la **activación estándar en Transformers y PLN** (**BERT, RoBERTa, ALBERT, GPT**), además de rendir muy bien en visión y voz.
11. **SELU (*Scaled Exponential Linear Unit*):** es una versión escalada de ELU, $f(\alpha, x) = \lambda \cdot \text{ELU}_\alpha(x)$ con constantes fijas teóricas ($\lambda \approx 1{,}0507$, $\alpha \approx 1{,}6733$), creada para construir **redes neuronales autonormalizantes**. Gracias a que emite valores positivos y negativos (centrando la media) y a que su pendiente en la zona positiva es $\lambda > 1$ (capaz de reamplificar varianzas que hayan disminuido), consigue mantener automáticamente las activaciones cerca de media $0$ y varianza $1$ a través de las capas sin necesitar capas externas de normalización. Su desventaja es que impone condiciones estrictas de arquitectura e inicialización y está menos extendida en CNN/RNN frente a la dupla ReLU + BatchNorm.

### 2.5 Softmax y el porqué de su acoplamiento con la Entropía Cruzada

12. **Softmax (capa de salida para clasificación multiclase excluyente):** cuando una red debe decidir entre $K$ clases mutuamente excluyentes (por ejemplo, identificar qué dígito del 0 al 9 aparece en una imagen), la última capa produce un vector de puntuaciones crudas o *logits* $\mathbf{z} = (z_1, \dots, z_K)$. Softmax aplica la exponencial a cada puntuación y la divide entre la suma de todas las exponenciales:

$$y_i = \operatorname{softmax}(z_i) = \frac{e^{z_i}}{\sum_{j=1}^{K} e^{z_j}}, \qquad \text{cumpliendo } y_i \in (0, 1) \text{ y } \sum_{i=1}^{K} y_i = 1$$

En términos intuitivos, la exponencial cumple dos funciones a la vez: vuelve todos los números estrictamente positivos y **amplifica las diferencias** entre el candidato ganador y los demás; dividir por la suma garantiza que el resultado sea una **distribución de probabilidad válida** que suma exactamente $1$. De hecho, la regresión Softmax (o logística multinomial) generaliza directamente la regresión logística binaria a $K$ clases.

Una pregunta teórica muy valiosa para el examen es: **¿por qué en clasificación multiclase usamos siempre Softmax junto con Entropía Cruzada, en lugar de varias Sigmoides con Error Cuadrático Medio (MSE)?** Hay dos razones contundentes:

* **Coherencia probabilística:** si ponemos $K$ sigmoides independientes a la salida, la red puede devolver $[0{,}8,\; 0{,}9,\; 0{,}7]$, cuyas probabilidades suman $2{,}4$ y no representan clases excluyentes (eso solo tiene sentido en problemas **multietiqueta**, donde una misma foto puede contener a la vez «playa», «perro» y «pelota»).
* **Rescate del gradiente ante errores enormes:** imagina que la clase verdadera es $t = 1$ y la red se equivoca estrepitosamente prediciendo $y = 0{,}000001$ ($10^{-6}$). Bajo MSE con sigmoide, el gradiente lleva multiplicado el factor $y(1 - y) \approx 10^{-6}$: cuanto más grave es el error en la zona saturada, **más pequeño es el gradiente** y más lento corrige la red. En cambio, al acoplar **Softmax** con la **Entropía Cruzada** $C = -\sum_{j=1}^{K} t_j \log y_j$, la derivada de la pérdida respecto a la probabilidad ($\frac{\partial C}{\partial y_j} = -\frac{t_j}{y_j}$) se dispara cuando $y_j \to 0$ y **cancela algebraicamente la saturación de Softmax**, dejando un gradiente limpio, estable y directamente proporcional al error cometido:

$$\frac{\partial C}{\partial z_i} = y_i - t_i$$

Esta pequeña ecuación dice algo precioso: el empujón de corrección sobre el *logit* $z_i$ es exactamente igual a la diferencia entre la probabilidad predicha y la etiqueta real. Si el error es enorme, la corrección es fuerte; cuando la predicción converge a la verdad, el gradiente se apaga suavemente.

---

## 3. Guía práctica de selección para el examen

En una pregunta de desarrollo sobre qué función elegir en cada parte de una red neuronal, resume siempre la decisión distinguiendo entre **capas ocultas** y **capa de salida**:

| Ubicación / Tipo de problema | Función recomendada | Razón principal |
|---|---|---|
| **Capas ocultas (regla general: MLP y CNN)** | **ReLU** (si aparecen neuronas muertas: **Leaky ReLU, PReLU o ELU**) | Rápida, sin saturación en $x > 0$, convergencia veloz |
| **Capas ocultas muy profundas ($> 40$ capas)** | **Swish** | Suave y no monótona; supera a ReLU a gran profundidad |
| **Capas ocultas en Transformers / PLN** | **GELU** (o **SwiGLU** en LLMs actuales) | Estándar en BERT y GPT; ponderación suave gaussiana |
| **Redes recurrentes (RNN / LSTM / GRU)** | **Tanh** (estados internos) y **Sigmoide** (puertas en $[0, 1]$) | Acotadas y centrada en cero ($\tanh$); puertas como válvulas $[0,1]$ |
| **Capa de salida — Regresión** | **Lineal** ($f(x)=x$; o ReLU si el valor es siempre $\ge 0$) | Sin cotas superiores ni inferiores |
| **Capa de salida — Clasificación binaria** | **Sigmoide** | Emite directamente $P(y=1 \mid \mathbf{x}) \in (0, 1)$ |
| **Capa de salida — Clasificación multiclase** | **Softmax** (+ Entropía Cruzada) | Probabilidades excluyentes que suman $1$; gradiente $y_i - t_i$ |
| **Capa de salida — Clasificación multietiqueta** | **Sigmoide** independiente por cada etiqueta | Permite activar simultáneamente varias clases no excluyentes |

---

## 4. Ejemplo numérico resuelto: cálculo de Softmax y su gradiente

Supongamos que un clasificador de 3 clases emite los *logits* $\mathbf{z} = [1{,}8,\; 0{,}9,\; 0{,}68]$:

1. Calculamos las exponenciales: $e^{1{,}8} \approx 6{,}05$, $\; e^{0{,}9} \approx 2{,}46$ y $e^{0{,}68} \approx 1{,}97$.
2. Sumamos los tres resultados para obtener el denominador normalizador: $S = 6{,}05 + 2{,}46 + 1{,}97 = 10{,}48$.
3. Dividimos cada exponencial por $S$ para obtener la distribución de probabilidad:
   $$\mathbf{y} = \left[\frac{6{,}05}{10{,}48},\; \frac{2{,}46}{10{,}48},\; \frac{1{,}97}{10{,}48}\right] \approx [0{,}58,\; 0{,}23,\; 0{,}19]$$
4. El modelo predice la clase `0` con un $58\%$ de probabilidad. Si la etiqueta correcta en realidad era la clase `1` ($\mathbf{t} = [0, 1, 0]$), el gradiente respecto a los *logits* bajo Entropía Cruzada resulta inmediato: $\mathbf{y} - \mathbf{t} = [0{,}58,\; -0{,}77,\; 0{,}19]$, empujando hacia arriba el *logit* de la clase `1` y reduciendo los de las otras dos.

---

## 5. ⚠️ Alertas de examen y erratas de las diapositivas

* **Derivada de Tanh (`Tema 2-7`, p. 32):** la figura original contiene la errata `1=tanh^2(x)` y un pico mal dibujado en $1{,}5$. La derivada exacta es **$1 - \tanh^2(x)$** y su máximo en $x = 0$ es exactamente **$1{,}0$**.
* **Derivada de ReLU (`Tema 2-7`, p. 39):** el gráfico la dibuja a altura $0{,}5$, pero para $x > 0$ la pendiente vale exactamente **$1$**.
* **Leaky ReLU (`Tema 2-7`, pp. 43 y 45):** las diapositivas mezclan $\alpha = 0{,}1$ en la expresión y $\alpha = 0{,}01$ en el dibujo de la derivada; en el examen escríbela en general con $\alpha$ (indicando que el valor habitual es $0{,}01$).
* **ELU (`Tema 2-7`, pp. 51 y 54):** el texto la llama por error «curva logarítmica», pero $\alpha(e^x - 1)$ es claramente una **curva exponencial**.
* **Softmax (`Tema 2-7`, p. 65):** las diapositivas confunden la salida de Softmax con un vector *one-hot* (`[1, 0, 0]`). Recuerda que Softmax siempre devuelve **probabilidades estrictamente positivas que suman $1$** (`[0.58, 0.23, 0.19]`); el vector *one-hot* solo aparece si aplicamos después un `argmax` para tomar la decisión discreta.

---

## 6. Autoevaluación rápida (estilo desarrollo)

1. Justifica por qué una red neuronal profunda pierde toda su ventaja si prescindimos de las **funciones de activación no lineales**.
2. Compara **Sigmoide** y **Tangente hiperbólica ($\tanh$)** explicando sus rangos, centrado en cero, magnitud máxima de derivada y relación con el **desvanecimiento del gradiente**.
3. Explica en qué consiste el problema de **Dying ReLU** y cómo intentan resolverlo **Leaky ReLU**, **PReLU** y **ELU**, señalando las ventajas e inconvenientes de cada propuesta.
4. Justifica con claridad por qué en clasificación multiclase combinamos **Softmax + Entropía Cruzada** en lugar de **Sigmoide + MSE**, y qué significa intuitivamente que $\frac{\partial C}{\partial z_i} = y_i - t_i$.
5. Explica el funcionamiento y casos de uso preferentes de las activaciones modernas **Swish**, **GELU** y **SELU**.
