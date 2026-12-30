# Módulo 09 · Redes Neuronales Recurrentes (RNN), BPTT, GRU, LSTM y Bi-LSTM

> **Fuentes integradas:** *Redes Neuronales Recurrentes — Tema 12-21* (109 págs.) y *Bi-LSTM-6* (26 págs.).

---

## 1. Por qué las redes *feedforward* no bastan para secuencias

Tanto el Perceptrón Multicapa (MLP) como las CNN clásicas trabajan bajo dos suposiciones rígidas: que **cada entrada es independiente de la anterior** y que todas las entradas y salidas tienen un **tamaño fijo**. Pero gran parte de los datos del mundo real son **secuencias con autocorrelación temporal y longitud variable**: una frase puede tener 4 o 60 palabras, un audio puede durar 2 segundos o una hora, y el valor bursátil o meteorológico de hoy depende fuertemente de lo que ocurrió ayer y la semana pasada.

Las **Redes Neuronales Recurrentes (RNN)** resuelven este reto añadiendo un **bucle de retroalimentación en su capa oculta**: la red mantiene un **estado oculto $\mathbf{h}^t$ que actúa como memoria interna**, actualizándolo en cada paso de tiempo $t$ al combinar lo nuevo que entra ($\mathbf{x}^t$) con el recuerdo acumulado del instante anterior ($\mathbf{h}^{t-1}$). Y lo más ingenioso: **reutiliza exactamente las mismas matrices de pesos en todos los instantes de tiempo**, de modo que puede procesar secuencias de longitud arbitraria sin que crezca el número de parámetros.

Este módulo cuenta el arco completo de la familia recurrente:
1. Cómo funciona y se entrena una **RNN básica** mediante **despliegue (*unfolding*) y BPTT**, y por qué su gradiente se desvanece o explota en secuencias largas.
2. Cómo las **RNN con puertas** (**LSTM** y su simplificación **GRU**) inventaron un mecanismo de memoria controlada que permite recordar información lejana.
3. Cómo **Bi-LSTM** incorpora además el contexto futuro leyendo la secuencia en ambos sentidos, y cuáles son las **cinco topologías de secuencia de Karpathy**.

---

## 2. RNN Básica, Despliegue (*Unfolding*) y BPTT

Observa la figura siguiente antes de pasar a las ecuaciones: a la izquierda ves cómo el bucle compacto de una RNN se despliega en el tiempo convirtiéndose en una cadena de copias con pesos compartidos (base del algoritmo BPTT), y a la derecha tienes el mapa de las cinco topologías de entrada/salida de Karpathy.

![RNN Unfolding, BPTT y Topologías de Karpathy](../../assets/img/09_rnn_unfolding_y_karpathy.png)

### 2.1 Funcionamiento paso a paso y pesos compartidos
En cada instante $t = 1, \dots, T$, una RNN básica toma el vector de entrada actual $\mathbf{x}^t$ y su estado oculto previo $\mathbf{h}^{t-1}$, los mezcla mediante dos matrices de pesos compartidos ($W_{hx}$ y $W_{hh}$) y aplica una activación no lineal $g_1$ (normalmente **$\tanh$**, aunque a veces ReLU). A partir de ese nuevo estado oculto genera, si corresponde, la salida $\mathbf{y}^t$:

$$\mathbf{h}^t = g_1\!\left(W_{hh}\,\mathbf{h}^{t-1} + W_{hx}\,\mathbf{x}^t + \mathbf{b}_h\right), \qquad \mathbf{y}^t = g_2\!\left(W_{yh}\,\mathbf{h}^t + \mathbf{b}_y\right)$$

*Traducción a palabras:* piensa en $\mathbf{h}^t$ como un resumen en evolución constante de todo lo que la red ha leído hasta el momento $t$. Al compartir $W_{hh}$, $W_{hx}$ y $W_{yh}$ en todos los pasos, un patrón aprendido al principio de una frase sirve igualmente si aparece al final, y el modelo admite frases de cualquier longitud con un número constante de parámetros.

### 2.2 Entrenamiento por *Backpropagation Through Time* (BPTT) y por qué falla la memoria larga
Para entrenar la red aplicamos la idea que ya anticiparon Rumelhart, Hinton y Williams en 1986: **desplegamos (*unfold*) la recurrencia durante los $T$ pasos de la secuencia**, obteniendo una red *feedforward* profunda de $T$ capas con pesos repetidos cuya pérdida total es la suma (o promedio) de los errores en cada paso temporal, $\mathcal{L} = \sum_{t=1}^{T} \mathcal{L}(\hat{\mathbf{y}}^t, \mathbf{y}^t)$. El algoritmo **BPTT** consiste en recorrer la secuencia hacia adelante acumulando los errores, y luego retropropagar hacia atrás desde $t = T$ hasta $t = 1$ sumando las contribuciones al gradiente de todas las apariciones temporales de los pesos compartidos.

Aquí emerge el talón de Aquiles matemático de las RNN simples. Al derivar el estado oculto $h_t = f(x_t, h_{t-1}, w_h)$ respecto a los pesos recurrentes $w_h$, como $h_{t-1}$ también depende de $w_h$, la regla de la cadena produce una suma donde cada paso lejano $i$ llega multiplicado por un **producto largo de derivadas intermedias**:

$$\frac{\partial h_t}{\partial w_h} = \frac{\partial f_t}{\partial w_h} + \sum_{i=1}^{t-1}\left(\prod_{j=i+1}^{t}\frac{\partial f_j}{\partial h_{j-1}}\right)\frac{\partial f_i}{\partial w_h}$$

¿Qué ocurre cuando intentamos conectar información separada por muchas palabras ($t - i$ grande), como en el famoso ejemplo *«Crecí en **Francia**... [varias frases sobre mi vida] ...hablo **francés** con fluidez»*?
* Si los factores $\frac{\partial f_j}{\partial h_{j-1}}$ dentro del producto son menores que $1$ (algo habitual al usar $\tanh$ o pesos pequeños), al multiplicarlos decenas de veces el gradiente **se desvanece exponencialmente hacia cero (*Vanishing Gradient*)**. La red solo recibe señal de las últimas palabras y **olvida por completo el contexto lejano** (*Francia*).
* Si esos factores son mayores que $1$, el producto **explota exponencialmente (*Exploding Gradient*)**, desestabilizando por completo los pesos con valores `NaN`.

Un punto muy valorado en el examen es **no mezclar los remedios de ambos fenómenos**, ya que tienen soluciones específicas distintas:

| Problema en RNN | Remedios específicos |
|---|---|
| **Explosión del gradiente (*Exploding*)** | 1. ***Gradient Clipping*:** si la norma del gradiente supera un umbral $C$, se reescala para acotar $\|\nabla \mathcal{L}\| \le C$ (mantiene la dirección pero frena el salto).<br>2. ***Truncated BPTT* (TBPTT):** limita hacia atrás cuántos pasos temporales se retropropaga el error.<br>3. **Inicialización identidad** de la matriz recurrente $W_{hh}$. |
| **Desvanecimiento del gradiente (*Vanishing*)** | 1. **Arquitecturas con puertas: LSTM y GRU** *(la solución principal)*.<br>2. Elección cuidadosa de activaciones.<br>3. Inicialización adecuada de pesos. |

---

## 3. RNN con Puertas (*Gated RNNs*): LSTM y GRU

Para curar la amnesia a largo plazo de las RNN simples nacieron las arquitecturas con **puertas (*gates*)**. Una puerta no es más que una pequeña capa con activación **sigmoide** $\Gamma = \sigma(W x_t + U h_{t-1} + b)$ que produce un vector de números entre **$0$ y $1$** y se aplica mediante el **producto elemento a elemento de Hadamard ($\odot$)** sobre la información: un `0` cierra la compuerta bloqueando por completo esa coordenada; un `1` la deja abierta dejando pasar el recuerdo intacto.

Observa con atención los tres paneles de la siguiente figura para ver cara a cara el interior de **LSTM**, el interior simplificado de **GRU** y el doble recorrido de **Bi-LSTM**.

![Celdas LSTM, GRU y arquitectura Bi-LSTM](../../assets/img/09_lstm_gru_bilstm.png)

### 3.1 LSTM — *Long Short-Term Memory* (Hochreiter & Schmidhuber, 1997)

La genialidad de **LSTM** consiste en separar la memoria de trabajo a corto plazo (el estado oculto $h_t$) de una **memoria a largo plazo independiente llamada estado de celda (*cell state*, $c_t$)**. Imagina $c_t$ como una **cinta transportadora** (la línea horizontal superior en el panel 1 de la figura) que recorre toda la secuencia con interacciones casi lineales: en vez de machacar la memoria con una matriz y una $\tanh$ en cada instante, la celda solo borra lo que ya no sirve y suma información nueva. Esto crea un **«carrusel de errores constante» (*Constant Error Carousel*)** que actúa como una autopista limpia —muy análoga a la de ResNet— para que los gradientes viajen decenas o cientos de pasos atrás sin desvanecerse.

Veamos cómo colaboran sus **tres puertas** siguiendo una frase real (*«**Juan** salió de casa muy temprano. Más tarde, **María** llegó y **ella**...»*):

1. **Puerta de olvido ($f_t$):** mira la palabra nueva ($x_t$, por ejemplo *«María»*) y el estado previo ($h_{t-1}$) para decidir **qué información antigua de la cinta $c_{t-1}$ debemos borrar** (por ejemplo, olvidar que el sujeto anterior era masculino porque acaba de aparecer un sujeto femenino nuevo):
   $$f_t = \sigma\!\left(W_f x_t + U_f h_{t-1} + b_f\right)$$
2. **Puerta de entrada o actualización ($i_t$) y estado candidato ($\tilde{c}_t$):** la red propone nueva información candidata con $\tanh$ ($\tilde{c}_t$, p. ej. «nuevo sujeto femenino») y la puerta $i_t$ decide **qué fracción de esa novedad merece guardarse** en la memoria larga:
   $$i_t = \sigma\!\left(W_i x_t + U_i h_{t-1} + b_i\right), \qquad \tilde{c}_t = \tanh\!\left(W_c x_t + U_c h_{t-1} + b_c\right)$$
3. **Actualización aditiva de la cinta transportadora ($c_t$):** multiplica la memoria vieja por la puerta de olvido y le suma la memoria nueva filtrada por la puerta de entrada:
   $$c_t = f_t \odot c_{t-1} + i_t \odot \tilde{c}_t$$
4. **Puerta de salida ($o_t$) y nuevo estado oculto ($h_t$):** no toda la memoria a largo plazo hace falta en este instante exacto; la puerta de salida $o_t$ filtra una versión suavizada de la celda ($\tanh(c_t)$) para exponer solo lo relevante en la predicción actual (por ejemplo, elegir el pronombre *«ella»*):
   $$o_t = \sigma\!\left(W_o x_t + U_o h_{t-1} + b_o\right), \qquad h_t = o_t \odot \tanh(c_t)$$

*(Nota de equivalencia de notación: en el PDF de Bi-LSTM con notación de Andrew Ng, las puertas se llaman $\Gamma_f, \Gamma_u, \Gamma_o$ y el estado oculto $a^{\langle t \rangle}$, pero las ecuaciones son exactamente las mismas).*

El curso destaca además **dos variantes clásicas de LSTM**:
* **Conexiones de mirilla (*Peephole connections*, Gers & Schmidhuber 2000):** permiten a las puertas echar un vistazo directo al propio estado de celda ($C_{t-1}$ dentro de $f_t$ e $i_t$, y $C_t$ dentro de $o_t$), afinando decisiones que dependen del contenido interno acumulado.
* **Puertas de olvido y entrada acopladas:** en lugar de decidir por separado qué borrar y qué añadir, una sola puerta regula el equilibrio: solo se añade nueva información en los huecos que se acaban de olvidar ($c_t = f_t \odot c_{t-1} + (1 - f_t) \odot \tilde{c}_t$).

### 3.2 GRU — *Gated Recurrent Unit* (Cho et al., 2014)

Diecisiete años después, **GRU** demostró que se podía conservar casi toda la eficacia de LSTM con una arquitectura más ligera: **fusiona el estado de celda y el estado oculto en un único vector $h_t$**, elimina la puerta de salida y emplea únicamente **dos puertas** (panel 2 de la figura):

* **Puerta de actualización ($z_t$):** decide simultáneamente cuánto conservar del pasado y cuánto aceptar del candidato nuevo (como una puerta de olvido y entrada acoplada).
* **Puerta de reinicio ($r_t$):** decide cuánto del estado pasado $h_{t-1}$ debe tenerse en cuenta al calcular el nuevo estado candidato $\hat{h}_t$:

$$\begin{aligned}
z_t &= \sigma\!\left(W_z x_t + U_z h_{t-1} + b_z\right), & r_t &= \sigma\!\left(W_r x_t + U_r h_{t-1} + b_r\right) \\
\hat{h}_t &= \tanh\!\left(W_h x_t + U_h (r_t \odot h_{t-1}) + b_h\right), & h_t &= z_t \odot \hat{h}_t + (1 - z_t) \odot h_{t-1}
\end{aligned}$$

**¿Cuándo elegir GRU frente a LSTM?** Como GRU tiene **menos parámetros** (2 puertas y 1 estado frente a 3 puertas y 2 estados), se entrena más rápido y suele rendir igual o incluso mejor cuando trabajamos con **conjuntos de datos pequeños**; LSTM, al ser más expresiva y flexible, conserva cierta ventaja en secuencias muy largas y complejas con grandes volúmenes de datos.

---

## 4. Bi-LSTM, Deep RNN y las 5 Topologías de Karpathy

### 4.1 Redes Recurrentes Bidireccionales (Bi-RNN / Bi-LSTM)
Una RNN o LSTM normal es **causal**: al leer la palabra $t$, solo conoce el pasado ($1 \dots t$). Sin embargo, en el lenguaje humano a menudo **necesitamos leer lo que viene después para entender lo que acabamos de leer**. Fíjate en los dos ejemplos clásicos del curso:
* *«He said, 'Teddy **bears** are on sale!'»* frente a *«He said, 'Teddy **Roosevelt** was a great president!'»*: mirando solo las tres primeras palabras es imposible saber si `Teddy` es un peluche o un presidente; la pista está en el futuro.
* *«**Rodilla** es algo que aparece en traumatología»* frente a *«**Rodilla** es un local donde comer»*: el significado de la primera palabra solo se desambigua al leer el final de la frase.

La solución (**Schuster y Paliwal, 1997/1999**, panel 3 de la figura) es la **Bi-LSTM** (esquema genérico aplicable a RNN, LSTM o GRU): ejecuta **dos redes independientes en paralelo**, una que recorre la secuencia de izquierda a derecha (**pasado $\to$ futuro**, $A$) y otra que la recorre de derecha a izquierda (**futuro $\to$ pasado**, $A'$). En cada paso temporal $t$, sus dos salidas se combinan mediante **concatenación** (la opción más habitual), **suma**, **promedio** o **multiplicación**.

Las Bi-LSTM brillan en reconocimiento de entidades nombradas (NER), análisis de sentimientos, clasificación de texto, traducción, voz, predicción de estructura de proteínas y embeddings contextuales como **ELMo**. Su **gran contrapartida práctica** es que resultan **mucho más lentas y costosas** en cómputo y memoria (duplican las operaciones y exigen disponer de la secuencia completa antes de emitir una salida), por lo que solo conviene usarlas cuando el contexto futuro aporte valor real.

### 4.2 Deep RNN (DRNN) y las 5 Topologías de Secuencia (Karpathy)
Igual que apilamos capas en una CNN, podemos apilar varias capas recurrentes una encima de otra formando una **Deep RNN (DRNN)** para aprender representaciones temporales jerárquicas. Además, gracias a su flexibilidad, las RNN soportan **cinco topologías entrada–salida** (panel derecho de la primera figura):
1. **One-to-one ($1 \to 1$):** entrada fija a salida fija (equivalente a una red *feedforward* clásica).
2. **One-to-many ($1 \to N$):** una entrada única produce una secuencia (ej. *Image Captioning*: generar una frase describiendo una foto, o generación de música).
3. **Many-to-one ($N \to 1$):** una secuencia completa produce una sola etiqueta (ej. análisis de sentimientos o clasificación de reseñas).
4. **Many-to-many sincronizada ($N \to N$):** una etiqueta en cada instante temporal (ej. etiquetado gramatical POS, NER o etiquetado de vídeo fotograma a fotograma).
5. **Many-to-many asíncrona ($N \to M$):** lee primero toda la secuencia de entrada y después genera una salida de longitud distinta (ej. traducción automática *Encoder–Decoder*).

### 4.3 El límite estructural que conduce al Transformer
Aunque LSTM, GRU y Bi-LSTM supusieron un avance colosal, arrastraban **una limitación estructural imposible de eliminar**: son **estrictamente secuenciales**. Para calcular $\mathbf{h}^{50}$ hay que haber calculado antes $\mathbf{h}^{49}, \mathbf{h}^{48}, \dots, \mathbf{h}^1$, lo que impide paralelizar el entrenamiento a lo largo del tiempo en GPU y hace lentísimo y frágil entrenar modelos gigantes sobre textos muy largos. Romper esta barrera secuencial fue el motivo exacto del nacimiento del **Transformer** (Módulo 10).

---

## 5. ⚠️ Alertas de examen y erratas de las diapositivas

* **Regla de la cadena en BPTT (`Tema 12-21`, pp. 31–32):** las diapositivas escriben erróneamente $\frac{\partial l}{\partial o_t}\frac{\partial l}{\partial h_t}\frac{\partial l}{\partial w_h}$ (repitiendo $l$ en los tres numeradores). La regla de la cadena correcta es **$\frac{\partial l}{\partial y_t}\frac{\partial y_t}{\partial h_t}\frac{\partial h_t}{\partial w_h}$**.
* **Omisión de $\tanh(c_t)$ en la tabla rápida CS230 (`Tema 12-21`, p. 58):** la tabla resumen escribe $a^{\langle t \rangle} = \Gamma_o \star c^{\langle t \rangle}$, olvidando el $\tanh$. Las ecuaciones formales del propio Tema 12 (pp. 73, 85) y de Bi-LSTM (p. 9) confirman la fórmula exacta: **$h_t = o_t \odot \tanh(c_t)$**.
* **Etiquetas intercambiadas en el dibujo de `Bi-LSTM-6` (p. 9):** el diagrama importado rotula $c^{\langle t \rangle}$ a la izquierda y $c^{\langle t-1 \rangle}$ a la derecha; recuerda que el flujo temporal entra siempre por $c^{\langle t-1 \rangle}$ y sale por $c^{\langle t \rangle}$.

---

## 6. Autoevaluación rápida (estilo desarrollo)

1. Explica cómo procesa secuencias una **RNN simple**, en qué consisten el **despliegue (*unfolding*)** y **BPTT**, y justifica matemáticamente por qué aparecen el **desvanecimiento** y la **explosión del gradiente**.
2. Diferencia con claridad qué técnicas corrigen la **explosión del gradiente** frente a cuáles corrigen el **desvanecimiento del gradiente** en RNN.
3. Explica con tus palabras —apoyándote en una frase de ejemplo y en sus 6 ecuaciones— el funcionamiento interno de una celda **LSTM** (estado de celda, carrusel de errores y sus 3 puertas), y describe las variantes de *peephole* y puertas acopladas.
4. Compara **GRU** frente a **LSTM** en estructura, ecuaciones, complejidad de parámetros y escenarios recomendados.
5. Explica cómo trabaja una **Bi-LSTM**, ilustra con un ejemplo por qué resulta imprescindible el contexto futuro, indica los modos de combinar ambas direcciones y resume las **5 topologías de Karpathy**.
