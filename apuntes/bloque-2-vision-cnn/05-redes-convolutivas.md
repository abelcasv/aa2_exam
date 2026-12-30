# Módulo 05 · Redes Neuronales Convolutivas (CNN): Fundamentos

> **Fuente integrada:** *Redes Convolutivas — Tema 5-9-5* (81 págs.).

---

## 1. Por qué fracasa un MLP con imágenes y cómo nacen las CNN

Lo primero que debemos preguntarnos al entrar en visión por computador es **por qué no basta con utilizar el Perceptrón Multicapa (MLP) del Bloque 1 para clasificar fotografías**. Imagina una imagen modesta en color de $224 \times 224 \times 3$ píxeles: un MLP nos obliga a **aplanarla** en un único vector unidimensional de $150.528$ números. Al hacer eso provocamos dos desastres simultáneos:

1. **Destruimos la estructura espacial:** en una imagen, los píxeles vecinos están fuertemente correlacionados y forman bordes, contornos y texturas. Al estirar la matriz en una fila interminable, el MLP pierde la noción de qué píxeles estaban arriba, abajo o al lado entre sí.
2. **Explosión inviable de parámetros:** si conectamos ese vector de $150.528$ entradas a una primera capa oculta de solo $1.000$ neuronas densas, ya necesitaríamos más de **150 millones de pesos** en una única capa. El modelo consumiría memoria desorbitada y sobreajustaría de inmediato.

Las **Redes Neuronales Convolutivas (CNN)** —inspiradas biológicamente en los experimentos de **Hubel y Wiesel (1959)** sobre la corteza visual felina, el **Neocognitrón de Fukushima (1980)** y el diseño moderno de **LeNet-5 (LeCun, 1990/1998)**— solucionan ambos problemas trabajando directamente sobre **volúmenes tridimensionales (`alto × ancho × canales`)** gracias a tres principios elegantes:

* **Conectividad local (campo receptivo):** en lugar de mirar la foto entera de golpe, cada neurona observa solo una pequeña ventana o parche espacial (por ejemplo $3 \times 3$ o $5 \times 5$ píxeles), buscando patrones locales.
* **Pesos compartidos (*weight sharing*):** imagina un filtro (*kernel*) como una **pequeña lupa especializada** en detectar un rasgo concreto (un borde vertical, una esquina, un cambio de color). Esa misma lupa se desliza por toda la imagen reutilizando **exactamente los mismos pesos** en cada posición. Si un gato aparece en la esquina superior izquierda o en el centro, el mismo filtro lo detectará igualmente. Esto desploma el número de parámetros, ahorra memoria y mejora radicalmente la generalización.
* **Jerarquía automática de características:** al apilar capas convolutivas una tras otra, la red construye representaciones cada vez más abstractas: las primeras capas detectan bordes simples y orientaciones; las capas intermedias combinan bordes en texturas y partes (ojos, ruedas, orejas); las capas profundas integran esas partes para reconocer objetos completos.

---

## 2. Convolución matemática frente a correlación cruzada en CNN

En procesamiento de señales, la operación clásica de **convolución 2D discreta** desliza un kernel $K$ sobre la imagen $I$ girándolo previamente $180^\circ$ (invirtiendo los signos en ambos ejes):

$$(I * K)(i, j) = \sum_{y} \sum_{x} K(x, y)\, I(i - x,\, j - y)$$

Sin embargo, en la práctica las librerías de Deep Learning (PyTorch, TensorFlow) implementan casi siempre la **correlación cruzada 2D**, que omite el giro de $180^\circ$ y multiplica directamente cada celda del filtro por el píxel que tiene debajo:

$$(I \star K)(i, j) = \sum_{y} \sum_{x} K(x, y)\, I(i + x,\, j + y)$$

¿Por qué no importa esta diferencia en las redes neuronales? Porque los valores del filtro $K$ **no vienen fijados de antemano, sino que los aprende la red durante el entrenamiento**: si la solución óptima requiere un filtro girado, Backpropagation aprenderá directamente los pesos ya girados.

Para ver en acción qué hace un filtro, piensa en el clásico **detector de bordes verticales $3 \times 3$**:

$$K = \begin{bmatrix} 1 & 0 & -1 \\ 1 & 0 & -1 \\ 1 & 0 & -1 \end{bmatrix}$$

Si deslizamos esta «lupa» sobre una zona de color uniforme (por ejemplo, todo píxeles con valor `100`), la columna izquierda suma $+300$ y la derecha resta $-300$, dando exactamente **$0$** (sin respuesta: ahí no hay ningún borde). En cambio, cuando el filtro cae justo sobre una frontera vertical brusca donde la izquierda vale `255` (blanco) y la derecha vale `0` (negro), el producto dispara una respuesta intensa de $255 + 255 + 255 = 765$. En una CNN, en lugar de diseñar estos filtros a mano como se hacía en visión clásica, dejamos que Backpropagation descubra decenas o cientos de filtros óptimos por capa.

---

## 3. Anatomía de una capa convolutiva: filtros, *stride*, *padding* y dimensiones

Para comprender visualmente cómo interactúan los hiperparámetros de una capa convolutiva y cómo actúa el *pooling* posterior, observa los tres paneles de la siguiente figura.

![Convolución 2D, Stride, Padding y Max Pooling](../../assets/img/05_convolucion_stride_padding_pooling.png)

En el panel izquierdo vemos cómo una ventana $3 \times 3$ se multiplica elemento a elemento sobre un parche de la imagen de entrada y suma sus resultados para generar un único número en el **mapa de características (*feature map*)** de salida. Cuando la entrada tiene varios canales (por ejemplo, $C_{\text{in}} = 3$ en una imagen RGB), **cada filtro tiene profundidad $C_{\text{in}}$** (un bloque $K \times K \times C_{\text{in}}$) que atraviesa todos los canales a la vez, pero produce un único mapa 2D de salida. Si colocamos $C_{\text{out}}$ filtros distintos en esa capa, apilamos sus mapas y obtenemos un volumen de salida de profundidad $C_{\text{out}}$.

Además del tamaño del kernel ($K \times K$) y el número de filtros ($C_{\text{out}}$), dos hiperparámetros controlan la geometría espacial (ilustrados en el panel central de la figura):

* **Relleno (*Padding*, $p$):** consiste en rodear la imagen con un marco de $p$ píxeles (normalmente ceros, *zero-padding*). Cumple dos objetivos clave: en primer lugar, **evita que la imagen encoja demasiado rápido** al apilar muchas capas convolutivas; en segundo lugar, corrige un sesgo geométrico importante, ya que sin *padding* los píxeles de las esquinas y bordes solo entran en una o pocas ventanas del filtro, mientras los píxeles centrales se leen muchas veces. El caso llamado ***same padding*** con $s = 1$ y $K$ impar elige $p = \frac{K - 1}{2}$ para que la salida conserve exactamente el mismo tamaño espacial que la entrada.
* **Paso (*Stride*, $s$):** indica cuántos píxeles salta el filtro en cada desplazamiento horizontal o vertical. Con $s = 1$ recorre la imagen píxel a píxel; aumentar $s$ (por ejemplo $s = 2$) hace que el filtro dé saltos más largos y **reduce el tamaño espacial** de la salida, realizando submuestreo directo dentro de la propia convolución.

### Fórmulas esenciales de salida y parámetros

Conociendo la dimensión espacial de entrada $I$ (alto o ancho), el tamaño del filtro $K$, el relleno $p$ y el paso $s$, el tamaño espacial de salida $O$ viene dado por:

$$O = \left\lfloor \frac{I - K + 2p}{s} \right\rfloor + 1$$

*Traducción a palabras:* al añadir relleno por ambos lados, el ancho efectivo pasa a ser $I + 2p$; le restamos $K$ para saber cuántos desplazamientos caben después de la primera posición, dividimos entre el tamaño del salto $s$ (quedándonos con la parte entera) y sumamos $1$ por la posición inicial. Por ejemplo, en el caso de clase (`Tema 5`, p. 40), una entrada $32 \times 32 \times 3$ con $p = 2$, $3$ filtros de tamaño $5 \times 5 \times 3$ y $s = 1$ produce $O = \frac{32 - 5 + 4}{1} + 1 = 32$, es decir, un volumen de salida $32 \times 32 \times 3$.

En cuanto al **número de parámetros entrenables**, cada filtro de tamaño $K_h \times K_w \times C_{\text{in}}$ tiene $K_h \cdot K_w \cdot C_{\text{in}}$ pesos más $1$ sesgo, por lo que una capa con $C_{\text{out}}$ filtros posee exactamente:

$$N_{\text{params}}(\text{Conv}) = \left(K_h \cdot K_w \cdot C_{\text{in}} + 1\right) \cdot C_{\text{out}}$$

Fíjate en una consecuencia maravillosa de los pesos compartidos: **la resolución espacial $I_h \times I_w$ ni siquiera aparece en la fórmula**. Una capa convolutiva tiene exactamente el mismo número de pesos tanto si analiza fotos de $32 \times 32$ como de $1000 \times 1000$.

---

## 4. Pooling, Flatten y cabeza clasificadora

Una CNN clásica encadena dos grandes bloques: un **extractor jerárquico de características** formado por repeticiones de `Conv → Activación (ReLU) → Pooling`, y una **cabeza clasificadora** formada por `Flatten → Capas Fully Connected (FC) → Softmax/Sigmoide`.

### 4.1 La capa de Pooling (agrupación o submuestreo)

El panel derecho de la figura anterior ilustra la operación de **Max Pooling** $2 \times 2$ con paso $s = 2$: la ventana divide el mapa en bloques de cuatro celdas y conserva únicamente el valor máximo de cada bloque, eliminando el **75 %** de los valores de golpe.

Un detalle conceptual muy importante es que **el Pooling no tiene parámetros entrenables** y opera **canal por canal de manera independiente**, de modo que reduce el alto y el ancho según:

$$O_h = \left\lfloor \frac{n_h - f}{s} \right\rfloor + 1, \qquad O_w = \left\lfloor \frac{n_w - f}{s} \right\rfloor + 1, \qquad O_c = n_c \text{ (la profundidad NO cambia)}$$

Existen cuatro variantes principales que conviene saber comparar:
* **Max Pooling (la más empleada):** conserva la respuesta más intensa de cada ventana; intuitivamente pregunta *«¿se ha detectado este rasgo en algún punto de esta pequeña zona?»*.
* **Average Pooling:** promedia los valores de la ventana, dando un resumen más suave (utilizado históricamente en LeNet-5 y en capas finales modernas).
* **Min Pooling:** retiene el valor mínimo.
* **Global Pooling (Global Max o Global Average):** colapsa cada mapa completo $n_h \times n_w \times n_c$ en un solo número por canal ($1 \times 1 \times n_c$), reduciendo drásticamente el número de parámetros antes de la capa final de clasificación.

¿Por qué usamos Pooling y cuál es su contrapartida? Sus **ventajas** son claras: reduce el coste computacional y la memoria, ayuda a frenar el sobreajuste y aporta **invarianza aproximada frente a pequeñas traslaciones** (si el borde de una oreja se desplaza un píxel a la derecha dentro de la ventana $2 \times 2$, el máximo sigue siendo el mismo). Su **inconveniente fundamental** es la otra cara de la moneda: **descarta la ubicación espacial exacta** del rasgo dentro de la ventana, lo cual puede perjudicar tareas donde las relaciones geométricas finas entre partes son críticas.

### 4.2 Activación, Flatten y capas Fully Connected

Tras cada convolución se aplica una activación no lineal elemento a elemento (por defecto **ReLU**, estudiada en el Módulo 02). Una vez que los sucesivos bloques de convolución y pooling han transformado la imagen original en un volumen compacto pero muy rico semánticamente $(H' \times W' \times C')$, la capa **Flatten** despliega ese volumen en un vector 1D de longitud $H' \cdot W' \cdot C'$ para entregarlo a unas **capas densas (*Fully Connected*)**. Estas capas finales actúan como un MLP clásico que combina los rasgos de alto nivel ya extraídos y produce las probabilidades de clase mediante **Softmax + Entropía Cruzada** (o una salida lineal con MSE si el problema es de regresión).

---

## 5. Ejemplo completo resuelto: recorrido dimensional en MNIST

Para consolidar las fórmulas en un caso real de examen (`Tema 5`, p. 53), sigamos paso a paso el paso de una imagen manuscrita de **MNIST** ($28 \times 28 \times 1$) por una CNN sencilla:

| Capa | Configuración | Cálculo de dimensiones | Salida resultante |
|---|---|---|---|
| **Entrada** | Imagen en escala de grises | — | $28 \times 28 \times 1$ |
| **Conv2D 1** | 32 filtros $3 \times 3$, $s=1, p=0$ + ReLU | $28 - 3 + 1 = 26$ | $26 \times 26 \times 32$ |
| **Conv2D 2** | 64 filtros $3 \times 3$, $s=1, p=0$ + ReLU | $26 - 3 + 1 = 24$ | $24 \times 24 \times 64$ |
| **MaxPool2D** | Ventana $2 \times 2$, $s=2$ | $\lfloor(24 - 2)/2\rfloor + 1 = 12$ | $12 \times 12 \times 64$ |
| **Flatten** | Aplanado a vector 1D | $12 \times 12 \times 64 = 9.216$ | $9.216$ |
| **FC 1** | Capa densa (128 neuronas + ReLU) | — | $128$ |
| **Salida** | Capa densa (10 dígitos + Softmax) | — | $10$ |

*(Recuerda que la parte final del Tema 5 sobre inicialización de pesos —Cero, Aleatoria, Xavier y He— y explosión/desvanecimiento de gradientes está integrada de forma completa en la Sección 4 del Módulo 03).*

---

## 6. ⚠️ Alertas de examen y erratas de las diapositivas

* **Paréntesis olvidados en la fórmula de convolución (`Tema 5-9-5`, pp. 33 y 41):** las diapositivas imprimen `[i-k/s]+1` y `[i-k+2p/s]+1`. Recuerda siempre dividir **todo el numerador** entre $s$: $\lfloor(I - K + 2p)/s\rfloor + 1$.
* **Fórmula errónea de Pooling (`Tema 5-9-5`, p. 48):** aparece escrita como `(nh - f + 1)/s`, lo cual falla en cuanto $s > 1$ (con $n_h = 4, f = 2, s = 2$ daría $1{,}5$ en vez de $2$). La expresión correcta es **$\lfloor(n_h - f)/s\rfloor + 1$**.
* **Errata aritmética (`Tema 5-9-5`, p. 12):** en el ejemplo del detector de bordes verticales, `255 + 255 + 255` aparece sumado como `755` en lugar de **`765`**.

---

## 7. Autoevaluación rápida (estilo desarrollo)

1. Explica por qué un **MLP tradicional** fracasa al trabajar con imágenes reales y cómo lo resuelven las **CNN** mediante conectividad local, pesos compartidos y jerarquía de características.
2. Distingue entre **convolución 2D estricta** y **correlación cruzada** en redes neuronales, y explica la utilidad concreta del **padding** y del **stride**.
3. Dada una imagen de $64 \times 64 \times 3$, calcula paso a paso las dimensiones y parámetros entrenables tras: (a) 16 filtros $5 \times 5$ con $p=2, s=1$; (b) MaxPooling $2 \times 2$ con $s=2$; (c) 32 filtros $3 \times 3$ con $p=0, s=2$.
4. Compara **Max Pooling**, **Average Pooling** y **Global Pooling**, explicando la principal ventaja (invarianza a pequeñas traslaciones) y el principal inconveniente (pérdida de posición exacta) del pooling.
