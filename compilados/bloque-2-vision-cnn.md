# Bloque 2 · Visión Artificial y Redes Convolutivas (CNN)

> Compilación automática por bloque — Aprendizaje Automático II (ULPGC).

---


---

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

![Convolución 2D, Stride, Padding y Max Pooling](../assets/img/05_convolucion_stride_padding_pooling.png)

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

---

# Módulo 06 · Arquitecturas CNN Clásicas y Profundas: LeNet-5, VGG-16 y ResNet

> **Fuentes integradas:** *Tema 6-6: Arquitecturas CNN y LeNet-5* (27 págs.), *Tema 8: VGG-16* (30 págs.) y *Tema 9: Redes Residuales ResNet* (62 págs.).

---

## 1. La «Revolución de la Profundidad» en visión por computador

Una vez comprendidos los bloques básicos de una CNN, este módulo narra cómo evolucionó su arquitectura a lo largo de casi dos décadas. En visión artificial, las arquitecturas CNN se agrupan en **cuatro grandes subdominios**: **clasificación de imágenes** (LeNet-5, AlexNet, VGG, GoogLeNet, ResNet, DenseNet), **detección de objetos** (familia R-CNN, YOLO), **segmentación semántica** (FCN, DeepLab, SegNet, **U-Net** —que veremos en el Módulo 14—) y **segmentación de instancias** (Mask R-CNN, DeepMask, PANet).

El hilo conductor de este módulo es la célebre **«Revolución de la Profundidad»** impulsada por la competición **ImageNet / ILSVRC** (1.000 categorías, 1.281.167 imágenes de entrenamiento, 50.000 de validación y 100.000 de test). Observa cómo, año tras año, aumentar la profundidad con diseños cada vez más ingeniosos desplomó el error **Top-5** (el porcentaje de imágenes donde la clase verdadera no aparece ni siquiera entre las 5 predicciones más probables del modelo):

| Año | Modelo | Profundidad | Error Top-5 (ILSVRC) | Gran avance arquitectónico |
|---|---|---:|---:|---|
| 1998 | **LeNet-5** | 5–7 capas | 0,95 % *(en MNIST)* | Primera CNN moderna (`Conv → AvgPool → FC`) |
| 2010–2011 | Modelos clásicos (*shallow*) | — | 28,2 % → 25,8 % | Rasgos diseñados a mano (SIFT/HOG + SVM) |
| 2012 | **AlexNet** *(puente histórico)* | 8 capas | 16,4 % | Despegue del Deep Learning en GPU con ReLU y Dropout |
| 2014 | **VGG-16 / VGG-19** | 16 / 19 capas | **7,32 %** *(2.º clasif.; 1.º localiz.)* | Bloques uniformes apilando pequeños filtros **$3 \times 3$** |
| 2014 | **GoogLeNet** *(referencia)* | 22 capas | 6,66 % | Ganadora ILSVRC 2014 con módulos multiescala paralelos |
| 2015 | **ResNet-152** | **152 capas** | **3,57 %** | **Conexiones residuales** que rompen el muro de la degradación |

*(Nota sobre la numeración de los PDFs de clase: no existe Tema 7 independiente; AlexNet, ZFNet y GoogLeNet se citan como puente histórico dentro de los Temas 6, 8 y 9).*

---

## 2. LeNet-5 (LeCun et al., 1998): la pionera que fijó el molde

![Arquitecturas LeNet-5 y VGG-16](../assets/img/06_lenet5_y_vgg16.png)

En el panel superior de la figura anterior aparece **LeNet-5**, diseñada por Yann LeCun y colaboradores para reconocer dígitos manuscritos del conjunto **MNIST** (60.000 imágenes de entrenamiento y 10.000 de test). Aunque los dígitos de MNIST son originalmente de $20 \times 20$ centrados en $28 \times 28$, LeNet-5 añade margen hasta **$32 \times 32 \times 1$** para que los filtros $5 \times 5$ de la primera capa puedan centrarse sobre los extremos de los trazos sin recortar información. Entrenada con SGD durante 20 épocas, alcanzó un notable **0,95 % de error en test** (solo 82 fallos frente a unos 20–30 del error humano estimado).

El flujo exacto capa por capa de LeNet-5 sigue la cadencia alterna que inspiró a todas las CNN posteriores:
* **C1** aplica 6 filtros $5 \times 5$ ($s=1, p=0$, activación $\tanh$), pasando de $32 \times 32 \times 1$ a $28 \times 28 \times 6$.
* **S2** aplica **Average Pooling** $2 \times 2$ con $s = 2$, reduciendo el mapa a la mitad: $14 \times 14 \times 6$.
* **C3** aplica 16 filtros $5 \times 5$ ($s=1, p=0$, $\tanh$), produciendo $10 \times 10 \times 16$.
* **S4** vuelve a aplicar **Average Pooling** $2 \times 2$ con $s = 2$, bajando a $5 \times 5 \times 16$.
* **C5** aplica 120 filtros $5 \times 5$ ($s=1, p=0$, $\tanh$), produciendo un volumen $1 \times 1 \times 120$ (120 valores).
* **F6** es una capa densa (*Fully Connected*) de 84 neuronas con $\tanh$, seguida de la **capa de salida** de 10 clases (originalmente unidades RBF; hoy Softmax).

Hay **dos detalles inteligentes de LeNet-5** que merece la pena destacar en cualquier pregunta de desarrollo:
1. **Conectividad parcial entre S2 y C3:** en lugar de conectar cada uno de los 16 mapas de C3 a los 6 mapas de S2, LeCun conectó 6 mapas a subconjuntos contiguos de 3 canales, 6 a subconjuntos contiguos de 4, 3 a subconjuntos no contiguos de 4 y solo el último mapa a los 6 completos. ¿Por qué? Por una doble razón: **ahorrar parámetros** en ordenadores de 1998 y **romper la simetría**, obligando a que cada filtro se especialice en combinar distintas características de bajo nivel.
2. **Por qué C5 se llama capa convolutiva y no densa (FC):** aunque para una entrada $32 \times 32$ el mapa S4 mide $5 \times 5$ y aplicar kernels $5 \times 5$ devuelve un único número por filtro ($1 \times 1 \times 120$, equivalente a una capa densa), la operación subyacente sigue siendo una convolución: si alimentásemos LeNet-5 con una imagen más grande, C5 devolvería mapas 2D mayores que $1 \times 1$ sin cambiar los pesos.

---

## 3. VGG-16 (Simonyan & Zisserman, ICLR 2015): profundidad con sencillez uniforme

Dieciséis años después, **VGG** (Universidad de Oxford) se propuso responder a una pregunta muy limpia: en vez de mezclar filtros enormes de distintos tamaños como hacía AlexNet ($11 \times 11$, $5 \times 5$), **¿qué pasa si construimos una red mucho más profunda usando exclusivamente filtros pequeñísimos de $3 \times 3$?**

Como se observa en la mitad inferior de la figura anterior, **VGG-16** (Configuración D de la familia VGG) destaca por su **extraordinaria uniformidad arquitectónica**. Recibe imágenes RGB de **$224 \times 224 \times 3$** (con un único preprocesamiento: restar el valor medio RGB del conjunto de entrenamiento) y las pasa por **cinco bloques convolutivos**: cada bloque apila 2 o 3 convoluciones **$3 \times 3$ con stride $1$ y *same padding* ($p=1$)** seguidas de **ReLU**, y termina con un **MaxPooling $2 \times 2$ de stride $2$** que parte las dimensiones espaciales por la mitad ($224 \to 112 \to 56 \to 28 \to 14 \to 7$) mientras el número de filtros se duplica progresivamente ($64 \to 128 \to 256 \to 512 \to 512$). Al terminar el quinto bloque obtenemos un volumen de **$7 \times 7 \times 512$**, que se aplana en $25.088$ valores y alimenta **3 capas densas** (`FC-4096 → FC-4096 → FC-1000` + Softmax).

* **Por qué se llama VGG-16:** aunque cuenta **21 capas en total** (13 convoluciones + 5 MaxPooling + 3 Fully Connected), las 5 capas de Pooling no tienen pesos aprendibles; exactamente **16 capas tienen parámetros entrenables** ($13\text{ Conv} + 3\text{ FC}$).
* **La familia completa VGG (configuraciones A–E):** el artículo evaluó arquitecturas crecientes desde 11 capas (A y A-LRN con normalización local) y 13 capas (B), pasando por 16 capas con convoluciones $1 \times 1$ (C, 134 M parámetros), hasta llegar a **VGG-16 (D, 138 M parámetros)** y **VGG-19 (E, 19 capas con pesos: bloques de 4 convoluciones en B3, B4 y B5)**, todas rematadas con la misma cabeza densa `4096 → 4096 → 1000`.
* **Éxito en ILSVRC 2014 (Clasificación y Localización):** en clasificación alcanzó un **7,32 % de error Top-5** (92,7 % de acierto Top-5, logrando el **2.º puesto** justo detrás de GoogLeNet con 6,66 %). Además, **ganó el 1.º puesto en localización de objetos** (25,32 % de error) añadiendo una rama de regresión entrenada con **MSE** para predecir las 4 coordenadas `(x, y, alto, ancho)` de la caja delimitadora (*bounding box*), ya fuera compartida para todas las clases (4 salidas) o independiente por clase (4.000 salidas).

Sin embargo, el éxito de VGG-16 reveló también **tres grandes limitaciones prácticas**:
1. **Entrenamiento muy lento:** tardaba de 2 a 3 semanas en GPUs Titan de la época.
2. **Modelo gigantesco en memoria y disco:** acumula **138 millones de parámetros ($\approx 528\text{ MB}$)**. Lo más sorprendente es que la inmensa mayoría de esos pesos NO están en las convoluciones, sino en la transición `Flatten (7×7×512 = 25.088) → FC-4096`, que acapara por sí sola más de **102 millones de parámetros**!
3. **Barrera de profundidad:** al intentar apilar muchas más capas siguiendo el mismo patrón plano, el rendimiento dejó de mejorar y empezó a empeorar gravemente, preparando el escenario para la gran ruptura de **ResNet**.

---

## 4. Redes Residuales — ResNet (He et al., CVPR 2016 y ECCV 2016)

### 4.1 El Problema de Degradación: por qué más capas pueden entrenar PEOR

Cuando Kaiming He y su equipo intentaron construir redes planas (*plain networks*) mucho más profundas que VGG —incluso usando inicialización de He y Batch Normalization para evitar que los gradientes se desvanecieran o explotaran—, descubrieron un resultado contraintuitivo que puedes ver en el panel izquierdo de la siguiente figura: en CIFAR-10, una CNN plana de **56 capas** obtuvo un error significativamente **más alto que una red plana de 20 capas, tanto en test COMO EN ENTRENAMIENTO**.

![Degradación, Bloques Residuales y Pre-activación](../assets/img/06_resnet_degradacion_y_bloques.png)

> **Punto absolutamente clave de examen — ¿Por qué esto NO es sobreajuste (*overfitting*)?**
> Cuando un modelo sobreajusta, memoriza demasiado bien el entrenamiento (el error de *train* cae casi a cero) mientras empeora en *test*. En el **Problema de Degradación**, en cambio, **el propio error de entrenamiento es peor** en la red de 56 capas que en la de 20!

¿Por qué resulta esto una paradoja teórica? Porque una red de 56 capas contiene como subconjunto a la de 20 capas: en teoría, podría copiar exactamente los pesos de la red de 20 capas en sus primeros niveles y hacer que las 36 capas sobrantes simplemente copiaran la entrada sin tocarla (la **función identidad** $H(x) = x$). Si hiciera eso, su error de entrenamiento sería al menos igual de bueno que el de la red de 20 capas, nunca peor. Que los optimizadores basados en gradiente no consigan encontrar ni siquiera esa solución trivial demuestra un **problema fundamental de optimización**: a una pila larga de capas no lineales le resulta extremadamente difícil aprender a comportarse como la función identidad.

### 4.2 La solución genial: aprendizaje residual y conexiones de atajo

La idea de **ResNet** es tan simple como revolucionaria. Si a un bloque de capas le cuesta aprender directamente una transformación compleja $H(x)$ que está cerca de la identidad, **reformulamos el bloque para que aprenda solo la diferencia o residuo** $F(x) = H(x) - x$, y le sumamos la entrada original directamente mediante una **conexión de atajo (*skip / shortcut connection*)** que salta por encima de las capas:

$$H(x) = F(x, \{W_i\}) + x$$

¿Por qué cambia todo esta suma? Piénsalo con la **hipótesis residual**: si en un bloque profundo la mejor transformación posible es prácticamente no cambiar la entrada ($H(x) \approx x$), ahora a la red le basta empujar los pesos de la rama $F(x)$ hacia **cero** ($F(x) = 0 \Rightarrow H(x) = x$), algo infinitamente más fácil para el descenso por gradiente que ajustar múltiples capas no lineales para que reconstruyan la identidad exacta. Además, la conexión de atajo **no añade ningún parámetro extra** y deja intacto Backpropagation.

En la práctica, ResNet combina dos tipos de bloques (ilustrados en el panel central de la figura):
1. **Bloque de Identidad (*Identity Block*):** se usa cuando la entrada $x$ y la salida residual $F(x)$ tienen exactamente las mismas dimensiones espaciales y el mismo número de canales. El atajo suma directamente $x$ a la salida de `Conv → BN → ReLU → Conv → BN`, aplicando la ReLU final tras la suma.
2. **Bloque Convolutivo (*Convolutional Block*):** cuando la red reduce el tamaño espacial (con stride 2) o duplica el número de canales, $x$ y $F(x)$ ya no tienen la misma forma y no pueden sumarse directamente. En ese caso el atajo aplica una **proyección lineal $W_s x$ mediante una convolución $1 \times 1$** (con stride 2 si se reduce la resolución) seguida de BatchNorm, **pero SIN función de activación ReLU**, obteniendo $H(x) = F(x, \{W_i\}) + W_s x$.

Gracias a este mecanismo, **ResNet-152** escaló hasta 152 capas y arrasó en ILSVRC 2015 bajando el error Top-5 hasta el **3,57 %** (superando la barrera del error humano estimado).

### 4.3 Autopista aditiva del gradiente, Pre-activación ResNet e interpretación como ensamble

En un segundo trabajo decisivo (He et al., ECCV 2016), los autores analizaron matemáticamente qué ocurre si tanto el atajo $h(x_l) = x_l$ como la función posterior a la suma son la **identidad pura** (sin ReLU obstaculizando el camino principal). Entonces la propagación desde cualquier capa temprana $l$ hasta cualquier capa profunda $L$ deja de ser un producto peligroso de matrices y se vuelve **puramente aditiva**:

$$x_L = x_l + \sum_{i=l}^{L-1} F(x_i, W_i)$$

Y al aplicar la regla de la cadena hacia atrás, aparece una ecuación espectacular para el gradiente:

$$\frac{\partial E}{\partial x_l} = \frac{\partial E}{\partial x_L}\left(1 + \frac{\partial}{\partial x_l}\sum_{i=l}^{L-1} F(x_i, W_i)\right)$$

*Traducción a palabras:* fíjate en ese número **`1`** dentro del paréntesis. Pase lo que pase en las ramas residuales $F(x_i)$, el gradiente de la capa más alta $\frac{\partial E}{\partial x_L}$ viaja multiplicado por $1$ directamente hasta la capa $l$ **sin desvanecerse ni atenuarse**, sin importar si entre ambas hay 20 o 1.000 capas. Es literalmente una **autopista directa para el gradiente**.

Esta demostración explica por qué, en los estudios de ablación sobre ResNet-110 en CIFAR-10, **cualquier intento de complicar el atajo empeoró el resultado**: el atajo de identidad pura $h(x) = x$ logró el mínimo error (**6,6 %**), mientras que escalar el atajo ($h(x) = 0{,}5x \to 12{,}4\%$ porque introduce un factor $\lambda^{L-l}$ que desvanece o explota), añadir puertas (*gating*, 8,7 %–12,9 %), usar convoluciones $1 \times 1$ en todos los atajos (12,2 %) o aplicar *dropout* en el atajo ($>20\%$) dañaron todos el flujo limpio del gradiente.

Para dejar el camino directo completamente limpio incluso de la ReLU posterior a la suma, los autores propusieron **Pre-activación ResNet** (panel derecho de la figura): en lugar de aplicar `Conv → BN → ReLU`, colocan **`BN → ReLU` ANTES de cada convolución** dentro de la rama residual, dejando la suma $+ x$ totalmente despejada. El impacto empírico fue extraordinario: permitió entrenar una monstruosa **ResNet-1001** en CIFAR-10 reduciendo su error del **7,61 %** original al **4,92 %**, y mejoró **ResNet-200** en ImageNet (error Top-1 de 21,8 % a **20,7 %**, y **20,1 %** con *data augmentation* de escala y relación de aspecto; Top-5 de **4,8 %**).

Por último, una interpretación complementaria muy celebrada (**Veit, Wilber y Belongie, NIPS 2016**) reveló que, al desenrollar una ResNet, cada módulo residual $f_i$ recibe la suma combinatoria de **$2^{i-1}$ caminos diferentes** de longitudes distintas. En la práctica, una ResNet no se comporta tanto como una sola red inmensamente profunda y frágil, sino como un **ensamble implícito de múltiples subredes relativamente poco profundas** que colaboran en paralelo —lo que explica tanto su facilidad para entrenar como su enorme robustez—.

---

## 5. ⚠️ Alertas de examen y erratas de las diapositivas

* **LeNet-5 (`Tema 6-6`):** la diapositiva 7 menciona «sigmoide», pero las tablas oficiales detalladas (pp. 17 y 20) y el artículo original de 1998 confirman el uso de **$\tanh$**. También se habla de «5 capas con parámetros» (p. 12: 3 Conv + 2 FC) y de «7 capas» (p. 14, incluyendo S2 y S4 porque originalmente llevaban un coeficiente entrenable y sesgo).
* **VGG-16 (`Tema 8`):** las diapositivas introductorias contienen varias erratas sueltas («224×244» en pp. 19–20, «16 capas convolucionales» en p. 2, «2 FC» en p. 3, «138 parámetros» en p. 14 y «ganó la clasificación» en p. 3). Memoriza las cifras oficiales verificadas en la tabla de p. 24 y resultados de p. 26: entrada **$224 \times 224 \times 3$**, **13 Conv + 5 Pool + 3 FC = 16 capas con pesos**, **138 millones de parámetros (528 MB)**, **2.ª en clasificación** (7,32 % Top-5) y **1.ª en localización** (25,32 %).
* **Definición de Top-1 error (`Tema 9`, p. 56):** la diapositiva redacta al revés el error Top-1 describiéndolo como porcentaje de aciertos (eso sería *Top-1 accuracy*). Recuerda: **Top-1 error** es el porcentaje de veces que la clase predicha con máxima probabilidad **NO** coincide con la etiqueta verdadera.

---

## 6. Autoevaluación rápida (estilo desarrollo)

1. Explica la evolución de las CNN en ImageNet desde **LeNet-5** hasta **ResNet-152**, y describe capa por capa **LeNet-5** justificando la conectividad parcial S2→C3 y por qué C5 es convolutiva.
2. Desarrolla la filosofía arquitectónica de **VGG-16** (uso uniforme de filtros $3 \times 3$, sus 21 capas y 16 con pesos, la familia A–E, la rama de localización) y explica sus **tres limitaciones principales** (en especial el cuello de botella de los 138 M de parámetros).
3. Define el **Problema de Degradación**, demuestra con rigor por qué **no es sobreajuste** y explica cómo lo resuelven el **Bloque de Identidad** y el **Bloque Convolutivo** de ResNet.
4. Deduce la ecuación de la autopista aditiva del gradiente en **ResNet**, explica por qué modificar o escalar el atajo empeora el rendimiento y justifica las mejoras aportadas por **Pre-activación ResNet** y la interpretación de ResNet como **ensamble**.

---

# Módulo 07 · Aprendizaje por Transferencia (Transfer Learning)

> **Fuente integrada:** *Aprendizaje por Transferencia — Tema 10* (18 págs.).

---

## 1. Por qué no siempre debemos entrenar una CNN desde cero

En el módulo anterior vimos que arquitecturas como **VGG-16** o **ResNet** contienen decenas o cientos de millones de parámetros y se entrenaron durante semanas sobre los 1,28 millones de imágenes de ImageNet. En la vida real, casi nunca disponemos ni de un millón de fotografías etiquetadas ni de un clúster de GPUs para cada proyecto concreto (piensa, por ejemplo, en clasificar unos pocos miles de radiografías o distinguir dos razas de animales). Si entrenamos una CNN profunda desde pesos aleatorios (*from scratch*) sobre un dataset pequeño, sobreajustará casi de inmediato.

Sin embargo, existe una propiedad maravillosa de las CNN que cambia por completo las reglas del juego: **los rasgos visuales que aprenden las primeras capas y las capas intermedias son universales**. Detectar bordes verticales, curvas, texturas de pelo, esquinas o contrastes de color sirve prácticamente igual para clasificar coches en ImageNet que para diagnosticar tumores o distinguir gatos de perros. Lo único específico de cada problema son las últimas capas encargadas de combinar esos rasgos de alto nivel para asignar las etiquetas finales.

En esa intuición descansa el **Aprendizaje por Transferencia (*Transfer Learning*)**: en lugar de empezar de cero, **reutilizamos los pesos ya aprendidos por un modelo preentrenado en una tarea fuente masiva** ($D_A, T_A$) para resolver de manera más rápida, precisa y económica una nueva tarea objetivo con muchos menos datos ($D_B, T_B$).

---

## 2. ML tradicional frente a Transfer Learning, beneficios y estrategias

![Pipeline de Transfer Learning con VGG-16](../assets/img/07_transfer_learning_pipeline.png)

Observa el diagrama de la figura anterior para seguir de un vistazo cómo se adapta una red preentrenada a un problema nuevo.

### 2.1 Cambio de paradigma y modalidades

En el **aprendizaje automático tradicional**, cada tarea vive en una isla aislada (*single-task*): para cada nuevo problema recolectamos un dataset, inicializamos un modelo desde cero y entrenamos sin conservar memoria de lo aprendido en tareas anteriores. En el **aprendizaje por transferencia**, en cambio, el conocimiento acumulado al resolver una tarea fuente rica en datos se transfiere como punto de partida para la tarea objetivo. Esto puede ocurrir bajo dos grandes escenarios:

1. **Mismo dominio, diferente tarea:** por ejemplo, tomar una red preentrenada en clasificación general de 1.000 categorías de fotografías naturales (ImageNet) y adaptarla a detectar objetos o a clasificar solo dos categorías nuevas.
2. **Diferente dominio, misma tarea:** por ejemplo, aprovechar los filtros visuales aprendidos sobre fotografías convencionales para clasificar imágenes de un dominio muy distinto, como radiografías médicas o imágenes satelitales.

Los **tres grandes beneficios prácticos** que justifican su enorme popularidad en visión por computador son:
* **Rapidez:** reduce el tiempo de entrenamiento de días o semanas a minutos u horas.
* **Mayor precisión:** en conjuntos de datos pequeños, un modelo adaptado por transferencia suele rendir alrededor de un **20 % mejor** que la misma arquitectura entrenada desde cero.
* **Menor exigencia de datos:** al heredar un extractor jerárquico ya afinado, podemos lograr excelentes resultados con apenas unos cientos o miles de ejemplos etiquetados.

### 2.2 Las dos estrategias de adaptación: *Feature Extraction* frente a *Fine-Tuning*

Partiendo de una red preentrenada $A$ —como la **VGG-16** de la figura, cuyo tronco convolutivo $A'$ entrega mapas de características de **$7 \times 7 \times 512$** antes de su cabeza original de 1.000 clases— cortamos (*chop*) la cabeza clasificadora original y colocamos una nueva cabeza $B$ adaptada al número de clases de nuestro problema. A partir de ahí elegimos entre dos estrategias según el tamaño y parecido de nuestros datos:

1. **Extracción de características (*Feature Extraction*):** **congelamos por completo los pesos del tronco preentrenado $A'$** (no se actualizan en Backpropagation), de modo que actúa como un extractor fijo de rasgos de alto nivel, y **entrenamos únicamente la cabeza clasificadora nueva $B$**. Es la opción más rápida y segura cuando nuestro dataset objetivo es **muy pequeño y similar** al dominio fuente, pues evita sobreajustar los millones de pesos del tronco.
2. **Ajuste fino (*Fine-Tuning*):** reemplazamos o añadimos la capa densa final y **descongelamos parte o toda la red preentrenada** para actualizar conjuntamente los pesos de la cabeza nueva y del tronco mediante retropropagación. Es la estrategia más potente cuando tenemos suficientes datos o cuando el dominio objetivo difiere del original, pero requiere un cuidado esencial: entrenar con una **tasa de aprendizaje moderada o baja** y un **decaimiento progresivo** para ir afinando delicadamente los filtros sin destruir el conocimiento valioso que ya traían preentrenado.

---

## 3. Recorrido práctico paso a paso: VGG-16 en *Cats vs. Dogs* con PyTorch

Las diapositivas del tema aterrizan toda la teoría anterior mediante un caso práctico completo en **PyTorch** sobre el conjunto binario **Microsoft Cats vs. Dogs** (2.500 imágenes de gatos y 2.500 de perros). Conviene narrar sus seis pasos en orden lógico:

1. **Preprocesamiento uniforme (`torchvision.transforms`):** las fotografías reales tienen tamaños y escalas muy distintas, pero VGG-16 exige entradas estrictamente de **$224 \times 224 \times 3$** normalizadas en la misma distribución que ImageNet. Por ello aplicamos una cadena de transformaciones que redimensiona todas las imágenes a una dimensión uniforme y las convierte en tensores normalizados.
2. **Carga estructurada y partición (`ImageFolder` + `DataLoader`):** organizamos las imágenes en carpetas por clase (`Cat/`, `Dog/`) para que `ImageFolder` asigne automáticamente las etiquetas, dividimos en **entrenamiento y validación** para vigilar el sobreajuste y construimos cargadores por minilotes (en el ejemplo de clase, **tamaño de lote = 8**).
3. **Inspección visual previa (control de calidad):** antes de lanzar el entrenamiento, se visualiza una cuadrícula de imágenes ya transformadas junto con sus etiquetas decodificadas. Esta comprobación sencilla evita perder horas entrenando con etiquetas cruzadas o imágenes mal recortadas.
4. **Adaptación de la arquitectura y paso a GPU:** cargamos **VGG-16 preentrenada**, transferimos el modelo y los lotes a la **GPU** para acelerar el cálculo y sustituimos la última capa densa de 1.000 salidas de ImageNet (o añadimos una capa lineal final) para emitir exactamente **2 salidas** (gato frente a perro).
5. **Configuración de optimización para *Fine-Tuning*:** se fija la **Entropía Cruzada** como función de pérdida, el optimizador **SGD** con tasa de aprendizaje **$\eta = 0{,}01$** e **impulso (*momentum*) $\gamma = 0{,}9$**, y un **programador de tasa de aprendizaje (*LR Scheduler*)** que reduce la tasa de aprendizaje cada **7 pasos (épocas)** multiplicándola por un factor **$\gamma = 0{,}1$** para refinar suavemente el ajuste al final del entrenamiento.
6. **Bucle de entrenamiento y evaluación:** en cada época se recorren los minilotes realizando propagación *forward*, cálculo de la entropía cruzada, retropropagación para ajustar pesos y sesgos, y evaluación periódica sobre el conjunto de validación.

---

## 4. ⚠️ Alertas de examen y matices de las diapositivas

* **Precisión sobre el programador de tasa de aprendizaje (`Tema 10`, p. 16):** el texto lo llama *«programador de tasa de aprendizaje exponencial que reduce el valor cada 7 pasos por un factor de gamma = 0.1»*; en términos estrictos de PyTorch esa regla escalonada corresponde a `StepLR(step_size=7, gamma=0.1)`.
* **Punto exacto de corte en VGG-16 (`Tema 10`, p. 12):** recuerda enlazar este módulo con el Módulo 06 señalando que el tronco convolutivo de VGG-16 produce mapas de **$7 \times 7 \times 512$** justo antes de las capas densas donde se realiza el corte (*Chopped*) para sustituir la cabeza clasificadora.

---

## 5. Autoevaluación rápida (estilo desarrollo)

1. Explica con tus palabras por qué funciona el **Aprendizaje por Transferencia** en redes convolutivas, en qué se diferencia del aprendizaje automático tradicional y cuáles son sus **tres beneficios principales**.
2. Contrasta **Extracción de características (*Feature Extraction*)** frente a **Ajuste fino (*Fine-Tuning*)**: cuándo conviene elegir cada una y qué cambios concretos hay que efectuar sobre una **VGG-16 preentrenada en ImageNet** para resolver una clasificación binaria.
3. Describe ordenadamente las **seis etapas del pipeline práctico** de Transfer Learning en imágenes con PyTorch (desde el preprocesamiento y verificación visual hasta la pérdida, optimizador y reducción progresiva de la tasa de aprendizaje).
