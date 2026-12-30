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

![Arquitecturas LeNet-5 y VGG-16](../../assets/img/06_lenet5_y_vgg16.png)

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

![Degradación, Bloques Residuales y Pre-activación](../../assets/img/06_resnet_degradacion_y_bloques.png)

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
