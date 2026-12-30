# Módulo 01 · Historia, Fundamentos Biológicos, Perceptrón y Red Densa (MLP)

> **Fuentes integradas:** *Redes Neuronales Artificiales — Prólogo* (65 págs.), *Tema I-13: De la Red de McCulloch-Pitts a la Red Densa* (95 págs.) y síntesis de los tres artículos fundacionales (McCulloch & Pitts 1943; Rosenblatt 1958; Rumelhart, Hinton & Williams 1986; ampliados en el [Anexo de Artículos Clásicos](../../anexos/articulos-clasicos-resumen.md)).

---

## 1. Visión panorámica: cómo encaja este módulo en toda la asignatura

Antes de sumergirnos en modelos concretos, conviene tener clara la historia que vertebra **Aprendizaje Automático II**. Si en Aprendizaje Automático I se estudiaron algoritmos clásicos que trabajan sobre atributos ya preparados de antemano, en esta asignatura damos el salto a las **Redes Neuronales Artificiales** y al **Aprendizaje Profundo (*Deep Learning*)**: modelos capaces de aprender automáticamente, directamente desde los datos en bruto, tanto las características relevantes como la decisión final.

![Mapa global de Aprendizaje Automático II](../../assets/img/00_mapa_global_aa2.png)

Como muestra el mapa global de la figura anterior, el recorrido de la asignatura parte de una línea histórica dividida en **tres grandes olas** y se despliega en **cuatro bloques temáticos**. En este primer módulo construimos la base conceptual completa de toda la disciplina: por qué surgen los modelos conexionistas inspirados en el cerebro humano, cómo nació la primera neurona lógica sin aprendizaje (**McCulloch y Pitts, 1943**), cómo dio paso a la primera neurona capaz de aprender pesos a partir de errores (**el Perceptrón de Rosenblatt, 1958**), por qué la imposibilidad de resolver problemas no lineales como **XOR** frenó el campo y cómo el **Perceptrón Multicapa (MLP)** junto con **Backpropagation (1986)** abrieron la puerta al aprendizaje profundo moderno.

---

## 2. Paradigmas de IA, inspiración biológica y las Tres Olas

### 2.1 Sistemas simbólicos frente a subsimbólicos y la metáfora de las matrioskas

Lo primero que debemos plantearnos al estudiar Inteligencia Artificial es **cómo se representa el conocimiento** dentro de una máquina. Históricamente han convivido dos grandes enfoques muy distintos:

* El **enfoque simbólico** intenta describir el mundo mediante símbolos explícitos, lógica formal y reglas del tipo *«si ocurre A y B, entonces haz C»* redactadas por expertos humanos. Su gran virtud es que resulta muy interpretable: siempre podemos leer qué regla se ha disparado. Sin embargo, cuando intentamos aplicarlo a tareas perceptivas naturales —reconocer un rostro con distinta iluminación, entender una frase hablada con acento o leer escritura manual— el enfoque simbólico se vuelve frágil e ingobernable, porque es prácticamente imposible escribir a mano todas las reglas y excepciones del mundo real.
* El **enfoque subsimbólico (o conexionista)** adopta la filosofía contraria: en lugar de programar reglas explícitas, construye redes de unidades de cálculo muy simples inspiradas en las neuronas y las entrena mostrándoles muchos ejemplos. Aquí el conocimiento no está guardado en una frase lógica aislada, sino **distribuido en los valores numéricos de los pesos sinápticos** que conectan unas neuronas con otras. Es menos transparente que un conjunto de reglas, pero brilla extraordinariamente frente a datos sensoriales ruidosos y complejos.

Para situar con precisión las etiquetas que usamos a diario, el prólogo de la asignatura recurre a la **metáfora de las muñecas matrioskas** (unas dentro de otras): la **Inteligencia Artificial (IA)** es la muñeca exterior que engloba cualquier técnica orientada a resolver tareas inteligentes; dentro de ella se encuentra el **Aprendizaje Automático (*Machine Learning*, ML)**, centrado en algoritmos que aprenden a partir de datos; dentro del ML están las **Redes Neuronales (NN)**; y en el núcleo interior se sitúa el **Aprendizaje Profundo (*Deep Learning*, DL)**:

$$\text{Inteligencia Artificial} \supset \text{Aprendizaje Automático (ML)} \supset \text{Redes Neuronales (NN)} \supset \text{Aprendizaje Profundo (DL)}$$

¿Qué distingue exactamente al *Deep Learning* de una red neuronal tradicional? De forma operativa, el temario lo define como una red neuronal con **más de tres capas** (contando entrada y salida, es decir, al menos dos capas ocultas) que realiza un **aprendizaje extremo a extremo (*end-to-end*)**, idea formulada por Yann LeCun y Marc'Aurelio Ranzato. En el aprendizaje automático clásico un ingeniero tenía que diseñar manualmente un extractor de características (*hand-crafted features*) antes de alimentar un clasificador; en el aprendizaje profundo, la propia red aprende de forma conjunta y jerárquica tanto qué rasgos extraer como cómo clasificarlos.

### 2.2 Fundamentos neurobiológicos esenciales

Aunque las redes artificiales modernas son construcciones matemáticas muy alejadas de la complejidad bioquímica del cerebro real, sus conceptos fundamentales nacieron observando cómo procesa información el sistema nervioso biológico.

El punto de partida histórico es la **doctrina de la neurona**, defendida por **Santiago Ramón y Cajal** frente a la teoría reticular de **Camillo Golgi** (ambos compartieron el Premio Nobel en 1906). Mientras Golgi sostenía que el tejido nervioso era una malla continua sin interrupciones, Cajal demostró que el cerebro está formado por **células discretas e independientes —las neuronas—** que no se tocan físicamente, sino que se comunican a través de uniones microscópicas especializadas llamadas **sinapsis**. Además, Cajal formuló la **ley de la polarización dinámica**, que describe el flujo unidireccional habitual de la señal: entra por las ramificaciones receptoras (**dendritas**), se integra en el cuerpo celular (**soma**) y sale disparada a lo largo de una prolongación principal (**axón**, envuelto en una vaina de mielina interrumpida por nodos de Ranvier que aceleran la conducción) hasta los terminales sinápticos. *(La neurociencia moderna matiza que existen excepciones como las sinapsis eléctricas/efapsis o la señalización retrógrada dendrítica, pero el esquema direccional sigue siendo el espejo directo de las redes feedforward).*

¿Cómo «decide» una neurona biológica disparar una señal? En 1939, **Hodgkin y Huxley** explicaron la física del impulso nervioso. En reposo, la membrana neuronal mantiene una diferencia de potencial cercana a $-70\text{ mV}$ gracias a la bomba ATPasa $\text{Na}^+/\text{K}^+$ (que expulsa tres iones de sodio por cada dos de potasio que introduce). Cuando llegan estímulos a través de las dendritas, el potencial se altera; si la despolarización acumulada supera un umbral crítico (en torno a $-55\text{ mV}$), se desencadena un **potencial de acción con comportamiento «todo o nada»**: la membrana invierte bruscamente su voltaje hasta aproximadamente $+40\text{ mV}$, transmite el pulso a lo largo del axón y luego se repolariza entrando en un breve periodo refractario. Al alcanzar el final del axón, el pulso eléctrico provoca la liberación de **neurotransmisores** en la hendidura sináptica: algunos son **excitatorios** (como el glutamato, que acercan a la neurona receptora al disparo), otros son **inhibidores** (como el GABA o la glicina, que dificultan el disparo) y otros son **moduladores** (dopamina, serotonina, noradrenalina, acetilcolina). Esta combinación de suma de señales, signo excitatorio o inhibitorio y disparo por umbral es exactamente lo que inspiró la primera neurona matemática.

### 2.3 Las Tres Olas históricas de las Redes Neuronales

La evolución del campo no fue lineal, sino que atravesó **tres grandes olas** separadas por etapas de escepticismo («inviernos de la IA») que conviene saber narrar con claridad:

| Ola | Periodo | Hitos y figuras clave | Qué aportó conceptualmente | Por qué llegó a su límite o detonó la siguiente |
|---|---|---|---|---|
| **1.ª Ola** | 1943–1969 | **McCulloch & Pitts (1943)**, **Rosenblatt (1958)**; en España, García Santesmases y **Roberto Moreno Díaz** (colaborador de McCulloch en el MIT y catedrático en la ULPGC) | Nacimiento de la neurona lógica (TLU) y del Perceptrón con pesos aprendibles | El libro *Perceptrons* de **Minsky y Papert (1969)** demostró rigurosamente que un perceptrón monocapa no puede resolver problemas no linealmente separables como **XOR**, congelando la financiación durante más de una década |
| **2.ª Ola** | Años 80 | Conexionismo **PDP** (*Parallel Distributed Processing*, Rumelhart & McClelland 1986); **Backpropagation** (Rumelhart, Hinton & Williams, *Nature* 1986) | Entrenamiento eficaz de redes multicapa (**MLP**) capaces de descubrir **representaciones internas distribuidas** y resolver XOR | Escasez de datos etiquetados, ordenadores lentos y **desvanecimiento del gradiente** al intentar apilar muchas capas (en los 90 dominaron SVM y modelos probabilísticos clásicos) |
| **3.ª Ola** | 2006–hoy | Hinton, Bengio, LeCun (Premio Turing 2018), Schmidhuber | **Deep Learning:** aprendizaje jerárquico *end-to-end* con redes profundas (CNN, RNN, Transformers, Generativos) | Impulsada por **5 motores simultáneos**: (1) investigación teórica acumulada en los 90–2000, (2) **GPUs/CUDA** y frameworks (TensorFlow, Keras, PyTorch), (3) fuerte inversión de grandes tecnológicas, (4) infraestructuras de datos masivos (Hadoop/Spark) y (5) cultura de **software libre** |

---

## 3. De McCulloch-Pitts (1943) al Perceptrón de Rosenblatt (1958)

Para entender bien el salto que supuso el Perceptrón y por qué chocó contra el muro del problema XOR, conviene observar primero la comparación visual de la siguiente figura.

![Evolución neuronal y problema XOR](../../assets/img/01_evolucion_neuronas_y_xor.png)

En el panel izquierdo de la figura se aprecian cara a cara las dos primeras neuronas artificiales de la historia; en el panel central vemos por qué ninguna recta puede separar la función XOR; y en el panel derecho comprobamos cómo añadir una sola capa oculta (dos rectas coordinadas) resuelve el problema por completo. Veamos cada paso en detalle.

### 3.1 La neurona lógica de McCulloch y Pitts (TLU — 1943)

Warren McCulloch (neurofisiólogo) y Walter Pitts (lógico matemático) propusieron en 1943 la **Unidad Lógica de Umbral (*Threshold Logic Unit*, TLU)**, el primer modelo matemático de una neurona artificial. Su objetivo no era todavía construir máquinas que aprendieran solas, sino demostrar que el cerebro, al funcionar mediante disparos binarios «todo o nada», podía formalizarse con las reglas de la lógica proposicional. Para ello establecieron **cinco suposiciones físicas** simplificadoras: la actividad de cada neurona es estrictamente binaria ($0$ o $1$), el disparo ocurre cuando se excita un número fijo de sinapsis sin importar dónde estén situadas, el único retardo temporal es el paso de una sinapsis a otra, **una sola entrada inhibitoria ejerce veto absoluto** impidiendo el disparo, y **la estructura de la red es completamente fija en el tiempo** (no existe aprendizaje).

¿Cómo calcula su salida una neurona de McCulloch-Pitts? Recibe entradas exclusivamente binarias $x_i \in \{0, 1\}$, divididas en conexiones **excitatorias** e **inhibitorias**. Si al menos una entrada inhibitoria vale $1$, se activa el veto y la salida es automáticamente $y = 0$, sin importar cuántas excitatorias estén activas. Si ninguna entrada inhibitoria está activa, la neurona simplemente suma sus entradas excitatorias y comprueba si alcanza un umbral $\theta$ fijado manualmente:

$$g(\mathbf{x}) = \sum_{i=1}^{n} x_i, \qquad y = f\bigl(g(\mathbf{x})\bigr) = \begin{cases} 1 & \text{si } g(\mathbf{x}) \ge \theta \\ 0 & \text{si } g(\mathbf{x}) < \theta \end{cases}$$

Leyendo esta fórmula en palabras sencillas: $g(\mathbf{x})$ cuenta cuántas señales excitatorias han llegado encendidas; si ese recuento iguala o supera el listón $\theta$, la neurona dispara un $1$, y en caso contrario permanece apagada en $0$. Jugando con qué entradas son excitatorias, cuáles son inhibitorias y qué valor damos al umbral $\theta$, una única neurona M-P implementa fácilmente puertas booleanas clásicas:

* **AND** (con $n$ entradas excitatorias): basta fijar $\theta = n$, de modo que solo dispara si **todas** valen $1$.
* **OR** (con $n$ entradas excitatorias): basta fijar $\theta = 1$, disparando en cuanto **al menos una** valga $1$.
* **NOT** (con $1$ entrada inhibitoria): se fija $\theta = 0$; si la entrada es $0$, no hay veto y $0 \ge 0$ dispara $1$, mientras que si la entrada es $1$, el veto fuerza la salida a $0$. Análogamente, **NOR** usa $n$ entradas inhibitorias con $\theta = 0$.
* **$x_1 \text{ AND } \neg x_2$:** se conecta $x_1$ como excitatoria, $x_2$ como inhibitoria y se fija $\theta = 1$. Solo cuando $x_1=1$ y $x_2=0$ se evita el veto y se alcanza el umbral, devolviendo $1$.

Geométricamente, la igualdad $\sum x_i = \theta$ traza una recta (en 2D) o un plano (en 3D) que parte el espacio binario en dos semiespacios. Sin embargo, este modelo pionero arrastraba **cuatro limitaciones fundamentales** que impedían usarlo para resolver problemas reales:

1. **Solo admite entradas binarias** ($0$ o $1$), incapaz de trabajar con magnitudes continuas como temperaturas, píxeles o medidas reales.
2. **No aprende:** el diseñador humano debe calcular y fijar a mano el umbral $\theta$ y el cableado exacto.
3. **Todas las entradas excitatorias pesan igual** (peso unitario $1$): no permite expresar que un indicio sea mucho más importante que otro.
4. **Solo representa funciones linealmente separables:** es matemáticamente imposible implementarle funciones como **XOR** con una sola neurona.

### 3.2 El Perceptrón de Rosenblatt (1958) y la regla premio-castigo

Quince años después, el psicólogo **Frank Rosenblatt** dio el gran salto de la lógica cableada al **aprendizaje automático**. Su propuesta superó de un plumazo las tres primeras limitaciones de McCulloch-Pitts: permitió **entradas reales continuas**, asignó a cada entrada un **peso ajustable** $w_i$ que mide su importancia (pudiendo ser positivo si excita o negativo si inhibe) y añadió un **sesgo (*bias*)** $w_0$ que desplaza el umbral de activación y se aprende junto con los pesos.

> **Matiz riguroso para destacar en el examen:** en el artículo original de 1958 (*Psychological Review*), Rosenblatt formuló en realidad un modelo probabilístico de tres a cuatro etapas ($S \to A \to R$) orientado a estudiar la generalización estadística en el cerebro (ver detalles en el Anexo). En la docencia estándar del Tema I se trabaja con su formulación determinista posterior —el **perceptrón lineal monocapa**—, que constituye la base formal del clasificador lineal supervisado.

En este modelo, la neurona calcula primero la combinación lineal ponderada de sus entradas más el sesgo, llamada potencial de activación $\eta$, y decide la clase mediante la función signo:

$$\eta = \sum_{i=1}^{n} w_i x_i + w_0 = \mathbf{w}^T \mathbf{x} + w_0, \qquad o = \operatorname{sgn}(\eta) = \begin{cases} +1 & \text{si } \eta > 0 \\ -1 & \text{si } \eta \le 0 \end{cases}$$

Para simplificar el álgebra del algoritmo de aprendizaje, se aplica un truco muy elegante llamado **normalización de muestras aumentadas**. En primer lugar, absorbemos el sesgo $w_0$ añadiendo una entrada fija $x_0 = 1$, de forma que el vector aumentado de pesos es $\mathbf{a} = [w_0, w_1, \dots, w_n]^T$ y la combinación lineal se escribe compactamente como $\mathbf{a}^T \mathbf{x}$. En segundo lugar, a todas las muestras de entrenamiento que pertenecen a la clase negativa ($-1$) les multiplicamos sus coordenadas por $-1$, llamando $\mathbf{Y}$ a los vectores así transformados. ¿Qué ganamos con esto? Una condición única y uniforme: **toda muestra $\mathbf{Y}$ (sea de la clase que sea) está bien clasificada si y solo si $\mathbf{a}^T \mathbf{Y} > 0$**, y está mal clasificada si $\mathbf{a}^T \mathbf{Y} \le 0$.

¿Cómo entrenamos entonces el vector de pesos $\mathbf{a}$? Definimos una **función de coste (criterio del perceptrón)** que vale exactamente $0$ cuando el modelo acierta y castiga de forma proporcional al tamaño del error cuando falla:

$$J(\mathbf{a}, \mathbf{Y}) = \frac{1}{2}\left(\lvert \mathbf{a}^T \mathbf{Y} \rvert - \mathbf{a}^T \mathbf{Y}\right) = \begin{cases} 0 & \text{si } \mathbf{a}^T \mathbf{Y} > 0 \text{ (acierto)} \\ -\mathbf{a}^T \mathbf{Y} & \text{si } \mathbf{a}^T \mathbf{Y} \le 0 \text{ (error)} \end{cases}$$

Comprobemos esta fórmula con un número concreto para ver lo intuitiva que es: supongamos que una muestra $\mathbf{Y}$ está mal clasificada y produce $\mathbf{a}^T \mathbf{Y} = -3$. Entonces el valor absoluto es $\lvert -3 \rvert = 3$, y la fórmula calcula $\frac{1}{2}(3 - (-3)) = \frac{1}{2}(6) = +3$: un coste positivo exactamente igual a la magnitud del error. En cambio, si la muestra está bien clasificada con $\mathbf{a}^T \mathbf{Y} = +4$, obtenemos $\frac{1}{2}(4 - 4) = 0$: cero penalización.

Si ahora calculamos el gradiente de $J(\mathbf{a}, \mathbf{Y})$ respecto a los pesos $\mathbf{a}$ y aplicamos descenso por gradiente con tasa de aprendizaje $\rho > 0$, obtenemos la célebre **regla de actualización premio-castigo**:

$$\mathbf{a}(k+1) = \mathbf{a}(k) - \rho \nabla_{\mathbf{a}} J(\mathbf{a}, \mathbf{Y}) = \mathbf{a}(k) + \rho \begin{cases} \mathbf{0} & \text{si } \mathbf{a}^T \mathbf{Y} > 0 \text{ (premio: no tocamos nada)} \\ \mathbf{Y} & \text{si } \mathbf{a}^T \mathbf{Y} \le 0 \text{ (castigo: corregimos hacia } \mathbf{Y}\text{)} \end{cases}$$

Su interpretación geométrica es cristalina: cada vez que el perceptrón falla sobre una muestra $\mathbf{Y}$, suma $\rho \mathbf{Y}$ al vector de pesos $\mathbf{a}$, lo cual **gira el hiperplano separador** en la dirección que hace que el nuevo producto escalar $(\mathbf{a} + \rho \mathbf{Y})^T \mathbf{Y} = \mathbf{a}^T \mathbf{Y} + \rho \|\mathbf{Y}\|^2$ sea estrictamente más positivo, acercando la muestra al lado correcto de la frontera.

El **Teorema de Convergencia del Perceptrón** garantiza que, si las dos clases son **linealmente separables**, este proceso termina encontrando un hiperplano separador perfecto en un número finito de iteraciones. Sin embargo, el perceptrón **sigue arrastrando la cuarta limitación de McCulloch-Pitts**: si las clases **no** son linealmente separables —como ocurre en la función **XOR**, donde los puntos $(0,0)$ y $(1,1)$ pertenecen a una clase y $(0,1)$ y $(1,0)$ a la opuesta (panel central de la figura anterior)— ninguna recta puede separarlas, el algoritmo oscila indefinidamente corrigiendo unos puntos a costa de estropear otros y **jamás converge**, por lo que hay que detenerlo fijando un límite máximo de épocas. Esta constatación, formalizada por **Minsky y Papert en 1969**, puso fin a la primera ola.

---

## 4. El Perceptrón Multicapa (MLP / Red Densa) y Backpropagation

La salida a la crisis de la inseparabilidad lineal resultó conceptualmente muy natural: si una sola recta no basta para separar dos clases, **combinemos varias rectas organizadas en capas sucesivas**. Así nace el **Perceptrón Multicapa (MLP)** o **Red Densa (*Fully Connected*)**, una red acíclica (*feedforward*, sin bucles hacia atrás) en la que cada neurona de una capa se conecta con todas las neuronas de la capa siguiente y aplica una **función de activación no lineal y diferenciable** (históricamente la sigmoide o la tangente hiperbólica).

### 4.1 Cómo las capas construyen regiones de decisión cada vez más complejas

Entender la geometría de un MLP explica de inmediato por qué resuelve el problema XOR y por qué las redes profundas son tan expresivas:

| Capas con pesos (MLP) | Capas ocultas | Qué regiones geométricas puede formar | Ejemplo representativo |
|---|---:|---|---|
| **1 capa** (Perceptrón simple) | 0 | Un único hiperplano que divide el espacio en dos semiespacios | Puertas AND, OR, NOT |
| **2 capas** | 1 | **Regiones convexas** (abiertas o cerradas) formadas por la intersección de varios hiperplanos | **Resuelve XOR** recortando una franja central |
| **3 capas** | 2 | **Regiones arbitrariamente complejas** (no convexas, cóncavas, islas desconectadas), combinando uniones e intersecciones de regiones convexas | Cualquier frontera continua, limitada solo por el número de neuronas |

Veamos el caso concreto de **XOR** mostrado en el panel derecho de la figura de la Sección 3. Lógicamente, $\text{XOR}(x_1, x_2)$ equivale a pedir que ocurra **OR** *y a la vez* **NAND**: $(x_1 \lor x_2) \land \neg(x_1 \land x_2)$. Una red con una capa oculta de solo dos neuronas aprende en esa capa oculta dos rectas paralelas —una frontera que implementa la puerta OR ($x_1 + x_2 \ge 0{,}5$) y otra que implementa la puerta NAND ($x_1 + x_2 \le 1{,}5$)— y la neurona de salida aplica un AND sobre ambas respuestas ocultas. El resultado es la franja sombreada central que engloba exactamente los puntos $(0,1)$ y $(1,0)$ dejando fuera $(0,0)$ y $(1,1)$. La clave es que la capa oculta **transforma el espacio original** en un nuevo espacio de representaciones donde el problema sí pasa a ser linealmente separable.

### 4.2 Estructura formal, propagación hacia adelante (*forward*) y conteo de parámetros

![Arquitectura MLP y flujo Forward/Backward](../../assets/img/01_mlp_backprop.png)

Como ilustra la figura anterior, un MLP sigue la jerarquía **Neurona $\to$ Capa $\to$ Red $\to$ Sistema neuronal**. La información entra por la capa de entrada $\mathbf{h}^{(0)} = \mathbf{x}$ (de dimensión $n$), atraviesa una o varias capas ocultas (de tamaños $m_1, m_2, \dots$) y llega a la capa de salida $\mathbf{o} = \mathbf{h}^{(L)}$ (de tamaño $c$, coincidente con el número de clases o variables a predecir).

En la **propagación hacia adelante (*forward pass*)**, representada por la flecha azul inferior de la figura, cada neurona $l$ de una capa $c$ realiza siempre dos pasos: primero suma las activaciones de la capa anterior multiplicadas por sus pesos (incluyendo el sesgo $h_0^{(c-1)} = 1$), y después pasa ese valor por la función de activación $g_l^{(c)}$:

$$v_l^{(c)} = \sum_{j=0}^{m_{c-1}} w_{jl}^{(c)}\, h_j^{(c-1)}, \qquad h_l^{(c)} = g_l^{(c)}\!\left(v_l^{(c)}\right)$$

Un cálculo clásico de examen consiste en contar cuántos **parámetros entrenables** (pesos más sesgos) tiene una red densa. Entre una capa anterior con $n_{\text{in}}$ neuronas y una capa destino con $n_{\text{out}}$ neuronas, cada neurona destino recibe $n_{\text{in}}$ conexiones más $1$ sesgo propio, es decir, $(n_{\text{in}} + 1) \cdot n_{\text{out}}$ parámetros. Así, un MLP con dos capas ocultas de estructura $n \to m_1 \to m_2 \to c$ contiene exactamente:

$$N_{\text{params}} = (n + 1)m_1 + (m_1 + 1)m_2 + (m_2 + 1)c$$

Al finalizar la propagación hacia adelante, comparamos la salida predicha $\mathbf{o}_n$ con la etiqueta real $\mathbf{y}_n$ mediante una **función de coste $J$** elegida según el tipo de problema (enlazando directamente con AA1):

* **Error cuadrático (regresión):** $J(n) = \frac{1}{2}\sum_{k=1}^{c}\bigl(o_k(n) - y_k(n)\bigr)^2$, que penaliza las desviaciones al cuadrado (el factor $\frac{1}{2}$ se incluye por comodidad para que se cancele al derivar el exponente $2$).
* **Entropía cruzada binaria (2 clases):** $J(n) = -\bigl[y_n \log o_n + (1 - y_n)\log(1 - o_n)\bigr]$.
* **Entropía cruzada multiclase ($c$ clases):** $J(n) = -\sum_{k=1}^{c} y_k(n)\log o_k(n)$.

### 4.3 Backpropagation: la intuición del «reparto de responsabilidad» y su derivación

Durante años el gran misterio de las redes multicapa fue el **problema de asignación de crédito**: en la capa de salida conocemos el error exacto porque tenemos la etiqueta correcta $y_k$, pero **¿cómo sabemos cuánto error cometió una neurona de una capa oculta intermedia**, si nadie nos dice cuál debería haber sido su salida ideal?

La respuesta que revolucionó el campo en 1986 (**Rumelhart, Hinton y Williams**, *Nature*) fue el algoritmo de **retropropagación del error (*Backpropagation*)**, ilustrado por la flecha roja discontinua de la figura anterior. Su idea intuitiva es un **reparto de responsabilidad hacia atrás**: medimos primero el error cometido al final de la red y, aplicando sistemáticamente la **regla de la cadena del cálculo diferencial**, devolvemos hacia las capas anteriores una fracción de ese error proporcional al peso que cada conexión tuvo sobre el resultado. Si un peso $w_{lk}$ era grande, esa neurona oculta tuvo mucha influencia en el error final y recibe una gran corrección; si el peso era cercano a cero, apenas tuvo responsabilidad y casi no se modifica.

Para escribirlo limpiamente con el error cuadrático $J = \frac{1}{2}\sum_{k=1}^{c}(o_k - y_k)^2$, definimos el **gradiente local o señal de error** de la neurona $l$ en la capa $c$ como $\delta_l^{(c)} \triangleq \frac{\partial J}{\partial v_l^{(c)}}$ (cuánto cambia el coste total si variamos ligeramente el potencial de entrada de esa neurona). Entonces el proceso consta de dos etapas simétricas:

1. **En la capa de salida ($c = L$):** la señal de error es simplemente la discrepancia directa entre lo predicho y lo deseado, multiplicada por la pendiente de la activación en ese punto:

$$\delta_k^{(L)} = \frac{\partial J}{\partial o_k}\frac{\partial o_k}{\partial v_k^{(L)}} = (o_k - y_k)\, g_k'^{(L)}\!\left(v_k^{(L)}\right)$$

   *Traducción a palabras:* si la red acierta ($o_k = y_k$), $\delta_k^{(L)} = 0$ y no hay corrección. Si además la activación está saturada ($g' \approx 0$, como ocurre en los extremos de la sigmoide), el factor $g'$ apaga la señal de error aunque la equivocación $(o_k - y_k)$ sea grande —semilla exacta del desvanecimiento del gradiente que estudiaremos en el Módulo 02—.

2. **En cualquier capa oculta ($c = L-1, \dots, 1$):** como la neurona $l$ alimenta a **todas** las neuronas $k$ de la capa siguiente $c+1$, recogemos las señales de error $\delta_k^{(c+1)}$ ya calculadas en la capa posterior, las ponderamos por los pesos $w_{lk}^{(c+1)}$ que salen de $l$, las sumamos y multiplicamos por la derivada local $g_l'^{(c)}$:

$$\delta_l^{(c)} = \left(\sum_{k=1}^{m_{c+1}} \delta_k^{(c+1)}\, w_{lk}^{(c+1)}\right) g_l'^{(c)}\!\left(v_l^{(c)}\right)$$

3. **Actualización de cualquier peso (Regla Delta General):** una vez conocidas las señales $\delta$ de todas las capas, el gradiente respecto a cualquier peso $w_{jl}^{(c)}$ obedece siempre la misma ley sencilla: es el producto de la **señal de error de la neurona destino** por la **activación de la neurona origen**, y el peso se mueve en sentido opuesto al gradiente con tasa de aprendizaje $\rho$:

$$\frac{\partial J}{\partial w_{jl}^{(c)}} = \delta_l^{(c)}\, h_j^{(c-1)}, \qquad w_{jl}^{(c)}(t+1) = w_{jl}^{(c)}(t) - \rho \frac{\partial J}{\partial w_{jl}^{(c)}}$$

### 4.4 Protocolo práctico de entrenamiento y modos de actualización

Entrenar un MLP requiere fijar antes de empezar unos hiperparámetros clave: la **topología** (número de capas y neuronas), la **función de activación**, la **tasa de aprendizaje $\rho$**, el **criterio de parada** y una **inicialización aleatoria pequeña de los pesos** —imprescindible para **romper la simetría**, pues si todas las neuronas empezaran con el mismo valor calcularían siempre lo mismo y nunca se especializarían (Rumelhart et al., 1986)—.

Respecto a cuándo actualizamos los pesos durante una época (*epoch*, una pasada completa por el conjunto de entrenamiento), el Tema I distingue dos modos clásicos (que en el Módulo 03 ampliaremos con el modo *mini-batch*):

* **Modo *online* (muestra a muestra):** tras presentar cada patrón $(\mathbf{x}_n, \mathbf{y}_n)$, se ejecuta *forward*, se retropropaga el error y se actualizan inmediatamente los pesos. No necesita almacenar gradientes acumulados, pero la trayectoria del aprendizaje oscila con mayor ruido.
* **Modo *batch* (por época):** se pasan todas las muestras del conjunto de entrenamiento acumulando sus gradientes $\sum_n \frac{\partial J(n)}{\partial w}$ y solo al terminar la época se efectúa una única actualización. Ofrece un descenso más suave y aprovecha mejor el cálculo vectorial, a costa de mayor consumo de memoria y lentitud en datasets grandes.

¿Cuándo damos por terminado el entrenamiento? Habitualmente mediante uno de estos **cuatro criterios de parada**: (1) los pesos se han estabilizado ($\|\Delta \mathbf{w}\| < \varepsilon$), (2) la suma total de errores cuadráticos cae por debajo de un umbral, (3) el error cuadrático medio (ECM) baja de un umbral fijado, o (4) se alcanza un número máximo de épocas. Por último, vale recordar que el propio artículo de **Rumelhart, Hinton y Williams (1986)** ya introdujo tres ideas que reaparecerán más adelante en el curso: el **término de momento** para acelerar el descenso, la **caída de pesos (*weight decay*)** para regularizar y la equivalencia entre una red recurrente y un MLP desplegado en el tiempo (precursor directo de **BPTT** en el Módulo 09).

---

## 5. ⚠️ Alertas de examen y erratas de las diapositivas

* **Errata de signo en Backpropagation (`Tema I-13`, pp. 78 y 91):** las diapositivas escriben $\delta_k^{(3)} = (y_k - o_k)g_k'$ y al mismo tiempo actualizan restando $w(t+1) = w(t) - \rho \frac{\partial J}{\partial w}$. Con $J = \frac{1}{2}\sum(y_k - o_k)^2$, la derivada respecto a $o_k$ es $-(y_k - o_k) = (o_k - y_k)$. En el examen mantén coherencia: o bien escribes **$\delta_k^{(L)} = (o_k - y_k)g_k'$ con resta**, o bien **$(y_k - o_k)g_k'$ con suma**.
* **Errata en el conteo de parámetros (`Tema I-13`, p. 74):** las diapositivas incluyen el sesgo en la primera capa oculta ($(n+1)m_1$) pero lo olvidan en las capas siguientes ($m_1 m_2$ y $m_2 c$), contradiciendo sus propios sumatorios desde $j=0$. Incluye siempre el $+1$ del sesgo en todas las capas (o especifica explícitamente si trabajas sin sesgo).
* **Derivada de la sigmoide generalizada (`Tema I-13`, pp. 68 y 79):** si la sigmoide lleva un factor de pendiente $g(v) = \frac{1}{1 + e^{-av}}$, su derivada es $a\,g(v)(1 - g(v))$; el factor $a$ solo desaparece cuando $a = 1$.
* **Matiz terminológico sobre Rosenblatt (1958):** no confundas el foto-perceptrón probabilístico $S \to A \to R$ del artículo original de 1958 con el perceptrón determinista monocapa de las diapositivas; mencionar brevemente esa distinción en un examen de desarrollo demuestra dominio real del temario.

---

## 6. Autoevaluación rápida (estilo desarrollo)

1. Explica con tus palabras la diferencia entre el **enfoque simbólico** y el **subsimbólico**, la jerarquía $\text{IA} \supset \text{ML} \supset \text{NN} \supset \text{DL}$ y el papel de las **tres olas históricas** de las redes neuronales.
2. Describe el funcionamiento y las **cuatro limitaciones** de la neurona de **McCulloch-Pitts (1943)**. ¿Cuáles logra superar el **Perceptrón de Rosenblatt** y cuál queda sin resolver?
3. Explica intuitivamente y deduce la **regla de actualización premio-castigo** del Perceptrón a partir de $J(\mathbf{a}, \mathbf{Y}) = \frac{1}{2}(\lvert \mathbf{a}^T \mathbf{Y} \rvert - \mathbf{a}^T \mathbf{Y})$. ¿Qué ocurre cuando el conjunto de datos no es linealmente separable?
4. Justifica geométricamente qué regiones de decisión construyen los **MLP de 1, 2 y 3 capas** con pesos, y explica cómo una sola capa oculta resuelve **XOR**.
5. Explica el propósito del algoritmo de **Backpropagation**, deduce mediante la regla de la cadena las señales de error $\delta$ en la capa de salida y en una capa oculta, y compara el entrenamiento *online* frente al *batch*.
