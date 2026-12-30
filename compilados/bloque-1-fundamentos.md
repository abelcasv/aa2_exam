# Bloque 1 · Fundamentos y Entrenamiento de Redes Neuronales

> Compilación automática por bloque — Aprendizaje Automático II (ULPGC).

---


---

# Módulo 01 · Historia, Fundamentos Biológicos, Perceptrón y Red Densa (MLP)

> **Fuentes integradas:** *Redes Neuronales Artificiales — Prólogo* (65 págs.), *Tema I-13: De la Red de McCulloch-Pitts a la Red Densa* (95 págs.) y síntesis de los tres artículos fundacionales (McCulloch & Pitts 1943; Rosenblatt 1958; Rumelhart, Hinton & Williams 1986; ampliados en el [Anexo de Artículos Clásicos](../anexos/articulos-clasicos-resumen.md)).

---

## 1. Visión panorámica: cómo encaja este módulo en toda la asignatura

Antes de sumergirnos en modelos concretos, conviene tener clara la historia que vertebra **Aprendizaje Automático II**. Si en Aprendizaje Automático I se estudiaron algoritmos clásicos que trabajan sobre atributos ya preparados de antemano, en esta asignatura damos el salto a las **Redes Neuronales Artificiales** y al **Aprendizaje Profundo (*Deep Learning*)**: modelos capaces de aprender automáticamente, directamente desde los datos en bruto, tanto las características relevantes como la decisión final.

![Mapa global de Aprendizaje Automático II](../assets/img/00_mapa_global_aa2.png)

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

![Evolución neuronal y problema XOR](../assets/img/01_evolucion_neuronas_y_xor.png)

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

![Arquitectura MLP y flujo Forward/Backward](../assets/img/01_mlp_backprop.png)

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

---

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

![Funciones de activación y derivadas exactas](../assets/img/02_activaciones_y_derivadas.png)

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

---

# Módulo 03 · Optimización, Inicialización y Dinámica del Gradiente

> **Fuentes integradas:** *Optimización en el Aprendizaje de Redes Neuronales — Tema 3* (94 págs.), integrando además las secciones de **inicialización de pesos** y **análisis matemático de gradientes** de *Tema 5* (pp. 71–80) y *Tema 9* (pp. 8–29) para estudiar toda la dinámica del entrenamiento de forma unificada.

---

## 1. La intuición del entrenamiento: el excursionista en la niebla

Entrenar una red neuronal consiste en encontrar el conjunto de pesos y sesgos $\boldsymbol{\theta}$ que haga lo más pequeña posible la función de coste $J(\boldsymbol{\theta})$. Si imaginamos esa función de coste como un paisaje montañoso, entrenar la red equivale a buscar el fondo del valle más bajo.

Para entender la dificultad real del Deep Learning, las diapositivas proponen una metáfora perfecta: **el excursionista perdido en una montaña cubierta por una niebla densa**. El excursionista no tiene un mapa global del terreno; lo único que puede sentir es la inclinación del suelo justo bajo sus pies (el **gradiente** $\nabla_{\boldsymbol{\theta}} J(\boldsymbol{\theta})$), y por eso da pasos en la dirección opuesta a la subida para descender. En problemas clásicos sencillos la montaña es un único cuenco convexo donde bajar siempre lleva al mínimo global. Sin embargo, en una red profunda con millones de parámetros la superficie es altamente **no convexa** y está llena de trampas: barrancos muy estrechos donde las paredes tienen una pendiente enorme pero el fondo avanza despacio, mesetas casi planas, mínimos locales y, sobre todo, **puntos de silla (*saddle points*)**.

Toda la evolución de los optimizadores que veremos en este tema responde de forma lógica a tres problemas sucesivos de ese excursionista:

1. **Coste y ruido al medir la pendiente:** decidir si calculamos el gradiente con todos los datos (**Batch GD**), con una sola muestra (**SGD**) o con un pequeño grupo equilibrado (**Mini-Batch GD**).
2. **Rebotes en barrancos estrechos y frenazos en mesetas:** dotar al descenso de inercia física (**Momentum**) y de capacidad de mirar hacia adelante antes de girar (**Nesterov / NAG**).
3. **Parámetros con escalas muy distintas y datos dispersos:** adaptar automáticamente el tamaño del paso de forma individual para cada parámetro (**AdaGrad**, corregido por **RMSprop** y **AdaDelta**), culminando en la síntesis moderna más utilizada: **Adam**.

---

## 2. Tasa de aprendizaje y variantes base del Descenso por Gradiente

Sea un conjunto de entrenamiento con $m$ muestras, vector de parámetros $\boldsymbol{\theta}$ y tasa de aprendizaje $\eta > 0$ *(unificamos aquí la notación a $\eta$ y paso $t$; recuerda que en la primera mitad del Tema 3 el profesor escribe $\rho$ y paso $k$)*.

Antes de comparar variantes, conviene tener muy claro el papel crítico de la **tasa de aprendizaje ($\eta$)**, que controla la longitud de cada zancada del excursionista:
* Si **$\eta$ es demasiado grande**, los pasos saltan de una pared a otra del valle sin asentarse en el fondo; la pérdida oscila violentamente e incluso puede **divergir** hacia infinito.
* Si **$\eta$ es demasiado pequeña**, el descenso es muy estable y fiel a la pendiente, pero la convergencia resulta **desesperantemente lenta** y el entrenamiento corre mayor riesgo de quedarse atascado en zonas casi planas o mínimos mediocres.

### Batch GD frente a SGD y Mini-Batch GD

Las tres variantes básicas solo se diferencian en **cuántas muestras usan para estimar el gradiente antes de actualizar los pesos**:

* **Descenso por Gradiente por Lotes (*Batch GD* o *Vanilla GD*):** calcula el gradiente sobre **todo el conjunto de entrenamiento completo** antes de dar un único paso al final de cada época:
  $$\boldsymbol{\theta}_{t+1} = \boldsymbol{\theta}_t - \eta \sum_{i=1}^{m} \nabla_{\boldsymbol{\theta}} J(\boldsymbol{\theta}_t; x_i, y_i) \qquad \text{(o su promedio } \tfrac{1}{m}\sum\text{)}$$
  Al usar todos los datos, la dirección de descenso es exacta y la curva de pérdida baja de forma limpia y sin ruido. Su problema es práctico: exige mantener enormes volúmenes de cálculo en memoria y resulta inviablemente lento en datasets modernos con cientos de miles o millones de ejemplos.
* **Descenso por Gradiente Estocástico (*SGD*):** se va al extremo opuesto y actualiza los pesos **tras cada muestra individual** ($m$ actualizaciones por época):
  $$\boldsymbol{\theta}_{t+1} = \boldsymbol{\theta}_t - \eta \nabla_{\boldsymbol{\theta}} J(\boldsymbol{\theta}_t; x_i, y_i)$$
  Su consumo de memoria es mínimo y reacciona al instante; además, las fluctuaciones aleatorias al pasar de una muestra a otra pueden ayudarle a saltar fuera de mínimos locales poco profundos. Sin embargo, esa misma **alta varianza** hace que la trayectoria zigzaguee ruidosamente alrededor del mínimo sin estabilizarse del todo (a menos que reduzcamos gradualmente $\eta$), impide aprovechar bien el paralelismo matricial de las GPUs y **tiende a atascarse en puntos de silla**.
* **Descenso por Mini-Lotes (*Mini-Batch GD*):** es el **estándar universal en Deep Learning** porque captura lo mejor de ambos mundos. Divide los datos en pequeños paquetes (minilotes $MB_i$ de tamaño típico potencia de 2, como 32, 64 o 128) y actualiza los pesos tras cada minilote:
  $$\boldsymbol{\theta}_{t+1} = \boldsymbol{\theta}_t - \eta \nabla_{\boldsymbol{\theta}} J(\boldsymbol{\theta}_t; MB_i)$$
  Reduce drásticamente la varianza respecto a SGD puro, permite vectorizar las operaciones matriciales a máxima velocidad en GPU y converge mucho más rápido que Batch GD. Sus únicos inconvenientes son que introduce un hiperparámetro nuevo (el tamaño del lote) y que, sin mecanismos de aceleración, sigue sufriendo en valles alargados y puntos de silla.

---

## 3. Optimizadores avanzados: inercia física y tasas adaptativas

Para visualizar por qué los optimizadores avanzados superan de forma tan contundente al descenso simple, observa los dos paneles de la siguiente figura: a la izquierda vemos un valle muy alargado (curvatura suave en $\theta_1$ y paredes muy empinadas en $\theta_2$) donde GD/SGD rebota en zig-zag mientras Momentum, Nesterov y Adam se deslizan directos al mínimo; a la derecha vemos un punto de silla donde SGD se queda frenado mientras los métodos con inercia o adaptación escapan rápidamente por la dirección descendente.

![Trayectorias de optimizadores y punto de silla](../assets/img/03_optimizadores_y_silla.png)

### 3.1 Métodos basados en impulso: Momentum y Nesterov (NAG)

1. **SGD con Impulso (*Momentum*):** sustituye la imagen del excursionista sin memoria por la de **una bola pesada rodando colina abajo a través de un medio viscoso**. En vez de obedecer ciegamente solo a la pendiente actual, la bola mantiene un vector de velocidad $\mathbf{v}_t$ que acumula una media ponderada de los gradientes pasados, atenuada por un coeficiente de fricción o inercia $\gamma$ (habitualmente $\gamma \approx 0{,}9$):

$$\mathbf{v}_t = \gamma \mathbf{v}_{t-1} + \eta \nabla_{\boldsymbol{\theta}} J(\boldsymbol{\theta}_t), \qquad \boldsymbol{\theta}_{t+1} = \boldsymbol{\theta}_t - \mathbf{v}_t$$

   ¿Por qué funciona tan bien en los valles estrechos de la figura? En la dirección a lo largo del fondo del valle ($\theta_1$), el gradiente apunta siempre en el mismo sentido, por lo que las contribuciones sucesivas **se suman y aceleran el avance**. En cambio, en la dirección perpendicular a las paredes ($\theta_2$), el gradiente cambia de signo en cada rebote, de modo que las fuerzas opuestas **se cancelan entre sí y amortiguan el zig-zag**. Sus pequeños inconvenientes son que requiere almacenar un vector extra $\mathbf{v}_t$ del tamaño de los parámetros y que, si la inercia $\gamma$ es demasiado alta, la bola puede **pasarse de largo (*overshoot*)** al llegar al fondo del valle.

2. **Gradiente Acelerado de Nesterov (*NAG*):** perfecciona la bola de Momentum dándole capacidad de **anticipación (*look-ahead*)**. Como ya sabemos que la inercia nos va a desplazar aproximadamente hasta el punto futuro $\boldsymbol{\theta}_t - \gamma \mathbf{v}_{t-1}$, en lugar de medir la pendiente donde estamos ahora, **Nesterov da primero el salto de inercia y evalúa el gradiente en esa posición futura**:

$$\mathbf{v}_t = \gamma \mathbf{v}_{t-1} + \eta \nabla_{\boldsymbol{\theta}} J\!\left(\boldsymbol{\theta}_t - \gamma \mathbf{v}_{t-1}\right), \qquad \boldsymbol{\theta}_{t+1} = \boldsymbol{\theta}_t - \mathbf{v}_t$$

   La ventaja intuitiva es muy clara: si la inercia está a punto de hacer que la bola suba por la ladera opuesta del valle, Nesterov detecta la subida antes de tiempo y **frena anticipadamente**, reduciendo drásticamente el *overshooting*. En la práctica destaca especialmente en el entrenamiento de **redes recurrentes (RNN)**.

### 3.2 Métodos de tasa de aprendizaje adaptativa: AdaGrad, AdaDelta, RMSprop y Adam

Todos los métodos anteriores aplican la **misma tasa de aprendizaje $\eta$ a todos los parámetros de la red**. Sin embargo, en muchos problemas reales —por ejemplo, en procesamiento de lenguaje natural con palabras muy frecuentes y otras rarísimas (**datos dispersos o *sparse***)— algunos parámetros reciben gradientes enormes en casi todos los lotes y otros apenas se actualizan de vez en cuando. Lo lógico sería dar pasos pequeños y cuidadosos en los parámetros muy frecuentes, y pasos más grandes en los parámetros poco frecuentes cuando por fin aparecen. Esa es la idea de los **optimizadores adaptativos**.

3. **AdaGrad (*Adaptive Gradient*):** lleva un contador histórico $G_{t,ii} = \sum_{\tau=1}^{t} g_{\tau,i}^2$ que suma los cuadrados de todos los gradientes pasados de cada parámetro individual $\theta_i$, y divide su tasa de aprendizaje entre la raíz cuadrada de ese acumulador (añadiendo un $\epsilon$ minúsculo para evitar divisiones por cero):

$$\theta_{t+1,i} = \theta_{t,i} - \frac{\eta}{\sqrt{G_{t,ii} + \epsilon}}\, g_{t,i}$$

   *Qué dice la fórmula:* cuanto más grandes y frecuentes hayan sido los gradientes pasados de un parámetro $\theta_i$, mayor será $G_{t,ii}$ en el denominador y **más pequeño será su paso efectivo**; al revés, un parámetro asociado a una característica rara tendrá un denominador pequeño y recibirá un paso generoso cuando aparezca. Por eso AdaGrad brilla en datos dispersos. Sin embargo, arrastra un **defecto fatal**: como $G_{t,ii}$ suma términos positivos (cuadrados) de forma acumulativa desde el principio del entrenamiento, el denominador crece sin parar y la tasa de aprendizaje efectiva acaba **encogiéndose hacia cero**, provocando que la red deje de aprender antes de terminar de entrenarse.

4. **RMSprop (Geoffrey Hinton) y AdaDelta:** ambos fueron propuestos de manera independiente para resolver exactamente el estancamiento de AdaGrad. Su solución es brillante y sencilla: en vez de sumar todos los cuadrados desde el inicio de los tiempos, mantienen una **media móvil exponencial** $E[g^2]_t$ que solo recuerda una ventana reciente de gradientes (con factor de decaimiento $\gamma \approx 0{,}9$):

$$E[g^2]_t = \gamma E[g^2]_{t-1} + (1 - \gamma)\, g_t^2$$

   Con esa media reciente, **RMSprop** simplemente sustituye $G_{t,ii}$ por $E[g^2]_t$ manteniendo una tasa fija pequeña (típico $\eta = 0{,}001$): $\theta_{t+1} = \theta_t - \frac{\eta}{\sqrt{E[g^2]_t + \epsilon}} g_t$. Por su parte, **AdaDelta** añade un segundo promedio móvil exponencial de los cuadrados de las propias actualizaciones pasadas ($\mathrm{RMS}[\Delta\theta]_{t-1}$) y lo coloca en el numerador en lugar de $\eta$:

$$\Delta \theta_t = -\frac{\mathrm{RMS}[\Delta \theta]_{t-1}}{\mathrm{RMS}[g]_t}\, g_t, \qquad \theta_{t+1} = \theta_t + \Delta \theta_t$$

   Gracias a este cociente, AdaDelta mantiene las unidades físicas coherentes, sigue aprendiendo en entrenamientos largos y **elimina por completo la necesidad de elegir una tasa de aprendizaje inicial $\eta$**.

5. **Adam (*Adaptive Moment Estimation*):** es el **optimizador rey por defecto en Deep Learning**, porque fusiona en un solo algoritmo las dos mejores ideas anteriores: el **primer momento** $m_t$ (media exponencial de los gradientes, es decir, **Momentum**) y el **segundo momento** $v_t$ (media exponencial de los gradientes al cuadrado, es decir, **RMSprop**):

$$m_t = \beta_1 m_{t-1} + (1 - \beta_1) g_t, \qquad v_t = \beta_2 v_{t-1} + (1 - \beta_2) g_t^2$$

   Como ambos vectores arrancan inicializados a cero ($m_0 = 0, v_0 = 0$) y los factores de decaimiento por defecto son cercanos a uno ($\beta_1 = 0{,}9$, $\beta_2 = 0{,}999$), en las primeras iteraciones tanto $m_t$ como $v_t$ quedan artificialmente **sesgados hacia cero** (piensa en $t=1$: $v_1 = 0{,}001\, g_1^2$, mil veces más pequeño de lo que debería). Para evitar pasos erráticos al arranque, Adam introduce una **corrección de sesgo** dividiendo entre $1 - \beta^t$, que compensa el inicio y se vuelve $1$ automáticamente cuando $t$ crece:

$$\hat{m}_t = \frac{m_t}{1 - \beta_1^t}, \qquad \hat{v}_t = \frac{v_t}{1 - \beta_2^t}, \qquad \theta_{t+1} = \theta_t - \frac{\eta}{\sqrt{\hat{v}_t} + \epsilon}\, \hat{m}_t$$

   Con sus valores estándar ($\beta_1 = 0{,}9$, $\beta_2 = 0{,}999$, $\epsilon = 10^{-8}$), Adam se comporta intuitivamente como una bola pesada con fricción que tiende a asentarse en **mínimos planos** (los que mejor generalizan) y ofrece excelente convergencia en la gran mayoría de arquitecturas profundas.

### 3.3 Puntos de silla y guía práctica de elección

En espacios de millones de dimensiones, el obstáculo geométrico más frecuente no son los mínimos locales profundos, sino los **puntos de silla (*saddle points*)**: lugares donde el gradiente se anula ($\nabla J = \mathbf{0}$) porque la superficie es un mínimo en unas direcciones pero un máximo en las perpendiculares (como la silla de montar de un caballo, representada en el panel derecho de la figura). **SGD puro queda fácilmente atrapado** al llegar cerca de un punto de silla porque la pendiente casi desaparece; en cambio, **Momentum** (gracias a la velocidad acumulada) y los **métodos adaptativos como RMSprop, AdaDelta y Adam** (al reescalar las direcciones con gradiente minúsculo) logran escapar con rapidez.

En la práctica: para redes muy pequeñas puede bastar Mini-Batch SGD; si hay **datos dispersos**, convienen optimizadores adaptativos; y como **regla general en Deep Learning**, **Adam** es el punto de partida más sólido, con **RMSprop** y **NAG** como excelentes alternativas (en particular en RNNs).

---

## 4. Inicialización de pesos y origen matemático de la explosión o desvanecimiento

Incluso con el mejor optimizador del mundo, una red profunda puede fracasar antes de empezar si **inicializamos mal sus pesos**. Para entenderlo sin rodeos, basta imaginar una red lineal muy profunda de $L$ capas sin sesgo donde todas las capas comparten una misma matriz de pesos $W$:

$$\hat{\mathbf{y}} = \mathbf{a}^{[L]} = W^{[L]} W^{[L-1]} \cdots W^{[1]} \mathbf{x} = W^{[L]} W^{L-1} \mathbf{x}$$

Observa qué ocurre con esa potencia $W^{L-1}$ cuando $L$ es grande (por ejemplo, 50 o 100 capas):
* Si los pesos son ligeramente mayores que $1$ (digamos $W = 1{,}5\,I$), la señal y los gradientes se multiplican por **$1{,}5^{L-1}$** y crecen exponencialmente hasta desbordarse (**explosión del gradiente**, divergencia y valores `NaN`).
* Si los pesos son ligeramente menores que $1$ (digamos $W = 0{,}5\,I$), se multiplican por **$0{,}5^{L-1}$** y se extinguen exponencialmente (**desvanecimiento del gradiente**, parálisis total de las primeras capas).

¿Cómo debemos inicializar entonces los pesos? Repasemos las cuatro estrategias vistas en el temario:

1. **Inicialización a cero o a una constante ($W^{[l]} = 0$ o $c$):** es un **error fatal** por el **problema de simetría**. Si todas las neuronas de una capa arrancan exactamente con los mismos pesos, todas calcularán la misma activación, recibirán idéntico gradiente en Backpropagation y se actualizarán de forma idéntica época tras época: la capa entera se comportará como si tuviera una sola neurona clonada cien veces. *(Los sesgos $b^{[l]}$, en cambio, sí suelen inicializarse a $0$ sin problema una vez rota la simetría en los pesos).*
2. **Inicialización aleatoria ingenua (gaussiana con $\sigma$ fija):** rompe la simetría, pero obliga a acertar a ojo con la escala: si $\sigma$ es grande las señales explotan; si es pequeña se desvanecen.
3. **Inicialización de Xavier / Glorot (2010):** elige la varianza en función del número de entradas de la capa anterior, $W^{[l]} \sim \mathcal{N}\!\left(0,\; \sigma^2 = \frac{1}{n^{[l-1]}}\right)$ (o su versión simétrica $\frac{2}{n^{[l-1]} + n^{[l]}}$). De este modo la varianza de las activaciones y de los gradientes se mantiene estable capa tras capa ($\operatorname{Var}(a^{[l]}) \approx \operatorname{Var}(a^{[l-1]})$). Es la opción ideal para activaciones simétricas como **sigmoide y $\tanh$**.
4. **Inicialización de Kaiming He (2015):** cuando usamos **ReLU**, la mitad de las entradas (las negativas) se anulan a cero, lo que reduce la varianza a la mitad en cada capa. Kaiming He compensa exactamente ese factor duplicando la varianza inicial: $W^{[l]} \sim \mathcal{N}\!\left(0,\; \sigma^2 = \frac{2}{n^{[l-1]}}\right)$. Es el estándar absoluto para **CNN y ResNet con ReLU**.

Como resumen transversal para el examen, recuerda siempre distinguir los remedios de ambos males del gradiente: contra el **desvanecimiento** actúan **ReLU/Leaky ReLU, inicialización Xavier/He, Batch Normalization, conexiones residuales (ResNet) y celdas LSTM/GRU**; contra la **explosión** actúan el **recorte de gradiente (*Gradient Clipping*, Módulo 09)**, reducir la tasa de aprendizaje, regularizar, BatchNorm y una buena inicialización.

---

## 5. ⚠️ Alertas de examen y erratas de las diapositivas

* **Cambio de notación en `Tema 3`:** hasta NAG se usa tasa $\rho$ y paso $k$, mientras que desde AdaGrad (p. 65) se cambia a $\eta$ y paso $t$. En el examen usa una única notación coherente y declárala al principio.
* **AdaGrad (`Tema 3`, p. 66):** las diapositivas dicen que $G_{t,ii}$ acumula cuadrados «respecto a todos los parámetros $\theta$»; en realidad acumula el historial de cuadrados de **un mismo parámetro individual $\theta_i$ a lo largo de todos los pasos de tiempo pasados** ($\tau \le t$).
* **AdaDelta (`Tema 3`, pp. 71–73):** el texto afirma correctamente que AdaDelta elimina $\eta$, pero en las fórmulas solo muestra el paso intermedio con $E[g^2]_t$ (idéntico a RMSprop, donde aún aparece $\eta$) y omite el numerador $\mathrm{RMS}[\Delta\theta]_{t-1}$ que sí hemos incluido arriba.
* **Diagrama de NAG (`Tema 3`, p. 61):** la leyenda textual intercambia los colores del vector gradiente y del paso combinado. Memoriza la lógica física, no los colores: **1.º paso de inercia $\to$ 2.º gradiente en el punto anticipado $\to$ 3.º desplazamiento final**.
* **Posición de $\epsilon$:** en AdaGrad/RMSprop suele escribirse dentro de la raíz ($\sqrt{E[g^2]+\epsilon}$) y en Adam fuera ($\sqrt{\hat{v}_t}+\epsilon$); en ambos casos su único fin es evitar divisiones por cero.

---

## 6. Autoevaluación rápida (estilo desarrollo)

1. Explica la metáfora del **excursionista en la niebla**, el efecto de elegir $\eta$ demasiado alta o demasiado baja y compara **Batch GD**, **SGD** y **Mini-Batch GD**.
2. Describe intuitivamente y matemáticamente cómo **Momentum** elimina el zig-zag en valles alargados, y en qué mejora **Nesterov (NAG)** respecto a Momentum clásico.
3. ¿Por qué destaca **AdaGrad** en datos dispersos, cuál es su defecto fatal en entrenamientos largos y cómo lo corrigen **RMSprop** y **AdaDelta**?
4. Escribe y traduce a palabras todas las ecuaciones de **Adam**, explicando por qué es imprescindible la **corrección de sesgo** en los primeros pasos y qué ventajas ofrece frente a puntos de silla.
5. Demuestra con una red lineal de $L$ capas cómo una mala inicialización genera explosión o desvanecimiento del gradiente, por qué **nunca se inicializan los pesos a cero** y cuándo usar **Xavier** frente a **Kaiming He**.

---

# Módulo 04 · Regularización en Aprendizaje Profundo y Batch Normalization

> **Fuente integrada:** *Regularización en Aprendizaje Profundo — Tema 4-14* (77 págs.).

---

## 1. El dilema de la capacidad: por qué memorizar no es aprender

Una red neuronal profunda tiene millones de pesos ajustables. Esa enorme capacidad expresiva es su gran superpoder, pero también su mayor peligro: si la dejamos entrenar sin restricciones sobre un conjunto finito de ejemplos, puede acabar **memorizando los detalles irrelevantes y el ruido particular de los datos de entrenamiento** en lugar de descubrir las reglas generales del problema. Cuando eso ocurre, el modelo saca una nota casi perfecta sobre las muestras vistas, pero falla estrepitosamente ante datos nuevos: es el fenómeno del **sobreajuste (*overfitting*)**.

Para combatirlo existe la **regularización**, que el temario recoge mediante la definición precisa de **Ian Goodfellow**:

> **Regularización:** *«Cualquier modificación que hacemos a un algoritmo de aprendizaje con el objetivo de reducir su error de generalización, sin pretender reducir (o sin modificar directamente) su error de entrenamiento.»*

En este módulo estudiamos primero cómo diagnosticar si nuestra red sufre subajuste o sobreajuste; después recorremos las herramientas prácticas de regularización y preprocesamiento (**penalizaciones L1/L2, Dropout y sus variantes especializadas, Data Augmentation y Early Stopping**); y cerramos con **Batch Normalization**, una técnica arquitectónica clave que estabiliza, acelera y regulariza el entrenamiento profundo.

---

## 2. Diagnóstico de generalización: Sesgo, Varianza y Matriz de Errores

Observa el panel izquierdo de la figura siguiente para visualizar el **compromiso sesgo–varianza (*bias–variance trade-off*)** a medida que aumenta la complejidad del modelo, y el panel derecho para ver cómo se detecta el momento exacto del sobreajuste durante las épocas de entrenamiento.

![Sesgo-Varianza y Early Stopping](../assets/img/04_sesgo_varianza_y_early_stopping.png)

* Cuando un modelo es demasiado simple para capturar la estructura real del problema, presenta **alto sesgo (*high bias*)** y cae en **subajuste (*underfitting*)**: el error es elevado tanto en entrenamiento como en prueba.
* Cuando el modelo es excesivamente complejo y flexible para la cantidad de datos disponible, presenta **alta varianza (*high variance*)** y cae en **sobreajuste (*overfitting*)**: el error de entrenamiento se acerca a cero, pero el error en prueba se dispara al no generalizar.
* El objetivo de todo ingeniero de aprendizaje automático es situarse en el **valle óptimo** donde se equilibran bajo sesgo y baja varianza.

En un examen, conviene saber leer al instante la **matriz de diagnóstico** que cruza el error en entrenamiento y el error en prueba:

| Error en Entrenamiento | Error en Prueba (Test) | Diagnóstico | Qué medidas tomar |
|---|---|---|---|
| **Bajo** | **Bajo** | **Buen ajuste** (generaliza bien) | Mantener el diseño y validar en producción |
| **Bajo** | **Alto** | **Sobreajuste (Alta varianza)** | Regularizar: Dropout, Data Augmentation, Early Stopping, L2/L1, conseguir más datos |
| **Alto** | **Alto (similar a train)** | **Subajuste (Alto sesgo)** | Aumentar capacidad (más capas/neuronas), entrenar más épocas, mejorar arquitectura |
| **Alto** | **Muy alto (mucho mayor)** | **Alto sesgo y alta varianza** | Revisar arquitectura, calidad de datos y regularización conjuntamente |

---

## 3. Estrategias de regularización y preprocesamiento

### 3.1 Penalización sobre los pesos: L2 (Ridge) y L1 (Lasso)

Retomando un concepto fundamental de Aprendizaje Automático I, la regularización por normas añade a la función de pérdida original $J(\boldsymbol{\theta})$ un término de castigo proporcional al tamaño de los pesos, controlado por un hiperparámetro $\lambda > 0$:

* **Regularización L2 (Ridge o *Weight Decay*):** suma $\lambda \sum_j w_j^2$. Al elevar los pesos al cuadrado, castiga con dureza los pesos grandes y obliga a la red a repartir el esfuerzo entre muchas conexiones con valores pequeños y suaves, sin llegar a anularlos exactamente a cero.
* **Regularización L1 (Lasso):** suma $\lambda \sum_j \lvert w_j \rvert$. Su efecto geométrico es muy distinto: empuja muchos pesos poco relevantes **exactamente hasta cero**, generando modelos **dispersos (*sparse*)** que actúan como una selección automática de características.
* **ElasticNet:** combina ambos castigos ($\lambda_1 \|\mathbf{w}\|_1 + \lambda_2 \|\mathbf{w}\|_2^2$) para beneficiarse a la vez de la suavidad de L2 y la dispersión de L1.

### 3.2 Dropout, Drop-Weights y sus variantes modernas

![Dropout y Batch Normalization](../assets/img/04_dropout_y_batchnorm.png)

El panel izquierdo de la figura ilustra **Dropout (*Abandono*)**, una de las técnicas de regularización más célebres e influyentes del Deep Learning. Su mecánica consiste en **inyectar ruido estructural durante el entrenamiento**: en cada paso de iteración, cada neurona de las capas donde se aplica (ocultas y, opcionalmente, entrada) se apaga aleatoriamente con una probabilidad $p$, desactivando temporalmente todas sus conexiones entrantes y salientes.

¿Por qué «romper» la red al azar mientras entrena consigue que luego generalice mucho mejor? Hay tres explicaciones complementarias muy fáciles de recordar y explicar en el examen:

1. **Rompe la co-adaptación entre neuronas:** sin Dropout, unas neuronas pueden volverse «perezosas» o dependientes de otras específicas para compensar sus errores. Si cualquier compañera puede desaparecer de repente en el siguiente lote, cada neurona se ve obligada a aprender características útiles y robustas por sí misma.
2. **Aproxima un comité (*ensemble*) masivo de subredes:** como en cada iteración se entrena una subred distinta pero todas comparten los mismos pesos, al final del entrenamiento haber aplicado Dropout equivale a promediar las predicciones de un número exponencial de modelos distintos con un coste computacional muy reducido.
3. **Favorece representaciones dispersas (*sparse*):** reduce la redundancia extrema y evita que la red memorice patrones aislados.

Un matiz **obligatorio** al explicar Dropout es la diferencia entre **entrenamiento e inferencia**: mientras entrenamos solo sobrevive en media una fracción $(1 - p)$ de las neuronas, pero en **test (inferencia)** queremos aprovechar la red completa con **todas** las neuronas encendidas. Si no hiciéramos nada, las sumas de activaciones en test serían más grandes de lo que la red vio durante el entrenamiento. Para mantener idéntica la escala esperada existen dos formas equivalentes: multiplicar los pesos/salidas por $(1 - p)$ en test, o emplear **Inverted Dropout**, que es el estándar actual en PyTorch y Keras.

Conviene conocer también las **variantes especializadas de Dropout**, ya que aparecen frecuentemente como preguntas de comparación:

* **Inverted Dropout (*Dropout invertido*):** durante el **entrenamiento**, divide las activaciones de las neuronas que permanecen activas entre $(1 - p)$. De este modo la escala esperada ya queda compensada y **en fase de inferencia no hay que modificar ni reescalar nada**.
* **Drop-Weights (o *DropConnect*):** en lugar de apagar neuronas enteras, aplica una máscara aleatoria directamente sobre **pesos individuales** de la matriz de conexiones $W$, logrando una regularización más fina.
* **Gaussian Dropout:** en vez de multiplicar por una máscara binaria $\{0, 1\}$, multiplica las activaciones por ruido gaussiano de media $1$, lo que añade suavidad y elimina el reescalado en test.
* **DropBlock (diseñado para CNNs):** en mapas de características de imágenes, los píxeles vecinos están fuertemente correlacionados; apagar un píxel aislado apenas molesta a la red porque los píxeles contiguos contienen casi la misma información. DropBlock soluciona esto anulando **bloques o regiones espaciales completas** de píxeles contiguos.
* **Variational Dropout (diseñado para RNNs):** aplicar una máscara aleatoria distinta en cada paso de tiempo de una secuencia destruiría la memoria temporal de la red recurrente; Variational Dropout congela exactamente la **misma máscara a lo largo de todos los instantes temporales** de una secuencia.
* **Attention Dropout** (en Transformers, aplicado sobre los pesos de atención) y **Adaptive Dropout** (que aprende automáticamente una probabilidad de abandono diferente para cada unidad).

### 3.3 Data Augmentation frente a Preprocesamiento de datos

Esta distinción metodológica es crucial porque confundirlas invalida cualquier experimento:

* **Data Augmentation (*Aumento de datos*):** busca fabricar nuevas muestras sintéticas realistas a partir de las existentes aplicando transformaciones que no cambian la etiqueta (por ejemplo, en imágenes: rotaciones, volteos horizontales, recortes aleatorios, traslaciones, escalados, cizallamiento o cambios de brillo/contraste). Resulta vital cuando tenemos pocos datos (como en diagnóstico médico por imagen), actúa como un regularizador potentísimo y enseña invarianzas geométricas a la red. **Regla de oro:** *Data Augmentation* se aplica **EXCLUSIVAMENTE al conjunto de entrenamiento**, jamás a validación ni a test.
* **Preprocesamiento de datos:** transforma el formato y la escala numérica de los atributos para facilitar la optimización; por ello se aplica de manera uniforme a **entrenamiento, validación y prueba** (calculando la media y desviación estándar únicamente sobre el conjunto de entrenamiento para no provocar fuga de datos). Las dos transformaciones clásicas son el **centrado en cero** (restar la media $x^* = \frac{1}{N}\sum_{i=1}^N x_i$ para obtener $X' = X - x^*$) y la **normalización o estandarización**, que divide $X'$ entre su desviación estándar para igualar la escala de todas las variables:

$$X'' = \frac{X - x^*}{\sqrt{\frac{1}{N - 1}\sum_{i=1}^{N}(x_i - x^*)^2}}$$

### 3.4 Early Stopping (*Detención anticipada*)

Volviendo al panel derecho de la primera figura de este módulo, **Early Stopping** es una forma elegante y gratuita de regularización temporal. Reservamos un conjunto de **validación** y monitorizamos época tras época su error junto al de entrenamiento. Al principio ambas curvas descienden en paralelo: la red está aprendiendo patrones generales. Pero llega un punto de inflexión a partir del cual el error de entrenamiento sigue cayendo mientras **el error de validación empieza a repuntar**: la red acaba de entrar en sobreajuste.

En lugar de detenernos al primer pequeño rebote (que podría ser un simple ruido de un mini-lote), fijamos un hiperparámetro de **paciencia (*patience*)**: el número de épocas consecutivas sin mejora en validación que toleramos antes de parar definitivamente. Al cumplirse esa ventana de paciencia, detenemos el entrenamiento y **recuperamos los pesos del mejor instante guardado** (la estrella verde en la figura).

---

## 4. Batch Normalization (Ioffe & Szegedy, 2015)

### 4.1 El problema del *Internal Covariate Shift*

Aunque preprocesemos perfectamente los datos de entrada antes de la primera capa, dentro de una red profunda ocurre un fenómeno perturbador durante el entrenamiento: cada vez que Backpropagation actualiza los pesos de una capa inicial, **cambia la distribución estadística (media y varianza) de las activaciones que llegan como entrada a la capa siguiente**. Imagina intentar aprender a disparar a una diana que se mueve de sitio después de cada intento: las capas superiores tienen que readaptarse constantemente a una distribución cambiante.

A este fenómeno se le denomina **Internal Covariate Shift (*desplazamiento interno de covariables*)**, y se agrava cuanto más profunda es la red, obligando a usar tasas de aprendizaje diminutas y ralentizando enormemente la convergencia. *(Investigaciones posteriores demostraron además que Batch Normalization produce otro beneficio decisivo: suaviza considerablemente el paisaje de la función de pérdida, haciendo los gradientes mucho más predecibles).*

### 4.2 Cómo funciona en entrenamiento (los 4 pasos) y el papel de $\gamma$ y $\beta$

La idea de **Batch Normalization (BN)**, esquematizada en el panel derecho de la figura de Dropout y BN, consiste en insertar una capa normalizadora entre capas neuronales que estandarice **cada característica o canal $k$ de forma independiente a lo largo del mini-lote actual $B = \{x_1, \dots, x_m\}$** en cuatro pasos ordenados:

1. **Calcular la media del mini-lote** para la dimensión $k$: $\mu_B^{(k)} = \frac{1}{m}\sum_{i=1}^{m} x_i^{(k)}$.
2. **Calcular la varianza del mini-lote** para esa misma dimensión: $\bigl(\sigma_B^{(k)}\bigr)^2 = \frac{1}{m}\sum_{i=1}^{m}\bigl(x_i^{(k)} - \mu_B^{(k)}\bigr)^2$.
3. **Normalizar** cada valor para dejarlo con media $0$ y varianza aproximadamente $1$ (sumando un $\epsilon > 0$ pequeño por estabilidad numérica):
   $$\hat{x}_i^{(k)} = \frac{x_i^{(k)} - \mu_B^{(k)}}{\sqrt{\left(\sigma_B^{(k)}\right)^2 + \epsilon}}$$
4. **Reescalar y desplazar con dos parámetros aprendibles ($\gamma^{(k)}$ y $\beta^{(k)}$):**
   $$y_i^{(k)} = \gamma^{(k)} \hat{x}_i^{(k)} + \beta^{(k)}$$

> **Pregunta clásica de examen — ¿Por qué NO basta con normalizar (paso 3) y hacen falta $\gamma^{(k)}$ y $\beta^{(k)}$?**
> Porque forzar rígidamente a que todas las activaciones tengan media $0$ y varianza $1$ podría **destruir la capacidad representativa de la red**. Piensa, por ejemplo, en una capa seguida de una función sigmoide: si encerramos casi todos sus valores cerca de cero, la sigmoide solo operará en su tramo central casi lineal y perderá su no linealidad. Al añadir $\gamma^{(k)}$ y $\beta^{(k)}$ como parámetros entrenables, damos a la red total libertad para elegir la escala y el desplazamiento óptimos; en el caso extremo, si la red necesitase recuperar intacta la distribución original, le bastaría aprender $\gamma^{(k)} = \sqrt{(\sigma_B^{(k)})^2 + \epsilon}$ y $\beta^{(k)} = \mu_B^{(k)}$.

¿Y cómo se entrena una red que contiene capas de Batch Normalization? Dado que las cuatro operaciones anteriores son sumas, restas, multiplicaciones y raíces suaves, **BN es completamente diferenciable**. Durante Backpropagation, el gradiente que llega desde la capa superior ($\frac{\partial l}{\partial y_i^{(k)}}$) se reparte mediante la regla de la cadena hacia los parámetros $\gamma^{(k)}$ y $\beta^{(k)}$ para actualizarlos, y retrocede hacia la entrada $x_i^{(k)}$ teniendo en cuenta tres caminos: la influencia directa sobre $\hat{x}_i^{(k)}$ y su influencia indirecta al formar parte de la media $\mu_B^{(k)}$ y la varianza $(\sigma_B^{(k)})^2$ del mini-lote. *(Si necesitas consultar o memorizar las 6 derivadas parciales desarrolladas de BN, las tienes recopiladas paso a paso en el [Formulario Maestro](../repaso-examen/formulario-maestro.md)).*

### 4.3 Inferencia determinista y las cinco grandes ventajas de BN

Cuando terminamos de entrenar y desplegamos la red en **inferencia (test)**, aparece un problema práctico obvio: la predicción para una foto o cliente individual **no puede depender de qué otras muestras vengan en el mismo lote**, y además muchas veces evaluamos de una en una ($m = 1$, donde la varianza del lote sería cero).

Por eso, en fase de inferencia **se congelan las estadísticas globales de la población** estimadas a lo largo del entrenamiento (promediando las medias y varianzas de los mini-lotes, aplicando la **corrección insesgada de Bessel $\frac{m}{m - 1}$** a la varianza):

$$\mathbb{E}\!\left[x^{(k)}\right] = \mathbb{E}_B\!\left[\mu_B^{(k)}\right], \qquad \operatorname{Var}\!\left[x^{(k)}\right] = \frac{m}{m - 1}\,\mathbb{E}_B\!\left[\left(\sigma_B^{(k)}\right)^2\right]$$

$$y^{(k)} = \gamma^{(k)}\frac{x^{(k)} - \mathbb{E}\!\left[x^{(k)}\right]}{\sqrt{\operatorname{Var}\!\left[x^{(k)}\right] + \epsilon}} + \beta^{(k)}$$

De esta forma, durante la inferencia la capa BN se vuelve **totalmente determinista** y se reduce a una simple transformación lineal fija (que incluso puede fusionarse matemáticamente dentro de los pesos de la capa anterior para ahorrar cómputo).

Para cerrar una pregunta de desarrollo sobre Batch Normalization, enumera siempre sus **cinco beneficios consolidados**:
1. **Estabiliza los gradientes** (mitiga *vanishing* y *exploding*) y permite entrenar con **tasas de aprendizaje mucho mayores**.
2. **Reduce drásticamente la sensibilidad** a una inicialización imperfecta de pesos o a la elección de hiperparámetros.
3. **Acelera de forma muy notable la convergencia** del entrenamiento en conjuntos de datos grandes.
4. **Actúa como regularizador intrínseco**, porque calcular estadísticas distintas en cada mini-lote introduce un ligero ruido estocástico similar al de Dropout (reduciendo en muchos casos la necesidad de usar Dropout adicional).
5. **Preserva íntegra la expresividad** de la red gracias a los parámetros aprendibles $\gamma$ y $\beta$.

---

## 5. ⚠️ Alertas de examen y erratas de las diapositivas

* **¡ERRATA GRAVE EN LAS DIAPOSITIVAS! (`Tema 4-14`, pp. 12 y 52):** las presentaciones escriben literalmente *«Ridge L1»* y *«Lasso L2»*. **Están invertidas.** En toda la literatura científica y en AA1/AA2 la correspondencia real es: **Ridge = regularización L2** (cuadrados) y **Lasso = regularización L1** (valores absolutos, genera esparsidad).
* **Inverted Dropout (`Tema 4-14`, p. 27):** la redacción de la diapositiva resulta confusa e invierte su propósito. Quédate con la idea clara: *Inverted Dropout* divide por $(1 - p)$ **durante el entrenamiento** precisamente para **no tener que tocar ni reescalar la red en test**.
* **Early Stopping (`Tema 4-14`, p. 51):** el texto de la gráfica habla de «5 épocas después con paciencia igual a 3»; por definición, una paciencia $p = 3$ detiene el entrenamiento exactamente tras **3 épocas consecutivas** sin mejora en validación.
* **Notación de varianza en BN (`Tema 4-14`, p. 63):** omite el exponente al cuadrado en $\sigma_B^{(k)}$ al definir la varianza, aunque en las ecuaciones siguientes sí escribe $(\sigma_B^{(k)})^2$.

---

## 6. Autoevaluación rápida (estilo desarrollo)

1. Enuncia la definición de **regularización** de Goodfellow y explica cómo diagnosticar **subajuste** y **sobreajuste** mediante el compromiso sesgo–varianza y la matriz Error Train vs. Error Test.
2. Explica con tus palabras cómo funciona **Dropout**, por qué mejora la generalización (co-adaptación y *ensemble*), qué aporta **Inverted Dropout** y por qué necesitamos variantes como **DropBlock** en CNN y **Variational Dropout** en RNN.
3. Contrasta **Data Augmentation** y **Preprocesamiento de datos** indicando sus objetivos, ejemplos de transformaciones y sobre qué particiones del dataset se aplica cada uno.
4. Desarrolla de forma completa **Batch Normalization**: el problema del *Internal Covariate Shift*, los 4 pasos de entrenamiento, por qué son indispensables $\gamma$ y $\beta$, cómo cambia su comportamiento en **inferencia** (con el factor $\frac{m}{m-1}$) y sus cinco grandes ventajas.

---

# Anexo · Lectura Narrativa de los Tres Artículos Clásicos Fundacionales

> Este anexo sintetiza los **3 artículos originales** incluidos en el material de la asignatura para enriquecer con rigor histórico y teórico cualquier pregunta de desarrollo del Bloque 1 (y el origen de BPTT en el Bloque 3).

---

## 1. McCulloch & Pitts (1943) — El cálculo lógico de la actividad nerviosa

* **Referencia:** W. S. McCulloch y W. Pitts (1943), *A Logical Calculus of the Ideas Immanent in Nervous Activity*, Bulletin of Mathematical Biophysics, 5, 115–133 *(reimpresión en Bull. Math. Biol., 1990)*.

### Idea central y propósito del artículo
En 1943, mucho antes de que existieran ordenadores comerciales modernos, Warren McCulloch y Walter Pitts se plantearon una pregunta filosófica y matemática fascinante: dado que las neuronas biológicas se disparan bajo un principio binario «todo o nada», ¿puede describirse el pensamiento nervioso mediante las leyes exactas de la **lógica proposicional**? Su gran tesis demuestra una doble correspondencia: cualquier red formada por sus neuronas formales puede analizarse como una expresión lógica, y recíprocamente, cualquier especificación lógica realizable puede sintetizarse construyendo una red neuronal apropiada.

### Las 5 suposiciones físicas de partida
Para hacer tratable el problema matemáticamente, el artículo fija cinco axiomas muy concretos sobre el comportamiento de las neuronas:
1. **Actividad «todo o nada»:** en cada instante discreto, cada neurona dispara ($1$) o calla ($0$).
2. **Umbral fijo y suma espacial uniforme:** una neurona dispara si se excita un número fijo $\theta_i$ de sus sinapsis excitatorias dentro del periodo de sumación, sin importar dónde estén ubicadas ni qué hizo la neurona en el pasado.
3. **Retardo sináptico único:** el único retraso temporal del sistema es el paso de una sinapsis a otra, lo que permite discretizar el tiempo en pasos $t = 0, 1, 2, \dots$ con un operador de retardo $S(P)(t) \equiv P(t-1)$.
4. **Inhibición absoluta (veto):** basta con que se active **una sola sinapsis inhibitoria** para impedir por completo el disparo en ese instante.
5. **Estructura fija en el tiempo:** las conexiones y los umbrales no cambian nunca; el modelo **no incorpora aprendizaje nativo**.

### Los grandes resultados teóricos (10 teoremas en 3 ideas)
* **Redes sin ciclos (Teoremas 1–3):** las redes acíclicas equivalen exactamente a las **Expresiones Proposicionales Temporales** construidas con retardo ($S$), OR, AND y AND-NOT (inhibición). Una proposición es realizable sin neuronas espontáneas si y solo si resulta falsa cuando todas sus entradas son falsas.
* **Equivalencia formal de otros mecanismos biológicos (Teoremas 4–7):** los autores demuestran que mecanismos más complejos —como la inhibición relativa, la fatiga o incluso sinapsis alterables que simulan aprendizaje— son *lógicamente equivalentes* (salvo retardos) a redes con los cinco postulados básicos y bucles reverberantes, aunque aclaran honestamente que esto es una equivalencia lógica, no una explicación fisiológica.
* **Redes con ciclos y Máquinas de Turing (Teoremas 8–10):** al introducir bucles cerrados la actividad puede reverberar indefinidamente, dotando a la red de memoria temporal. Si además se conecta la red a una cinta externa mediante sensores y efectores, alcanza exactamente la misma potencia de cálculo que una **Máquina de Turing** (sin cinta externa equivale a un autómata finito).

**Puente hacia el siguiente hito:** la rigidez de la quinta suposición —tener que cablear y fijar umbrales a mano sin pesos continuos ni capacidad de aprender— motivó directamente la propuesta radicalmente opuesta de Frank Rosenblatt quince años más tarde.

---

## 2. Frank Rosenblatt (1958) — El Perceptrón como modelo probabilístico

* **Referencia:** F. Rosenblatt (1958), *The Perceptron: A Probabilistic Model for Information Storage and Organization in the Brain*, Psychological Review, 65(6), 386–408.

### Idea central: del determinismo lógico a la separabilidad estadística
Frente al enfoque determinista y rígido de McCulloch y Pitts, Frank Rosenblatt argumentó que el cerebro biológico no puede depender de un cableado lógico exacto donde un solo fallo lo arruine todo. En su lugar inauguró el paradigma **conexionista probabilístico**, basado en la **teoría de la separabilidad estadística**: demostró que una red con conexiones inicialmente aleatorias y plasticidad sináptica local es capaz de aprender a reconocer estímulos, discriminar clases y **generalizar a ejemplos nunca vistos**, prediciendo matemáticamente sus curvas de aprendizaje a partir de solo seis parámetros físicos medibles del sistema ($x, y, \theta, \omega, N_A, N_R$).

### Arquitectura S–A–R y dinámica de refuerzo
En su modelo original (el **foto-perceptrón**), las señales atraviesan una cadena de etapas biológicamente inspiradas: entran por una **retina sensorial ($S$)**, pasan opcionalmente por un **área de proyección ($A_I$)** con conexiones locales sensibles a contornos (un sorprendente precursor remoto de los campos receptivos de las CNN), alimentan un **área de asociación ($A_{II}$)** formada por unidades de umbral con conexiones aleatorias y una eficacia o **valor modificable $V$**, y culminan en **unidades de respuesta ($R_1, \dots, R_n$)** que retroalimentan sus conjuntos de neuronas fuente.

Rosenblatt analizó tres reglas de actualización para esos valores $V$: el **$\alpha$-system** (las unidades activas ganan $+1$, pero los valores crecen sin tope y se sesgan hacia las clases más frecuentes), el **$\beta$-system** (reparte una ganancia fija $K$, amplificando el ruido con mal desempeño) y el **$\gamma$-system (*ganancia parasitaria*)**, que mantiene constante el valor total recompensando a las unidades activas a costa de restar a las inactivas; este último elimina los sesgos de frecuencia y obtiene el mejor rendimiento.

Su resultado teórico más profundo distingue entre **reconocimiento** ($P_r$, acertar estímulos ya vistos) y **generalización** ($P_g$, acertar estímulos nuevos de la misma clase). En un entorno completamente aleatorio sin estructura de clases, el perceptrón no puede generalizar ($P_g \le 0{,}5$). En cambio, en un **entorno diferenciado** donde los estímulos de una misma clase se parecen entre sí más que a los de otra clase —condición expresada por $P_{c_{11}} > P_a > P_{c_{12}}$—, tanto el reconocimiento como la generalización convergen hacia la misma asíntota y pueden acercarse arbitrariamente a $1$ aumentando el número de unidades de asociación $N_A$.

El artículo incluye además avances visionarios: sistemas **bivalentes** con refuerzo positivo y negativo ($\pm \Delta V$), **codificación binaria** donde $k$ bits de respuesta representan $2^k$ clases, **formación espontánea de conceptos** sin supervisión verificada en un ordenador IBM 704, y **memoria distribuida** resistente a daños locales (las lesiones degradan suavemente el rendimiento en vez de destruirlo de golpe). Con todo, el propio Rosenblatt reconoció con lucidez su límite: al ser fija la capa $S \to A$, el modelo fallaba en **relaciones espacio-temporales complejas**, anticipando el debate abierto por Minsky y Papert en 1969.

---

## 3. Rumelhart, Hinton & Williams (1986) — Backpropagation en *Nature*

* **Referencia:** D. E. Rumelhart, G. E. Hinton y R. J. Williams (1986), *Learning representations by back-propagating errors*, Nature, 323(6088), 533–536.

### Idea central: aprender representaciones internas en capas ocultas
El problema histórico del perceptrón era que sus «analizadores de características» previos a la salida venían fijados a mano o al azar: la red solo ajustaba la última capa. Este artículo breve pero trascendental presenta el procedimiento de **backpropagation**, capaz de ajustar automáticamente los pesos de **unidades ocultas internas** en redes multicapa para que la propia red invente **representaciones internas distribuidas** adaptadas al problema.

### Aportes metodológicos y experimentos emblemáticos
Partiendo de neuronas con activación sigmoide diferenciable y error cuadrático global $E = \frac{1}{2}\sum_c \sum_j (y_{j,c} - d_{j,c})^2$, los autores derivan la propagación recursiva del error mediante la regla de la cadena hacia atrás y añaden tres ingredientes técnicos que hoy siguen siendo estándar:
1. **Inicialización aleatoria pequeña** de los pesos para romper la simetría entre neuronas ocultas.
2. **Aceleración por momento (*momentum*):** $\Delta w(t) = -\varepsilon \frac{\partial E}{\partial w(t)} + \alpha \Delta w(t-1)$, suavizando oscilaciones y acelerando el aprendizaje en direcciones consistentes.
3. **Caída de pesos (*weight decay*):** encoger ligeramente cada peso en cada paso ($0{,}2\%$) para limpiar conexiones irrelevantes y volver más interpretables las representaciones internas.

Para demostrar que las capas ocultas realmente descubren estructura abstracta y no meras correlaciones superficiales, el artículo presenta **tres experimentos clásicos**:
* **Detección de simetría especular:** imposible para una sola capa; Backpropagation descubre de manera autónoma una solución extraordinariamente elegante con solo **2 unidades ocultas** cuyos pesos son opuestos a izquierda y derecha del eje y guardan la proporción exacta $1:2:4$.
* **Árboles genealógicos isomorfos:** entrenaron una red de 5 capas con 100 de las 104 tripletas `(persona1, relación, persona2)` de dos familias paralelas (una inglesa y otra italiana), codificadas en formato *one-hot* sin ninguna información semántica previa. Al inspeccionar las neuronas ocultas, descubrieron que la red había inventado por sí sola **rasgos distribuidos** de nacionalidad, generación y rama familiar, generalizando correctamente a las 4 tripletas jamás vistas.
* **Puente hacia las redes recurrentes (BPTT):** demostraron que cualquier red recurrente síncrona ejecutada durante $T$ pasos equivale matemáticamente a una red multicapa desplegada de $T$ capas que **comparte los mismos pesos** entre capas sucesivas (sumando los gradientes de todas las copias), sentando la base exacta de *Backpropagation Through Time* (Módulo 09).

Finalmente, observaron empíricamente que las redes rara vez quedan atrapadas en malos mínimos locales —añadir unas pocas neuronas extra abre caminos en el espacio de pesos para rodear barreras— y concluyeron con honestidad que, aunque la retropropagación exacta no es biológicamente plausible tal cual en el cerebro, demuestra la potencia del descenso por gradiente para construir representaciones internas.

---

## 4. Tabla puente de los tres artículos clásicos

| Dimensión | McCulloch & Pitts (1943) | Rosenblatt (1958) | Rumelhart, Hinton & Williams (1986) |
|---|---|---|---|
| **Base matemática** | Lógica proposicional y autómatas | Probabilidad y separabilidad estadística | Cálculo diferencial y descenso por gradiente |
| **Aprendizaje** | Ninguno (estructura fija) | Ajuste de valores $V$ en la salida ($A \to R$) | **Backpropagation** en todas las capas (ocultas incluidas) |
| **Representaciones internas** | Cableadas manualmente | Fijas / aleatorias en la capa $A$ | **Aprendidas y distribuidas** automáticamente |
| **Hito emblemático** | Puertas lógicas y equivalencia Turing (con cinta) | Generalización estadística, memoria distribuida y aprendizaje espontáneo | Simetría especular, árboles genealógicos, momento y puente a BPTT |
