# Aprendizaje Automático II — Apuntes Maestros Completos

> **Grado en Ciencia e Ingeniería de Datos (EII-ULPGC)** — Documento unificado con los 4 bloques temáticos (14 módulos), anexo de los 3 artículos clásicos, formulario maestro, tablas comparativas, registro de erratas y preguntas de desarrollo.

---

---

# Bloque 1 · Fundamentos y Entrenamiento de Redes Neuronales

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

---

# Bloque 2 · Visión Artificial y Redes Convolutivas (CNN)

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

---

# Bloque 3 · Secuencias, Lenguaje Natural y Transformers

---

# Módulo 08 · Word Embeddings y Modelos de Lenguaje

> **Fuente integrada:** *Word Embeddings-10-12* (150 págs.; `Word Embeddings-10-12 (1).pdf` es una copia idéntica).

---

## 1. El gran problema del PLN: convertir palabras en vectores con significado

Las redes neuronales solo saben operar con números reales; no entienden letras ni palabras. Por tanto, el primer gran desafío del **Procesamiento del Lenguaje Natural (PLN)** consiste en traducir texto a representaciones numéricas sin perder por el camino su significado semántico ni su función sintáctica.

La historia que vertebra este módulo avanza en **cinco peldaños muy claros**:
1. La **codificación *One-Hot***: simple, pero gigantesca y completamente ciega al significado.
2. Los **modelos de lenguaje estadísticos ($N$-gramas)**: predicen palabras por conteos locales, pero chocan contra el problema de la escasez de datos.
3. Los **modelos de lenguaje neuronales (NNLM de Bengio, 2003)**: descubren que podemos aprender vectores densos con significado como subproducto de predecir la siguiente palabra.
4. Los ***embeddings* estáticos eficientes**: **Word2Vec** (CBOW y Skip-gram acelerado con *Negative Sampling*) y **GloVe** (aprovechando la matriz global de co-ocurrencia).
5. Los ***embeddings* contextuales**: **ELMo (Bi-LSTM)**, donde una misma palabra cambia de vector según la frase en la que aparece, abriendo la puerta a **BERT y GPT** (Módulo 10).

---

## 2. Hipótesis Distributiva, Preprocesamiento y fracaso de *One-Hot*

### 2.1 De Zellig Harris al concepto de *Word Embedding*
Toda la teoría moderna de representaciones del lenguaje descansa sobre la célebre **Hipótesis Distributiva de Zellig Harris (1954)**: *«Las palabras que aparecen en contextos similares tienden a tener significados similares»*. Si en millones de textos leemos frases como *«el gato duerme en el sofá»* y *«el perro duerme en el sofá»*, un algoritmo puede deducir que *gato* y *perro* están estrechamente emparentados simplemente observando sus vecinos, sin necesidad de ningún diccionario humano.

Un **Word Embedding (o incrustación)** materializa esta idea traduciendo cada palabra de un vocabulario gigante de tamaño $V$ a un **vector numérico continuo, denso y de baja dimensión** ($d \ll V$, típicamente entre 50 y 300 números) donde **la cercanía geométrica refleja similitud semántica y sintáctica**. Antes de construirlos, a partir de un **corpus** (colección de textos), la **tokenización** divide las frases en **tokens** (ocurrencias) y extrae el **vocabulario** (palabras únicas), fijando criterios sobre puntuación, mayúsculas, errores tipográficos, flexión (género/plural) y marcas de inicio o fin de oración.

### 2.2 Por qué la codificación *One-Hot* no basta en lenguaje natural
La forma más ingenua de codificar un vocabulario de $N$ palabras es el vector ***One-Hot*** (conocido en estadística como *variables dummy*, cuyo opuesto se llama *one-cold*): un vector de longitud $N$ lleno de ceros excepto un único `1` en la posición que corresponde a la palabra. En datos tabulares resulta útil para variables **nominales** sin orden natural (como `Apple, Chicken, Broccoli`), a diferencia de las variables **ordinales** donde sí hay jerarquía (como notas `A..F` $\to$ `6..1`).

Sin embargo, en PLN la codificación *One-Hot* presenta **dos defectos fatales**:
1. **Dimensionalidad explosiva y dispersión:** un idioma real tiene fácilmente decenas o cientos de miles de palabras; representar cada palabra con un vector de 100.000 posiciones casi vacío desperdicia memoria y cómputo.
2. **Ceguera semántica total (ortogonalidad):** el producto escalar entre dos vectores *One-Hot* distintos es **siempre exactamente cero**. En ese espacio, la palabra *perro* está geométricamente a la misma distancia de *gato* que de *camión* o *democracia*; no hay ninguna noción de similitud.

---

## 3. Modelos de Lenguaje: de los $N$-gramas al NNLM de Bengio (2003)

Un **Modelo de Lenguaje (LM)** asigna una probabilidad a cualquier secuencia de palabras para predecir cuál es la siguiente palabra más probable dado el contexto previo. Por la regla del producto de la probabilidad, la probabilidad conjunta de una frase se factoriza palabra a palabra:

$$P(w_1, w_2, \dots, w_n) = P(w_1)\, P(w_2 \mid w_1)\, P(w_3 \mid w_1, w_2) \cdots P(w_n \mid w_1, \dots, w_{n-1})$$

Como estimar condicionamientos sobre frases arbitrariamente largas es inviable por conteo directo, los **modelos de $N$-gramas** (unigramas, bigramas, trigramas) aplican el **supuesto de Markov**: truncan la memoria a las últimas $n - 1$ palabras y calculan probabilidades contando frecuencias en el corpus. Aunque son rápidos y sencillos, sufren **tres límites graves**: son incapaces de capturar dependencias a largo plazo, chocan contra el **problema de la escasez (*sparsity*)** (infinidad de frases perfectamente válidas jamás han aparecido tal cual en el corpus, recibiendo probabilidad cero) y no generalizan entre sinónimos (saber la probabilidad de *«el perro corre»* no les ayuda a estimar *«el gato corre»*).

El salto histórico llegó con el ***Neural Network Language Model* (NNLM) de Bengio et al. (2003)**. En lugar de contar combinaciones rígidas, Bengio propuso una **red neuronal *feedforward* de tres etapas**: primero proyecta las $n - 1$ palabras de contexto a vectores densos aprendibles $\mathbf{e}(w)$ y los concatena en un vector $\mathbf{x}$; después los procesa mediante una capa oculta con activación $\tanh$, $\mathbf{h} = \tanh(\mathbf{b}^{(1)} + H\mathbf{x})$; y finalmente emite una distribución `softmax` sobre todo el vocabulario para predecir la siguiente palabra $w_i$ (con una conexión lineal directa opcional $W\mathbf{x}$). Al entrenarse para acertar la palabra siguiente, **los vectores de proyección $\mathbf{e}(w)$ aprenden automáticamente representaciones distribuidas ricas**, permitiendo generalizar a frases nunca vistas siempre que contengan palabras semánticamente parecidas.

---

## 4. Word2Vec (Mikolov et al., 2013): CBOW, Skip-gram y *Negative Sampling*

Aunque el NNLM fue visionario, su capa oculta no lineal lo hacía muy lento para corpus masivos. Diez años después, **Mikolov y su equipo en Google** revolucionaron el PLN con **Word2Vec**: eliminaron la costosa capa oculta no lineal y aprovecharon el **contexto bidireccional** (palabras a izquierda y derecha dentro de una ventana deslizante de radio $c$) mediante dos arquitecturas espejadas que puedes comparar en la figura siguiente.

![Word2Vec CBOW, Skip-gram, Negative Sampling y Analogías](../assets/img/08_word2vec_cbow_skipgram_sgns.png)

### 4.1 CBOW frente a Skip-gram
Como ilustran los dos paneles superiores de la figura, **CBOW (*Continuous Bag of Words*)** y **Skip-gram** resuelven exactamente el problema inverso uno del otro:
* **CBOW** toma las palabras del contexto que rodean un hueco (promediando o sumando sus vectores) e intenta predecir la **palabra central $w_t$**. Es más rápido de entrenar y rinde muy bien con palabras frecuentes.
* **Skip-gram** hace lo contrario: recibe únicamente la **palabra central $w_t$** e intenta predecir **todas las palabras de su contexto cercano $w_{t+j}$** ($-c \le j \le c,\; j \neq 0$). Aunque es computacionalmente más lento, genera múltiples ejemplos de entrenamiento por cada palabra central y ofrece **mejor calidad general**, especialmente para **palabras poco frecuentes**.

En su formulación teórica inicial, Skip-gram maximiza la log-verosimilitud de predecir el contexto mediante un **Softmax completo** sobre todo el vocabulario $V$:

$$p(w_{t+j} \mid w_t) = \frac{\exp(\vec{w}_{t+j} \cdot \vec{w}_t)}{\sum_{w' \in V}\exp(\vec{w}' \cdot \vec{w}_t)}$$

### 4.2 El cuello de botella del Softmax y cómo lo resuelve *Negative Sampling* (SGNS)

Aquí surge el gran obstáculo práctico: para calcular ese denominador $\sum_{w' \in V} \exp(\cdot)$ hay que evaluar un producto escalar contra **todas las palabras del vocabulario** (por ejemplo, $V = 100.000$) y actualizar todos sus pesos en cada único paso de un corpus con millones de palabras. Es computacionalmente inviable. (Aunque existe una primera solución llamada *Hierarchical Softmax*, la técnica estrella detallada en el curso es ***Negative Sampling***, inspirada en *Noise Contrastive Estimation*).

¿En qué consiste **Negative Sampling**? Da un giro brillante: **convierte un problema gigantesco de clasificación multiclase sobre $V$ clases en un sencillo problema de clasificación binaria (regresión logística)**. En vez de preguntar *«¿cuál de las 100.000 palabras es la vecina?»*, pregunta simplemente a una pareja `(palabra_central, palabra_candidata)`: **¿son estas dos palabras vecinas reales (`1`) o no (`0`)?**

Ahora bien, surge una trampa muy intuitiva que las diapositivas bautizan como el **«modelo listillo» (*Smartass Model*)**: si solo alimentáramos al clasificador con pares de vecinos reales del texto (todos con etiqueta `1`), una red tramposa que ignorase por completo los vectores y devolviera siempre `return 1.0` acertaría el 100 % de los ejemplos sin aprender nada útil. Para obligar a la red a aprender verdadera semántica, **por cada par positivo real añadimos $k$ palabras aleatorias negativas** sacadas del vocabulario con etiqueta `0` (ej. `(thou, aaron) → 0`).

Observa en el panel inferior izquierdo de la figura cómo opera paso a paso **Skip-gram con Negative Sampling (SGNS)**:
1. Se inicializan aleatoriamente **dos matrices** de tamaño $V \times d$ (por ejemplo $10.000 \times 300$): la matriz **Embedding** (para consultar la palabra de entrada) y la matriz **Context** (para consultar las palabras candidatas de salida).
2. Para cada ejemplo, buscamos (*lookup*) la fila de la palabra central en **Embedding** y las $1 + k$ filas (el vecino positivo más los $k$ negativos) en **Context**.
3. Calculamos sus productos escalares y aplicamos la función **sigmoide** $\sigma(\cdot) \in (0, 1)$ para obtener la probabilidad de que sean vecinas.
4. Medimos el error `target - sigmoid()` y **actualizamos únicamente esas $1 + k$ filas implicadas** (por ejemplo 6 filas en lugar de 100.000, logrando una aceleración descomunal).
5. Una vez finalizado el entrenamiento, **descartamos la matriz Context** y nos quedamos con la matriz **Embedding** como tabla final de *word embeddings*.

Dos hiperparámetros moldean profundamente lo que aprende SGNS:
* **Tamaño de la ventana ($c$):** ventanas **pequeñas (2–15 palabras)** acercan términos **sintácticamente intercambiables** que caben en el mismo hueco de la frase —incluyendo **antónimos** como *bueno* y *malo*—; ventanas **grandes (15–50+ palabras)** capturan **afinidad temática amplia** (palabras que pertenecen al mismo tema o dominio).
* **Número de muestras negativas ($k$):** se recomienda usar **$k = 5\text{–}20$** en corpus pequeños o medianos, y **$k = 2\text{–}5$** cuando el corpus es muy grande.

---

## 5. Similitud Coseno, Analogías, GloVe y el salto contextual de ELMo

### 5.1 Similitud Coseno y aritmética semántica
Para medir cuán parecidas son dos palabras representadas por los vectores $\mathbf{u}$ y $\mathbf{v}$, empleamos la **similitud coseno**:

$$\operatorname{sim}_{\cos}(\mathbf{u}, \mathbf{v}) = \frac{\mathbf{u} \cdot \mathbf{v}}{\|\mathbf{u}\|\,\|\mathbf{v}\|} \in [-1, 1]$$

Fíjate en su interpretación geométrica: al dividir entre las normas $\|\mathbf{u}\|$ y $\|\mathbf{v}\|$, la similitud coseno **depende exclusivamente del ángulo entre los dos vectores** (es completamente invariante a su longitud). Vale $+1$ si apuntan en la misma dirección, $0$ si son ortogonales y $-1$ si son opuestos. Lo fascinante es que en el espacio de embeddings las relaciones lingüísticas emergen como desplazamientos lineales consistentes (panel inferior derecho de la figura): en *Gensim* con GloVe 50D entrenado en Wikipedia, la operación `king - man + woman` devuelve **`queen`** con similitud `0,852`, y se capturan igualmente ejes de juventud o tiempo verbal (`drinking → drank`, `swimming → swam`).

### 5.2 GloVe — *Global Vectors* (Pennington, Socher & Manning, 2014)
Word2Vec aprende muy bien, pero tiene una limitación conceptual: recorre el texto a través de ventanas locales individuales sin aprovechar de golpe las estadísticas globales del corpus. **GloVe** (Stanford) une ambos mundos: primero construye la **matriz global de co-ocurrencia $X$**, donde cada celda $X_{ij}$ cuenta cuántas veces co-ocurren las palabras $w_i$ y $w_j$ en todo el corpus, y luego entrena los embeddings mediante mínimos cuadrados ponderados para que el producto escalar entre sus vectores aproxime el logaritmo de su co-ocurrencia ($w_i^T \tilde{w}_j + b_i + \tilde{b}_j \approx \log X_{ij}$):

$$J = \sum_{i,j=1}^{V} f(X_{ij})\left(w_i^T \tilde{w}_j + b_i + \tilde{b}_j - \log(X_{ij})\right)^2, \qquad f(x) = \begin{cases} (x / x_{\max})^{0{,}75} & \text{si } x < x_{\max} \\ 1 & \text{si } x \ge x_{\max} \end{cases}$$

¿Para qué sirve esa función de ponderación $f(X_{ij})$ delante del error cuadrático? Cumple dos tareas críticas: primero, vale $0$ cuando $X_{ij} = 0$, evitando que $\log(0)$ explote; segundo, se satura en $1$ a partir de $x_{\max}$, impidiendo que pares hiper-frecuentes pero poco informativos (como *«de la»* o *«en el»*) acaparen por completo la función de coste.

### 5.3 El límite de la polisemia y el salto a ELMo (Peters et al., 2018)
Tanto Word2Vec como GloVe producen ***embeddings* estáticos**: cada palabra del diccionario tiene **un único vector congelado**. Pero el lenguaje humano está lleno de **polisemia**: la palabra *banco* significa cosas completamente distintas en *«me senté en un banco del parque»*, *«ingresé dinero en el banco»* o *«un banco de peces»*.

**ELMo (*Embeddings from Language Models*)** resolvió esta barrera generando ***embeddings* contextuales dinámicos**: en vez de consultar una fila fija, pasa la oración completa por un **modelo de lenguaje Bi-LSTM profundo de $L$ capas** que lee el texto simultáneamente de izquierda a derecha y de derecha a izquierda (optimizando la suma de ambas log-verosimilitudes):

$$\sum_{k=1}^{N}\Bigl(\log p(w_k \mid w_1, \dots, w_{k-1}) + \log p(w_k \mid w_{k+1}, \dots, w_N)\Bigr)$$

Para cada palabra $k$ de la frase, ELMo recopila las representaciones de todas las capas —el embedding léxico inicial más los estados ocultos *forward* y *backward* de cada una de las $L$ capas— y los combina linealmente según la tarea destino. Así, el vector de *banco* cambia automáticamente según las palabras que lo rodean. El único coste de ELMo era su lentitud secuencial (por basarse en Bi-LSTM), lo que enseguida dio paso a los modelos contextuales paralelos basados en **Transformers** (Módulo 10).

---

## 6. ⚠️ Alertas de examen y erratas de las diapositivas

* **NNLM de Bengio (2003) (`Word Embeddings`, p. 33):** el texto de las diapositivas la llama por error «red recurrente de tres capas», cuando tanto su diagrama (p. 32) como sus ecuaciones (pp. 33–34) corresponden a una **red *feedforward*** sobre una ventana fija de $n - 1$ palabras.
* **Similitud coseno (`Word Embeddings`, p. 64):** las diapositivas afirman que «el módulo y el ángulo juegan ambos su papel»; matemáticamente es incorrecto, pues al dividir por $\|\mathbf{u}\|\|\mathbf{v}\|$ el resultado depende **exclusivamente del ángulo** entre los vectores.
* **Signo suelto en el objetivo de CBOW (`Word Embeddings`, p. 43):** aparece un signo `−` delante del promedio; recuerda que con `−` se **minimiza** la log-verosimilitud negativa y sin `−` se **maximiza** la log-verosimilitud.
* **Archivo duplicado en el material:** `Word Embeddings-10-12 (1).pdf` es una copia idéntica byte a byte de `Word Embeddings-10-12.pdf`.

---

## 7. Autoevaluación rápida (estilo desarrollo)

1. Enuncia la **hipótesis distributiva** y explica las dos limitaciones fundamentales de la codificación **One-Hot** frente a los *word embeddings* densos.
2. Compara un modelo estadístico de **$N$-gramas** con el **NNLM de Bengio (2003)** explicando qué problemas supera el enfoque neuronal.
3. Contrasta **CBOW** y **Skip-gram**, justifica por qué el Softmax completo es inviable en vocabularios grandes y narra paso a paso cómo funciona **Negative Sampling** (incluyendo el «modelo listillo», las matrices *Embedding* y *Context*, el tamaño de ventana y $k$).
4. Compara **Word2Vec**, **GloVe** (explicando su función de coste y el papel de $f(X_{ij})$) y **ELMo** (explicando cómo resuelve la polisemia).

---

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

![RNN Unfolding, BPTT y Topologías de Karpathy](../assets/img/09_rnn_unfolding_y_karpathy.png)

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

![Celdas LSTM, GRU y arquitectura Bi-LSTM](../assets/img/09_lstm_gru_bilstm.png)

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

---

# Módulo 10 · Arquitectura Transformer y Evolución hacia LLMs Modernos

> **Fuente integrada:** *Transformer 29* (172 págs., actualizado al curso 2026-2027).

---

## 1. La revolución de 2017: por qué el Transformer reemplazó a RNN y LSTM

En 2017, Vaswani y su equipo en Google publicaron el artículo más influyente de la década en IA: ***«Attention Is All You Need»***. Su propuesta, la arquitectura **Transformer**, dio un golpe de timón radical: **eliminó por completo la recurrencia y las convoluciones** para modelar secuencias basándose únicamente en un mecanismo llamado **atención (*Self-Attention*)**.

¿Por qué arrasó tan rápido sobre las RNN y LSTM que acabamos de estudiar? Porque pulverizó de una sola vez sus **dos grandes cuellos de botella históricos**:

1. **Fin del cuello de botella secuencial:** mientras RNN y LSTM están condenadas a leer una palabra detrás de otra (desaprovechando la capacidad masiva de cálculo paralelo de las GPUs), el Transformer ingiere y procesa **todas las palabras de la secuencia a la vez en paralelo**.
2. **Fin del olvido en contextos largos:** en una RNN, para que la palabra 100 recuerde la palabra 1, la información debe sobrevivir a 99 pasos secuenciales; en un Transformer, **cada palabra se conecta directamente con cualquier otra palabra de la frase en un solo salto ($O(1)$)**, sin importar cuán separadas estén.

| Aspecto | RNN | LSTM | **Transformer** |
|---|---|---|---|
| **Lectura de la secuencia** | Secuencial (palabra a palabra) | Secuencial (palabra a palabra) | **Todas las palabras en paralelo** |
| **Entrenamiento en GPU** | Lento (no paralelizable en $t$) | Lento (no paralelizable en $t$) | **Altamente paralelizable y rápido** |
| **Memoria a largo plazo** | Muy limitada | Buena (gracias a puertas) | **Excelente (atención directa global)** |
| **Papel actual** | Prácticamente en desuso | Algunas series temporales | **Base universal de LLMs, ViT y IA multimodal** |

---

## 2. Arquitectura global: el «lector», el «escritor» y las tres familias

Para orientarte dentro del Transformer antes de ver sus piezas internas, observa la figura siguiente: a la izquierda se despliega la arquitectura clásica **Encoder–Decoder** de 2017, y a la derecha cómo ha evolucionado hoy hacia el bloque **Pre-Norm moderno** usado en Llama, Gemma o Mistral.

![Arquitectura Transformer y evolución hacia LLMs modernos](../assets/img/10_transformer_arquitectura.png)

### 2.1 Codificador (*Encoder*) y Decodificador (*Decoder*)
En el diseño original pensado para traducción automática ($N = 6$ bloques apilados en cada pila; hoy los LLMs apilan $N = 32, 64$ o $96$ bloques **sin compartir pesos entre capas**):

* **El Codificador (*Encoder*) — «el lector que toma notas»:** lee toda la secuencia de entrada a la vez de forma bidireccional y construye una representación profunda de su significado. Cada bloque contiene **dos subcapas**, rodeadas siempre por una conexión residual y normalización (`Add & Norm`):
  1. **Multi-Head Self-Attention** (bidireccional): permite que todas las palabras de la entrada conversen entre sí para enriquecer su significado con el contexto.
  2. **Red Feed-Forward (FFN):** se aplica de manera idéntica pero **independiente a cada posición** (mientras la atención comunica palabras horizontalmente, la FFN procesa verticalmente cada token por separado).
* **El Decodificador (*Decoder*) — «el escritor autorregresivo»:** genera la secuencia de salida token a token apoyándose tanto en lo que ya ha escrito como en las notas del lector. Cada bloque añade una tercera subcapa:
  1. **Masked Multi-Head Self-Attention (atención causal):** permite consultar solo las palabras ya generadas, bloqueando estrictamente las futuras para no hacer trampas durante el entrenamiento.
  2. **Cross-Attention (atención Encoder–Decoder):** es el puente entre ambas pilas. El escritor formula las preguntas (**Queries $Q$**) desde el decodificador y busca las respuestas en las notas (**Keys $K$ y Values $V$**) producidas por la última capa del codificador.
  3. **Red Feed-Forward (FFN)** independiente por posición.

Un matiz conceptual importante para el examen es no confundir **Multi-Head** con **apilar capas**: *Multi-Head* coloca varias cabezas **en paralelo dentro de una misma capa** para observar distintos tipos de relaciones a la vez (sujeto-verbo, adjetivo-sustantivo, pronombres), mientras que *apilar capas* coloca bloques completos **en serie** para refinar abstracciones de orden cada vez superior.

### 2.2 Las tres familias derivadas del Transformer (y más allá del texto)
La enorme modularidad del Transformer permitió especializar sus mitades en **tres grandes familias** que dominan la IA actual:
1. **Solo Codificador (*Encoder-only* — BERT, RoBERTa):** aprovecha la atención bidireccional completa. Son excelentes para **comprender texto** (clasificación, detección de spam, NER, extracción de respuestas), pero no están diseñados para generar texto libre.
2. **Solo Decodificador (*Decoder-only* — GPT, Claude, Gemini, Llama):** emplea únicamente atención causal autorregresiva prediciendo el siguiente token. Es el estándar absoluto de los **Grandes Modelos de Lenguaje (LLMs)** modernos.
3. **Codificador–Decodificador (*Encoder–Decoder* — Transformer 2017, T5, Whisper):** ideal para transformar una secuencia completa en otra distinta (traducción automática, resumen, transcripción de audio a texto).
4. **Extensión multimodal:** la arquitectura funciona igual de bien fuera del lenguaje; por ejemplo, los **Vision Transformers (ViT)** trocean una imagen en pequeños parches (*patches*) tratados exactamente igual que tokens de texto, y el mismo esquema se aplica en audio o predicción de proteínas.

---

## 3. Cómo sabe el orden de las palabras: *Positional Encoding* y *RoPE*

Al eliminar la recurrencia y leer todas las palabras en paralelo surge un problema inmediato: **la atención por sí sola es ciega al orden**. Sin información de posición, para un Transformer las frases *«El perro muerde al hombre»* y *«El hombre muerde al perro»* contienen exactamente las mismas palabras y producirían el mismo resultado.

### 3.1 Codificación Posicional Sinusoidal (2017) y Aprendida
En el Transformer original, tras tokenizar el texto y proyectar cada token a su vector *embedding* $E$ (de dimensión $d_{\text{model}} = 512$), inyectamos la posición **sumando directamente** un vector de codificación posicional $PE$ del mismo tamaño antes de la primera capa:

$$X = E + PE$$

¿Por qué **sumamos** $E + PE$ en lugar de concatenarlos? Por dos razones muy prácticas: primero, **eficiencia**, pues concatenar duplicaría la dimensión y cuadruplicaría el tamaño de las matrices de pesos; segundo, porque en **espacios de alta dimensión** (512 a 4096 dimensiones) existe sitio de sobra para que el significado léxico y la señal de posición convivan en subespacios distintos sin estorbarse.

Para fabricar $PE$ sin añadir parámetros entrenables, Vaswani et al. utilizaron ondas de **seno** en las dimensiones pares y **coseno** en las impares, con longitudes de onda crecientes:

$$PE_{(pos,\, 2i)} = \sin\!\left(\frac{pos}{10000^{2i / d_{\text{model}}}}\right), \qquad PE_{(pos,\, 2i+1)} = \cos\!\left(\frac{pos}{10000^{2i / d_{\text{model}}}}\right)$$

Esta fórmula ofrece **tres ventajas matemáticas**: asigna a cada posición una **huella única** (como un reloj binario continuo con frecuencias rápidas y lentas), mantiene todos los valores **acotados en $[-1, 1]$** para no desestabilizar los gradientes en textos largos, y garantiza que cualquier desplazamiento $PE_{pos + k}$ sea una **transformación lineal fija** de $PE_{pos}$, facilitando que la red aprenda distancias relativas. *(Modelos como BERT o GPT-2/3 simplificaron esto aprendiendo una tabla `nn.Embedding` de posiciones, aunque eso impide extrapolar más allá de la longitud máxima vista en entrenamiento).*

### 3.2 La evolución moderna: RoPE (*Rotary Position Embedding*, 2021)
Los LLMs actuales (**Llama, Mistral, Gemma, Qwen**) superan la suma inicial mediante **RoPE** (ilustrado en el panel derecho de la figura siguiente). En lugar de sumar un vector al principio, RoPE deja limpios los embeddings y **rota geométricamente los vectores $Q$ y $K$ dentro de cada capa de atención** (pero **nunca rota $V$**, para no deformar el contenido semántico). Divide las dimensiones en parejas 2D $(x_1, x_2)$ y gira cada pareja un ángulo proporcional a su posición $m$ mediante una matriz de rotación estándar:

$$R_m \begin{bmatrix} x_1 \\ x_2 \end{bmatrix} = \begin{bmatrix} \cos(m\theta) & -\sin(m\theta) \\ \sin(m\theta) & \cos(m\theta) \end{bmatrix} \begin{bmatrix} x_1 \\ x_2 \end{bmatrix}$$

Su propiedad mágica aparece al calcular el producto escalar de atención $Q_m \cdot K_n^T$: gracias a las identidades trigonométricas de las rotaciones, el resultado **depende únicamente de la distancia relativa $(n - m)$ entre ambos tokens**, conserva intacta la norma de los vectores y permite generalizar de forma extraordinaria a **contextos muchísimo más largos**.

---

## 4. El corazón del modelo: Atención ($Q, K, V$), Multi-Head y Máscara Causal

![Scaled Dot-Product Attention, Máscara Causal y RoPE](../assets/img/10_atencion_mascara_y_rope.png)

### 4.1 Intuición de *Queries* ($Q$), *Keys* ($K$) y *Values* ($V$)
¿Cómo entiende una máquina a qué se refiere la palabra *«it»* en *«The animal didn't cross the street because **it** was too tired»*, o qué significa *«banco»* en *«El **banco** estaba cerrado porque el río subió»*? Lo logra haciendo que cada palabra **pregunte al resto de palabras de la frase cuánta atención debe prestarles**.

Para ello, a partir de la matriz de entrada $X$, el Transformer proyecta cada token mediante tres matrices de pesos entrenables ($W_Q, W_K, W_V$) en **tres roles distintos** (como buscar un libro en una biblioteca):
* **Query ($Q = X W_Q$):** *«¿qué estoy buscando?»* (por ejemplo, el pronombre *it* busca un sustantivo capaz de estar cansado).
* **Key ($K = X W_K$):** *«¿qué etiqueta o información ofrezco?»* (por ejemplo, *animal* anuncia ser un ser vivo; *street* anuncia ser un objeto).
* **Value ($V = X W_V$):** *«este es mi contenido semántico real»* que entregaré a quien me preste atención.

Con estos tres ingredientes se calcula la célebre **Atención por Producto Escalar Escalado (*Scaled Dot-Product Attention*)**, esquematizada en el panel izquierdo de la figura:

$$\operatorname{Attention}(Q, K, V) = \operatorname{softmax}\!\left(\frac{Q K^T}{\sqrt{d_k}}\right) V$$

Leamos los cuatro pasos exactos en español llano (que se traducen en apenas 3 líneas de PyTorch: `scores = Q @ K.transpose(-2, -1) / math.sqrt(d_k)`, `weights = scores.softmax(dim=-1)`, `out = weights @ V`):
1. **$Q K^T$** mide la afinidad (producto escalar) entre la pregunta de cada palabra y la etiqueta de todas las demás.
2. **Dividir por $\sqrt{d_k}$** (en 2017, con $d_{\text{model}} = 512$ y $h = 8$ cabezas, $d_k = 64 \implies \sqrt{d_k} = 8$): **paso indispensable** porque cuando la dimensión $d_k$ es grande, los productos escalares crecen mucho en magnitud y empujan a la función **softmax hacia sus zonas saturadas** (una probabilidad casi $1$ y las demás casi $0$), haciendo que los gradientes se desvanezcan y el entrenamiento se vuelva inestable.
3. **$\operatorname{softmax}(\cdot)$** convierte las afinidades escaladas en pesos de atención positivos que suman $1$ para cada palabra.
4. **Multiplicar por $V$** calcula una suma ponderada de los contenidos reales: cada palabra absorbe principalmente el significado de las palabras a las que prestó mayor atención.

### 4.2 Multi-Head Attention y Máscara Causal
Una sola atención solo puede enfocarse en una relación a la vez. **Multi-Head Attention** ejecuta $h$ cabezas de atención independientes en paralelo con sus propias matrices $(W_Q^i, W_K^i, W_V^i)$, de modo que una cabeza se especializa en pronombres, otra en concordancia verbal y otra en contexto temático; luego **concatena** todas las salidas y las combina de vuelta a $d_{\text{model}}$ mediante una matriz de salida $W_O$:

$$\operatorname{MultiHead}(Q, K, V) = \operatorname{Concat}(\operatorname{head}_1, \dots, \operatorname{head}_h)\, W_O$$

En el **Decodificador**, durante el entrenamiento le entregamos la frase completa para aprovechar el paralelismo de la GPU, pero **la palabra en la posición $i$ NO puede espiar a las palabras futuras ($j > i$)**. Como muestra el panel central de la figura con la frase `"El gato bebe"`, esto se impone sumando una **matriz de máscara $M$** antes del softmax que contiene $0$ en la diagonal y debajo, y **$-\infty$ en el triángulo superior**:

$$\operatorname{MaskedAttention}(Q, K, V) = \operatorname{softmax}\!\left(\frac{Q K^T}{\sqrt{d_k}} + M\right) V$$

Como $e^{-\infty} = 0$, el softmax asigna exactamente probabilidad **`0,00`** a cualquier token futuro, permitiendo entrenar todas las predicciones de la frase en una sola operación matricial paralela sin ninguna fuga de información.

---

## 5. `Add & Norm`, FFN y el bloque Pre-Norm de los LLMs modernos

Dos mecanismos adicionales permiten que un Transformer tenga decenas de capas sin colapsar:

* **Conexiones residuales (`Add`):** heredadas directamente de **ResNet** (Módulo 06), suman la entrada original a la salida de cada subcapa ($X + \operatorname{Subcapa}(X)$), garantizando autopistas limpias de gradiente y preservando la identidad de cada token mientras cada subcapa aporta refinamientos incrementales.
* **Normalización por Capa (`LayerNorm` frente a `RMSNorm`):** a diferencia de BatchNorm (que promedia entre muestras de un lote y funciona mal con secuencias de longitudes distintas), **LayerNorm** normaliza **cada vector de token por separado** a lo largo de sus dimensiones $d_{\text{model}}$: $\frac{x - \mu}{\sqrt{\sigma^2 + \epsilon}}\gamma + \beta$. Los LLMs actuales (**Llama, Gemma**) la agilizan con **RMSNorm**, que omite el cálculo y resta de la media $\mu$ y divide solo por la raíz cuadrática media, logrando la misma estabilidad con menor coste.
* **Red Feed-Forward (FFN) frente a SwiGLU:** tras mezclar información entre tokens en la atención, cada posición pasa por una MLP de dos capas con expansión interna habitual $\times 4$ (p. ej. $512 \to 2048 \to 512$, usando **ReLU** en 2017 o **GELU** en BERT/GPT), lugar donde los modelos almacenan buena parte de su conocimiento factual. Los LLMs modernos reemplazan esta FFN por **SwiGLU**, un bloque con compuerta multiplicativa que combina **Swish** con una proyección paralela: $\operatorname{SwiGLU}(x) = (\operatorname{Swish}(x W_1) \otimes (x W_3)) W_2$.
* **De Post-Norm (2017) a Pre-Norm (LLMs actuales):** el Transformer clásico normalizaba *después* de sumar el atajo (*Post-Norm*). Los modelos actuales de 32 a 96+ capas aplican la normalización **antes** de cada subcapa (*Pre-Norm*), dejando intacta la autopista residual (idéntica filosofía a Pre-activación ResNet):

$$X_1 = X + \operatorname{Attention}\bigl(\operatorname{RMSNorm}(X)\bigr), \qquad X_{\text{out}} = X_1 + \operatorname{FFN}\bigl(\operatorname{RMSNorm}(X_1)\bigr)$$

---

## 6. Salida, entrenamiento y estrategias de decodificación de texto

Al salir del último bloque del decodificador, una **capa Lineal** proyecta el vector oculto al tamaño total del vocabulario (`vocab_size`) generando *logits*, y **Softmax** los convierte en probabilidades para cada posible palabra siguiente. Durante el entrenamiento, comparamos esa distribución contra la palabra correcta (*one-hot*) mediante **Entropía Cruzada** (o divergencia KL) y actualizamos toda la red con Backpropagation.

En fase de **generación (inferencia autorregresiva)**, arrancamos con un token de inicio (`*start*`), elegimos la siguiente palabra, la añadimos a la entrada y repetimos el bucle hasta emitir el token de fin (`<eos>`). ¿Cómo elegimos qué palabra tomar en cada paso a partir de la distribución Softmax? Existen tres grandes estrategias:
* **Búsqueda codiciosa (*Greedy*):** elige siempre el token de máxima probabilidad (`argmax`). Es rapidísima y determinista, pero miope: elegir una palabra ligeramente más probable hoy puede conducir a una frase globalmente mediocre o repetitiva mañana.
* **Búsqueda en haz (*Beam Search*):** mantiene vivas en paralelo las `beam_size` mejores secuencias parciales (por ejemplo, las 2 mejores hipótesis), expande sus continuaciones posibles y conserva las que logran mayor **probabilidad conjunta acumulada**, produciendo traducciones y textos mucho más coherentes.
* **Muestreo estocástico en LLMs modernos:** para ganar naturalidad y creatividad en conversación, se regula la aleatoriedad mediante **temperatura** (suaviza o afila la distribución), **top-k** (restringe el sorteo a las $k$ palabras más probables) y **top-p (*nucleus sampling*)** (sortea dentro del conjunto mínimo de palabras cuya probabilidad acumulada alcanza $p$).

---

## 7. Ejemplos numéricos oficiales resueltos

### Ejemplo A — Positional Encoding sinusoidal ($d_{\text{model}} = 4$, posición $pos = 2$)
* Dim 0 ($i=0$, par): $\sin(2 / 10000^0) = \sin(2) \approx 0{,}909$
* Dim 1 ($i=0$, impar): $\cos(2 / 10000^0) = \cos(2) \approx -0{,}416$
* Dim 2 ($i=1$, par): $\sin(2 / 10000^{2/4}) = \sin(0{,}02) \approx 0{,}020$
* Dim 3 ($i=1$, impar): $\cos(0{,}02) \approx 0{,}999$
* Vector final: $PE_2 \approx [0{,}909,\; -0{,}416,\; 0{,}020,\; 0{,}999]$.

### Ejemplo B — Atención escalada (`Thinking Machines`, $d_k = 64 \Rightarrow \sqrt{d_k} = 8$)
Si $q_1 \cdot k_1 = 112$ y $q_1 \cdot k_2 = 96$, primero dividimos por $8$ obteniendo $[14,\; 12]$; al aplicar softmax resultan los pesos $[0{,}88,\; 0{,}12]$, de modo que la salida de la primera palabra combina un $88\%$ de su propio valor y un $12\%$ de la segunda: $z_1 = 0{,}88\,v_1 + 0{,}12\,v_2$.

### Ejemplo C — Máscara causal sobre `"El gato bebe"`
$$\begin{bmatrix} 1{,}2 & 0{,}8 & 0{,}5 \\ 0{,}9 & 1{,}5 & 1{,}1 \\ 0{,}4 & 1{,}3 & 1{,}8 \end{bmatrix} + \begin{bmatrix} 0 & -\infty & -\infty \\ 0 & 0 & -\infty \\ 0 & 0 & 0 \end{bmatrix} \xrightarrow{\text{softmax por fila}} \begin{bmatrix} 1{,}00 & 0{,}00 & 0{,}00 \\ 0{,}35 & 0{,}65 & 0{,}00 \\ 0{,}13 & 0{,}33 & 0{,}54 \end{bmatrix}$$

La primera palabra (`El`) solo se atiende a sí misma ($100\%$); la segunda (`gato`) reparte su atención entre `El` y `gato`; y solo la tercera (`bebe`) puede mirar toda la frase completa.

---

## 8. ⚠️ Alertas de examen y notas sobre el PDF original

* **Cuidado al estudiar `Transformer 29.pdf`:** el documento incluye una diapositiva con el texto `FIN` en p. 124 y repite pp. 34–64 en pp. 126–146, pero **contiene contenido clave detrás**: p. 125 (implementación PyTorch de atención) y pp. 147–171 (Linear + Softmax, entrenamiento por Entropía Cruzada y Greedy vs. Beam Search), todo ya integrado aquí.
* **Trampa clásica de Cross-Attention:** nunca intercambies de dónde salen $Q, K$ y $V$. Recuerda siempre la metáfora: el **escritor (Decoder)** formula las preguntas (**$Q$**), mientras que las notas del **lector (Encoder)** aportan las claves y los valores (**$K$ y $V$**).

---

## 9. Autoevaluación rápida (estilo desarrollo)

1. Explica los **dos problemas estructurales de RNN/LSTM** que supera el Transformer y describe el flujo completo de un bloque **Encoder** y un bloque **Decoder** (diferenciando *Self-Attention*, *Masked Self-Attention* y *Cross-Attention*).
2. Explica la intuición de **$Q, K, V$**, escribe la ecuación de **Scaled Dot-Product Attention** y justifica tanto **por qué se divide por $\sqrt{d_k}$** como **por qué se suma $-\infty$** en la máscara causal.
3. Compara **Positional Encoding sinusoidal** (por qué se suma a $E$ y sus tres propiedades matemáticas) frente a **RoPE** (por qué rota solo $Q$ y $K$ y cómo mejora contextos largos).
4. Contrasta el bloque clásico de 2017 (**Post-Norm, LayerNorm, ReLU**) con el bloque de un LLM actual (**Pre-Norm, RMSNorm, SwiGLU, RoPE**).
5. Compara las **tres familias** (BERT, GPT, T5/Whisper + ViT) y las estrategias de decodificación (**Greedy, Beam Search, temperatura, top-k y top-p**).

---

# Bloque 4 · Modelos Generativos Profundos

---

# Módulo 11 · Fundamentos del Modelado Generativo y Divergencia de Kullback-Leibler

> **Fuentes unificadas:** *Modelos Generativos* (24 págs.) junto con las secciones comunes repetidas en *Autoencoder Variacional 16* (pp. 5–20, 53–62), *Autoencoder Variacional-4* (pp. 13–22) y *GAN tema 13* (pp. 3–7, 22–25, 91–96).

---

## 1. De clasificar a crear: el espíritu del modelado generativo

Hasta este punto de la asignatura, casi todos los modelos que hemos estudiado (Perceptrón, MLP, CNN clasificadora, RNN de sentimientos) tenían un mismo objetivo: dada una entrada $x$, **predecir una etiqueta $y$**. Son modelos que aprenden a *distinguir*. Sin embargo, comprender de verdad datos ricos y complejos —imágenes, voz, texto, escenas 3D— exige dar un paso mucho más ambicioso, condensado en la célebre cita del físico **Richard Feynman** que abre el bloque:

> *«Lo que no puedo crear, no lo entiendo»* (*What I cannot create, I do not understand*) $\longleftrightarrow$ **Modelado Generativo:** *«Lo que entiendo, puedo crearlo.»*

¿Qué hace exactamente un **modelo generativo estadístico**? Parte de un conjunto de ejemplos reales extraídos de una distribución desconocida $p_{\text{data}}(x)$ y elige una familia paramétrica de distribuciones $p_\theta$ ajustando sus parámetros para minimizar alguna medida de discrepancia $\min_{\theta \in \mathcal{M}} d(p_{\text{data}}, p_\theta)$. Si logra aproximar fielmente esa distribución subyacente, entonces **muestrear $p_\theta$ genera datos completamente nuevos pero realistas** que nunca existieron en el conjunto de entrenamiento.

En este módulo consolidamos las **tres piezas conceptuales comunes** sobre las que se apoyan VAE, GAN y Difusión:
1. La diferencia profunda entre **Modelos Discriminativos (MD)** y **Modelos Generativos (MG)**.
2. Los **problemas mal planteados (*ill-posed*)** y el reto de la dimensionalidad masiva.
3. La **Entropía** y la **Divergencia de Kullback-Leibler (KL)**, herramienta clave para medir cuán lejos está nuestro modelo de la realidad.

---

## 2. Modelos Discriminativos (MD) frente a Modelos Generativos (MG)

Antes de comparar ambos enfoques en detalle, observa la figura siguiente: en el panel izquierdo se aprecia geométricamente que un modelo discriminativo solo traza la **frontera** roja que separa dos clases, mientras un modelo generativo estima los **contornos completos de densidad** de cada clase (pudiendo así generar nuevos puntos dentro de ellas); en el panel derecho se visualiza la asimetría de la Divergencia KL.

![Modelos Discriminativos vs. Generativos y Divergencia KL](../assets/img/11_discriminativo_vs_generativo_y_kl.png)

### 2.1 La analogía del Zoo (Juan y Pedro) y el Teorema de Bayes
Para entender sin ninguna confusión la diferencia entre ambos paradigmas, recuerda la historia de **Juan y Pedro visitando un zoológico** (y su versión equivalente aprendiendo idiomas):

* **Pedro (Modelo Discriminativo — MD):** cuando ve un león y un elefante, Pedro se fija únicamente en **qué rasgos los diferencian** (trompa larga, melena, color) para poder separarlos si vuelve a ver una foto. No sabría dibujarte un elefante desde cero, pero clasifica con rapidez y precisión. Matemáticamente, un MD estima directamente la **probabilidad condicional $p(Y \mid X)$** o la **frontera de decisión** $f: X \to Y$.
* **Juan (Modelo Generativo — MG):** Juan estudia con todo detalle cómo es cada animal por dentro y por fuera hasta ser capaz de **dibujar un león o un elefante completamente nuevos de memoria**. Cuando le enseñan una foto para clasificarla, compara esa foto con lo que sabe de cómo se generan los leones y los elefantes para decidir a cuál corresponde. Matemáticamente, un MG modela la **distribución conjunta $p(X, Y)$** (o la marginal **$p(X)$** en aprendizaje no supervisado) y, si desea clasificar, aplica el **Teorema de Bayes** para deducir la condicional:

$$p(x, y) = p(y \mid x)\, p(x) = p(x \mid y)\, p(y) \qquad \Longrightarrow \qquad p(y \mid x) = \frac{p(x, y)}{p(x)} = \frac{p(x \mid y)\, p(y)}{p(x)}$$

### 2.2 Comparativa sistemática para preguntas de desarrollo

| Dimensión | Modelos Discriminativos (MD) | Modelos Generativos (MG) |
|---|---|---|
| **Qué estiman** | $p(Y \mid X)$ — **la frontera de decisión** | $p(X, Y)$ o $p(X)$ — **la estructura completa de los datos** |
| **Capacidad de crear datos** | No pueden generar muestras nuevas | **Sí:** muestrean $p_\theta(x)$ y habilitan *inpainting*, *denoising* o *data augmentation* |
| **Clasificación pura** | Suelen ser **más precisos y fáciles de entrenar** (resuelven una tarea más simple sin exigir supuestos rígidos sobre $p(X)$) | Pueden clasificar vía Bayes, pero sufren si fallan sus supuestos de distribución (p. ej. independencia en Naïve Bayes) |
| **Datos faltantes** | Difícil de manejar de manera nativa | **Natural:** basta **marginar** (sumar/integrar) las variables no observadas |
| **Sensibilidad a *outliers*** | **Más robustos** (solo importan los puntos cerca de la frontera) | **Más sensibles** (los valores atípicos distorsionan la densidad estimada) |
| **Coste computacional** | Menor | Mayor |
| **Ejemplos clave** | Regresión Logística, SVM, Perceptrón, MLP, CNN, k-NN, CRF | Naïve Bayes, Redes Bayesianas, HMM, GMM, **VAE**, **GAN**, **Difusión**, LLMs autorregresivos |

### 2.3 Ejemplo numérico oficial (`Modelos Generativos`, pp. 19–20)
Imagina un pequeño conjunto con solo cuatro pares observados: $S = \{(1, 0),\; (1, 0),\; (2, 0),\; (2, 1)\}$.
* Un **modelo generativo** cuenta frecuencias relativas de cada pareja para obtener la **distribución conjunta $p(x, y)$**: $p(1, 0) = \frac{2}{4} = \frac{1}{2}$, $\; p(1, 1) = 0$, $\; p(2, 0) = \frac{1}{4}$ y $p(2, 1) = \frac{1}{4}$ (las cuatro probabilidades suman $1$).
* Un **modelo discriminativo** solo estima la **condicional $p(y \mid x)$**: dado $x = 1$, $p(y=0 \mid x=1) = 1$ y $p(y=1 \mid x=1) = 0$; dado $x = 2$, $p(y=0 \mid x=2) = \frac{1}{2}$ y $p(y=1 \mid x=2) = \frac{1}{2}$.

La conclusión conceptual es inmediata: con $p(x, y)$ siempre podemos recuperar $p(y \mid x)$ por Bayes **y además** sabemos cuán probable es observar $x=1$ o $x=2$ para generar nuevos pares; con $p(y \mid x)$ a solas, esa información se ha perdido para siempre.

---

## 3. Problemas mal planteados (*Ill-posed*) y el reto de la dimensionalidad

Para motivar por qué necesitamos modelos generativos sofisticados, el curso contrapone **Gráficos por Computador frente a Visión Artificial**. Si te entrego una descripción geométrica exacta de una escena (`Cubo(azul, posición, tamaño, luz)`), renderizar la imagen 2D es un problema directo y bien definido (*gráficos*). Pero el camino inverso —mirar una foto de píxeles ruidosos y reconstruir la escena 3D real (*visión*)— es un **problema mal planteado (*ill-posed*)**.

Según el matemático **Jacques Hadamard**, un problema está **bien planteado (*well-posed*)** únicamente si cumple **tres condiciones**: (1) **existencia y unicidad** de la solución, (2) **dependencia continua** respecto a los datos de entrada y (3) **estabilidad** frente a pequeñas perturbaciones. Un problema *ill-posed* viola alguna de ellas —casi siempre la unicidad, como al intentar colorear una fotografía en blanco y negro o rellenar una zona tapada de un rostro, donde existen infinitas soluciones plausibles—. Los modelos generativos son esenciales aquí porque permiten aprender la distribución completa de soluciones realistas.

A esto se suma un **reto dimensional colosal** (`GAN`, pp. 93–95): una simple fotografía de móvil de $700 \times 1400$ píxeles RGB con 256 niveles de intensidad vive en un espacio con $256^{700 \times 1400 \times 3} \approx 10^{8\,000\,000}$ imágenes posibles, una cifra inimaginablemente superior a los $\sim 1{,}5 \times 10^7$ ejemplos de todo ImageNet. ¿Por qué no resulta imposible aprender $p_{\text{data}}$? Porque casi todas esas combinaciones aleatorias son pura estática sin sentido: las imágenes naturales habitan en **variedades (*manifolds*) estructuradas de dimensión mucho menor**. Todo modelo generativo se define tomando **tres decisiones de diseño**: qué familia paramétrica $\mathcal{M}$ representa $p_\theta$, qué divergencia $d(p_{\text{data}}, p_\theta)$ optimiza y qué algoritmo emplea para minimizarla.

---

## 4. Entropía y Divergencia de Kullback-Leibler (KL)

Cuando entrenamos un modelo generativo necesitamos una brújula matemática que nos diga **cuán lejos está nuestra distribución aproximada $Q$ de la distribución verdadera $P$**. Esa brújula es la **Divergencia de Kullback-Leibler (KL)** (también llamada *entropía relativa* o *ganancia de información*).

Partiendo de la **Entropía de Shannon** —que mide la incertidumbre media o sorpresa esperada de una distribución $P$, $H(P) = -\sum_i P(i)\ln P(i)$ en el caso discreto y $H(p) = -\int p(x)\ln p(x)\,dx$ en el continuo—, la **Divergencia KL** mide cuánta **información adicional se pierde** (en **nats** cuando se usa el logaritmo natural $\ln$) al aproximar $P$ mediante $Q$:

$$D_{\mathrm{KL}}(P \,\|\, Q) = \sum_{i} P(i)\ln\frac{P(i)}{Q(i)} \qquad \text{(discreta)}, \qquad D_{\mathrm{KL}}(P \,\|\, Q) = \int_{-\infty}^{\infty} p(x)\ln\frac{p(x)}{q(x)}\,dx \qquad \text{(continua)}$$

Para que esté bien definida, tanto $P$ como $Q$ deben ser distribuciones válidas que sumen o integren $1$, y siempre que $P(i) > 0$ debe cumplirse $Q(i) > 0$ (con el convenio $0 \ln 0 = 0$). Memoriza y entiende bien sus **dos propiedades matemáticas fundamentales**, pregunta fija en exámenes:

1. **No negatividad (Desigualdad de Gibbs / consecuencia de Jensen):** la divergencia KL nunca puede ser negativa, y vale exactamente cero si y solo si ambas distribuciones coinciden:
   $$D_{\mathrm{KL}}(P \,\|\, Q) \ge 0, \qquad D_{\mathrm{KL}}(P \,\|\, Q) = 0 \iff P = Q \text{ en casi todo punto}$$
2. **Asimetría — NO es una distancia (métrica) matemática:** como muestra claramente el panel derecho de la figura inicial ($D_{\mathrm{KL}}(P\|Q) = 1{,}02 \neq D_{\mathrm{KL}}(Q\|P) = 2{,}14$), el orden importa profundamente:
   $$D_{\mathrm{KL}}(P \,\|\, Q) \neq D_{\mathrm{KL}}(Q \,\|\, P)$$
   *¿Por qué ocurre esto intuitivamente?* Porque la fórmula pondera el error logarítmico $\ln\frac{P(x)}{Q(x)}$ multiplicándolo por **$P(x)$**. Por tanto, castiga con enorme severidad que $Q$ se equivoque en eventos que son muy frecuentes bajo la distribución de referencia $P$, pero apenas le importa lo que haga $Q$ en regiones donde $P$ es casi cero (justo como ilustra el ejemplo del filtro de spam en las diapositivas).

La Divergencia KL es un hilo transversal de toda AA2: en **VAE (Módulo 12)** obliga al espacio latente a parecerse a $\mathcal{N}(0, I)$ dentro del ELBO; en **Difusión (Módulo 14)** fundamenta la cota variacional $L_{\text{VLB}}$; y en **clasificación y Transformers (Módulos 02 y 10)** minimizar la entropía cruzada contra una distribución objetivo fija equivale exactamente a minimizar $D_{\mathrm{KL}}(P_{\text{real}} \| P_{\text{modelo}})$.

---

## 5. Mapa de las familias generativas del Bloque 4

| Familia | Cómo genera y aprende | Gran punto fuerte | Principal limitación |
|---|---|---|---|
| **VAE** *(Módulo 12)* | Inferencia variacional + maximización del **ELBO** (latente continuo gaussiano) | Entrenamiento muy estable; espacio latente suave e interpolable | Muestras a menudo ligeramente borrosas |
| **GAN** *(Módulo 13)* | Juego adversarial **minimax** entre Generador $G$ y Discriminador $D$ | Muestras muy nítidas y generación instantánea en 1 paso | Entrenamiento inestable, **colapso de modo**, sin verosimilitud explícita |
| **Flow-based** *(mención)* | Transformaciones **estrictamente invertibles** ($f, f^{-1}$) | Evalúa la verosimilitud exacta | Fuerte restricción arquitectónica por invertibilidad |
| **Difusión (DDPM / LDM)** *(Módulo 14)* | Cadena de Markov fija de ruido + *denoising* aprendido con **U-Net** | **Máxima calidad visual**, entrenamiento estable, **sin colapso de modo** | Lento en píxeles (acelerado con **Difusión Latente / Stable Diffusion**) |

---

## 6. Autoevaluación rápida (estilo desarrollo)

1. Explica mediante la analogía del zoológico y el Teorema de Bayes la diferencia entre **Modelos Discriminativos** y **Modelos Generativos**, comparando capacidad generativa, clasificación pura, manejo de datos faltantes y robustez frente a *outliers*.
2. A partir del conjunto $S = \{(1,0), (1,0), (2,0), (2,1)\}$, calcula $p(x,y)$ y $p(y\mid x)$ y explica qué puede hacer un modelo generativo que un modelo discriminativo no puede.
3. Enuncia las **3 condiciones de Hadamard** de un problema bien planteado y explica por qué el modelado generativo es crucial en problemas *ill-posed* de alta dimensionalidad.
4. Escribe las definiciones discreta y continua de la **Divergencia KL** y explica sus propiedades de **no negatividad** y **asimetría**. ¿Por qué no cumple los axiomas de una métrica matemática?

---

# Módulo 12 · Autoencoders (AE) y Autoencoders Variacionales (VAE)

> **Fuentes integradas:** *Autoencoders 16* (60 págs.), *Autoencoder Variacional 16* (120 págs.) y la ficha terminológica única de la pág. 6 de *Autoencoder Variacional-4* (24 págs.).

---

## 1. El hilo conductor: de comprimir datos a crear datos nuevos

Este módulo cuenta una evolución natural en dos actos que conviene tener cristalina para el examen:

1. **Primer acto — Autoencoders clásicos (AE):** ¿cómo puede una red neuronal aprender representaciones comprimidas y ricas de los datos **sin etiquetas**? Entrenándose para reconstruir su propia entrada a través de un estrecho **cuello de botella (*bottleneck*)**.
2. **Segundo acto — Autoencoders Variacionales (VAE):** ¿por qué un AE clásico **fracasa como modelo generativo**, y qué cambia radicalmente el VAE? Como veremos, un AE determinista agrupa los datos en islas aisladas dejando grandes **huecos vacíos** en su espacio latente: si elegimos un punto al azar dentro de un hueco y se lo damos al decodificador, produce pura basura sin sentido. El **VAE** resuelve el problema convirtiendo el cuello de botella en un **espacio probabilístico continuo**: en vez de mapear cada foto a un punto rígido, la mapea a una **distribución gaussiana** $q_\theta(z \mid x)$ y la empuja hacia $\mathcal{N}(0, I)$ mediante la **Divergencia KL** (maximizando el **ELBO**), consiguiendo un espacio latente suave, sin huecos y perfectamente interpolable.

---

## 2. Autoencoders Clásicos (AE): compresión no lineal sin etiquetas

Observa primero la figura siguiente: a la izquierda se muestra la clásica forma de **reloj de arena** de un autoencoder, y a la derecha las cuatro familias principales diseñadas para obligar a la red a aprender características útiles en lugar de limitarse a copiar la entrada.

![Arquitectura de Autoencoder y variantes principales](../assets/img/12_autoencoder_arquitectura_y_variantes.png)

### 2.1 Arquitectura, hiperparámetros y relación con PCA y JPEG
Un **Autoencoder** es una red *feedforward* de aprendizaje no supervisado (autosupervisado) formada por **tres partes**: el **Codificador (*Encoder*)** $f_\theta(x)$ comprime la entrada $x \in \mathbb{R}^d$ en un vector compacto llamado **código o cuello de botella (*bottleneck*)** $h$; a continuación, el **Decodificador (*Decoder*)** $g_\phi(h)$ intenta reconstruir una aproximación $\hat{x} \approx x$ tan fiel como sea posible.

Al diseñar un AE ajustamos **cuatro hiperparámetros clave**: el **tamaño del código** (cuanto menor, mayor compresión), el **número de capas**, el **número de neuronas por capa** (habitualmente simétrico en reloj de arena, aunque no es obligatorio) y la **función de pérdida de reconstrucción**:
* Si las entradas están normalizadas en **$[0, 1]$** (como intensidades de píxeles), suele usarse **Entropía Cruzada Binaria (BCE)**, que castiga con fuerza las desviaciones cerca de los extremos $0$ y $1$.
* Si las entradas son valores reales sin acotar en $[0, 1]$, se emplea el **Error Cuadrático Medio (MSE)**: $\frac{1}{2}\|x - \hat{x}\|_2^2$.

Dos comparaciones clásicas muy preguntables sitúan exactamente qué es (y qué no es) un autoencoder:
* **Frente a PCA:** si todas las capas del Encoder y del Decoder son estrictamente **lineales**, el autoencoder aprende exactamente el mismo subespacio plano que el Análisis de Componentes Principales (**PCA**). En cuanto introducimos **activaciones no lineales**, el AE supera a PCA porque aprende **variedades (*manifolds*) curvas no lineales**, admite capas convolutivas y escala en profundidad.
* **Frente a compresores generales (JPEG, MP3):** los autoencoders **no** reemplazan a JPEG porque son **específicos del dominio de datos** (*data-specific*: un AE entrenado con fotos de gatos comprimirá fatal un bosque de árboles), son **con pérdidas (*lossy*)** (la reconstrucción es aproximada, nunca exacta bit a bit) y se **aprenden automáticamente desde ejemplos** en lugar de programar algoritmos manuales.

### 2.2 Cómo evitar la función identidad trivial: variantes de Autoencoder
Existe un peligro evidente al entrenar un autoencoder: si el modelo tiene demasiada capacidad, puede hacer «trampa» y aprender simplemente la **función identidad trivial** $g(f(x)) = x$, copiando la entrada sin entender nada de su estructura. Para impedirlo existen cuatro estrategias, resumidas en los cuatro paneles derechos de la figura anterior:

1. **Autoencoder Subcompleto (*Undercomplete*):** impone un **cuello de botella físico** haciendo $\dim(h) < \dim(x)$. La red está forzada a conservar solo las regularidades más importantes; no obstante, si el codificador y el decodificador son demasiado potentes, todavía podrían memorizar un índice arbitrario del dataset.
2. **Autoencoder Sobrecompleto (*Overcomplete*) + Regularización:** permite $\dim(h) \ge \dim(x)$ para obtener representaciones más ricas, pero **exige obligatoriamente una penalización explícita** (de lo contrario aprendería la identidad al instante).
3. **Autoencoder Disperso (*Sparse AE*):** añade a la pérdida de reconstrucción una **penalización L1 sobre el código oculto**: $\mathcal{L}_{\text{sparse}} = \sum_i \frac{1}{2}\|g(f(x_i)) - x_i\|_2^2 + \lambda\|f(x_i)\|_1$. Obliga a que solo se enciendan unas pocas neuronas latentes por cada muestra, logrando representaciones especializadas incluso sin encoger $\dim(h)$ (a cambio de ser sensible a $\lambda$).
4. **Autoencoder de Eliminación de Ruido (*Denoising AE*, DAE):** corrompe deliberadamente la entrada $x_i$ (añadiendo ruido gaussiano o apagando píxeles al azar) para crear $\tilde{x}_i$, pero exige al decodificador reconstruir la **entrada limpia original $x_i$**: $\mathcal{L}_{\text{DAE}} = \sum_i \frac{1}{2}\|g(f(\tilde{x}_i)) - x_i\|_2^2$. Al verse forzado a deshacer el ruido, el modelo aprende a **proyectar puntos perturbados de vuelta sobre la variedad real de los datos**, extrayendo rasgos sumamente robustos.
5. **Autoencoder Convolutivo (CAE) y Profundo (*Deep / Stacked AE*):** el CAE sustituye las capas densas por convoluciones y convoluciones transpuestas para respetar la estructura 2D de imágenes (útil en reconstrucción, coloreado y super-resolución), mientras que los AE profundos apilan varias capas para capturar jerarquías abstractas.

Entre sus aplicaciones prácticas destacan la reducción de dimensionalidad, la limpieza de ruido (*denoising*), la extracción de características y la **detección de anomalías** (si una muestra anómala nunca vista produce un error de reconstrucción muy alto, salta la alarma).

### 2.3 Por qué el AE estándar falla al generar datos nuevos
Imagina que entrenas un AE clásico con imágenes de personas, perros y muebles. Como su única misión es reconstruir sin equivocarse, el codificador empuja cada categoría a **islas o clústeres muy separados** en el espacio latente, dejando enormes **huecos vacíos** entre medias (mira la mitad superior del panel 1 de la figura siguiente). Si ahora queremos usar el decodificador para crear una imagen nueva eligiendo un vector $z$ al azar, lo más probable es que caiga en uno de esos huecos jamás entrenados y genere una imagen absurda e irreal (el famoso ejemplo del «orangután» deforme de las diapositivas). Necesitamos llenar y ordenar ese espacio latente: ahí entra el **VAE**.

---

## 3. Autoencoder Variacional (VAE)

Observa atentamente los tres paneles de la figura siguiente, que condensan el corazón completo del VAE: (1) la transformación del espacio latente discontinuo en una nube continua $\mathcal{N}(0, I)$, (2) la arquitectura probabilística del VAE con su función de pérdida y (3) el truco de la reparametrización que desbloquea Backpropagation.

![AE vs. VAE, Arquitectura y Truco de la Reparametrización](../assets/img/12_ae_vs_vae_latente_y_reparam.png)

### 3.1 De atributos deterministas a distribuciones: la sonrisa de la Mona Lisa
Un autoencoder clásico describe cada atributo latente con un único número fijo (por ejemplo, `sonrisa = 0,7`). Pero muchos atributos reales son inherentemente **ambiguos o continuos** —como ilustra la célebre **sonrisa ambigua de la Mona Lisa**: ¿está sonriendo o está seria?—. El **VAE** propone una idea mucho más natural: en lugar de asignar a cada imagen $x$ un punto fijo, el **Codificador** (llamado también **red de inferencia** o **modelo de reconocimiento**, con parámetros $\theta$ en la notación del profesor) asigna una **distribución de probabilidad gaussiana** $q_\theta(z \mid x) = \mathcal{N}\bigl(\boldsymbol{\mu}(x; \theta),\, \operatorname{diag}(\boldsymbol{\sigma}^2(x; \theta))\bigr)$, devolviendo mediante un tronco neuronal compartido dos vectores: las medias $\boldsymbol{\mu}$ y las desviaciones $\boldsymbol{\sigma}$ (asumiendo matriz de covarianza diagonal para independencia condicional entre dimensiones latentes).

Por su parte, el **Decodificador** (o **red generativa**, con parámetros $\phi$) recibe una muestra $z$ del espacio latente y produce los parámetros de la distribución de salida $p_\phi(x \mid z)$:
* Para **datos binarios** (como MNIST 784D), emite 784 probabilidades de **Bernoulli**, cuya log-verosimilitud negativa equivale a la **entropía cruzada binaria** (medida en *nats*).
* Para **datos continuos con ruido gaussiano** ($x = D(z;\phi) + e$), emite la media de una gaussiana $p_\phi(x \mid z) = \mathcal{N}(x; D(z;\phi), \sigma^2 I)$, cuya log-verosimilitud negativa equivale al **MSE ponderado**.

El modelo generativo completo asume un **prior gaussiano estándar isótropo** $p(z) = \mathcal{N}(\mathbf{0}, I)$ (totalmente simétrico frente a rotaciones y con coordenadas independientes) y asigna una **variable latente local $z_i$ a cada dato $x_i$ sin variables latentes globales**. Este detalle arquitectónico es clave: al ser locales, la función objetivo total se descompone como una suma independiente sobre cada dato, lo que permite entrenar el VAE de forma escalable mediante **SGD y mini-lotes**.

### 3.2 Por qué Bayes es intratable y cómo nace el ELBO
Idealmente, para inferir qué código latente $z$ generó una imagen $x$, aplicaríamos el Teorema de Bayes:

$$p(z \mid x) = \frac{p(x \mid z)p(z)}{p(x)}, \qquad \text{donde} \quad p(x) = \int p(x \mid z)p(z)\,dz$$

Sin embargo, como señala **David Blei et al. (2018)** (referencia citada en las diapositivas), esa integral del denominador $p(x)$ es **doblemente intratable**: no tiene solución analítica en forma cerrada y calcularla numéricamente exige un coste exponencial en la dimensión latente.

La **Inferencia Variacional** rodea este muro aproximando el posterior verdadero intratable $p(z \mid x)$ mediante nuestra gaussiana manejable del encoder $q_\theta(z \mid x)$, buscando minimizar $D_{\mathrm{KL}}\bigl(q_\theta(z \mid x) \,\|\, p(z \mid x)\bigr)$. Desarrollando esa divergencia KL y sustituyendo el Teorema de Bayes se llega a la **identidad fundamental del VAE**:

$$\log p(x) = \underbrace{\mathbb{E}_{z \sim q_\theta(z \mid x)}\!\left[\log p_\phi(x \mid z)\right] - D_{\mathrm{KL}}\!\left(q_\theta(z \mid x) \,\|\, p(z)\right)}_{\mathrm{ELBO}(\theta, \phi)} + \underbrace{D_{\mathrm{KL}}\!\left(q_\theta(z \mid x) \,\|\, p(z \mid x)\right)}_{\ge 0}$$

Mira qué elegante es esta igualdad: como la divergencia KL final es siempre mayor o igual que cero, el **ELBO (*Evidence Lower Bound*)** es siempre una **cota inferior de la log-verosimilitud $\log p(x)$**, y además **maximizar el ELBO logra dos objetivos a la vez**: acerca nuestro encoder $q_\theta(z \mid x)$ al posterior verdadero intratable y maximiza la verosimilitud de los datos reales. En el entrenamiento minimizamos el negativo del ELBO (`optimizador.minimize(-elbo)`), obteniendo la **pérdida por dato $x_i$** formada por dos términos opuestos:

$$l_i(\theta, \phi) = -\mathrm{ELBO}_i(\theta, \phi) = \underbrace{-\mathbb{E}_{z \sim q_\theta(z \mid x_i)}\!\left[\log p_\phi(x_i \mid z)\right]}_{\text{1. Error de reconstrucción (BCE o MSE)}} + \underbrace{D_{\mathrm{KL}}\!\left(q_\theta(z \mid x_i) \,\|\, \mathcal{N}(\mathbf{0}, I)\right)}_{\text{2. Regularización del espacio latente}}$$

### 3.3 El tira y afloja entre Reconstrucción y KL (y $\beta$-VAE)
Una enorme ventaja de usar gaussianas es que el segundo término (la divergencia KL contra $\mathcal{N}(\mathbf{0}, I)$) **no requiere aproximación ni muestreo**, pues tiene una **fórmula analítica cerrada exacta**. Para el caso diagonal estándar con dimensión latente $d_z$:

$$D_{\mathrm{KL}}\!\bigl(\mathcal{N}(\boldsymbol{\mu}, \operatorname{diag}(\boldsymbol{\sigma}^2)) \,\|\, \mathcal{N}(\mathbf{0}, I)\bigr) = \frac{1}{2}\sum_{j=1}^{d_z}\left(\sigma_j^2 + \mu_j^2 - 1 - \log\sigma_j^2\right)$$

*(Nota: la expresión matricial general con traza y determinante, $\frac{1}{2}(\operatorname{tr}(\Sigma) + \boldsymbol{\mu}^T\boldsymbol{\mu} - d_z - \log\lvert\Sigma\rvert)$, figura también en el [Formulario Maestro](../repaso-examen/formulario-maestro.md)).*

Para entender por qué el VAE necesita **ambos términos a la vez** (experimento clásico sobre MNIST en 2D), analiza los dos extremos:
* **Si entrenamos solo con reconstrucción (sin KL):** el encoder hace **«trampa»** encogiendo las varianzas hasta $\sigma \to 0$ (colapsando las nubes en puntos rígidos, idéntico a un AE determinista) y separando las clases en islas con huecos vacíos donde no se puede muestrear. *(Añadir una penalización determinista L2 tampoco resuelve esto porque no modela incertidumbre ni garantiza que el espacio siga una distribución $\mathcal{N}(0, I)$).*
* **Si entrenamos solo con KL (sin reconstrucción):** todas las imágenes del dataset colapsan exactamente sobre $\mathcal{N}(0, I)$, mezclando todos los dígitos unos encima de otros y destruyendo por completo la información de entrada.
* **Con ambos términos en equilibrio:** la reconstrucción obliga a mantener regiones distinguibles para cada dato, mientras que la KL atrae todas las nubes hacia el origen con varianza suficiente para que **se solapen suavemente y cierren los huecos** (mitad inferior del panel 1 de la figura). Al terminar el entrenamiento, basta muestrear un punto $z \sim \mathcal{N}(0, I)$ y pasarlo por el Decoder para generar dígitos o rostros completamente nuevos, e incluso recorrer el espacio latente logrando transiciones continuas y suaves.

Si además multiplicamos la KL por un coeficiente **$\beta > 1$** obtenemos el **$\beta$-VAE (*Disentangled VAE*)**: $\mathcal{L}_{\beta\text{-VAE}} = \mathcal{L}_{\text{rec}} + \beta \cdot D_{\mathrm{KL}}$. Penalizar con mayor fuerza la KL junto con la covarianza diagonal empuja a cada coordenada latente a especializarse en un único factor independiente y **desenredado** (una coordenada controla la sonrisa, otra las gafas, otra el ángulo de la cara), sacrificando a cambio algo de nitidez en la reconstrucción.

### 3.4 El Truco de la Reparametrización (*Reparameterization Trick*)
Al intentar entrenar esta arquitectura surge un bloqueo crítico mostrado en el panel derecho de la figura: para pasar del encoder al decoder debemos **muestrear** $z \sim \mathcal{N}(\boldsymbol{\mu}, \boldsymbol{\sigma}^2)$. Pero un nodo de muestreo aleatorio **no es diferenciable respecto a $\boldsymbol{\mu}$ y $\boldsymbol{\sigma}$**: Backpropagation choca contra ese bloque estocástico y **no puede actualizar los pesos del encoder**.

La solución —el **truco de la reparametrización**— es una de las ideas más limpias del Deep Learning: **sacamos la aleatoriedad fuera del camino de los gradientes** generando un ruido auxiliar estándar totalmente independiente $\boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, I)$, y construimos $z$ mediante una operación determinista y perfectamente diferenciable:

$$\mathbf{z} = \boldsymbol{\mu} + \boldsymbol{\sigma} \odot \boldsymbol{\epsilon}, \qquad \boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, I)$$

La variable resultante $\mathbf{z}$ tiene **exactamente la misma distribución** $\mathcal{N}(\boldsymbol{\mu}, \operatorname{diag}(\boldsymbol{\sigma}^2))$, pero ahora los gradientes atraviesan el nodo limpiamente gracias a $\frac{\partial z_j}{\partial \mu_j} = 1$ y $\frac{\partial z_j}{\partial \sigma_j} = \epsilon_j$. Como detalle práctico final, para garantizar que la desviación estándar sea siempre estrictamente positiva, el encoder predice en realidad **$\log\sigma$** (o $\log\sigma^2$) y aplica la función exponencial antes de reparametrizar.

---

## 4. ⚠️ Alertas de examen y erratas de las diapositivas

* **Errata de paréntesis en la KL matricial (`VAE 16`, pp. 111–112):** la diapositiva imprime `tr(Σ) + μ^T(μ - d - log|Σ|)`, lo cual es dimensionalmente imposible. La expresión correcta es **$\frac{1}{2}\bigl(\operatorname{tr}(\Sigma) + \boldsymbol{\mu}^T\boldsymbol{\mu} - d_z - \log\lvert\Sigma\rvert\bigr)$**; además distingue siempre $d_z$ (dimensión latente) de $d_x$ (dimensión de entrada).
* **Errata de signo en pérdida (`VAE 16`, p. 109):** la caja verde pone un signo `-` delante del término cuadrático de reconstrucción en vez de **`+`** (corregido en pp. 110–112).
* **Confusión $\sigma$ frente a $\sigma^2$ (`VAE 16`, pp. 22, 37, 70, 73):** en pp. 22 y 37 ambas salidas del encoder salen rotuladas como $\mu(x)$ (la segunda es $\sigma(x)$), y p. 73 dice «exponenciar $\log\sigma$ para obtener la varianza» (en rigor $\exp(\log\sigma) = \sigma$, desviación estándar; $\sigma^2 = \exp(\log\sigma^2)$).
* **Erratas en `Autoencoders 16`:** en p. 52 (Denoising AE) un párrafo dice «entre salida y entrada corrupta», pero se compara contra la **entrada limpia $x_i$** (correcto en la fórmula de p. 53); en p. 55 (*overcomplete*) contradice su propia figura diciendo que no hay más dimensiones en medio ($\dim(h) > \dim(x)$).
* **Notación $\theta / \phi$:** recuerda que las diapositivas del curso asignan $\theta$ al encoder y $\phi$ al decoder (al revés que Kingma & Welling 2013); indícalo brevemente al escribir las fórmulas en el examen.

---

## 5. Autoevaluación rápida (estilo desarrollo)

1. Compara un **Autoencoder** con **PCA** y con algoritmos de compresión general (JPEG/MP3), y explica cómo evitan aprender la función identidad los modelos **Undercomplete**, **Sparse AE** y **Denoising AE**.
2. Explica con claridad **por qué un Autoencoder clásico falla como modelo generativo** y cómo soluciona ese defecto el **VAE**.
3. Partiendo del Teorema de Bayes, explica por qué $p(z\mid x)$ es **intratable** (Blei 2018), cómo se obtiene el **ELBO** y por qué la existencia de **variables latentes locales** permite entrenar con SGD.
4. Analiza el **compromiso entre reconstrucción y Divergencia KL** (qué sucede si eliminamos uno u otro término), escribe la forma cerrada de la KL diagonal y explica el papel de $\beta > 1$ en **$\beta$-VAE**.
5. Explica por qué Backpropagation queda bloqueado al muestrear $z$ directamente en un VAE y cómo lo desbloquea el **truco de la reparametrización** (incluyendo el uso de $\log\sigma$).

---

# Módulo 13 · Redes Generativas Adversarias (GAN) y Convolución Transpuesta

> **Fuente integrada:** *Redes Generativas Adversarias — GAN tema 13-13-2* (99 págs.).

---

## 1. La analogía del falsificador y el perito de arte

Mientras los Autoencoders Variacionales aprenden a generar intentando maximizar explícitamente una cota de la verosimilitud (ELBO), **Ian Goodfellow y sus colaboradores (2014)** propusieron una alternativa radicalmente distinta que prescinde por completo de estimar densidades explícitas: las **Redes Generativas Adversarias (GAN)**. Su idea consiste en enfrentar a **dos redes neuronales en un juego competitivo de suma cero** donde el progreso de una obliga a mejorar a la otra.

La metáfora clásica de las diapositivas lo hace inolvidable: piensa en un **falsificador de cuadros de Vermeer** compitiendo contra un **perito tasador de arte**:

* **El Generador ($G_\alpha$, «el falsificador»):** recibe un vector de ruido aleatorio $\mathbf{z}$ sacado de una distribución simple (como $\mathcal{N}(\mathbf{0}, I)$ o $U(-1, 1)$, típicamente de dimensión 100) y lo transforma en una imagen sintética $\tilde{\mathbf{x}} = G_\alpha(\mathbf{z})$ con el mismo formato que las imágenes reales ($h \times w \times c$). Un detalle fascinante es que **$G$ jamás ve las imágenes reales directamente**: solo aprende a pintar mejor a partir de la señal de corrección (los gradientes) que le devuelve el perito al descubrir sus fallos.
* **El Discriminador ($D_\theta$, «el perito tasador»):** es un clasificador binario con salida **sigmoide** $D_\theta(\mathbf{x}) \in [0, 1]$ que recibe mezcladas fotografías reales $\mathbf{x} \sim p_{\text{data}}$ y falsificaciones $G_\alpha(\mathbf{z})$, y estima la probabilidad de que cada una sea auténtica (`1` = real, `0` = falsa).

Al comienzo el falsificador produce manchas aleatorias y el perito las descarta al instante. Pero en cada ronda el perito afina su ojo detectando defectos sutiles y el falsificador corrige sus pinceladas para engañarlo. Si el juego alcanzara el **equilibrio teórico ideal**, las falsificaciones serían indistinguibles de la realidad ($p_g = p_{\text{data}}$) y el mejor perito del mundo solo podría acertar lanzando una moneda al aire: **$D^*(\mathbf{x}) = 0{,}5$**.

---

## 2. El juego Minimax, la pérdida no saturante y el bucle de entrenamiento

Observa los dos paneles de la figura siguiente: a la izquierda se traza el flujo completo de una GAN junto con su objetivo minimax; a la derecha veremos la demostración gráfica de por qué optimizar un juego de dos jugadores es muchísimo más inestable que entrenar una red convencional.

![Arquitectura GAN Minimax y contraejemplo de Nash V=xy](../assets/img/13_gan_minimax_y_nash.png)

### 2.1 Traducción de la función Minimax a palabras claras
Goodfellow formalizó la competición entre $D$ y $G$ mediante la siguiente **función de valor Minimax**:

$$\min_{G} \max_{D} V(D, G) = \mathbb{E}_{\mathbf{x} \sim p_{\text{data}}(\mathbf{x})}\bigl[\log D(\mathbf{x})\bigr] + \mathbb{E}_{\mathbf{z} \sim p_{\mathbf{z}}(\mathbf{z})}\bigl[\log\bigl(1 - D(G(\mathbf{z}))\bigr)\bigr]$$

Leamos ambos sumandos en español llano para no memorizar símbolos vacíos:
* **Qué quiere el Discriminador $D$ (maximizar la suma completa):**
  * En el primer término llegan **imágenes reales $\mathbf{x}$**: $D$ quiere responder $D(\mathbf{x}) \to 1$, lo que hace $\log(1) = 0$ (máximo posible; si se equivoca respondiendo $0{,}2$, el logaritmo se vuelve muy negativo).
  * En el segundo término llegan **imágenes falsas $G(\mathbf{z})$**: $D$ quiere responder $D(G(\mathbf{z})) \to 0$, de modo que $1 - D(G(\mathbf{z})) \to 1$ y $\log(1) = 0$ (si se deja engañar respondiendo $0{,}99$, $\log(0{,}01)$ lo castiga severamente).
* **Qué quiere el Generador $G$ (engañar a $D$):** solo interviene en el segundo término. En la fórmula minimax estricta intentaría **minimizar $\log(1 - D(G(\mathbf{z})))$**. Sin embargo, esto provoca un problema práctico grave al inicio del entrenamiento: como $G$ todavía genera malas imágenes, $D$ las detecta fácilmente dando $D(G(\mathbf{z})) \approx 0$, y cerca de $0$ la curva $\log(1 - u)$ es casi plana, lo que **anula el gradiente y paraliza el aprendizaje de $G$**.
  * **Solución práctica (pérdida no saturante):** en vez de minimizar $\log(1 - D(G(\mathbf{z})))$, **$G$ maximiza $\log D(G(\mathbf{z}))$**. Mantiene exactamente el mismo punto óptimo ($D(G(\mathbf{z})) \to 1$), pero ofrece gradientes muy fuertes precisamente cuando $G$ todavía es malo y más necesita aprender.

### 2.2 Cómo se entrena paso a paso por mini-lotes
A diferencia de las redes convencionales, en una GAN la pérdida de cada jugador depende de los pesos de **ambas** redes, pero cada una solo puede actualizar sus propios parámetros. El bucle de entrenamiento combina dos pasos:
1. **Entrenar a $D$ (con $G$ congelado):** tomamos un mini-lote de datos reales (etiqueta `1`) y generamos un mini-lote de falsificaciones $G(\mathbf{z})$ (etiqueta `0`), evaluamos ambos en $D$ y actualizamos **únicamente los pesos $\theta$ de $D$** para maximizar su acierto.
2. **Entrenar a $G$ (con $D$ congelado):** muestreamos nuevo ruido $\mathbf{z}$, generamos imágenes $G(\mathbf{z})$, las pasamos por $D$ pidiendo la etiqueta «real» (`1`) y retropropagamos el gradiente a través de $D$ hacia atrás **actualizando únicamente los pesos $\alpha$ de $G$**.

Esta actualización puede hacerse de forma **alternada** (primero se actualiza un jugador y con sus nuevos pesos se actualiza el otro) o **simultánea** (se calculan ambos gradientes en el mismo punto y se aplican a la vez).

---

## 3. Equilibrio de Nash, contraejemplo $V = xy$ y los 5 problemas de las GAN

### 3.1 Por qué SGD no garantiza converger en una GAN
Cuando entrenamos un MLP o una CNN, minimizamos una única función de pérdida: con una tasa de aprendizaje razonable, el descenso por gradiente garantiza bajar hacia un mínimo. Una GAN, en cambio, es un **juego no cooperativo de dos jugadores** cuyo objetivo no es un mínimo, sino un **Equilibrio de Nash**: un estado donde a ninguno de los dos jugadores le compensa cambiar unilateralmente su estrategia dada la del rival.

Las diapositivas demuestran de manera brillante y elemental por qué el descenso/ascenso por gradiente falla en juegos minimax mediante el **contraejemplo $V(x, y) = xy$** (panel derecho de la figura), donde el jugador $A$ controla $x$ intentando **maximizar** $xy$ y el jugador $B$ controla $y$ intentando **minimizar** $xy$:
* Su único **Equilibrio de Nash** es el origen $(x^*, y^*) = (0, 0)$.
* Si aplicamos gradiente simultáneo con paso $\alpha > 0$, las reglas de actualización son:
  $$\Delta x = +\alpha \frac{\partial(xy)}{\partial x} = +\alpha y, \qquad \Delta y = -\alpha \frac{\partial(xy)}{\partial y} = -\alpha x$$
* **Resultado sorprendente:** en vez de acercarse a $(0, 0)$, ambos parámetros empiezan a girar persiguiéndose uno al otro en una **oscilación de amplitud creciente que diverge** (cuanto mayor es $\alpha$, antes explota), como muestra la curva azul y naranja de la figura. Esto explica de raíz la famosa inestabilidad de las GAN.

### 3.2 Los cinco grandes problemas prácticos de las GAN
En cualquier pregunta de examen sobre las dificultades de entrenar GANs conviene enumerar y explicar estos cinco fallos:
1. **No-convergencia:** los parámetros de $G$ y $D$ oscilan indefinidamente sin estabilizarse jamás.
2. **Colapso de modo (*Mode Collapse*):** es el defecto más icónico de las GAN. Las distribuciones reales tienen múltiples modos (por ejemplo, MNIST tiene 10 modos correspondientes a los dígitos del `0` al `9`), pero el generador descubre un único tipo de imagen que engaña bien al discriminador y **colapsa produciendo siempre la misma clase de salida** con nula variedad (en el ejemplo de las diapositivas, tras 50k–100k iteraciones la red genera prácticamente solo el dígito **`6`**).
3. **Gradiente desvanecido / disminuido:** si el discriminador aprende demasiado rápido y distingue reales de falsas con confianza perfecta, deja de devolver señales útiles y el generador se bloquea sin saber cómo mejorar.
4. **Sobreajuste por desequilibrio:** si una red supera ampliamente en capacidad o pasos de entrenamiento a la otra, el juego se rompe.
5. **Alta sensibilidad a hiperparámetros:** exigen ajustes finos y numerosos trucos arquitectónicos para estabilizarse.

---

## 4. Patrón convolucional (DCGAN) y Convolución Transpuesta

### 4.1 Cómo se construyen $D$ y $G$ para imágenes
Para generar fotografías (por ejemplo de $32 \times 32 \times 3$), las GAN modernas utilizan arquitecturas convolutivas asimétricas (patrón tipo DCGAN):
* El **Discriminador $D$** es una CNN reductora clásica que va achicando la imagen mediante convoluciones con **stride 2**, **BatchNorm** (omitido en la primera capa) y **LeakyReLU** ($32^2 \to 16^2 \to 8^2 \to 4^2$), rematada por `Flatten → Dense(1) → Sigmoid` (en la variante Keras del curso también se usa Dropout).
* El **Generador $G$** recorre el camino inverso: proyecta el vector de ruido $\mathbf{z}$ (dim. 100) a un bloque compacto `4×4×512` y lo expande progresivamente hasta `32×32×3` usando **capas convolutivas transpuestas**, BatchNorm, ReLU y una activación final **$\tanh$**. Además de crear imágenes desde ruido, esta arquitectura se aplica con éxito a la **reconstrucción o *inpainting* de imágenes** tapadas combinando una pérdida de reconstrucción con la pérdida adversarial para rellenar los huecos con texturas nítidas y creíbles.

### 4.2 La Capa Convolutiva Transpuesta (*ConvTranspose2d*)

![Capa Convolutiva Transpuesta paso a paso](../assets/img/13_convolucion_transpuesta.png)

Si una convolución normal reduce el tamaño espacial de una imagen para extraer rasgos, el Generador necesita la operación contraria: **sobremuestreo (*upsampling*) aprendible** para pasar de un vector pequeño a una imagen grande. Para ello se utiliza la **Convolución Transpuesta (*Transposed Convolution*)**, ilustrada paso a paso en la figura anterior.

> **Matiz clave de examen — NO la confundas con «deconvolución»:** una *deconvolución* matemática exacta intenta recuperar los **valores numéricos originales** que había antes de aplicar una convolución; la **convolución transpuesta NO invierte los valores**, sino que únicamente invierte la transformación de **dimensiones espaciales**, multiplicando cada píxel de entrada por el kernel completo $K$ y sumando las ventanas resultantes en sus posiciones desplazadas (como muestra el ejemplo `2×2 → 3×3` de la figura, donde el píxel central `16` suma las cuatro contribuciones solapadas $0\cdot 3 + 1\cdot 2 + 2\cdot 1 + 3\cdot 4$).

Para una entrada de tamaño $I_h \times I_w$, kernel $K_h \times K_w$, paso $(s_h, s_w)$ y relleno $p$, la **fórmula exacta de las dimensiones de salida** es:

$$O_h = (I_h - 1)\cdot s_h + K_h - 2p, \qquad O_w = (I_w - 1)\cdot s_w + K_w - 2p$$

Comprobemos los **tres casos oficiales de las diapositivas**:
1. **PyTorch (`s=1, p=0`):** entrada $2 \times 2$ `[[0,1],[2,3]]` con kernel $2 \times 2$ `[[4,1],[2,3]]` $\implies O = (2 - 1)\cdot 1 + 2 = 3 \implies$ salida $3 \times 3$ `[[0,4,1],[8,16,6],[4,12,9]]`.
2. **Paso 2 sin solapamiento (`s=2, p=0`):** entrada $2 \times 2$ `[[0,1],[2,3]]` con kernel $2 \times 2$ `[[1,4],[2,3]]` $\implies O = (2 - 1)\cdot 2 + 2 = 4 \implies$ salida $4 \times 4$ formada por los cuatro bloques escalados yuxtapuestos.
3. **TensorFlow / Keras sobre entrada $4 \times 4 \times 3$ con kernel $3 \times 3$ y stride $2$:** con `padding='valid'` ($p=0$) produce $O = (4-1)\cdot 2 + 3 = \mathbf{9 \times 9}$; con `padding='same'` duplica limpiamente las dimensiones a $O = I \cdot s = \mathbf{8 \times 8}$.

---

## 5. ⚠️ Alertas de examen y erratas de las diapositivas

* **Equilibrio óptimo (`GAN tema 13`, p. 31):** la diapositiva escribe erróneamente $p(x) = \hat{p}(x) = 0{,}5$. Las densidades de probabilidad no valen $0{,}5$: en el equilibrio óptimo coinciden las distribuciones (**$p_g(\mathbf{x}) = p_{\text{data}}(\mathbf{x})$**) y lo que vale exactamente $0{,}5$ es la salida del discriminador (**$D^*(\mathbf{x}) = 0{,}5$**).
* **Etiquetas del entrenamiento de $D$ (pp. 30 y 35):** la p. 30 invierte verbalmente el objetivo de $D$, y la p. 35 etiqueta el primer término como `D training` y el segundo como `G training`. Recuerda siempre que **$D$ se entrena maximizando la suma de AMBOS términos** (reales y falsas), mientras $G$ actúa únicamente sobre el segundo.
* **Logaritmos y erratas menores (pp. 46–47 y 60):** los ejemplos numéricos usan $\log_{10}$ en vez de $\ln$, p. 47 escribe «imágenes reales» donde quiere decir «imágenes falsas», y la fórmula de $O_w$ en p. 60 tiene el typo `K_h` en lugar de `K_w` (corregido arriba).
* **Alcance real del curso:** las diapositivas no desarrollan matemáticamente WGAN, cGAN, CycleGAN, StyleGAN ni métricas IS/FID; concentra tu preparación en Goodfellow (2014), equilibrio de Nash ($V = xy$), los 5 problemas, diseño convolucional y `ConvTranspose2d`.

---

## 6. Autoevaluación rápida (estilo desarrollo)

1. Explica con la analogía del falsificador y el perito cómo funciona una **GAN**, traduce a palabras los dos términos de la función **minimax $V(D, G)$**, indica cuál es el equilibrio óptimo y justifica por qué en la práctica $G$ maximiza **$\log D(G(\mathbf{z}))$**.
2. Explica por qué el descenso por gradiente estándar no garantiza alcanzar un **Equilibrio de Nash**, demostrándolo con el contraejemplo **$V(x, y) = xy$**.
3. Enumera y desarrolla los **5 problemas fundamentales** de las GAN, detallando especialmente qué es el **colapso de modo (*mode collapse*)**.
4. Diferencia **convolución transpuesta** y **deconvolución**, escribe su fórmula de salida y calcula paso a paso la salida para entrada `[[0,1],[2,3]]` con kernel `[[4,1],[2,3]]`, $s=1, p=0$.

---

# Módulo 14 · Modelos de Difusión (DDPM) y Difusión Latente (Stable Diffusion)

> **Fuente integrada:** *Modelos de difusión 6* (45 págs.).

---

## 1. De la física de la difusión a la generación fotorrealista

Imagina que dejas caer una gota de tinta azul en un vaso de agua transparente: paso a paso, las moléculas se dispersan hasta que todo el vaso se convierte en un líquido uniforme y desordenado. Inspirados directamente en la **termodinámica de no equilibrio** (hitos fundacionales: **DPM** de Sohl-Dickstein et al. 2015, **NCSN** de Song & Ermon 2019 y **DDPM** de **Ho, Jain y Abbeel 2020**), los **Modelos de Difusión** aplican exactamente esa idea a las imágenes mediante una **Cadena de Markov** en dos direcciones simétricas:

1. **Proceso directo (*forward*) — FIJO (sin pesos entrenables):** toma una fotografía real $\mathbf{x}_0$ y la corrompe muy poco a poco añadiendo pequeñas dosis de ruido gaussiano a lo largo de $T$ pasos (típicamente $T = 1000$) hasta borrar por completo su contenido y convertirla en ruido puro isotrópico $\mathbf{x}_T \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$.
2. **Proceso inverso (*reverse*) — APRENDIDO (red neuronal U-Net):** entrena una red neuronal para hacer la película al revés: partiendo de puro ruido aleatorio $\mathbf{x}_T$, aprende a predecir y restar el ruido paso tras paso hasta esculpir una fotografía completamente nueva y fotorrealista $\mathbf{x}_0$.

### Por qué los Modelos de Difusión lideran hoy la generación visual
En una pregunta de comparación entre familias generativas, destaca cómo DDPM supera las debilidades clave de sus predecesores:
* **Frente a los VAE:** el codificador hacia el espacio ruidoso es **fijo** (no hay que entrenarlo), la variable latente conserva la **misma alta dimensionalidad** que la imagen original en DDPM y las muestras resultantes son enormemente más nítidas.
* **Frente a las GAN:** su entrenamiento se reduce a una regresión MSE muy estable (predecir ruido), evitando las oscilaciones minimax y **eliminando por completo el colapso de modo**.
* **Frente a los *Flow-based models*:** no impone la rígida restricción arquitectónica de utilizar capas estrictamente invertibles ($f, f^{-1}$).
* **Su gran punto débil original:** ejecutar $T = 1000$ pasos secuenciales de limpieza directamente sobre imágenes de alta resolución en espacio de píxeles resulta **muy lento y costoso**, problema que revolucionaron los **Modelos de Difusión Latente (*Stable Diffusion*, Rombach et al. 2022)**.

---

## 2. Cómo funciona DDPM paso a paso (Ho et al., 2020)

Observa la figura siguiente para tener ante los ojos el panorama completo: la mitad superior esquematiza la cadena directa e inversa de DDPM junto con el salto en un solo paso que acelera el entrenamiento, y la mitad inferior muestra cómo *Stable Diffusion* traslada todo ese mecanismo a un espacio latente compacto con condicionamiento multimodal.

![Difusión DDPM y Difusión Latente / Stable Diffusion](../assets/img/14_difusion_ddpm_y_ldm.png)

### 2.1 El proceso directo (*forward*) y el salto mágico en 1 paso
En el proceso directo definimos un **plan de varianza (*variance schedule*)** estrictamente creciente de pequeños pasos de ruido $0 < \beta_1 < \beta_2 < \dots < \beta_T < 1$. Gracias a la **propiedad de Markov** (el estado $\mathbf{x}_t$ solo depende del estado inmediatamente anterior $\mathbf{x}_{t-1}$), en cada paso encogemos ligeramente la imagen anterior y sumamos ruido gaussiano:

$$q(\mathbf{x}_t \mid \mathbf{x}_{t-1}) = \mathcal{N}\!\left(\mathbf{x}_t;\; \sqrt{1 - \beta_t}\,\mathbf{x}_{t-1},\; \beta_t \mathbf{I}\right)$$

Si durante el entrenamiento tuviéramos que simular 700 pasos secuenciales cada vez que queremos fabricar una imagen ruidosa $\mathbf{x}_{700}$, entrenar sería eterno. Afortunadamente, definiendo $\alpha_t = 1 - \beta_t$ (la fracción de señal conservada en el paso $t$) y su producto acumulado $\bar{\alpha}_t = \prod_{i=1}^{t} \alpha_i$ (estrictamente decreciente hacia $0$), al aplicar reiteradamente el **truco de reparametrización** y la propiedad de suma de gaussianas independientes surge una **fórmula cerrada en un solo paso** (flecha morada superior en la figura):

$$\mathbf{x}_t = \sqrt{\bar{\alpha}_t}\,\mathbf{x}_0 + \sqrt{1 - \bar{\alpha}_t}\,\boldsymbol{\epsilon}, \qquad \boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$$

*Traducción a palabras:* podemos saltar directamente desde la imagen limpia $\mathbf{x}_0$ hasta cualquier instante de ruido $t$ mezclando una proporción $\sqrt{\bar{\alpha}_t}$ de la imagen real con una proporción $\sqrt{1 - \bar{\alpha}_t}$ de ruido gaussiano puro $\boldsymbol{\epsilon}$. Cuando $t$ es pequeño, $\bar{\alpha}_t \approx 1$ y la foto está casi intacta; cuando $t \to T$, $\bar{\alpha}_T \to 0$ y la foto se ha disuelto completamente en ruido puro $\mathcal{N}(\mathbf{0}, \mathbf{I})$.

### 2.2 El proceso inverso (*reverse*): por qué basta con predecir el ruido
Invertir directamente la cadena calculando $q(\mathbf{x}_{t-1} \mid \mathbf{x}_t)$ es **intratable**, porque requeriría conocer la distribución completa de todas las imágenes del mundo. Sin embargo, si los pasos de ruido $\beta_t$ son **suficientemente pequeños**, la física demuestra que cada pequeño paso hacia atrás también sigue una distribución gaussiana. Por eso lo aproximamos con una red neuronal $p_\theta(\mathbf{x}_{t-1} \mid \mathbf{x}_t) = \mathcal{N}\bigl(\boldsymbol{\mu}_\theta(\mathbf{x}_t, t),\, \boldsymbol{\Sigma}_\theta(\mathbf{x}_t, t)\bigr)$.

¿Cómo entrenamos esa red si $q(\mathbf{x}_{t-1} \mid \mathbf{x}_t)$ es intratable? Aquí entra una clave matemática bellísima: **aunque $q(\mathbf{x}_{t-1} \mid \mathbf{x}_t)$ es intratable, si condicionamos además en la imagen original limpia $\mathbf{x}_0$** (que **sí** conocemos durante el entrenamiento), aplicando Bayes el posterior $q(\mathbf{x}_{t-1} \mid \mathbf{x}_t, \mathbf{x}_0)$ se vuelve **exactamente tratable en forma cerrada**, con varianza $\tilde{\beta}_t = \frac{1 - \bar{\alpha}_{t-1}}{1 - \bar{\alpha}_t}\beta_t$ y una media $\tilde{\boldsymbol{\mu}}_t$ que —al sustituir $\mathbf{x}_0$ mediante la fórmula del salto directo— queda expresada únicamente en función de la entrada actual $\mathbf{x}_t$ y del ruido $\boldsymbol{\epsilon}_t$ añadido:

$$\tilde{\boldsymbol{\mu}}_t = \frac{1}{\sqrt{\alpha_t}}\left(\mathbf{x}_t - \frac{1 - \alpha_t}{\sqrt{1 - \bar{\alpha}_t}}\,\boldsymbol{\epsilon}_t\right)$$

**Consecuencia práctica brillante:** puesto que $\mathbf{x}_t$ ya nos viene dado, aprender la media inversa $\boldsymbol{\mu}_\theta(\mathbf{x}_t, t)$ equivale sencillamente a entrenar una red neuronal $\boldsymbol{\epsilon}_\theta(\mathbf{x}_t, t)$ que mire la imagen ruidosa y el paso $t$, y **adivine exactamente qué ruido $\boldsymbol{\epsilon}$ se había añadido**. Al igual que el ELBO en los VAE, la teoría variacional construye una cota superior $L_{\text{VLB}}$ sobre $-\mathbb{E}[\log p_\theta(\mathbf{x}_0)]$, pero Ho et al. (2020) demostraron que en la práctica basta con minimizar el error cuadrático simple del ruido predicho!

### 2.3 Los algoritmos de Entrenamiento y Muestreo (y el *manifold* natural)
* **Entrenamiento DDPM (muy rápido y simple):** (1) elegimos una imagen real $\mathbf{x}_0$; (2) sorteamos un paso temporal al azar $t \in \{1, \dots, T\}$ (codificado mediante un *time step embedding*); (3) sorteamos ruido $\boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ y fabricamos $\mathbf{x}_t$ en un solo paso; (4) pasamos $(\mathbf{x}_t, t)$ por nuestra **U-Net** $\boldsymbol{\epsilon}_\theta$ y actualizamos los pesos mediante **descenso de gradiente** (con signo **menos**):
  $$\boldsymbol{\theta} \leftarrow \boldsymbol{\theta} - \eta \nabla_{\boldsymbol{\theta}}\,\bigl\|\boldsymbol{\epsilon} - \boldsymbol{\epsilon}_\theta(\mathbf{x}_t, t)\bigr\|_2^2$$
* **Generación o Muestreo (*Sampling*):** partimos de ruido puro $\mathbf{x}_T \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ y recorremos hacia atrás todos los pasos $t = T, T-1, \dots, 1$, restando en cada paso la fracción de ruido predicho por la red y añadiendo una pizca de aleatoriedad $\sigma_t \mathbf{z}$ (excepto en el último paso $t = 1$, donde $\mathbf{z} = \mathbf{0}$):
  $$\mathbf{x}_{t-1} = \frac{1}{\sqrt{\alpha_t}}\left(\mathbf{x}_t - \frac{1 - \alpha_t}{\sqrt{1 - \bar{\alpha}_t}}\,\boldsymbol{\epsilon}_\theta(\mathbf{x}_t, t)\right) + \sigma_t\,\mathbf{z}$$

Un resultado espectacular (mostrado sobre rostros de **CelebA-HQ**) es la **interpolación sobre el *manifold***: si mezclamos dos fotos directamente en espacio de píxeles obtenemos un fantasma doble irreal; en cambio, si añadimos ruido a ambas fotos hasta un paso intermedio, interpolamos sus estados ruidosos y aplicamos el proceso inverso de *denoising*, el modelo proyecta la mezcla de vuelta sobre la variedad natural de rostros produciendo transiciones perfectamente fotorrealistas.

---

## 3. La arquitectura columna vertebral: U-Net

Para predecir el mapa de ruido $\boldsymbol{\epsilon}_\theta(\mathbf{x}_t, t)$, la red neuronal debe recibir una imagen ruidosa (junto con el instante de tiempo $t$) y devolver un mapa de ruido **exactamente con la misma resolución espacial píxel a píxel**. La arquitectura elegida por excelencia es la **U-Net** (nacida en la Universidad de Friburgo a partir de las FCN de Long et al. 2014 para segmentación biomédica), representada paso a paso en la figura siguiente.

![Arquitectura U-Net en Modelos de Difusión](../assets/img/14_unet_arquitectura.png)

Como muestra claramente la silueta en forma de «U» de la figura, U-Net combina **tres piezas complementarias**:
1. **Ruta de contracción (*contracting path* — codificador izquierdo):** encadena bloques de `Conv 3×3 + BN + ReLU` seguidos de `MaxPooling 2×2` que reducen progresivamente el alto y el ancho de la imagen mientras duplican el número de canales ($64 \to 128 \to 256 \to 512$ en el cuello de botella). Esta bajada captura el **contexto semántico global** (el «qué» hay en la imagen).
2. **Ruta expansiva (*expansive path* — decodificador derecho):** sube de forma simétrica recuperando la resolución original mediante operaciones de *upsampling* o convoluciones transpuestas, rematando con una convolución $1 \times 1$ que ajusta los canales finales de salida.
3. **Conexiones de salto (*Skip Connections* horizontales por concatenación):** son el secreto de U-Net. Al comprimir hasta el cuello de botella se pierden los detalles finos y los bordes exactos; las conexiones horizontales copian y concatenan directamente los mapas de alta resolución de cada nivel izquierdo con su nivel espejo derecho, fusionando el **«qué»** (semántica profunda) con el **«dónde»** (detalles locales). Además, en difusión cada bloque recibe el ***Time Embedding* $t$** para saber si debe eliminar ruido grueso o afinar detalles minúsculos. Al carecer de capas densas (*fully connected*), U-Net acepta imágenes de tamaños variados (utilizando una estrategia *overlap-tile* por reflexión en bordes cuando segmenta imágenes biomédicas enormes).

---

## 4. Modelos de Difusión Latente (*Stable Diffusion*, Rombach et al., 2022)

Aunque DDPM logra imágenes asombrosas, ejecutar cientos o miles de pasadas de una U-Net directamente sobre imágenes de alta resolución en espacio de píxeles consume enormes cantidades de tiempo y GPU. **Stable Diffusion** (nombre popular de los **Modelos de Difusión Latente, LDM**) resolvió este cuello de botella e inauguró la generación moderna texto-a-imagen mediante **dos innovaciones decisivas**, ilustradas en la mitad inferior de la primera figura de este módulo:

1. **Difusión acelerada en espacio latente comprimido:** en lugar de difundir y limpiar píxeles en bruto, se entrena primero un **Autoencoder perceptual $(E, D)$** que comprime cualquier imagen $\mathbf{x}_0$ en un tensor latente mucho más pequeño $\mathbf{z}_0 = E(\mathbf{x}_0)$ eliminando detalles imperceptibles de alta frecuencia. Todo el proceso de difusión directa ($\mathbf{z}_0 \to \mathbf{z}_T$) y todo el bucle iterativo inverso con la U-Net ($\mathbf{z}_T \to \dots \to \mathbf{z}_0$) ocurre enteramente en ese espacio latente compacto, multiplicando drásticamente la velocidad de entrenamiento e inferencia. Solo al finalizar los $T$ pasos, el **Decodificador $D$** traduce $\mathbf{z}_0$ una única vez de vuelta a píxeles de alta resolución $\hat{\mathbf{x}}_0 = D(\mathbf{z}_0)$.
2. **Generación condicional multimodal:** para guiar qué imagen debe crear la U-Net (a partir de un **texto o *prompt***, un mapa semántico o una imagen de referencia), un **codificador específico de dominio $\tau_\theta$** convierte esa condición en una representación vectorial y la inyecta en la U-Net mediante dos mecanismos:
   * **Atención Cruzada (*Cross-Attention* con $Q, K, V$)** dentro de las capas internas de la U-Net (puente directo con el Módulo 10, ideal para guiar la generación a partir de texto libre).
   * **Concatenación directa (`Concat`)** junto al tensor latente ruidoso de entrada (ideal cuando la condición ya tiene estructura espacial, como mapas de segmentación o imágenes de referencia).

---

## 5. ⚠️ Alertas de examen y erratas de las diapositivas

* **¡ERRATA CRÍTICA DE SIGNO EN DDPM! (`Difusión 6`, p. 31):** el pseudocódigo de entrenamiento escribe la actualización con signo **`+`**: $\boldsymbol{\theta} \leftarrow \boldsymbol{\theta} + \eta \nabla_{\boldsymbol{\theta}}\|\boldsymbol{\epsilon} - \boldsymbol{\epsilon}_\theta(\mathbf{x}_t, t)\|_2^2$, lo cual haría ascenso de gradiente y **maximizaría** el error. Para minimizar el MSE el descenso lleva obligatoriamente signo **`-`**.
* **Límite superior de $\bar{\alpha}_t$ (`Difusión 6`, p. 20):** escribe por errata $\prod_{i=1}^T \alpha_i$ en vez de **$\prod_{i=1}^t \alpha_i$** (en pp. 15, 27 y 32 está correcto).
* **Justificación de la gaussianidad inversa (`Difusión 6`, p. 28):** afirma que «la conjunta es gaussiana»; en realidad $q(\mathbf{x}_0)$ es una distribución de imágenes arbitraria, y la razón por la que $q(\mathbf{x}_{t-1} \mid \mathbf{x}_t)$ es aproximadamente gaussiana es que **los pasos de varianza $\beta_t$ son suficientemente pequeños** (como aclara p. 29).
* **Notación de $\sigma_t$ en muestreo (p. 39):** escribe $+\sqrt{\sigma_t}\boldsymbol{\epsilon}$ (usando $\sigma_t$ como varianza en vez de desviación estándar $\sigma_t \mathbf{z}$); aclara brevemente tu convenio al escribir la ecuación.
* **Traducción automática en U-Net (pp. 35–36):** las diapositivas traducen *contracting path* como «ruta de contratación»; en español correcto di siempre **ruta de contracción**.

---

## 6. Autoevaluación rápida (estilo desarrollo)

1. Compara los **Modelos de Difusión** frente a **VAE**, **GAN** y **Flow-based models** en mecanismo, estabilidad, colapso de modo, nitidez y coste computacional.
2. Explica el proceso directo de **DDPM**, define $\alpha_t$ y $\bar{\alpha}_t$, y justifica por qué la **forma cerrada en 1 paso** $\mathbf{x}_t = \sqrt{\bar{\alpha}_t}\mathbf{x}_0 + \sqrt{1 - \bar{\alpha}_t}\boldsymbol{\epsilon}$ hace viable el entrenamiento.
3. Explica por qué $q(\mathbf{x}_{t-1} \mid \mathbf{x}_t)$ es intratable pero $q(\mathbf{x}_{t-1} \mid \mathbf{x}_t, \mathbf{x}_0)$ tiene forma cerrada, y cómo eso simplifica el objetivo hasta predecir simplemente el ruido $\boldsymbol{\epsilon}_\theta(\mathbf{x}_t, t)$.
4. Describe paso a paso la arquitectura **U-Net** (ruta de contracción, cuello de botella, ruta expansiva, *skip connections* y *time embedding*) y los algoritmos de entrenamiento y muestreo de DDPM.
5. Explica las **dos grandes innovaciones de los Modelos de Difusión Latente (*Stable Diffusion*)** frente a DDPM en píxeles, detallando el rol del Autoencoder $(E, D)$, del codificador $\tau_\theta$ y de la **Atención Cruzada** frente a la **Concatenación**.

---

# Repaso Final de Examen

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
