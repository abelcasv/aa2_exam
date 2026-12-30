# Módulo 07 · Aprendizaje por Transferencia (Transfer Learning)

> **Fuente integrada:** *Aprendizaje por Transferencia — Tema 10* (18 págs.).

---

## 1. Por qué no siempre debemos entrenar una CNN desde cero

En el módulo anterior vimos que arquitecturas como **VGG-16** o **ResNet** contienen decenas o cientos de millones de parámetros y se entrenaron durante semanas sobre los 1,28 millones de imágenes de ImageNet. En la vida real, casi nunca disponemos ni de un millón de fotografías etiquetadas ni de un clúster de GPUs para cada proyecto concreto (piensa, por ejemplo, en clasificar unos pocos miles de radiografías o distinguir dos razas de animales). Si entrenamos una CNN profunda desde pesos aleatorios (*from scratch*) sobre un dataset pequeño, sobreajustará casi de inmediato.

Sin embargo, existe una propiedad maravillosa de las CNN que cambia por completo las reglas del juego: **los rasgos visuales que aprenden las primeras capas y las capas intermedias son universales**. Detectar bordes verticales, curvas, texturas de pelo, esquinas o contrastes de color sirve prácticamente igual para clasificar coches en ImageNet que para diagnosticar tumores o distinguir gatos de perros. Lo único específico de cada problema son las últimas capas encargadas de combinar esos rasgos de alto nivel para asignar las etiquetas finales.

En esa intuición descansa el **Aprendizaje por Transferencia (*Transfer Learning*)**: en lugar de empezar de cero, **reutilizamos los pesos ya aprendidos por un modelo preentrenado en una tarea fuente masiva** ($D_A, T_A$) para resolver de manera más rápida, precisa y económica una nueva tarea objetivo con muchos menos datos ($D_B, T_B$).

---

## 2. ML tradicional frente a Transfer Learning, beneficios y estrategias

![Pipeline de Transfer Learning con VGG-16](../../assets/img/07_transfer_learning_pipeline.png)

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
