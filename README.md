# Apuntes Unificados — Aprendizaje Automático II (AA2)

**Grado en Ciencia e Ingeniería de Datos — Escuela de Ingeniería Informática (ULPGC)**
*Basado íntegramente en las 20 presentaciones del curso (1.461 diapositivas) y los 3 artículos fundacionales (44 páginas), redactados en formato narrativo orientado a examen de desarrollo (intuición, analogías y funcionamiento teórico primero, fórmulas esenciales traducidas a palabras después), con corrección de erratas de las diapositivas, 2 simulacros de examen realistas y 23 figuras técnicas de referencia.*

![Mapa global de Aprendizaje Automático II](assets/img/00_mapa_global_aa2.png)

---

## Formatos disponibles para estudiar (elige el que prefieras en cada momento)

1. **Estudio modular (14 módulos individuales):** carpeta [`apuntes/`](apuntes/) — ideal para estudiar tema a tema con foco total.
2. **Estudio por bloques (4 documentos grandes):** carpeta [`compilados/`](compilados/) — un único archivo Markdown por cada gran bloque temático (`bloque-1` a `bloque-4`).
3. **Documento maestro completo (todo en uno):** [`compilados/AA2-apuntes-completos.md`](compilados/AA2-apuntes-completos.md) — los 4 bloques + anexo de artículos clásicos + dossier completo de repaso.
4. **Versiones PDF limpias listas para leer o imprimir:** carpeta [`pdf/`](pdf/) — compiladas mediante XeLaTeX con tipografía matemática vectorial, índice navegable, banners de bloque sin páginas vacías, cajas de alerta y las 23 figuras de alta resolución:
   * `pdf/AA2-apuntes-completos.pdf` *(libro completo unificado)*
   * `pdf/bloque-1-fundamentos.pdf` · `pdf/bloque-2-vision-cnn.pdf` · `pdf/bloque-3-secuencias-pln-transformers.pdf` · `pdf/bloque-4-modelos-generativos.pdf`
   * `pdf/repaso-examen-completo.pdf` *(formulario maestro + tablas comparativas + erratas + 2 simulacros + preguntas y ejercicios)*

---

## Índice Maestro del Temario

### Bloque 1 · Fundamentos y Entrenamiento de Redes Neuronales
* [01 · Historia, Fundamentos Biológicos, Perceptrón y Red Densa (MLP)](apuntes/bloque-1-fundamentos/01-historia-fundamentos-y-mlp.md)
* [02 · Funciones de Activación](apuntes/bloque-1-fundamentos/02-funciones-de-activacion.md)
* [03 · Optimización, Inicialización y Dinámica del Gradiente](apuntes/bloque-1-fundamentos/03-optimizacion-y-gradientes.md)
* [04 · Regularización en Aprendizaje Profundo y Batch Normalization](apuntes/bloque-1-fundamentos/04-regularizacion-y-batch-norm.md)
* *Anexo:* [Lectura Narrativa de los 3 Artículos Clásicos (McCulloch & Pitts 1943, Rosenblatt 1958, Rumelhart et al. 1986)](anexos/articulos-clasicos-resumen.md)

### Bloque 2 · Visión Artificial y Redes Convolutivas (CNN)
* [05 · Redes Neuronales Convolutivas (CNN): Fundamentos](apuntes/bloque-2-vision-cnn/05-redes-convolutivas.md)
* [06 · Arquitecturas CNN Clásicas y Profundas: LeNet-5, VGG-16 y ResNet](apuntes/bloque-2-vision-cnn/06-arquitecturas-cnn.md)
* [07 · Aprendizaje por Transferencia (Transfer Learning)](apuntes/bloque-2-vision-cnn/07-transfer-learning.md)

### Bloque 3 · Secuencias, Lenguaje Natural y Transformers
* [08 · Word Embeddings y Modelos de Lenguaje](apuntes/bloque-3-secuencias-pln-transformers/08-word-embeddings-y-lm.md)
* [09 · Redes Neuronales Recurrentes (RNN), BPTT, GRU, LSTM y Bi-LSTM](apuntes/bloque-3-secuencias-pln-transformers/09-rnn-lstm-gru-y-bilstm.md)
* [10 · Arquitectura Transformer y Evolución hacia LLMs Modernos](apuntes/bloque-3-secuencias-pln-transformers/10-transformers-y-llms.md)

### Bloque 4 · Modelos Generativos Profundos
* [11 · Fundamentos del Modelado Generativo y Divergencia KL](apuntes/bloque-4-modelos-generativos/11-fundamentos-generativos-y-kl.md)
* [12 · Autoencoders (AE) y Autoencoders Variacionales (VAE)](apuntes/bloque-4-modelos-generativos/12-autoencoders-y-vae.md)
* [13 · Redes Generativas Adversarias (GAN) y Convolución Transpuesta](apuntes/bloque-4-modelos-generativos/13-gan-y-conv-transpuesta.md)
* [14 · Modelos de Difusión (DDPM) y Difusión Latente (Stable Diffusion)](apuntes/bloque-4-modelos-generativos/14-modelos-de-difusion-y-ldm.md)

### Material de Sprint Final (`repaso-examen/`)
* [Formulario Maestro Unificado](repaso-examen/formulario-maestro.md) *(incluye las derivaciones largas como las 6 parciales de Backprop de BatchNorm)*
* [Tablas Comparativas de Decisión Rápida](repaso-examen/tablas-comparativas.md)
* [Erratas y Trampas Detectadas en las Diapositivas](repaso-examen/erratas-y-trampas-diapositivas.md)
* [Simulacros, Preguntas de Desarrollo y Ejercicios Tipo](repaso-examen/preguntas-y-ejercicios-tipo.md)

---

## Recompilación de Markdowns y PDFs

Si editas cualquier módulo en `apuntes/`, puedes regenerar automáticamente los compilados por bloque, el documento maestro y todos los PDFs (con verificación automática de cero páginas vacías) ejecutando:

```powershell
# Regenerar todos los compilados Markdown y todos los PDFs
python scripts/build_all.py

# Compilar también PDFs individuales de los 14 módulos (opcional)
python scripts/build_all.py --modules

# Regenerar solo las 23 figuras de referencia (opcional)
python scripts/fig_bloque1.py; python scripts/fig_bloque2.py; python scripts/fig_bloque3.py; python scripts/fig_bloque4.py
```
