"""Genera las figuras del Bloque 2 (CNNs, LeNet-5, VGG-16, ResNet y Transfer Learning)."""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches

from _fig_style import PALETTE, apply_style, draw_box, draw_arrow, save_fig


def _draw_grid(ax, mat, x0, y0, cell=0.72, highlight=None, fc=PALETTE["white"], hfc=PALETTE["sky"], ec=PALETTE["gray"], title=""):
    rows, cols = mat.shape
    for r in range(rows):
        for c in range(cols):
            is_hi = highlight is not None and highlight(r, c)
            rect = patches.Rectangle(
                (x0 + c * cell, y0 + (rows - 1 - r) * cell),
                cell,
                cell,
                facecolor=hfc if is_hi else fc,
                edgecolor=PALETTE["blue"] if is_hi else ec,
                lw=1.7 if is_hi else 0.9,
            )
            ax.add_patch(rect)
            ax.text(
                x0 + (c + 0.5) * cell,
                y0 + (rows - 1 - r + 0.5) * cell,
                f"{mat[r, c]}",
                ha="center",
                va="center",
                fontsize=9.5,
                fontweight="bold" if is_hi else "normal",
                color=PALETTE["navy"] if is_hi else PALETTE["gray_dark"],
            )
    if title:
        ax.text(x0 + cols * cell / 2, y0 + rows * cell + 0.28, title, ha="center", va="bottom", fontsize=9.2, fontweight="bold", color=PALETTE["navy"])


def fig_05_convolucion_pooling():
    apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 4.9), gridspec_kw={"width_ratios": [1.35, 1.0]})
    fig.suptitle("Operaciones fundamentales de una CNN: Convolución 2D (correlación cruzada) y Max Pooling", fontsize=13, fontweight="bold", color=PALETTE["navy"], y=1.02)

    # Panel 1: Exact course example (Tema 5 pp. 29-30): 4x4 * 2x2 -> 3x3
    ax = axes[0]
    ax.set_xlim(0, 12.2)
    ax.set_ylim(0, 6.2)
    ax.axis("off")
    ax.set_title("1. Convolución 2D (ejemplo oficial: entrada 4×4, kernel 2×2, s=1, p=0)", color=PALETTE["navy"])

    img = np.array([[1, 0, -2, 1], [-1, 0, 1, 2], [0, 2, 1, 0], [1, 0, 0, 1]])
    ker = np.array([[0, 1], [-1, 2]])
    out = np.array([[1, 0, 4], [4, 1, 1], [1, 1, 2]])

    _draw_grid(ax, img, 0.3, 2.3, cell=0.78, highlight=lambda r, c: r < 2 and c < 2, title="Entrada (4×4)")
    ax.text(3.85, 3.85, "*", ha="center", va="center", fontsize=20, fontweight="bold", color=PALETTE["navy"])
    _draw_grid(ax, ker, 4.3, 3.08, cell=0.78, fc=PALETTE["amber_light"], ec=PALETTE["amber"], title="Kernel (2×2)")
    ax.text(6.35, 3.85, "=", ha="center", va="center", fontsize=18, fontweight="bold", color=PALETTE["navy"])
    _draw_grid(ax, out, 6.85, 2.68, cell=0.78, highlight=lambda r, c: r == 0 and c == 0, hfc=PALETTE["green_light"], title="Mapa salida (3×3)")

    draw_box(ax, 0.3, 0.25, 11.4, 1.65,
             "Cálculo celda (0,0):  (1·0) + (0·1) + (−1·−1) + (0·2) = 0 + 0 + 1 + 0 = 1\n"
             "Fórmula general de tamaño de salida (con padding p y stride s):\n"
             "$O = \\lfloor (I - K + 2p) / s \\rfloor + 1$    (aquí: $\\lfloor(4 - 2 + 0)/1\\rfloor + 1 = 3$)",
             PALETTE["sky"], PALETTE["blue"], fontsize=8.8)

    # Panel 2: MaxPooling 2x2 stride 2
    ax = axes[1]
    ax.set_xlim(0, 8.8)
    ax.set_ylim(0, 6.2)
    ax.axis("off")
    ax.set_title("2. Max Pooling 2×2 (s=2): reduce 75% y conserva canales", color=PALETTE["navy"])

    p_in = np.array([[1, 3, 2, 4], [5, 6, 1, 2], [0, 2, 8, 3], [4, 1, 2, 7]])
    p_out = np.array([[6, 4], [4, 8]])

    colors_quad = [
        [PALETTE["sky"], PALETTE["amber_light"]],
        [PALETTE["green_light"], PALETTE["purple_light"]],
    ]
    cell = 0.78
    x0, y0 = 0.4, 2.3
    for r in range(4):
        for c in range(4):
            qfc = colors_quad[r // 2][c // 2]
            rect = patches.Rectangle((x0 + c * cell, y0 + (3 - r) * cell), cell, cell, facecolor=qfc, edgecolor=PALETTE["gray"], lw=1.0)
            ax.add_patch(rect)
            is_max = (r, c) in {(1, 1), (0, 3), (3, 0), (2, 2)}
            ax.text(x0 + (c + 0.5) * cell, y0 + (3 - r + 0.5) * cell, f"{p_in[r, c]}", ha="center", va="center",
                    fontsize=10, fontweight="bold" if is_max else "normal", color=PALETTE["red"] if is_max else PALETTE["gray_dark"])
    ax.text(x0 + 2 * cell, y0 + 4 * cell + 0.25, "Entrada (4×4×C)", ha="center", fontsize=9.2, fontweight="bold", color=PALETTE["navy"])

    draw_arrow(ax, 3.8, 3.85, 5.15, 3.85, color=PALETTE["navy"], lw=2.0)
    ax.text(4.48, 4.18, "Max 2×2\ns = 2", ha="center", fontsize=8.3, fontweight="bold", color=PALETTE["navy"])

    x1, y1 = 5.4, 3.08
    for r in range(2):
        for c in range(2):
            rect = patches.Rectangle((x1 + c * cell, y1 + (1 - r) * cell), cell, cell, facecolor=colors_quad[r][c], edgecolor=PALETTE["navy"], lw=1.4)
            ax.add_patch(rect)
            ax.text(x1 + (c + 0.5) * cell, y1 + (1 - r + 0.5) * cell, f"{p_out[r, c]}", ha="center", va="center",
                    fontsize=10.5, fontweight="bold", color=PALETTE["red"])
    ax.text(x1 + cell, y1 + 2 * cell + 0.25, "Salida (2×2×C)", ha="center", fontsize=9.2, fontweight="bold", color=PALETTE["navy"])

    draw_box(ax, 0.3, 0.25, 8.2, 1.65,
             "Fórmula correcta de Pooling (canales $n_c$ invariantes):\n"
             "$O_h = \\lfloor(n_h - f)/s\\rfloor + 1, \\quad O_w = \\lfloor(n_w - f)/s\\rfloor + 1$\n"
             "Ventaja: invarianza aproximada a traslación | Desventaja: pierde posición exacta.",
             PALETTE["amber_light"], PALETTE["amber"], fontsize=8.4)

    fig.tight_layout()
    save_fig(fig, "05_convolucion_stride_padding_pooling.png")


def fig_06_lenet5_vgg16():
    apply_style()
    fig, axes = plt.subplots(2, 1, figsize=(14.0, 5.6))
    fig.suptitle("Arquitecturas CNN clásicas: evolución de dimensiones en LeNet-5 (1998) y VGG-16 (2014)", fontsize=13, fontweight="bold", color=PALETTE["navy"], y=1.01)

    # Row 1: LeNet-5
    ax = axes[0]
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 3.2)
    ax.axis("off")
    ax.set_title("1. LeNet-5 (LeCun et al., 1998 — MNIST, error test 0,95 %, activación tanh)", loc="left", fontsize=10.5, color=PALETTE["navy"])

    lenet_blocks = [
        ("Input\n32×32×1", PALETTE["gray_light"], PALETTE["gray"], 1.55),
        ("C1: Conv\n6 @ 5×5, s=1\n28×28×6", PALETTE["sky"], PALETTE["blue"], 1.75),
        ("S2: AvgPool\n2×2, s=2\n14×14×6", PALETTE["amber_light"], PALETTE["amber"], 1.65),
        ("C3: Conv*\n16 @ 5×5, s=1\n10×10×16", PALETTE["sky"], PALETTE["blue"], 1.75),
        ("S4: AvgPool\n2×2, s=2\n5×5×16", PALETTE["amber_light"], PALETTE["amber"], 1.65),
        ("C5: Conv\n120 @ 5×5\n1×1×120", PALETTE["teal_light"], PALETTE["teal"], 1.7),
        ("F6: FC\n84\ntanh", PALETTE["green_light"], PALETTE["green"], 1.35),
        ("Output\n10\nSoftmax", PALETTE["purple_light"], PALETTE["purple"], 1.4),
    ]
    x = 0.25
    for idx, (txt, fc, ec, w) in enumerate(lenet_blocks):
        draw_box(ax, x, 0.85, w, 1.7, txt, fc, ec, fontsize=8.3, bold=(idx in {0, 7}))
        if idx < len(lenet_blocks) - 1:
            draw_arrow(ax, x + w + 0.04, 1.7, x + w + 0.36, 1.7, color=PALETTE["navy"], lw=1.4)
        x += w + 0.4
    ax.text(8.0, 0.25, "*C3 usa conectividad parcial respecto a S2 (rompe simetría y reduce parámetros). C5 es convolutiva porque si la entrada fuera mayor que 32×32 produciría un mapa > 1×1.",
            ha="center", fontsize=8.2, color=PALETTE["gray"], style="italic")

    # Row 2: VGG-16
    ax = axes[1]
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 3.2)
    ax.axis("off")
    ax.set_title("2. VGG-16 / Config. D (Simonyan & Zisserman, ICLR 2015 — 13 Conv 3×3 + 5 MaxPool 2×2 + 3 FC = 16 capas con pesos, 138M params)", loc="left", fontsize=10.5, color=PALETTE["navy"])

    vgg_blocks = [
        ("Input RGB\n224×224×3", PALETTE["gray_light"], PALETTE["gray"], 1.45),
        ("Bloque 1\n2×Conv3-64\n+ Pool\n112×112×64", PALETTE["sky"], PALETTE["blue"], 1.75),
        ("Bloque 2\n2×Conv3-128\n+ Pool\n56×56×128", PALETTE["sky"], PALETTE["blue"], 1.8),
        ("Bloque 3\n3×Conv3-256\n+ Pool\n28×28×256", PALETTE["teal_light"], PALETTE["teal"], 1.8),
        ("Bloque 4\n3×Conv3-512\n+ Pool\n14×14×512", PALETTE["teal_light"], PALETTE["teal"], 1.8),
        ("Bloque 5\n3×Conv3-512\n+ Pool\n7×7×512", PALETTE["teal_light"], PALETTE["teal"], 1.75),
        ("FC-6 & FC-7\n4096 → 4096\n(ReLU)", PALETTE["green_light"], PALETTE["green"], 1.7),
        ("FC-8\n1000\nSoftmax", PALETTE["purple_light"], PALETTE["purple"], 1.35),
    ]
    x = 0.2
    for idx, (txt, fc, ec, w) in enumerate(vgg_blocks):
        draw_box(ax, x, 0.85, w, 1.8, txt, fc, ec, fontsize=8.0, bold=(idx in {0, 7}))
        if idx < len(vgg_blocks) - 1:
            draw_arrow(ax, x + w + 0.04, 1.75, x + w + 0.28, 1.75, color=PALETTE["navy"], lw=1.4)
        x += w + 0.32
    ax.text(8.0, 0.22, "Filosofía uniforme: todas las Conv son 3×3 (s=1, same padding) + ReLU y todos los MaxPool 2×2 (s=2). Limitación: 138M parámetros (528 MB), muy costosa de entrenar.",
            ha="center", fontsize=8.2, color=PALETTE["gray"], style="italic")

    fig.tight_layout()
    save_fig(fig, "06_lenet5_y_vgg16.png")


def fig_06_resnet():
    apply_style()
    fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.9), gridspec_kw={"width_ratios": [1.05, 1.1, 1.1]})
    fig.suptitle("ResNet: Problema de degradación, Bloques Residuales y Pre-activación (He et al., 2016)", fontsize=13, fontweight="bold", color=PALETTE["navy"], y=1.02)

    # Panel 1: Degradation problem (CIFAR-10 20 vs 56 layers)
    ax = axes[0]
    ax.set_title("1. Degradación en CNN planas (NO es overfitting)", color=PALETTE["navy"])
    it = np.linspace(0, 60, 120)
    tr20 = 42 * np.exp(-0.14 * it) + 2.5 + 1.2 * np.exp(-0.04 * it)
    te20 = 45 * np.exp(-0.12 * it) + 8.5
    tr56 = 48 * np.exp(-0.10 * it) + 7.5 + 2.0 * np.exp(-0.03 * it)
    te56 = 50 * np.exp(-0.09 * it) + 12.8

    ax.plot(it, tr20, color=PALETTE["blue"], lw=2.0, ls="--", label="20 capas (Train)")
    ax.plot(it, te20, color=PALETTE["blue"], lw=2.3, label="20 capas (Test)")
    ax.plot(it, tr56, color=PALETTE["red"], lw=2.0, ls="--", label="56 capas (Train)")
    ax.plot(it, te56, color=PALETTE["red"], lw=2.3, label="56 capas (Test)")
    ax.annotate("56 capas tiene PEOR error\nincluso en entrenamiento", xy=(42, 9.2), xytext=(14, 24),
                arrowprops=dict(arrowstyle="->", color=PALETTE["red"], lw=1.4), fontsize=8.2, fontweight="bold", color=PALETTE["red"],
                bbox=dict(boxstyle="round,pad=0.25", facecolor=PALETTE["red_light"], edgecolor=PALETTE["red"], lw=0.7))
    ax.set_xlabel("Iteraciones (×10³)")
    ax.set_ylabel("Error (%) en CIFAR-10")
    ax.set_ylim(0, 52)
    ax.legend(loc="upper right", fontsize=7.8, framealpha=0.95)

    # Panel 2: Identity vs Convolutional Block
    ax = axes[1]
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 8)
    ax.axis("off")
    ax.set_title("2. Bloque Identidad vs. Bloque Convolutivo", color=PALETTE["navy"])

    # Left sub-column: Identity block
    ax.text(2.1, 7.6, "Identidad ($H(x)=F(x)+x$)", ha="center", fontsize=8.6, fontweight="bold", color=PALETTE["blue"])
    ax.text(2.0, 7.05, "$x$", ha="center", fontsize=9.5, fontweight="bold")
    draw_arrow(ax, 2.0, 6.8, 2.0, 6.2, color=PALETTE["navy"])
    draw_box(ax, 0.75, 5.2, 2.5, 0.95, "Conv → BN → ReLU", PALETTE["sky"], PALETTE["blue"], fontsize=7.6)
    draw_arrow(ax, 2.0, 5.15, 2.0, 4.55, color=PALETTE["navy"])
    draw_box(ax, 0.75, 3.55, 2.5, 0.95, "Conv → BN", PALETTE["sky"], PALETTE["blue"], fontsize=7.6)
    draw_arrow(ax, 2.0, 3.5, 2.0, 2.85, color=PALETTE["navy"])
    c1 = patches.Circle((2.0, 2.45), 0.35, facecolor=PALETTE["green_light"], edgecolor=PALETTE["green"], lw=1.6)
    ax.add_patch(c1)
    ax.text(2.0, 2.45, "+", ha="center", va="center", fontsize=13, fontweight="bold", color=PALETTE["green"])
    # Skip connection
    ax.plot([2.0, 3.85, 3.85, 2.4], [6.5, 6.5, 2.45, 2.45], color=PALETTE["green"], lw=1.9)
    draw_arrow(ax, 2.8, 2.45, 2.38, 2.45, color=PALETTE["green"], lw=1.9)
    ax.text(3.98, 4.55, "$x$\n(0 params)", fontsize=6.9, color=PALETTE["green"], fontweight="bold")
    draw_arrow(ax, 2.0, 2.05, 2.0, 1.5, color=PALETTE["navy"])
    draw_box(ax, 1.1, 0.75, 1.8, 0.7, "ReLU", PALETTE["amber_light"], PALETTE["amber"], fontsize=8.2, bold=True)

    # Right sub-column: Conv block
    ax.text(7.7, 7.6, "Convolutivo ($+ W_s x$)", ha="center", fontsize=8.6, fontweight="bold", color=PALETTE["purple"])
    ax.text(7.05, 7.05, "$x$ (cambio dim.)", ha="center", fontsize=8.3, fontweight="bold")
    draw_arrow(ax, 7.05, 6.8, 7.05, 6.2, color=PALETTE["navy"])
    draw_box(ax, 5.75, 5.2, 2.6, 0.95, "Conv(s=2)→BN→ReLU", PALETTE["purple_light"], PALETTE["purple"], fontsize=7.1)
    draw_arrow(ax, 7.05, 5.15, 7.05, 4.55, color=PALETTE["navy"])
    draw_box(ax, 5.75, 3.55, 2.6, 0.95, "Conv → BN", PALETTE["purple_light"], PALETTE["purple"], fontsize=7.6)
    draw_arrow(ax, 7.05, 3.5, 7.05, 2.85, color=PALETTE["navy"])
    c2 = patches.Circle((7.05, 2.45), 0.35, facecolor=PALETTE["green_light"], edgecolor=PALETTE["green"], lw=1.6)
    ax.add_patch(c2)
    ax.text(7.05, 2.45, "+", ha="center", va="center", fontsize=13, fontweight="bold", color=PALETTE["green"])
    # Projection shortcut
    ax.plot([7.05, 9.25, 9.25], [6.5, 6.5, 5.3], color=PALETTE["purple"], lw=1.7)
    draw_box(ax, 8.5, 3.85, 1.48, 1.4, "Conv 1×1\n(s=2)+BN\n(sin ReLU)", PALETTE["amber_light"], PALETTE["amber"], fontsize=6.8, bold=True)
    ax.plot([9.25, 9.25, 7.45], [3.8, 2.45, 2.45], color=PALETTE["purple"], lw=1.7)
    draw_arrow(ax, 7.75, 2.45, 7.43, 2.45, color=PALETTE["purple"], lw=1.7)
    draw_arrow(ax, 7.05, 2.05, 7.05, 1.5, color=PALETTE["navy"])
    draw_box(ax, 6.15, 0.75, 1.8, 0.7, "ReLU", PALETTE["amber_light"], PALETTE["amber"], fontsize=8.2, bold=True)

    # Panel 3: Original vs Pre-Activation (He et al. ECCV 2016)
    ax = axes[2]
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 8)
    ax.axis("off")
    ax.set_title("3. Pre-activación ResNet (autopista limpia de gradiente)", color=PALETTE["navy"])

    ax.text(5.0, 7.55, "Atajo limpio $h(x)=x$ y $f(y)=y$ (sin ReLU tras suma)", ha="center", fontsize=8.4, fontweight="bold", color=PALETTE["teal"])
    ax.text(2.8, 6.95, "$x_l$", ha="center", fontsize=10, fontweight="bold", color=PALETTE["navy"])
    draw_arrow(ax, 2.8, 6.7, 2.8, 6.1, color=PALETTE["navy"])
    for ytop, txt, fc, ec in [
        (5.25, "BN → ReLU", PALETTE["amber_light"], PALETTE["amber"]),
        (4.2, "Conv (Pesos)", PALETTE["teal_light"], PALETTE["teal"]),
        (3.15, "BN → ReLU", PALETTE["amber_light"], PALETTE["amber"]),
        (2.1, "Conv (Pesos)", PALETTE["teal_light"], PALETTE["teal"]),
    ]:
        draw_box(ax, 1.25, ytop, 3.1, 0.8, txt, fc, ec, fontsize=8.2, bold=("Conv" in txt))
        draw_arrow(ax, 2.8, ytop - 0.04, 2.8, ytop - 0.25, color=PALETTE["navy"])

    c3 = patches.Circle((2.8, 1.45), 0.34, facecolor=PALETTE["green_light"], edgecolor=PALETTE["green"], lw=1.8)
    ax.add_patch(c3)
    ax.text(2.8, 1.45, "+", ha="center", va="center", fontsize=13, fontweight="bold", color=PALETTE["green"])
    ax.plot([2.8, 5.15, 5.15, 3.2], [6.45, 6.45, 1.45, 1.45], color=PALETTE["green"], lw=2.3)
    draw_arrow(ax, 3.7, 1.45, 3.18, 1.45, color=PALETTE["green"], lw=2.3)
    ax.text(5.45, 4.65, "Identidad\npura\n(sin obstrucción)", fontsize=7.9, color=PALETTE["green"], fontweight="bold")
    draw_arrow(ax, 2.8, 1.07, 2.8, 0.62, color=PALETTE["navy"])
    ax.text(2.8, 0.35, "$x_{l+1}$", ha="center", fontsize=10, fontweight="bold", color=PALETTE["navy"])

    draw_box(ax, 5.45, 0.25, 4.45, 2.55,
             "Gradiente aditivo:\n$\\frac{\\partial E}{\\partial x_l} = \\frac{\\partial E}{\\partial x_L}\\left(1 + \\frac{\\partial}{\\partial x_l}\\sum F\\right)$\n\nResNet-1001 (CIFAR-10):\n7,61% → 4,92% error",
             PALETTE["sky"], PALETTE["blue"], fontsize=7.7)

    fig.tight_layout()
    save_fig(fig, "06_resnet_degradacion_y_bloques.png")


def fig_07_transfer_learning():
    apply_style()
    fig, ax = plt.subplots(figsize=(13.2, 4.5))
    ax.set_xlim(0, 15)
    ax.set_ylim(0, 6.5)
    ax.axis("off")
    ax.set_title("Aprendizaje por Transferencia (Transfer Learning): de ImageNet (1000 clases) a una tarea específica", fontsize=12.8, fontweight="bold", color=PALETTE["navy"], pad=10)

    # Top row: Source task (ImageNet + VGG-16)
    ax.text(0.3, 5.85, "1. TAREA FUENTE (datos masivos: ej. ImageNet — 1,28M imágenes, 1000 clases)", fontsize=9.5, fontweight="bold", color=PALETTE["navy"])
    draw_box(ax, 0.3, 4.1, 2.3, 1.35, "Dataset fuente\n$D_A$ (ImageNet)\n224×224×3", PALETTE["gray_light"], PALETTE["gray"], fontsize=8.5, bold=True)
    draw_arrow(ax, 2.65, 4.77, 3.3, 4.77, color=PALETTE["navy"], lw=1.6)
    draw_box(ax, 3.35, 3.95, 5.6, 1.65, "Backbone Convolutivo Preentrenado ($A'$)\nBloques 1–5 VGG-16 (13 Conv + 5 Pool)\nExtrae bordes → texturas → partes → objetos (7×7×512)", PALETTE["amber_light"], PALETTE["amber"], fontsize=8.6, bold=True)
    draw_arrow(ax, 9.0, 4.77, 9.65, 4.77, color=PALETTE["navy"], lw=1.6)
    draw_box(ax, 9.7, 4.1, 2.5, 1.35, "Cabeza original\nFC 4096→4096\n→1000 (Softmax)", PALETTE["red_light"], PALETTE["red"], fontsize=8.3)
    draw_arrow(ax, 12.25, 4.77, 12.85, 4.77, color=PALETTE["red"], lw=1.4, ls="--")
    ax.text(13.8, 4.77, "Se descarta\n(corte)", ha="center", va="center", fontsize=8.8, fontweight="bold", color=PALETTE["red"])

    # Transfer arrow down (placed cleanly to the right of bottom subtitle)
    draw_arrow(ax, 7.6, 3.9, 7.6, 2.48, color=PALETTE["teal"], lw=2.8)
    ax.text(7.85, 3.2, "Reutilización de pesos aprendidos $A'$", fontsize=9.1, fontweight="bold", color=PALETTE["teal"])

    # Bottom row: Target task (Cats vs Dogs)
    ax.text(0.3, 2.82, "2. TAREA OBJETIVO (Cats vs. Dogs — 5000 img., 2 clases)", fontsize=9.3, fontweight="bold", color=PALETTE["green"])
    draw_box(ax, 0.3, 0.85, 2.3, 1.55, "Dataset objetivo\n$D_B$ (Cats/Dogs)\nPreprocesado\nuniforme (lote=8)", PALETTE["green_light"], PALETTE["green"], fontsize=8.2, bold=True)
    draw_arrow(ax, 2.65, 1.62, 3.3, 1.62, color=PALETTE["green"], lw=1.6)
    draw_box(ax, 3.35, 0.85, 5.6, 1.55, "Backbone Preentrenado ($A'$)\n• Feature Extraction: pesos congelados\n• Fine-Tuning: ajuste suave con LR bajo (ej. SGD lr=0.01, m=0.9)", PALETTE["sky"], PALETTE["blue"], fontsize=8.3, bold=True)
    draw_arrow(ax, 9.0, 1.62, 9.65, 1.62, color=PALETTE["green"], lw=1.6)
    draw_box(ax, 9.7, 0.85, 2.5, 1.55, "Nueva Cabeza ($B$)\nCapa lineal densa\n→ 2 clases\n(Entropía cruzada)", PALETTE["green_light"], PALETTE["green"], fontsize=8.3, bold=True)
    draw_arrow(ax, 12.25, 1.62, 12.85, 1.62, color=PALETTE["green"], lw=1.6)
    draw_box(ax, 12.9, 1.05, 1.85, 1.15, "Salida $T_B$\nPerro / Gato", PALETTE["teal_light"], PALETTE["teal"], fontsize=8.6, bold=True)

    ax.text(7.5, 0.15, "Beneficios clave: (1) Entrenamiento mucho más rápido   (2) Mayor precisión (~20 % mejor frente a modelo desde cero)   (3) Necesita muchos menos datos etiquetados.",
            ha="center", fontsize=8.6, fontweight="bold", color=PALETTE["navy"])

    fig.tight_layout()
    save_fig(fig, "07_transfer_learning_pipeline.png")


if __name__ == "__main__":
    fig_05_convolucion_pooling()
    fig_06_lenet5_vgg16()
    fig_06_resnet()
    fig_07_transfer_learning()
    print("Bloque 2: 4 figuras generadas.")
