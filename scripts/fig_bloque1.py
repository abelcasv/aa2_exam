"""Genera las figuras del Bloque 1 (Fundamentos, Activación, Optimización, Regularización)."""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from scipy.special import erf

from _fig_style import PALETTE, apply_style, draw_box, draw_arrow, save_fig


def fig_00_mapa_global_aa2():
    apply_style()
    fig, ax = plt.subplots(figsize=(14.5, 6.2))
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 8.2)
    ax.axis("off")
    ax.set_title(
        "Mapa Global de Aprendizaje Automático II (AA2): de las Tres Olas a los Modelos Generativos Modernos",
        fontsize=13.2,
        fontweight="bold",
        color=PALETTE["navy"],
        pad=10,
    )

    # Top timeline bar: 3 Waves
    ax.text(0.25, 7.72, "HILO HISTÓRICO · LAS TRES OLAS DE LAS REDES NEURONALES", fontsize=9.0, fontweight="bold", color=PALETTE["navy"])
    draw_box(ax, 0.25, 6.55, 4.65, 0.95,
             "1.ª Ola (1943–1969): Fundamentos monocapa\nMcCulloch-Pitts (1943) → Perceptrón (1958)\nLímite: XOR (Minsky & Papert, 1969)",
             PALETTE["gray_light"], PALETTE["gray"], fontsize=7.9, bold=False)
    draw_arrow(ax, 4.95, 7.02, 5.55, 7.02, color=PALETTE["navy"], lw=1.8)
    draw_box(ax, 5.6, 6.55, 4.75, 0.95,
             "2.ª Ola (años 80): Conexionismo PDP\nMLP + Backpropagation (Rumelhart et al., 1986)\nAprende representaciones internas distribuidas",
             PALETTE["sky"], PALETTE["blue"], fontsize=7.9, bold=False)
    draw_arrow(ax, 10.4, 7.02, 11.0, 7.02, color=PALETTE["navy"], lw=1.8)
    draw_box(ax, 11.05, 6.55, 4.7, 0.95,
             "3.ª Ola (2006–hoy): Deep Learning\nGPUs + Big Data + aprendizaje end-to-end\nCNN · Transformers · Modelos Generativos",
             PALETTE["green_light"], PALETTE["green"], fontsize=7.9, bold=False)

    # Downward connector from timeline to 4 blocks
    draw_arrow(ax, 8.0, 6.5, 8.0, 5.98, color=PALETTE["navy"], lw=2.0)

    # 4 Block Columns
    blocks = [
        (
            0.25,
            PALETTE["sky"],
            PALETTE["blue"],
            "BLOQUE 1 · FUNDAMENTOS\n(Módulos 01–04 + Artículos)",
            [
                ("01 · Historia, Biología y MLP", "M-P → Perceptrón → XOR\nMLP y Backpropagation"),
                ("02 · Activaciones", "Sigmoide, Tanh, ReLU, ELU,\nSwish, GELU, SELU, Softmax"),
                ("03 · Optimización e Inic.", "GD/SGD/MB, Momentum, NAG,\nAdaGrad, RMSprop, Adam, He"),
                ("04 · Regularización y BN", "L1/L2, Dropout, Early Stop,\nData Aug., Batch Normalization"),
            ],
            "Motor común para\ntodo el Deep Learning",
        ),
        (
            4.2,
            PALETTE["teal_light"],
            PALETTE["teal"],
            "BLOQUE 2 · VISIÓN (CNN)\n(Módulos 05–07)",
            [
                ("05 · Redes Convolutivas", "Campos receptivos locales,\npesos compartidos, Pooling"),
                ("06 · Arquitecturas CNN", "LeNet-5 → VGG-16 (3×3)\n→ ResNet (atajos residuales)"),
                ("07 · Transfer Learning", "Feature Extraction (congelar)\nvs. Fine-Tuning (reajustar)"),
            ],
            "Datos espaciales (2D)\njerarquía de rasgos",
        ),
        (
            8.15,
            PALETTE["amber_light"],
            PALETTE["amber"],
            "BLOQUE 3 · SECUENCIAS / PLN\n(Módulos 08–10)",
            [
                ("08 · Embeddings y LM", "One-Hot → N-gramas →\nWord2Vec (SGNS), GloVe, ELMo"),
                ("09 · RNN, LSTM, GRU", "Despliegue BPTT, memoria\nlarga (celda cₜ), Bi-LSTM"),
                ("10 · Transformers y LLMs", "Self-Attention (Q,K,V), RoPE,\nPre-Norm, BERT / GPT / T5"),
            ],
            "Datos secuenciales\nparalelismo y contexto",
        ),
        (
            12.1,
            PALETTE["purple_light"],
            PALETTE["purple"],
            "BLOQUE 4 · GENERATIVOS\n(Módulos 11–14)",
            [
                ("11 · Fundamentos y KL", "Discriminativo p(Y|X) vs.\nGenerativo p(X,Y) y D_KL"),
                ("12 · Autoencoders y VAE", "AE (compresión) → VAE\n(ELBO + reparametrización)"),
                ("13 · GAN y ConvTransp.", "Juego Minimax G vs. D,\nNash, colapso de modos"),
                ("14 · Difusión y LDM", "DDPM (ruido + U-Net) →\nStable Diffusion (esp. latente)"),
            ],
            "Crear datos nuevos\nmodelando p(X)",
        ),
    ]

    col_w = 3.65
    for idx, (x0, fc, ec, header, items, footer) in enumerate(blocks):
        # Outer column frame
        frame = patches.FancyBboxPatch(
            (x0, 0.85), col_w, 5.05,
            boxstyle="round,pad=0.04,rounding_size=0.14",
            facecolor="#FAFBFC", edgecolor=ec, lw=1.6, zorder=1
        )
        ax.add_patch(frame)
        # Header box
        draw_box(ax, x0 + 0.08, 5.10, col_w - 0.16, 0.72, header, fc, ec, PALETTE["navy"], fontsize=8.0, bold=True, zorder=3)
        # Module cards inside
        n_items = len(items)
        top_y = 4.92
        bot_y = 1.62
        slot_h = (top_y - bot_y) / n_items
        for j, (mtitle, mdesc) in enumerate(items):
            cy = top_y - (j + 1) * slot_h + 0.06
            ch = slot_h - 0.12
            draw_box(ax, x0 + 0.12, cy, col_w - 0.24, ch, f"{mtitle}\n{mdesc}", PALETTE["white"], PALETTE["border"], PALETTE["gray_dark"], fontsize=7.25, bold=False, lw=1.0, zorder=3)
        # Footer pill
        draw_box(ax, x0 + 0.15, 0.96, col_w - 0.30, 0.54, footer, fc, ec, PALETTE["navy"], fontsize=7.5, bold=True, lw=1.0, zorder=3)
        # Horizontal bridge arrow to next block
        if idx < 3:
            draw_arrow(ax, x0 + col_w + 0.03, 3.4, x0 + col_w + 0.27, 3.4, color=PALETTE["navy"], lw=1.8)

    # Bottom transversal bar showing key cross-block dependencies
    draw_box(
        ax, 0.25, 0.04, 15.5, 0.64,
        "Puentes transversales clave para el examen:   ResNet (atajos) → Transformers (Add & Norm) y U-Net (skip connections)\n"
        "CNN / ConvTranspose2d → DCGAN y U-Net   |   Cross-Attention (Bloque 3) → Difusión Latente / Stable Diffusion (Bloque 4)",
        PALETTE["gray_light"], PALETTE["navy"], PALETTE["navy"], fontsize=7.8, bold=True, lw=1.1,
    )

    fig.tight_layout()
    save_fig(fig, "00_mapa_global_aa2.png")


def fig_01_evolucion_y_xor():
    apply_style()
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2))
    fig.suptitle("Evolución del modelo neuronal y problema de separabilidad lineal (XOR)", fontsize=13, fontweight="bold", color=PALETTE["navy"], y=1.03)

    # Panel 1: McCulloch-Pitts vs Rosenblatt
    ax = axes[0]
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 8)
    ax.axis("off")
    ax.set_title("1. Neurona M-P (1943) vs. Perceptrón (1958)", color=PALETTE["navy"], pad=6)

    # M-P top half
    ax.text(0.2, 7.3, "McCulloch-Pitts (binaria, sin pesos aprendibles)", fontsize=8.5, fontweight="bold", color=PALETTE["blue"])
    for idx, (label, y, col) in enumerate([("x₁ ∈ {0,1}", 6.5, PALETTE["blue"]), ("x₂ ∈ {0,1}", 5.6, PALETTE["blue"]), ("Inhib. (veto)", 4.7, PALETTE["red"])]):
        ax.text(0.3, y, label, fontsize=8, va="center", color=col, fontweight="bold" if idx == 2 else "normal")
        draw_arrow(ax, 2.5, y, 4.3, 5.6, color=col, lw=1.3, ls="--" if idx == 2 else "-")
    draw_box(ax, 4.35, 4.9, 1.8, 1.4, "g = Σxᵢ\n≥ θ ?", PALETTE["sky"], PALETTE["blue"], fontsize=8.5, bold=True)
    draw_arrow(ax, 6.2, 5.6, 7.6, 5.6, color=PALETTE["navy"])
    draw_box(ax, 7.65, 5.1, 1.8, 1.0, "y ∈ {0,1}", PALETTE["gray_light"], PALETTE["gray"], fontsize=8.5, bold=True)

    # Separator
    ax.plot([0.2, 9.6], [3.95, 3.95], color=PALETTE["border"], ls=":", lw=1.2)

    # Perceptron bottom half
    ax.text(0.2, 3.4, "Perceptrón (entradas reales, pesos wᵢ y sesgo b)", fontsize=8.5, fontweight="bold", color=PALETTE["teal"])
    for label, y, wlbl in [("x₁ ∈ ℝ", 2.6, "w₁"), ("x₂ ∈ ℝ", 1.7, "w₂"), ("1 (sesgo)", 0.8, "w₀")]:
        ax.text(0.2, y, label, fontsize=7.8, va="center", color=PALETTE["gray_dark"])
        draw_arrow(ax, 1.95, y, 3.85, 1.7, color=PALETTE["teal"], lw=1.3)
        ax.text(2.8, (y + 1.7) / 2 + 0.14, wlbl, fontsize=7.5, color=PALETTE["teal"], fontweight="bold")
    draw_box(ax, 3.9, 0.95, 2.55, 1.5, "v = wᵀx + b\nφ(v) = sgn(v)", PALETTE["teal_light"], PALETTE["teal"], fontsize=7.8, bold=True)
    draw_arrow(ax, 6.5, 1.7, 7.25, 1.7, color=PALETTE["teal"])
    draw_box(ax, 7.3, 1.15, 2.35, 1.1, "o ∈ {-1, +1}", PALETTE["green_light"], PALETTE["green"], fontsize=8.0, bold=True)

    # Panel 2: AND/OR separable vs XOR no separable
    ax = axes[1]
    ax.set_title("2. XOR: no separable linealmente (1 capa)", color=PALETTE["navy"], pad=6)
    ax.set_xlim(-0.35, 1.35)
    ax.set_ylim(-0.35, 1.35)
    ax.set_xlabel("$x_1$")
    ax.set_ylabel("$x_2$")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    # Points XOR
    ax.scatter([0, 1], [0, 1], s=140, color=PALETTE["red"], edgecolor="white", linewidth=1.5, zorder=5, label="Clase 0 (XOR=0)")
    ax.scatter([0, 1], [1, 0], s=140, color=PALETTE["blue"], marker="s", edgecolor="white", linewidth=1.5, zorder=5, label="Clase 1 (XOR=1)")
    xs = np.linspace(-0.3, 1.3, 100)
    ax.plot(xs, 0.5 - 0.15 * (xs - 0.5), color=PALETTE["amber"], ls="--", lw=1.8, label="Ninguna recta separa")
    ax.text(0.5, 0.15, "Imposible con\n1 solo hiperplano", ha="center", fontsize=8.5, color=PALETTE["red"],
            bbox=dict(boxstyle="round,pad=0.3", facecolor=PALETTE["red_light"], edgecolor=PALETTE["red"], lw=0.8))
    ax.legend(loc="upper center", fontsize=7.5, framealpha=0.95)

    # Panel 3: XOR resuelto por MLP (1 capa oculta = 2 hiperplanos)
    ax = axes[2]
    ax.set_title("3. XOR resuelto por MLP (2 capas de pesos)", color=PALETTE["navy"], pad=6)
    ax.set_xlim(-0.35, 1.35)
    ax.set_ylim(-0.35, 1.35)
    ax.set_xlabel("$x_1$")
    ax.set_ylabel("$x_2$")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    xx, yy = np.meshgrid(np.linspace(-0.35, 1.35, 250), np.linspace(-0.35, 1.35, 250))
    # Region between x1 + x2 = 0.5 and x1 + x2 = 1.5
    band = ((xx + yy >= 0.5) & (xx + yy <= 1.5)).astype(float)
    ax.contourf(xx, yy, band, levels=[-0.1, 0.5, 1.1], colors=[PALETTE["red_light"], PALETTE["sky"]], alpha=0.75)
    xs = np.linspace(-0.35, 1.35, 100)
    ax.plot(xs, 0.5 - xs, color=PALETTE["navy"], lw=1.7, ls="-", label="Hiperplano 1 (OR)")
    ax.plot(xs, 1.5 - xs, color=PALETTE["teal"], lw=1.7, ls="-", label="Hiperplano 2 (NAND)")
    ax.scatter([0, 1], [0, 1], s=140, color=PALETTE["red"], edgecolor="white", linewidth=1.5, zorder=5)
    ax.scatter([0, 1], [1, 0], s=140, color=PALETTE["blue"], marker="s", edgecolor="white", linewidth=1.5, zorder=5)
    ax.text(0.5, 0.5, "Región\nXOR = 1", ha="center", va="center", fontsize=9, fontweight="bold", color=PALETTE["navy"])
    ax.legend(loc="upper right", fontsize=7.5, framealpha=0.95)

    fig.tight_layout()
    save_fig(fig, "01_evolucion_neuronas_y_xor.png")


def fig_01_mlp_backprop():
    apply_style()
    fig, ax = plt.subplots(figsize=(11.5, 4.6))
    ax.set_xlim(0, 14)
    ax.set_ylim(-0.75, 7.3)
    ax.axis("off")
    ax.set_title("Perceptrón Multicapa (MLP): propagación hacia adelante (Forward) y Backpropagation", fontsize=12.5, fontweight="bold", color=PALETTE["navy"], pad=10)

    layers = [
        ("Entrada\n$h^{(0)} = x$", 1.3, [5.3, 3.6, 1.9], PALETTE["gray_light"], PALETTE["gray"], ["$x_1$", "$x_2$", "$x_n$"]),
        ("Oculta 1\n$h^{(1)} = g(v^{(1)})$", 4.6, [5.8, 4.3, 2.8, 1.3], PALETTE["sky"], PALETTE["blue"], ["$h_1^{(1)}$", "$h_2^{(1)}$", "$h_3^{(1)}$", "$h_{m_1}^{(1)}$"]),
        ("Oculta 2\n$h^{(2)} = g(v^{(2)})$", 7.9, [5.2, 3.6, 2.0], PALETTE["teal_light"], PALETTE["teal"], ["$h_1^{(2)}$", "$h_2^{(2)}$", "$h_{m_2}^{(2)}$"]),
        ("Salida\n$o = g(v^{(3)})$", 11.1, [4.6, 2.6], PALETTE["green_light"], PALETTE["green"], ["$o_1$", "$o_c$"]),
    ]

    # Connections
    for li in range(len(layers) - 1):
        x1 = layers[li][1]
        ys1 = layers[li][2]
        x2 = layers[li + 1][1]
        ys2 = layers[li + 1][2]
        for y1 in ys1:
            for y2 in ys2:
                ax.plot([x1 + 0.42, x2 - 0.42], [y1, y2], color="#CBD5E1", lw=0.9, zorder=1)

    # Weight labels
    for xmid, wtxt in [(2.95, "$W^{(1)}$"), (6.25, "$W^{(2)}$"), (9.5, "$W^{(3)}$")]:
        ax.text(xmid, 6.25, wtxt, ha="center", fontsize=10, fontweight="bold", color=PALETTE["navy"])

    # Nodes
    for title, x, ys, fc, ec, lbls in layers:
        ax.text(x, 6.75, title, ha="center", va="center", fontsize=9, fontweight="bold", color=PALETTE["navy"])
        for y, lbl in zip(ys, lbls):
            circ = patches.Circle((x, y), 0.42, facecolor=fc, edgecolor=ec, lw=1.6, zorder=3)
            ax.add_patch(circ)
            ax.text(x, y, lbl, ha="center", va="center", fontsize=9, fontweight="bold", color=PALETTE["gray_dark"], zorder=4)

    # Loss box
    draw_box(ax, 12.2, 2.9, 1.55, 1.4, "Coste\n$J(o, y)$\nMSE / CE", PALETTE["amber_light"], PALETTE["amber"], fontsize=8.8, bold=True)
    draw_arrow(ax, 11.55, 4.4, 12.2, 3.85, color=PALETTE["green"], lw=1.5)
    draw_arrow(ax, 11.55, 2.8, 12.2, 3.35, color=PALETTE["green"], lw=1.5)

    # Forward arrow banner
    draw_arrow(ax, 1.4, 0.35, 11.4, 0.35, color=PALETTE["blue"], lw=2.2)
    ax.text(6.4, 0.56, "FORWARD:  $v^{(c)} = W^{(c)T} h^{(c-1)} + b^{(c)}, \\quad h^{(c)} = g(v^{(c)})$", ha="center", fontsize=9.0, fontweight="bold", color=PALETTE["blue"])

    # Backward arrow banner
    draw_arrow(ax, 12.8, -0.18, 2.2, -0.18, color=PALETTE["red"], lw=2.2, ls="--")
    ax.text(7.5, -0.58, "BACKPROPAGATION (Regla de la cadena):  $\\delta^{(c)} = (W^{(c+1)}\\delta^{(c+1)}) \\odot g'(v^{(c)}), \\quad \\Delta W^{(c)} = -\\rho \\, \\frac{\\partial J}{\\partial W^{(c)}}$",
            ha="center", fontsize=8.7, fontweight="bold", color=PALETTE["red"])

    fig.tight_layout()
    save_fig(fig, "01_mlp_backprop.png")


def fig_02_activaciones():
    apply_style()
    x = np.linspace(-5, 5, 600)

    sigmoid = 1 / (1 + np.exp(-x))
    dsigmoid = sigmoid * (1 - sigmoid)

    tanh = np.tanh(x)
    dtanh = 1 - tanh ** 2

    relu = np.maximum(0, x)
    drelu = (x >= 0).astype(float)

    alpha_lr = 0.1
    lrelu = np.where(x >= 0, x, alpha_lr * x)
    dlrelu = np.where(x >= 0, 1.0, alpha_lr)

    alpha_elu = 1.0
    elu = np.where(x >= 0, x, alpha_elu * (np.exp(x) - 1))
    delu = np.where(x >= 0, 1.0, elu + alpha_elu)

    swish = x * sigmoid
    dswish = swish + sigmoid * (1 - swish)

    phi = 0.5 * (1 + erf(x / np.sqrt(2)))
    pdf = np.exp(-0.5 * x ** 2) / np.sqrt(2 * np.pi)
    gelu = x * phi
    dgelu = phi + x * pdf

    lam_s, alp_s = 1.0507, 1.6733
    selu = lam_s * np.where(x >= 0, x, alp_s * (np.exp(x) - 1))
    dselu = lam_s * np.where(x >= 0, 1.0, alp_s * np.exp(x))

    funcs = [
        ("Sigmoide (rango (0,1))", sigmoid, dsigmoid, (-0.2, 1.25), "Saturación → Vanishing"),
        ("Tanh (centrada en 0)", tanh, dtanh, (-1.25, 1.25), "Máx f'(0) = 1 (vs 0.25 sigm.)"),
        ("ReLU: max(0, x)", relu, drelu, (-0.5, 5.0), "f'(x)=0 si x<0 (Dying ReLU)"),
        ("Leaky ReLU (α=0.1)", lrelu, dlrelu, (-0.8, 5.0), "Evita gradiente nulo"),
        ("ELU (α=1.0)", elu, delu, (-1.4, 5.0), "Suave y media ≈ 0"),
        ("Swish: x·σ(x)", swish, dswish, (-0.8, 5.0), "No monótona, redes >40 capas"),
        ("GELU: x·Φ(x)", gelu, dgelu, (-0.8, 5.0), "Estándar en BERT / GPT"),
        ("SELU (autonormalizante)", selu, dselu, (-2.1, 5.2), "Pendiente >1 en x>0"),
    ]

    fig, axes = plt.subplots(2, 4, figsize=(14.5, 6.6))
    fig.suptitle("Funciones de Activación y sus Derivadas Exactas (f(x) continua, f'(x) discontinua)", fontsize=13.5, fontweight="bold", color=PALETTE["navy"], y=1.01)

    for ax, (title, y, dy, ylim, note) in zip(axes.flat, funcs):
        ax.axhline(0, color=PALETTE["gray_mid"], lw=0.8)
        ax.axvline(0, color=PALETTE["gray_mid"], lw=0.8)
        ax.plot(x, y, color=PALETTE["blue"], lw=2.2, label="$f(x)$")
        ax.plot(x, dy, color=PALETTE["red"], lw=1.7, ls="--", label="$f'(x)$")
        ax.set_title(title, fontsize=10.2, color=PALETTE["navy"])
        ax.set_ylim(*ylim)
        ax.set_xlim(-5, 5)
        ax.text(0.04, 0.06, note, transform=ax.transAxes, fontsize=7.8, color=PALETTE["gray"],
                bbox=dict(boxstyle="round,pad=0.22", facecolor=PALETTE["gray_light"], edgecolor="none", alpha=0.9))
        ax.legend(loc="upper left", fontsize=8, framealpha=0.85)

    fig.tight_layout()
    save_fig(fig, "02_activaciones_y_derivadas.png")


def fig_03_optimizadores_y_silla():
    apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.9))
    fig.suptitle("Optimización: trayectorias en valles alargados y puntos de silla", fontsize=13, fontweight="bold", color=PALETTE["navy"], y=1.02)

    # Panel 1: Simulated trajectories on f(x, y) = 0.1 x^2 + 2.0 y^2
    ax = axes[0]
    ax.set_title("1. Convergencia en valle mal condicionado $J(\\theta_1,\\theta_2)=0.1\\theta_1^2 + 2\\theta_2^2$", color=PALETTE["navy"])
    gx = np.linspace(-4.5, 4.5, 200)
    gy = np.linspace(-2.2, 2.2, 200)
    XX, YY = np.meshgrid(gx, gy)
    ZZ = 0.1 * XX ** 2 + 2.0 * YY ** 2
    ax.contour(XX, YY, ZZ, levels=np.geomspace(0.05, 8.0, 14), colors="#CBD5E1", linewidths=0.9)

    def grad(p):
        return np.array([0.2 * p[0], 4.0 * p[1]])

    p0 = np.array([-4.0, 1.5])
    steps = 32

    # GD (oscilaciones verticales)
    p = p0.copy()
    path_gd = [p.copy()]
    for _ in range(steps):
        p = p - 0.43 * grad(p)
        path_gd.append(p.copy())
    path_gd = np.array(path_gd)

    # Momentum
    p = p0.copy()
    v = np.zeros(2)
    path_mom = [p.copy()]
    for _ in range(steps):
        v = 0.72 * v + 0.18 * grad(p)
        p = p - v
        path_mom.append(p.copy())
    path_mom = np.array(path_mom)

    # NAG
    p = p0.copy()
    v = np.zeros(2)
    path_nag = [p.copy()]
    for _ in range(steps):
        v = 0.72 * v + 0.18 * grad(p - 0.72 * v)
        p = p - v
        path_nag.append(p.copy())
    path_nag = np.array(path_nag)

    # Adam
    p = p0.copy()
    m = np.zeros(2)
    v2 = np.zeros(2)
    path_adam = [p.copy()]
    for t in range(1, steps + 1):
        g = grad(p)
        m = 0.85 * m + 0.15 * g
        v2 = 0.99 * v2 + 0.01 * (g ** 2)
        mh = m / (1 - 0.85 ** t)
        vh = v2 / (1 - 0.99 ** t)
        p = p - 0.35 * mh / (np.sqrt(vh) + 1e-8)
        path_adam.append(p.copy())
    path_adam = np.array(path_adam)

    ax.plot(path_gd[:, 0], path_gd[:, 1], "o-", ms=3, lw=1.4, color=PALETTE["red"], alpha=0.8, label="GD/SGD (zig-zag)")
    ax.plot(path_mom[:, 0], path_mom[:, 1], "s-", ms=3, lw=1.8, color=PALETTE["amber"], label="SGD + Momentum")
    ax.plot(path_nag[:, 0], path_nag[:, 1], "^-", ms=3, lw=1.8, color=PALETTE["teal"], label="Nesterov (NAG)")
    ax.plot(path_adam[:, 0], path_adam[:, 1], "d-", ms=3.5, lw=2.2, color=PALETTE["blue"], label="Adam")
    ax.scatter([0], [0], s=140, marker="*", color=PALETTE["green"], zorder=10, label="Mínimo global")
    ax.set_xlim(-4.3, 1.5)
    ax.set_ylim(-1.8, 1.8)
    ax.set_xlabel("$\\theta_1$ (curvatura baja)")
    ax.set_ylabel("$\\theta_2$ (curvatura alta)")
    ax.legend(loc="lower right", fontsize=8.3, framealpha=0.95)

    # Panel 2: Saddle point z = x^2 - y^2
    ax = axes[1]
    ax.set_title("2. Punto de silla $J(\\theta_1,\\theta_2) = \\theta_1^2 - \\theta_2^2$ (gradiente = 0)", color=PALETTE["navy"])
    xs = np.linspace(-2.2, 2.2, 200)
    ys = np.linspace(-2.2, 2.2, 200)
    X, Y = np.meshgrid(xs, ys)
    Z = X ** 2 - Y ** 2
    cs = ax.contourf(X, Y, Z, levels=22, cmap="RdBu_r", alpha=0.65)
    ax.contour(X, Y, Z, levels=12, colors=PALETTE["gray"], linewidths=0.5, alpha=0.5)
    # Gradient field (-grad J = (-2x, 2y))
    qx, qy = np.meshgrid(np.linspace(-1.8, 1.8, 9), np.linspace(-1.8, 1.8, 9))
    ax.quiver(qx, qy, -2 * qx, 2 * qy, color=PALETTE["gray_dark"], alpha=0.55, scale=42)
    # SGD stalled path along y≈0
    ax.plot([-2.0, -0.05], [0.02, 0.02], "o-", color=PALETTE["red"], lw=2.2, ms=4, label="SGD atrapado si $\\theta_2 \\approx 0$")
    # Adaptive / momentum escape
    t_esc = np.linspace(0, 1, 25)
    ex = -2.0 * (1 - t_esc) ** 1.6
    ey = 0.06 * np.exp(3.4 * t_esc)
    mask = ey <= 2.0
    ax.plot(ex[mask], ey[mask], "s-", color=PALETTE["green"], lw=2.2, ms=4, label="Escape rápido (Momentum / Adam)")
    ax.scatter([0], [0], s=130, color="yellow", edgecolor="black", lw=1.4, zorder=10, label="Punto de silla (0,0)")
    ax.set_xlim(-2.1, 2.1)
    ax.set_ylim(-2.1, 2.1)
    ax.set_xlabel("$\\theta_1$ (mínimo en esta dirección)")
    ax.set_ylabel("$\\theta_2$ (máximo en esta dirección)")
    ax.legend(loc="lower right", fontsize=8.2, framealpha=0.95)

    fig.tight_layout()
    save_fig(fig, "03_optimizadores_y_silla.png")


def fig_04_sesgo_varianza_y_early_stopping():
    apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.4))
    fig.suptitle("Diagnóstico de generalización: Compromiso Sesgo–Varianza y Early Stopping", fontsize=13, fontweight="bold", color=PALETTE["navy"], y=1.02)

    # Panel 1: Bias-Variance Trade-off
    ax = axes[0]
    ax.set_title("1. Compromiso Sesgo–Varianza", color=PALETTE["navy"])
    c = np.linspace(0.5, 10, 200)
    bias2 = 3.2 * np.exp(-0.55 * c) + 0.12
    var = 0.03 * np.exp(0.45 * c)
    total = bias2 + var + 0.25
    opt_idx = np.argmin(total)

    ax.plot(c, bias2, color=PALETTE["blue"], lw=2, ls="--", label="Sesgo² (Bias²)")
    ax.plot(c, var, color=PALETTE["amber"], lw=2, ls="-.", label="Varianza (Variance)")
    ax.plot(c, total, color=PALETTE["red"], lw=2.5, label="Error total de generalización")
    ax.axvline(c[opt_idx], color=PALETTE["green"], lw=1.8, ls=":")
    ax.scatter([c[opt_idx]], [total[opt_idx]], s=90, color=PALETTE["green"], zorder=6)
    ax.text(1.7, 3.0, "Subajuste\n(Underfitting)\nAlto sesgo", ha="center", fontsize=8.5, color=PALETTE["blue"],
            bbox=dict(boxstyle="round,pad=0.25", facecolor=PALETTE["sky"], edgecolor=PALETTE["blue"], lw=0.7))
    ax.text(8.5, 3.0, "Sobreajuste\n(Overfitting)\nAlta varianza", ha="center", fontsize=8.5, color=PALETTE["red"],
            bbox=dict(boxstyle="round,pad=0.25", facecolor=PALETTE["red_light"], edgecolor=PALETTE["red"], lw=0.7))
    ax.text(c[opt_idx], 0.22, "Óptimo", ha="center", fontsize=8.5, fontweight="bold", color=PALETTE["green"])
    ax.set_xlabel("Complejidad / capacidad del modelo")
    ax.set_ylabel("Error")
    ax.set_ylim(0, 4.0)
    ax.legend(loc="upper center", fontsize=8.2, framealpha=0.95)

    # Panel 2: Early Stopping with patience
    ax = axes[1]
    ax.set_title("2. Detención anticipada (Early Stopping) y Paciencia", color=PALETTE["navy"])
    ep = np.arange(1, 51)
    tr = 1.45 * np.exp(-0.085 * ep) + 0.08
    val = 1.48 * np.exp(-0.095 * ep) + 0.16 + 0.00055 * np.maximum(0, ep - 22) ** 2
    best_ep = int(ep[np.argmin(val)])
    patience = 6
    stop_ep = best_ep + patience

    ax.plot(ep, tr, color=PALETTE["blue"], lw=2.2, label="Error de entrenamiento (Train)")
    ax.plot(ep, val, color=PALETTE["red"], lw=2.2, label="Error de validación (Val)")
    ax.axvspan(best_ep, stop_ep, color=PALETTE["amber_light"], alpha=0.7, label=f"Ventana de paciencia (p = {patience})")
    ax.axvline(best_ep, color=PALETTE["green"], lw=1.8, ls="--")
    ax.axvline(stop_ep, color=PALETTE["amber"], lw=1.8, ls="--")
    ax.scatter([best_ep], [val[best_ep - 1]], s=90, color=PALETTE["green"], zorder=6)
    ax.annotate("Mejor modelo\n(se guardan pesos)", xy=(best_ep, val[best_ep - 1]), xytext=(best_ep - 14, 0.92),
                arrowprops=dict(arrowstyle="->", color=PALETTE["green"], lw=1.3), fontsize=8.5, fontweight="bold", color=PALETTE["green"])
    ax.annotate("Parada\n(tras p épocas\nsin mejora)", xy=(stop_ep, val[stop_ep - 1]), xytext=(stop_ep + 3, 0.95),
                arrowprops=dict(arrowstyle="->", color=PALETTE["amber"], lw=1.3), fontsize=8.5, fontweight="bold", color=PALETTE["amber"])
    ax.set_xlabel("Épocas (Epochs)")
    ax.set_ylabel("Pérdida (Loss)")
    ax.set_ylim(0, 1.55)
    ax.legend(loc="upper right", fontsize=8.0, framealpha=0.95)

    fig.tight_layout()
    save_fig(fig, "04_sesgo_varianza_y_early_stopping.png")


def fig_04_dropout_y_batchnorm():
    apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.6))
    fig.suptitle("Regularización en Deep Learning: Dropout y Batch Normalization", fontsize=13, fontweight="bold", color=PALETTE["navy"], y=1.02)

    # Panel 1: Dropout
    ax = axes[0]
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 7)
    ax.axis("off")
    ax.set_title("1. Dropout: subred activa por iteración (rompe co-adaptación)", color=PALETTE["navy"])

    xs = [1.5, 4.5, 7.5]
    ys_all = [[5.7, 4.35, 3.0, 1.65], [5.85, 4.6, 3.35, 2.1], [4.75, 2.85]]
    dropped = {(0, 2), (1, 1), (1, 3)}

    for li in range(2):
        for i, y1 in enumerate(ys_all[li]):
            for j, y2 in enumerate(ys_all[li + 1]):
                if (li, i) in dropped or (li + 1, j) in dropped:
                    ax.plot([xs[li], xs[li + 1]], [y1, y2], color="#E5E7EB", lw=0.7, ls=":", zorder=1)
                else:
                    ax.plot([xs[li], xs[li + 1]], [y1, y2], color=PALETTE["blue"], lw=1.2, alpha=0.8, zorder=2)

    for li, ys in enumerate(ys_all):
        for i, y in enumerate(ys):
            if (li, i) in dropped:
                c = patches.Circle((xs[li], y), 0.36, facecolor=PALETTE["red_light"], edgecolor=PALETTE["red"], lw=1.4, ls="--", zorder=3)
                ax.add_patch(c)
                ax.text(xs[li], y, "✕", ha="center", va="center", fontsize=11, color=PALETTE["red"], fontweight="bold", zorder=4)
            else:
                c = patches.Circle((xs[li], y), 0.36, facecolor=PALETTE["sky"], edgecolor=PALETTE["blue"], lw=1.5, zorder=3)
                ax.add_patch(c)
    ax.text(1.5, 6.45, "Entrada", ha="center", fontsize=9, fontweight="bold", color=PALETTE["navy"])
    ax.text(4.5, 6.45, "Oculta (prob. p)", ha="center", fontsize=9, fontweight="bold", color=PALETTE["navy"])
    ax.text(7.5, 6.45, "Salida", ha="center", fontsize=9, fontweight="bold", color=PALETTE["navy"])
    draw_box(ax, 0.4, 0.05, 9.2, 0.85,
             "Entrenamiento: anula neuronas con prob. p (Inverted Dropout escala activas × 1/(1-p))\n"
             "Inferencia: todas las neuronas activas (actúa como ensemble implícito)",
             PALETTE["gray_light"], PALETTE["border"], fontsize=8.0)

    # Panel 2: Batch Normalization flow
    ax = axes[1]
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 7)
    ax.axis("off")
    ax.set_title("2. Batch Normalization: Entrenamiento vs. Inferencia", color=PALETTE["navy"])

    draw_box(ax, 0.2, 4.3, 1.95, 1.65, "Mini-lote $B$\n$x_1^{(k)},\\dots,x_m^{(k)}$\n(tamaño $m$)", PALETTE["gray_light"], PALETTE["gray"], fontsize=8.0, bold=True)
    draw_arrow(ax, 2.2, 5.12, 2.65, 5.12, color=PALETTE["navy"])
    draw_box(ax, 2.7, 4.15, 2.45, 1.95, "", PALETTE["sky"], PALETTE["blue"], fontsize=7.6)
    ax.text(3.92, 5.75, "Estadísticos del lote", ha="center", va="center", fontsize=8.0, fontweight="bold", color=PALETTE["navy"], zorder=5)
    ax.text(3.92, 5.2, "$\\mu_B^{(k)} = \\frac{1}{m}\\sum x_i^{(k)}$", ha="center", va="center", fontsize=8.0, zorder=5)
    ax.text(3.92, 4.55, "$(\\sigma_B^{(k)})^2 = \\frac{1}{m}\\sum(x_i-\\mu_B)^2$", ha="center", va="center", fontsize=7.7, zorder=5)
    draw_arrow(ax, 5.2, 5.12, 5.6, 5.12, color=PALETTE["navy"])
    draw_box(ax, 5.65, 4.25, 2.1, 1.75, "", PALETTE["teal_light"], PALETTE["teal"], fontsize=7.8)
    ax.text(6.7, 5.62, "Normalizar", ha="center", va="center", fontsize=8.1, fontweight="bold", color=PALETTE["navy"], zorder=5)
    ax.text(6.7, 4.82, "$\\hat{x}_i^{(k)} = \\frac{x_i - \\mu_B}{\\sqrt{\\sigma_B^2 + \\epsilon}}$", ha="center", va="center", fontsize=8.3, zorder=5)
    draw_arrow(ax, 7.8, 5.12, 8.15, 5.12, color=PALETTE["navy"])
    draw_box(ax, 8.2, 4.25, 1.65, 1.75, "Escala y\ndesplaz.\n$y_i = \\gamma \\hat{x}_i + \\beta$", PALETTE["green_light"], PALETTE["green"], fontsize=7.9, bold=True)

    ax.text(5.0, 6.48, "ENTRENAMIENTO (parámetros aprendibles γ, β restauran capacidad representativa)", ha="center", fontsize=8.1, fontweight="bold", color=PALETTE["blue"])

    # Inference box below (clean separate lines)
    draw_box(ax, 0.2, 0.45, 9.65, 3.1, "", PALETTE["amber_light"], PALETTE["amber"], fontsize=8.0)
    ax.text(5.02, 3.18, "INFERENCIA (determinista, independiente del tamaño del mini-lote):", ha="center", va="center", fontsize=8.3, fontweight="bold", color=PALETTE["navy"], zorder=5)
    ax.text(5.02, 2.52, "• Estadísticas poblacionales fijas:   $E[x^{(k)}] = E_B[\\mu_B^{(k)}], \\quad \\mathrm{Var}[x^{(k)}] = \\frac{m}{m-1} E_B[(\\sigma_B^{(k)})^2]$", ha="center", va="center", fontsize=8.0, zorder=5)
    ax.text(5.02, 1.68, "• Transformación lineal fija:   $y^{(k)} = \\gamma^{(k)} \\frac{x^{(k)} - E[x^{(k)}]}{\\sqrt{\\mathrm{Var}[x^{(k)}] + \\epsilon}} + \\beta^{(k)}$", ha="center", va="center", fontsize=8.2, zorder=5)
    ax.text(5.02, 0.85, "• Ventajas: mitiga Internal Covariate Shift, permite LR mayores, acelera convergencia y regulariza.", ha="center", va="center", fontsize=7.9, color=PALETTE["gray_dark"], zorder=5)

    fig.tight_layout()
    save_fig(fig, "04_dropout_y_batchnorm.png")


if __name__ == "__main__":
    fig_00_mapa_global_aa2()
    fig_01_evolucion_y_xor()
    fig_01_mlp_backprop()
    fig_02_activaciones()
    fig_03_optimizadores_y_silla()
    fig_04_sesgo_varianza_y_early_stopping()
    fig_04_dropout_y_batchnorm()
    print("Bloque 1: 7 figuras generadas (incluyendo mapa global).")
