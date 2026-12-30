"""Genera las figuras del Bloque 3 (Word Embeddings, RNN/LSTM/GRU/Bi-LSTM y Transformers)."""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches

from _fig_style import PALETTE, apply_style, draw_box, draw_arrow, save_fig


def fig_08_word2vec_sgns():
    apply_style()
    fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.6), gridspec_kw={"width_ratios": [1.05, 1.2, 0.95]})
    fig.suptitle("Word Embeddings: Word2Vec (CBOW vs. Skip-gram), Negative Sampling y Analogías Semánticas", fontsize=12.8, fontweight="bold", color=PALETTE["navy"], y=1.02)

    # Panel 1: CBOW vs Skip-gram
    ax = axes[0]
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 8)
    ax.axis("off")
    ax.set_title("1. Arquitecturas CBOW vs. Skip-gram", color=PALETTE["navy"])

    # CBOW left
    ax.text(2.4, 7.55, "CBOW\n(Contexto → Centro)", ha="center", fontsize=8.5, fontweight="bold", color=PALETTE["blue"])
    for y, lbl in [(6.2, "$w_{t-2}$"), (5.1, "$w_{t-1}$"), (4.0, "$w_{t+1}$"), (2.9, "$w_{t+2}$")]:
        draw_box(ax, 0.4, y - 0.35, 1.35, 0.7, lbl, PALETTE["gray_light"], PALETTE["gray"], fontsize=8.2)
        draw_arrow(ax, 1.8, y, 2.55, 4.55, color=PALETTE["blue"], lw=1.1)
    draw_box(ax, 2.55, 3.8, 1.6, 1.5, "Suma /\nProy.", PALETTE["sky"], PALETTE["blue"], fontsize=8.0, bold=True)
    draw_arrow(ax, 3.35, 3.75, 3.35, 2.0, color=PALETTE["blue"], lw=1.4)
    draw_box(ax, 2.45, 1.1, 1.8, 0.85, "Objetivo\n$w_t$", PALETTE["green_light"], PALETTE["green"], fontsize=8.3, bold=True)

    ax.plot([4.95, 4.95], [0.8, 7.6], color=PALETTE["border"], ls=":")

    # Skip-gram right
    ax.text(7.5, 7.55, "Skip-gram\n(Centro → Contexto)", ha="center", fontsize=8.5, fontweight="bold", color=PALETTE["teal"])
    draw_box(ax, 5.5, 4.15, 1.5, 0.85, "Centro\n$w_t$", PALETTE["green_light"], PALETTE["green"], fontsize=8.3, bold=True)
    draw_arrow(ax, 7.05, 4.57, 7.75, 4.57, color=PALETTE["teal"], lw=1.4)
    draw_box(ax, 7.8, 3.85, 1.55, 1.45, "Oculta\n(Emb. $d$)", PALETTE["teal_light"], PALETTE["teal"], fontsize=7.8, bold=True)
    for y, lbl in [(6.4, "$w_{t-2}$"), (2.5, "$w_{t-1}$"), (1.6, "$w_{t+1}$"), (0.7, "$w_{t+2}$")]:
        draw_box(ax, 7.7, y - 0.3, 1.7, 0.62, lbl, PALETTE["amber_light"], PALETTE["amber"], fontsize=8.0)
    draw_arrow(ax, 8.55, 5.35, 8.55, 6.05, color=PALETTE["teal"], lw=1.2)
    draw_arrow(ax, 8.55, 3.8, 8.55, 2.85, color=PALETTE["teal"], lw=1.2)
    ax.text(6.3, 1.4, "Mejor en\npalabras raras,\nmás costoso", ha="center", fontsize=7.6, color=PALETTE["gray"], style="italic")

    # Panel 2: SGNS step by step
    ax = axes[1]
    ax.set_xlim(0, 11.4)
    ax.set_ylim(0, 8)
    ax.axis("off")
    ax.set_title("2. Skip-gram con Negative Sampling (SGNS)", color=PALETTE["navy"])

    draw_box(ax, 0.15, 5.15, 3.95, 2.1, "Matriz Embedding ($V \\times d$)\nLookup palabra central\nej. 'not' → $v_{\\text{in}}$\n(se conserva al final)", PALETTE["sky"], PALETTE["blue"], fontsize=7.3, bold=True)
    draw_box(ax, 0.15, 1.85, 3.95, 2.65, "Matriz Context ($V \\times d$)\n1 par positivo: ('thou', y=1)\nk negativos: ('aaron', y=0),\n('taco', y=0) → $u_{\\text{out}}$\n(se descarta al final)", PALETTE["amber_light"], PALETTE["amber"], fontsize=7.0)
    draw_arrow(ax, 4.15, 6.1, 4.85, 4.8, color=PALETTE["blue"], lw=1.5)
    draw_arrow(ax, 4.15, 3.2, 4.85, 4.25, color=PALETTE["amber"], lw=1.5)
    draw_box(ax, 4.9, 3.65, 2.2, 1.7, "Producto\nescalar +\nSigmoide\n$\\sigma(v \\cdot u)$", PALETTE["teal_light"], PALETTE["teal"], fontsize=7.6, bold=True)
    draw_arrow(ax, 7.15, 4.5, 7.65, 4.5, color=PALETTE["navy"], lw=1.5)
    draw_box(ax, 7.7, 3.45, 3.55, 2.1, "Clasificación binaria\nError = $y - \\sigma(v\\cdot u)$\nActualiza SOLO las\n1 + k filas implicadas", PALETTE["green_light"], PALETTE["green"], fontsize=7.3, bold=True)
    draw_box(ax, 0.15, 0.22, 11.1, 1.15,
             "Evita el softmax sobre todo V. Ventana pequeña (2–15): palabras intercambiables;\n"
             "ventana grande (15–50+): relación temática; negativos k = 5–20 (o 2–5 en corpus masivos).",
             PALETTE["gray_light"], PALETTE["border"], fontsize=6.9)

    # Panel 3: Semantic analogy vector arithmetic
    ax = axes[2]
    ax.set_title("3. Analogía vectorial (coseno)", color=PALETTE["navy"])
    pts = {"Man": (2.0, 1.0), "Woman": (3.0, 2.0), "King": (5.0, 3.0), "Queen": (6.0, 4.0)}
    offsets = {"Man": (-0.68, 0.18), "Woman": (-0.15, 0.22), "King": (0.14, -0.35), "Queen": (-0.1, 0.2)}
    for name, (px, py) in pts.items():
        col = PALETTE["purple"] if name in {"King", "Queen"} else PALETTE["blue"]
        ax.scatter([px], [py], s=110, color=col, zorder=5)
        ox, oy = offsets[name]
        ax.text(px + ox, py + oy, f"{name}\n[{int(px)},{int(py)}]", fontsize=8.3, fontweight="bold", color=col)

    draw_arrow(ax, 2.0, 1.0, 3.0, 2.0, color=PALETTE["teal"], lw=2.0)
    draw_arrow(ax, 5.0, 3.0, 6.0, 4.0, color=PALETTE["teal"], lw=2.0)
    draw_arrow(ax, 2.0, 1.0, 5.0, 3.0, color=PALETTE["amber"], lw=1.6, ls="--")
    draw_arrow(ax, 3.0, 2.0, 6.0, 4.0, color=PALETTE["amber"], lw=1.6, ls="--")
    ax.text(3.7, 0.55, "King − Man + Woman = Queen\n[5,3] − [2,1] + [3,2] = [6,4]", ha="center", fontsize=8.1, fontweight="bold", color=PALETTE["navy"],
            bbox=dict(boxstyle="round,pad=0.25", facecolor=PALETTE["sky"], edgecolor=PALETTE["blue"], lw=0.8))
    ax.set_xlim(1.0, 7.2)
    ax.set_ylim(0.1, 4.9)
    ax.set_xlabel("Dimensión latente 1 (realeza / estatus)")
    ax.set_ylabel("Dimensión latente 2 (género)")

    fig.tight_layout()
    save_fig(fig, "08_word2vec_cbow_skipgram_sgns.png")


def fig_09_rnn_y_karpathy():
    apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 4.6), gridspec_kw={"width_ratios": [1.25, 1.0]})
    fig.suptitle("Redes Neuronales Recurrentes (RNN): Despliegue en el tiempo (BPTT) y Topologías de Secuencia", fontsize=12.8, fontweight="bold", color=PALETTE["navy"], y=1.02)

    # Panel 1: Rolled vs Unrolled RNN + BPTT
    ax = axes[0]
    ax.set_xlim(0, 12.5)
    ax.set_ylim(0, 6.8)
    ax.axis("off")
    ax.set_title("1. Despliegue (Unfolding) y flujo de gradientes en BPTT", color=PALETTE["navy"])

    # Rolled left
    draw_box(ax, 0.4, 2.8, 1.5, 1.3, "RNN\n$h^t$", PALETTE["sky"], PALETTE["blue"], fontsize=9.5, bold=True)
    draw_arrow(ax, 1.15, 1.55, 1.15, 2.75, color=PALETTE["gray_dark"], lw=1.4)
    ax.text(1.15, 1.25, "$x^t$", ha="center", fontsize=9.5, fontweight="bold")
    draw_arrow(ax, 1.15, 4.15, 1.15, 5.2, color=PALETTE["green"], lw=1.4)
    ax.text(1.15, 5.5, "$y^t$", ha="center", fontsize=9.5, fontweight="bold", color=PALETTE["green"])
    # Self-loop
    ax.annotate("", xy=(1.9, 3.8), xytext=(1.9, 3.1),
                arrowprops=dict(arrowstyle="-|>", connectionstyle="arc3,rad=2.0", color=PALETTE["navy"], lw=1.6))
    ax.text(2.45, 3.45, "$W_{hh}$", fontsize=8.5, fontweight="bold", color=PALETTE["navy"])

    ax.text(3.35, 3.45, "≡", fontsize=22, ha="center", va="center", color=PALETTE["navy"])

    # Unrolled 3 steps
    t_xs = [4.6, 7.6, 10.6]
    t_lbls = ["t-1", "t", "t+1"]
    for idx, (tx, tl) in enumerate(zip(t_xs, t_lbls)):
        draw_box(ax, tx - 0.7, 2.8, 1.4, 1.3, f"$h^{{{tl}}}$", PALETTE["sky"], PALETTE["blue"], fontsize=9.5, bold=True)
        draw_arrow(ax, tx, 1.6, tx, 2.75, color=PALETTE["gray_dark"], lw=1.4)
        ax.text(tx, 1.25, f"$x^{{{tl}}}$", ha="center", fontsize=9.2, fontweight="bold")
        ax.text(tx + 0.35, 2.1, "$W_{hx}$", fontsize=7.6, color=PALETTE["gray"])
        draw_arrow(ax, tx, 4.15, tx, 5.15, color=PALETTE["green"], lw=1.4)
        ax.text(tx, 5.45, f"$y^{{{tl}}}$", ha="center", fontsize=9.2, fontweight="bold", color=PALETTE["green"])
        ax.text(tx + 0.35, 4.65, "$W_{yh}$", fontsize=7.6, color=PALETTE["green"])
        if idx < 2:
            draw_arrow(ax, tx + 0.74, 3.45, t_xs[idx + 1] - 0.74, 3.45, color=PALETTE["navy"], lw=1.7)
            ax.text((tx + t_xs[idx + 1]) / 2, 3.72, "$W_{hh}$", ha="center", fontsize=8.3, fontweight="bold", color=PALETTE["navy"])

    # BPTT backward arrow
    draw_arrow(ax, 10.7, 6.05, 4.5, 6.05, color=PALETTE["red"], lw=2.0, ls="--")
    ax.text(7.6, 6.32, "BPTT: producto $\\prod_{j=i+1}^{t} \\frac{\\partial h_j}{\\partial h_{j-1}}$ → Vanishing / Exploding Gradient", ha="center", fontsize=8.3, fontweight="bold", color=PALETTE["red"])

    draw_box(ax, 0.3, 0.1, 11.9, 0.82,
             "Pesos compartidos en todos los pasos ($W_{hh}, W_{hx}, W_{yh}$) → admite longitudes variables sin aumentar parámetros.",
             PALETTE["gray_light"], PALETTE["border"], fontsize=8.2)

    # Panel 2: Karpathy topologies
    ax = axes[1]
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6.8)
    ax.axis("off")
    ax.set_title("2. Topologías de composición (Karpathy)", color=PALETTE["navy"])

    cases = [
        ("1 → 1\n(Clasif. img.)", 1.0, [(0, True, True)]),
        ("1 → N\n(Captioning)", 3.0, [(0, True, True), (1, False, True), (2, False, True)]),
        ("N → 1\n(Sentimiento)", 5.0, [(0, True, False), (1, True, False), (2, True, True)]),
        ("N → N\n(Sincroniz.)", 7.0, [(0, True, True), (1, True, True), (2, True, True)]),
        ("N → M\n(Traducción)", 9.0, [(0, True, False), (1, True, False), (2, False, True), (3, False, True)]),
    ]
    for title, cx, steps_cfg in cases:
        ax.text(cx, 6.15, title, ha="center", va="center", fontsize=8.0, fontweight="bold", color=PALETTE["navy"])
        n_s = len(steps_cfg)
        ys = np.linspace(1.1, 4.8, max(n_s, 3))[:n_s]
        for k, (idx, has_in, has_out) in enumerate(steps_cfg):
            y = ys[k]
            draw_box(ax, cx - 0.32, y - 0.25, 0.64, 0.5, "h", PALETTE["sky"], PALETTE["blue"], fontsize=7.8, bold=True, rounding=0.05)
            if has_in:
                draw_box(ax, cx - 0.85, y - 0.18, 0.32, 0.36, "x", PALETTE["amber_light"], PALETTE["amber"], fontsize=7.0, rounding=0.04)
                draw_arrow(ax, cx - 0.52, y, cx - 0.33, y, color=PALETTE["amber"], lw=1.0)
            if has_out:
                draw_box(ax, cx + 0.53, y - 0.18, 0.32, 0.36, "y", PALETTE["green_light"], PALETTE["green"], fontsize=7.0, rounding=0.04)
                draw_arrow(ax, cx + 0.33, y, cx + 0.52, y, color=PALETTE["green"], lw=1.0)
            if k < n_s - 1:
                draw_arrow(ax, cx, y + 0.26, cx, ys[k + 1] - 0.26, color=PALETTE["navy"], lw=1.1)

    fig.tight_layout()
    save_fig(fig, "09_rnn_unfolding_y_karpathy.png")


def fig_09_lstm_gru_bilstm():
    apply_style()
    fig, axes = plt.subplots(1, 3, figsize=(14.6, 4.9), gridspec_kw={"width_ratios": [1.3, 1.0, 1.0]})
    fig.suptitle("Arquitecturas Recurrentes con Memoria y Contexto Bidireccional: LSTM, GRU y Bi-LSTM", fontsize=12.8, fontweight="bold", color=PALETTE["navy"], y=1.02)

    # Panel 1: LSTM Cell
    ax = axes[0]
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 7.6)
    ax.axis("off")
    ax.set_title("1. Celda LSTM (3 puertas + Carrusel de errores $c_t$)", color=PALETTE["navy"])

    # Outer cell border
    outer = patches.FancyBboxPatch((0.8, 1.4), 9.2, 5.3, boxstyle="round,pad=0.05,rounding_size=0.25",
                                   facecolor="#F8FAFC", edgecolor=PALETTE["navy"], lw=1.5)
    ax.add_patch(outer)

    # Cell state highway
    draw_arrow(ax, 0.2, 5.75, 10.6, 5.75, color=PALETTE["green"], lw=2.6)
    ax.text(0.45, 6.1, "$c_{t-1}$", fontsize=9.5, fontweight="bold", color=PALETTE["green"])
    ax.text(10.35, 6.1, "$c_t$", fontsize=9.5, fontweight="bold", color=PALETTE["green"])

    # Ops on highway: x (forget) and + (input)
    for ox, sym, col in [(2.6, "×", PALETTE["red"]), (5.6, "+", PALETTE["blue"])]:
        c = patches.Circle((ox, 5.75), 0.34, facecolor="white", edgecolor=col, lw=1.8, zorder=5)
        ax.add_patch(c)
        ax.text(ox, 5.75, sym, ha="center", va="center", fontsize=12, fontweight="bold", color=col, zorder=6)

    # Gates along bottom
    gates = [
        (2.0, "Olvido\n$f_t = \\sigma$", PALETTE["red_light"], PALETTE["red"]),
        (4.15, "Entrada\n$i_t = \\sigma$", PALETTE["sky"], PALETTE["blue"]),
        (6.0, "Cand.\n$\\tilde{c}_t=\\tanh$", PALETTE["teal_light"], PALETTE["teal"]),
        (8.05, "Salida\n$o_t = \\sigma$", PALETTE["amber_light"], PALETTE["amber"]),
    ]
    for gx, txt, fc, ec in gates:
        draw_box(ax, gx, 2.35, 1.45, 1.05, txt, fc, ec, fontsize=7.6, bold=True)

    # Arrows from gates to operations
    draw_arrow(ax, 2.6, 3.45, 2.6, 5.38, color=PALETTE["red"], lw=1.4)
    # i_t * c~_t
    cmul = patches.Circle((5.6, 4.45), 0.3, facecolor="white", edgecolor=PALETTE["blue"], lw=1.5, zorder=5)
    ax.add_patch(cmul)
    ax.text(5.6, 4.45, "×", ha="center", va="center", fontsize=11, fontweight="bold", color=PALETTE["blue"], zorder=6)
    draw_arrow(ax, 4.85, 3.45, 5.38, 4.25, color=PALETTE["blue"], lw=1.3)
    draw_arrow(ax, 6.55, 3.45, 5.82, 4.25, color=PALETTE["teal"], lw=1.3)
    draw_arrow(ax, 5.6, 4.78, 5.6, 5.38, color=PALETTE["blue"], lw=1.5)

    # Output gate * tanh(c_t)
    draw_box(ax, 8.2, 4.6, 1.15, 0.65, "tanh", PALETTE["green_light"], PALETTE["green"], fontsize=7.8, bold=True)
    draw_arrow(ax, 8.77, 5.72, 8.77, 5.28, color=PALETTE["green"], lw=1.4)
    cout = patches.Circle((8.77, 3.85), 0.3, facecolor="white", edgecolor=PALETTE["amber"], lw=1.6, zorder=5)
    ax.add_patch(cout)
    ax.text(8.77, 3.85, "×", ha="center", va="center", fontsize=11, fontweight="bold", color=PALETTE["amber"], zorder=6)
    draw_arrow(ax, 8.77, 4.58, 8.77, 4.18, color=PALETTE["green"], lw=1.3)
    draw_arrow(ax, 8.77, 3.45, 8.77, 3.53, color=PALETTE["amber"], lw=1.3)
    draw_arrow(ax, 9.1, 3.85, 10.6, 3.85, color=PALETTE["navy"], lw=2.0)
    ax.text(10.35, 4.18, "$h_t$", fontsize=9.5, fontweight="bold", color=PALETTE["navy"])

    # Bottom inputs h_{t-1}, x_t
    ax.plot([0.2, 8.8], [1.85, 1.85], color=PALETTE["gray_dark"], lw=1.5)
    ax.text(0.4, 2.08, "$h_{t-1}$", fontsize=9.2, fontweight="bold")
    draw_arrow(ax, 1.6, 0.65, 1.6, 1.82, color=PALETTE["gray_dark"], lw=1.6)
    ax.text(1.6, 0.35, "$x_t$", ha="center", fontsize=9.5, fontweight="bold")
    for gx in [2.6, 4.85, 6.6, 8.77]:
        draw_arrow(ax, gx, 1.85, gx, 2.33, color=PALETTE["gray_dark"], lw=1.2)

    ax.text(5.5, 0.35, "$c_t = f_t \\odot c_{t-1} + i_t \\odot \\tilde{c}_t$,   $h_t = o_t \\odot \\tanh(c_t)$", ha="center", fontsize=8.5, fontweight="bold", color=PALETTE["navy"])

    # Panel 2: GRU summary
    ax = axes[1]
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 7.6)
    ax.axis("off")
    ax.set_title("2. Celda GRU (2 puertas, menos parámetros)", color=PALETTE["navy"])

    draw_box(ax, 0.6, 4.5, 8.8, 2.3,
             "Fusiona estado oculto y celda ($h_t$ único)\n"
             "• Puerta Reset $r_t = \\sigma(W_r x_t + U_r h_{t-1} + b_r)$\n"
             "• Puerta Update $z_t = \\sigma(W_z x_t + U_z h_{t-1} + b_z)$",
             PALETTE["teal_light"], PALETTE["teal"], fontsize=8.0, bold=False)
    draw_arrow(ax, 5.0, 4.45, 5.0, 3.85, color=PALETTE["teal"], lw=1.8)
    draw_box(ax, 0.6, 2.15, 8.8, 1.65,
             "Candidato:  $\\hat{h}_t = \\tanh(W_h x_t + U_h(r_t \\odot h_{t-1}) + b_h)$\n"
             "Interpolación directa (sin puerta de salida):\n"
             "$h_t = z_t \\odot \\hat{h}_t + (1 - z_t) \\odot h_{t-1}$",
             PALETTE["sky"], PALETTE["blue"], fontsize=8.0, bold=True)
    draw_box(ax, 0.6, 0.35, 8.8, 1.35,
             "GRU vs. LSTM:\n• Menos pesos → más rápida y útil en datasets pequeños.\n• LSTM más expresiva en secuencias muy largas.",
             PALETTE["gray_light"], PALETTE["border"], fontsize=7.9)

    # Panel 3: Bi-LSTM
    ax = axes[2]
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 7.6)
    ax.axis("off")
    ax.set_title("3. Bi-LSTM (contexto pasado + futuro)", color=PALETTE["navy"])

    xs = [1.8, 5.0, 8.2]
    for k, (x, tok) in enumerate(zip(xs, ["$x_1$", "$x_2$", "$x_3$"])):
        draw_box(ax, x - 0.65, 0.45, 1.3, 0.72, tok, PALETTE["gray_light"], PALETTE["gray"], fontsize=8.8, bold=True)
        # Forward LSTM row
        draw_box(ax, x - 0.72, 2.1, 1.44, 0.9, "$\\overrightarrow{\\mathrm{LSTM}}$", PALETTE["sky"], PALETTE["blue"], fontsize=8.0, bold=True)
        # Backward LSTM row
        draw_box(ax, x - 0.72, 3.8, 1.44, 0.9, "$\\overleftarrow{\\mathrm{LSTM}}$", PALETTE["amber_light"], PALETTE["amber"], fontsize=8.0, bold=True)
        # Output combine
        draw_box(ax, x - 0.72, 5.55, 1.44, 0.85, f"$Y_{k+1}$", PALETTE["green_light"], PALETTE["green"], fontsize=8.8, bold=True)

        draw_arrow(ax, x - 0.25, 1.2, x - 0.25, 2.08, color=PALETTE["blue"], lw=1.2)
        draw_arrow(ax, x + 0.25, 1.2, x + 0.25, 3.78, color=PALETTE["amber"], lw=1.2, ls="--")
        draw_arrow(ax, x - 0.25, 3.04, x - 0.25, 5.52, color=PALETTE["blue"], lw=1.2)
        draw_arrow(ax, x + 0.25, 4.74, x + 0.25, 5.52, color=PALETTE["amber"], lw=1.2)

    # Horizontal arrows forward & backward
    for i in range(2):
        draw_arrow(ax, xs[i] + 0.75, 2.55, xs[i + 1] - 0.75, 2.55, color=PALETTE["blue"], lw=1.8)
        draw_arrow(ax, xs[i + 1] - 0.75, 4.25, xs[i] + 0.75, 4.25, color=PALETTE["amber"], lw=1.8)

    ax.text(5.0, 6.85, "Combinación: Concatenación (estándar), Suma, Media o Producto", ha="center", fontsize=7.6, fontweight="bold", color=PALETTE["green"])

    fig.tight_layout()
    save_fig(fig, "09_lstm_gru_bilstm.png")


def fig_10_transformer_arquitectura():
    apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(14.4, 6.4), gridspec_kw={"width_ratios": [1.55, 0.85]})
    fig.suptitle("Arquitectura Transformer: Codificador–Decodificador (Vaswani 2017) y Bloque LLM Moderno (Pre-Norm)", fontsize=13, fontweight="bold", color=PALETTE["navy"], y=1.01)

    # Panel 1: Full Encoder-Decoder
    ax = axes[0]
    ax.set_xlim(0, 13.5)
    ax.set_ylim(0, 10.5)
    ax.axis("off")
    ax.set_title("1. Transformer Encoder–Decoder ($N = 6$ capas; $d_{\\mathrm{model}} = 512$, $h = 8$ cabezas)", color=PALETTE["navy"])

    # Encoder frame
    enc_frame = patches.FancyBboxPatch((0.5, 2.6), 5.2, 5.5, boxstyle="round,pad=0.05,rounding_size=0.25",
                                       facecolor="#F8FAFC", edgecolor=PALETTE["blue"], lw=1.6, ls="--")
    ax.add_patch(enc_frame)
    ax.text(0.7, 7.85, "ENCODER (×N)", fontsize=9.2, fontweight="bold", color=PALETTE["blue"])

    # Decoder frame
    dec_frame = patches.FancyBboxPatch((7.3, 2.55), 5.6, 6.3, boxstyle="round,pad=0.05,rounding_size=0.25",
                                       facecolor="#FFFBEB", edgecolor=PALETTE["amber"], lw=1.6, ls="--")
    ax.add_patch(dec_frame)
    ax.text(12.65, 8.62, "DECODER (×N)", ha="right", fontsize=8.8, fontweight="bold", color=PALETTE["amber"])

    # Encoder bottom input
    draw_box(ax, 1.2, 0.35, 3.8, 0.8, "Tokens Entrada → Embedding ($E$)", PALETTE["gray_light"], PALETTE["gray"], fontsize=8.3, bold=True)
    draw_box(ax, 1.2, 1.45, 3.8, 0.72, "+ Positional Encoding ($X = E + PE$)", PALETTE["purple_light"], PALETTE["purple"], fontsize=8.2, bold=True)
    draw_arrow(ax, 3.1, 1.18, 3.1, 1.43, color=PALETTE["navy"])
    draw_arrow(ax, 3.1, 2.2, 3.1, 2.95, color=PALETTE["navy"])

    # Encoder internals
    draw_box(ax, 1.1, 3.0, 4.0, 1.0, "Multi-Head Self-Attention\n(bidireccional: Q, K, V de $X$)", PALETTE["sky"], PALETTE["blue"], fontsize=8.2, bold=True)
    draw_box(ax, 1.1, 4.35, 4.0, 0.68, "Add & LayerNorm", PALETTE["green_light"], PALETTE["green"], fontsize=8.2, bold=True)
    draw_box(ax, 1.1, 5.45, 4.0, 0.95, "Feed-Forward (FFN)\n(misma MLP por posición, ×4)", PALETTE["teal_light"], PALETTE["teal"], fontsize=8.2, bold=True)
    draw_box(ax, 1.1, 6.75, 4.0, 0.68, "Add & LayerNorm", PALETTE["green_light"], PALETTE["green"], fontsize=8.2, bold=True)
    for y1, y2 in [(4.02, 4.32), (5.05, 5.42), (6.42, 6.72)]:
        draw_arrow(ax, 3.1, y1, 3.1, y2, color=PALETTE["navy"])
    # Residual lines encoder
    ax.plot([3.1, 0.8, 0.8, 1.08], [2.75, 2.75, 4.68, 4.68], color=PALETTE["green"], lw=1.4)
    ax.plot([3.1, 0.8, 0.8, 1.08], [5.22, 5.22, 7.08, 7.08], color=PALETTE["green"], lw=1.4)

    # Decoder bottom input
    draw_box(ax, 8.1, 0.35, 4.1, 0.8, "Salida desplazada → Embedding", PALETTE["gray_light"], PALETTE["gray"], fontsize=8.3, bold=True)
    draw_box(ax, 8.1, 1.45, 4.1, 0.72, "+ Positional Encoding", PALETTE["purple_light"], PALETTE["purple"], fontsize=8.2, bold=True)
    draw_arrow(ax, 10.15, 1.18, 10.15, 1.43, color=PALETTE["navy"])
    draw_arrow(ax, 10.15, 2.2, 10.15, 2.88, color=PALETTE["navy"])

    # Decoder internals
    draw_box(ax, 8.0, 2.9, 4.3, 0.92, "Masked Self-Attention\n(causal: máscara $M$ con $-\\infty$)", PALETTE["red_light"], PALETTE["red"], fontsize=8.0, bold=True)
    draw_box(ax, 8.0, 4.05, 4.3, 0.58, "Add & LayerNorm", PALETTE["green_light"], PALETTE["green"], fontsize=8.0, bold=True)
    draw_box(ax, 8.0, 4.9, 4.3, 0.98, "Cross-Attention (Enc–Dec)\n$Q$ del Decoder | $K, V$ del Encoder", PALETTE["sky"], PALETTE["blue"], fontsize=8.0, bold=True)
    draw_box(ax, 8.0, 6.1, 4.3, 0.58, "Add & LayerNorm", PALETTE["green_light"], PALETTE["green"], fontsize=8.0, bold=True)
    draw_box(ax, 8.0, 6.9, 4.3, 0.75, "Feed-Forward (FFN)", PALETTE["teal_light"], PALETTE["teal"], fontsize=8.0, bold=True)
    draw_box(ax, 8.0, 7.82, 4.3, 0.55, "Add & LayerNorm", PALETTE["green_light"], PALETTE["green"], fontsize=8.0, bold=True)
    for y1, y2 in [(3.84, 4.03), (4.65, 4.88), (5.90, 6.08), (6.70, 6.88), (7.67, 7.80)]:
        draw_arrow(ax, 10.15, y1, 10.15, y2, color=PALETTE["navy"])

    # Cross-attention bridge from Encoder top to Decoder Cross-Attention
    ax.plot([3.1, 3.1, 6.5, 6.5, 7.98], [7.46, 8.65, 8.65, 5.4, 5.4], color=PALETTE["blue"], lw=2.1)
    draw_arrow(ax, 7.2, 5.4, 7.98, 5.4, color=PALETTE["blue"], lw=2.1)
    ax.text(4.8, 8.88, "Memorias $K, V$ del Encoder", ha="center", fontsize=8.3, fontweight="bold", color=PALETTE["blue"])

    # Output head
    draw_arrow(ax, 10.15, 8.9, 10.15, 9.15, color=PALETTE["navy"])
    draw_box(ax, 8.0, 9.18, 4.3, 0.58, "Capa Lineal (logits) → Softmax", PALETTE["purple_light"], PALETTE["purple"], fontsize=8.2, bold=True)
    draw_arrow(ax, 10.15, 9.78, 10.15, 10.08, color=PALETTE["purple"])
    ax.text(10.15, 10.28, "Probabilidades del siguiente token (Greedy / Beam / Top-p)", ha="center", fontsize=8.1, fontweight="bold", color=PALETTE["purple"])

    # Panel 2: Classic Post-Norm vs Modern Pre-Norm LLM block
    ax = axes[1]
    ax.set_xlim(0, 9)
    ax.set_ylim(0, 10.5)
    ax.axis("off")
    ax.set_title("2. Evolución hacia LLMs modernos", color=PALETTE["navy"])

    draw_box(ax, 0.4, 6.2, 8.2, 3.7,
             "BLOQUE PRE-NORM MODERNO\n(Llama, Gemma, Mistral)\n\n"
             "1. $X_1 = X + \\mathrm{Attention}(\\mathrm{RMSNorm}(X))$\n"
             "   • Posición mediante RoPE (en $Q, K$)\n\n"
             "2. $X_{\\mathrm{out}} = X_1 + \\mathrm{SwiGLU}(\\mathrm{RMSNorm}(X_1))$\n"
             "   • $\\mathrm{SwiGLU}(x) = (\\mathrm{Swish}(xW_1) \\otimes xW_3)W_2$",
             PALETTE["teal_light"], PALETTE["teal"], fontsize=8.2, bold=False)

    draw_box(ax, 0.4, 0.6, 8.2, 5.0,
             "LAS 3 FAMILIAS DE TRANSFORMERS\n\n"
             "• Solo Encoder (bidireccional):\n"
             "  BERT, RoBERTa → clasificación, NER, QA\n\n"
             "• Solo Decoder (causal autorregresivo):\n"
             "  GPT, Llama, Claude, Gemini → LLMs\n\n"
             "• Encoder–Decoder (seq2seq):\n"
             "  Transformer 2017, T5, Whisper →\n"
             "  traducción, resumen, audio\n\n"
             "• Visión: ViT (parches = tokens)",
             PALETTE["sky"], PALETTE["blue"], fontsize=8.2, bold=False)

    fig.tight_layout()
    save_fig(fig, "10_transformer_arquitectura.png")


def fig_10_atencion_mascara_rope():
    apply_style()
    fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.6), gridspec_kw={"width_ratios": [1.05, 1.0, 1.05]})
    fig.suptitle("Mecanismos clave del Transformer: Scaled Dot-Product, Máscara Causal y RoPE", fontsize=12.8, fontweight="bold", color=PALETTE["navy"], y=1.02)

    # Panel 1: Scaled Dot-Product flow
    ax = axes[0]
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 8)
    ax.axis("off")
    ax.set_title("1. Scaled Dot-Product Attention", color=PALETTE["navy"])

    draw_box(ax, 0.7, 6.5, 2.0, 0.85, "Query $Q$", PALETTE["sky"], PALETTE["blue"], fontsize=9, bold=True)
    draw_box(ax, 3.6, 6.5, 2.0, 0.85, "Key $K$", PALETTE["amber_light"], PALETTE["amber"], fontsize=9, bold=True)
    draw_box(ax, 7.2, 6.5, 2.0, 0.85, "Value $V$", PALETTE["green_light"], PALETTE["green"], fontsize=9, bold=True)

    draw_arrow(ax, 1.7, 6.45, 2.9, 5.65, color=PALETTE["blue"])
    draw_arrow(ax, 4.6, 6.45, 3.5, 5.65, color=PALETTE["amber"])
    draw_box(ax, 0.8, 4.8, 4.8, 0.82, "MatMul $Q \\cdot K^T$ (afinidad)", PALETTE["gray_light"], PALETTE["gray"], fontsize=8.2, bold=True)
    draw_arrow(ax, 3.2, 4.75, 3.2, 4.2, color=PALETTE["navy"])
    draw_box(ax, 0.65, 3.38, 5.1, 0.78, "Escalar $\\div \\sqrt{d_k}$ (estabilidad)", PALETTE["purple_light"], PALETTE["purple"], fontsize=8.0, bold=True)
    draw_arrow(ax, 3.2, 3.33, 3.2, 2.8, color=PALETTE["navy"])
    draw_box(ax, 0.45, 2.0, 5.5, 0.75, "+ Máscara $M$ (opcional) → Softmax", PALETTE["red_light"], PALETTE["red"], fontsize=7.8, bold=True)
    draw_arrow(ax, 5.95, 2.38, 6.5, 1.75, color=PALETTE["red"])
    draw_arrow(ax, 8.2, 6.45, 8.2, 1.85, color=PALETTE["green"], lw=1.6)
    draw_box(ax, 5.2, 0.75, 4.3, 1.0, "MatMul (Pesos × $V$)\nSalida contextualizada $Z$", PALETTE["teal_light"], PALETTE["teal"], fontsize=8.4, bold=True)

    # Panel 2: Exact course Causal Mask heatmap ("El gato bebe")
    ax = axes[1]
    ax.set_title("2. Atención Causal (ejemplo «El gato bebe»)", color=PALETTE["navy"])
    probs = np.array([[1.00, 0.00, 0.00], [0.35, 0.65, 0.00], [0.13, 0.33, 0.54]])
    im = ax.imshow(probs, cmap="Blues", vmin=0, vmax=1.05)
    tokens = ["El", "gato", "bebe"]
    ax.set_xticks([0, 1, 2])
    ax.set_yticks([0, 1, 2])
    ax.set_xticklabels(tokens, fontweight="bold")
    ax.set_yticklabels(tokens, fontweight="bold")
    ax.set_xlabel("Keys (tokens visibles)")
    ax.set_ylabel("Queries (token actual)")
    ax.grid(False)
    for r in range(3):
        for c in range(3):
            if c > r:
                ax.text(c, r, "0.00\n(−∞)", ha="center", va="center", fontsize=8.8, color=PALETTE["red"], fontweight="bold")
            else:
                col = "white" if probs[r, c] > 0.55 else PALETTE["navy"]
                ax.text(c, r, f"{probs[r, c]:.2f}", ha="center", va="center", fontsize=10, color=col, fontweight="bold")

    # Panel 3: RoPE 2D rotation relative angle (n - m) * theta
    ax = axes[2]
    ax.set_title("3. RoPE: rotación 2D sobre $Q, K$ (nunca $V$)", color=PALETTE["navy"])
    ang = np.linspace(0, 2 * np.pi, 200)
    ax.plot(np.cos(ang), np.sin(ang), color=PALETTE["border"], lw=1.2, ls="--")
    theta_m = np.deg2rad(28)
    theta_n = np.deg2rad(78)
    # Draw vectors
    ax.annotate("", xy=(np.cos(theta_m), np.sin(theta_m)), xytext=(0, 0),
                arrowprops=dict(arrowstyle="-|>", color=PALETTE["blue"], lw=2.3))
    ax.annotate("", xy=(np.cos(theta_n), np.sin(theta_n)), xytext=(0, 0),
                arrowprops=dict(arrowstyle="-|>", color=PALETTE["teal"], lw=2.3))
    arc = np.linspace(theta_m, theta_n, 40)
    ax.plot(0.45 * np.cos(arc), 0.45 * np.sin(arc), color=PALETTE["red"], lw=2.2)
    ax.text(0.55, 0.55, "$(n-m)\\theta$", fontsize=9.5, fontweight="bold", color=PALETTE["red"])
    ax.text(0.95, 0.42, "$R_m Q_m$\n(pos. $m$)", fontsize=8.5, fontweight="bold", color=PALETTE["blue"])
    ax.text(0.25, 1.02, "$R_n K_n$\n(pos. $n$)", fontsize=8.5, fontweight="bold", color=PALETTE["teal"])
    ax.text(0.0, -0.78, "Producto escalar $Q_m \\cdot K_n^T$ depende\nsolo de la distancia relativa $(n - m)$\ny preserva la norma del vector.",
            ha="center", fontsize=8.0, color=PALETTE["navy"],
            bbox=dict(boxstyle="round,pad=0.25", facecolor=PALETTE["sky"], edgecolor=PALETTE["blue"], lw=0.7))
    ax.set_xlim(-1.15, 1.35)
    ax.set_ylim(-1.15, 1.25)
    ax.set_aspect("equal")
    ax.axhline(0, color=PALETTE["gray_mid"], lw=0.7)
    ax.axvline(0, color=PALETTE["gray_mid"], lw=0.7)

    fig.tight_layout()
    save_fig(fig, "10_atencion_mascara_y_rope.png")


if __name__ == "__main__":
    fig_08_word2vec_sgns()
    fig_09_rnn_y_karpathy()
    fig_09_lstm_gru_bilstm()
    fig_10_transformer_arquitectura()
    fig_10_atencion_mascara_rope()
    print("Bloque 3: 5 figuras generadas.")
