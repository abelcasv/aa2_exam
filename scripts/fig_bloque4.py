"""Genera las figuras del Bloque 4 (Modelos Generativos/KL, AE/VAE, GAN/ConvTranspose y Difusión)."""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from scipy.stats import norm

from _fig_style import PALETTE, apply_style, draw_box, draw_arrow, save_fig


def fig_11_disc_gen_y_kl():
    apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.6))
    fig.suptitle("Fundamentos del Modelado Generativo: Discriminativo vs. Generativo y Divergencia KL", fontsize=12.8, fontweight="bold", color=PALETTE["navy"], y=1.02)

    # Panel 1: Discriminative boundary vs Generative densities
    ax = axes[0]
    ax.set_title("1. Frontera $p(Y|X)$ (MD) vs. Densidades $p(X,Y)$ (MG)", color=PALETTE["navy"])
    rng = np.random.default_rng(42)
    c0 = rng.multivariate_normal([-1.4, -0.5], [[0.45, 0.15], [0.15, 0.55]], size=65)
    c1 = rng.multivariate_normal([1.5, 0.7], [[0.55, -0.15], [-0.15, 0.45]], size=65)
    ax.scatter(c0[:, 0], c0[:, 1], s=28, color=PALETTE["blue"], alpha=0.75, label="Clase $y=0$")
    ax.scatter(c1[:, 0], c1[:, 1], s=28, color=PALETTE["amber"], marker="s", alpha=0.75, label="Clase $y=1$")

    gx, gy = np.meshgrid(np.linspace(-3.5, 3.6, 150), np.linspace(-2.8, 3.0, 150))
    def g2d(x, y, mu, cov):
        inv = np.linalg.inv(cov)
        dx, dy = x - mu[0], y - mu[1]
        return np.exp(-0.5 * (inv[0, 0] * dx**2 + 2 * inv[0, 1] * dx * dy + inv[1, 1] * dy**2))

    z0 = g2d(gx, gy, [-1.4, -0.5], [[0.45, 0.15], [0.15, 0.55]])
    z1 = g2d(gx, gy, [1.5, 0.7], [[0.55, -0.15], [-0.15, 0.45]])
    ax.contour(gx, gy, z0, levels=[0.18, 0.45, 0.75], colors=PALETTE["blue"], linewidths=1.3)
    ax.contour(gx, gy, z1, levels=[0.18, 0.45, 0.75], colors=PALETTE["amber"], linewidths=1.3)
    xs = np.linspace(-1.5, 1.5, 100)
    ax.plot(xs, -2.1 * xs + 0.25, color=PALETTE["red"], lw=2.3, ls="--", label="Frontera MD: $p(Y|X)$")
    ax.text(-2.3, 1.9, "MG modela los contornos\nde cada clase $p(X|Y)p(Y)$\n→ permite muestrear", fontsize=8.1, color=PALETTE["navy"],
            bbox=dict(boxstyle="round,pad=0.25", facecolor=PALETTE["sky"], edgecolor=PALETTE["blue"], lw=0.7))
    ax.set_xlim(-3.4, 3.5)
    ax.set_ylim(-2.6, 2.8)
    ax.set_xlabel("$x_1$")
    ax.set_ylabel("$x_2$")
    ax.legend(loc="lower right", fontsize=8.0, framealpha=0.95)

    # Panel 2: KL divergence asymmetry
    ax = axes[1]
    ax.set_title("2. Divergencia KL: no negatividad y asimetría", color=PALETTE["navy"])
    x = np.linspace(-4.5, 6.5, 500)
    p = norm.pdf(x, 0.0, 1.0)
    q = norm.pdf(x, 1.8, 1.5)
    kl_pq = np.trapezoid(p * np.log(p / q), x)
    kl_qp = np.trapezoid(q * np.log(q / p), x)

    ax.plot(x, p, color=PALETTE["blue"], lw=2.3, label="$P(x) = \\mathcal{N}(0, 1)$")
    ax.plot(x, q, color=PALETTE["red"], lw=2.3, label="$Q(x) = \\mathcal{N}(1.8, 1.5^2)$")
    ax.fill_between(x, p, q, color=PALETTE["purple_light"], alpha=0.55)
    ax.text(2.4, 0.30, f"$D_{{KL}}(P\\|Q) = {kl_pq:.2f}$ nats\n$D_{{KL}}(Q\\|P) = {kl_qp:.2f}$ nats\n\n$D_{{KL}}(P\\|Q) \\neq D_{{KL}}(Q\\|P)$\n(No es métrica, siempre $\\geq 0$)",
            fontsize=8.4, fontweight="bold", color=PALETTE["navy"],
            bbox=dict(boxstyle="round,pad=0.32", facecolor=PALETTE["gray_light"], edgecolor=PALETTE["purple"], lw=0.9))
    ax.set_xlabel("$x$")
    ax.set_ylabel("Densidad de probabilidad")
    ax.set_ylim(0, 0.45)
    ax.legend(loc="upper left", fontsize=8.3, framealpha=0.95)

    fig.tight_layout()
    save_fig(fig, "11_discriminativo_vs_generativo_y_kl.png")


def fig_12_autoencoder_arquitectura_y_variantes():
    apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(14.4, 4.9), gridspec_kw={"width_ratios": [1.12, 1.18]})
    fig.suptitle(
        "Autoencoders (AE): arquitectura reloj de arena y estrategias para evitar la función identidad trivial",
        fontsize=12.6,
        fontweight="bold",
        color=PALETTE["navy"],
        y=1.02,
    )

    # Panel 1: Standard Hourglass Autoencoder
    ax = axes[0]
    ax.set_xlim(0, 11.6)
    ax.set_ylim(0, 7.2)
    ax.axis("off")
    ax.set_title("1. Arquitectura básica: Encoder → Cuello de botella → Decoder", color=PALETTE["navy"])

    # Draw hourglass trapezoids + nodes
    enc_poly = patches.Polygon(
        [[2.05, 5.85], [4.95, 4.65], [4.95, 2.75], [2.05, 1.55]],
        facecolor=PALETTE["sky"], edgecolor=PALETTE["blue"], lw=1.7, zorder=2
    )
    dec_poly = patches.Polygon(
        [[6.65, 4.65], [9.55, 5.85], [9.55, 1.55], [6.65, 2.75]],
        facecolor=PALETTE["teal_light"], edgecolor=PALETTE["teal"], lw=1.7, zorder=2
    )
    ax.add_patch(enc_poly)
    ax.add_patch(dec_poly)

    draw_box(ax, 0.25, 2.85, 1.35, 1.7, "Entrada\n$x \\in \\mathbb{R}^d$\n(alta dim.)", PALETTE["gray_light"], PALETTE["gray"], fontsize=8.3, bold=True)
    draw_arrow(ax, 1.65, 3.7, 2.02, 3.7, color=PALETTE["navy"], lw=1.7)

    ax.text(3.45, 3.7, "Encoder\n$f_\\theta(x)$\n\nComprime\nrasgos clave", ha="center", va="center", fontsize=8.5, fontweight="bold", color=PALETTE["navy"], zorder=4)

    draw_arrow(ax, 4.98, 3.7, 5.22, 3.7, color=PALETTE["navy"], lw=1.6)
    draw_box(ax, 5.25, 2.75, 1.1, 1.9, "Código\n$h$\n(cuello\nbotella)", PALETTE["amber_light"], PALETTE["amber"], fontsize=8.1, bold=True)
    draw_arrow(ax, 6.38, 3.7, 6.62, 3.7, color=PALETTE["navy"], lw=1.6)

    ax.text(8.15, 3.7, "Decoder\n$g_\\phi(h)$\n\nReconstruye\ndesde $h$", ha="center", va="center", fontsize=8.5, fontweight="bold", color=PALETTE["navy"], zorder=4)

    draw_arrow(ax, 9.58, 3.7, 9.95, 3.7, color=PALETTE["navy"], lw=1.7)
    draw_box(ax, 10.0, 2.85, 1.38, 1.7, "Salida\n$\\hat{x} \\in \\mathbb{R}^d$\n(≈ $x$)", PALETTE["green_light"], PALETTE["green"], fontsize=8.3, bold=True)

    # Loss comparison arc underneath
    ax.annotate(
        "", xy=(10.7, 2.78), xytext=(0.92, 2.78),
        arrowprops=dict(arrowstyle="<->", connectionstyle="arc3,rad=0.20", color=PALETTE["red"], lw=1.7, ls="--")
    )
    draw_box(
        ax, 1.7, 0.28, 8.2, 1.02,
        "Aprendizaje autosupervisado (sin etiquetas): minimizar pérdida de reconstrucción\n"
        "$\\mathcal{L}(x, \\hat{x}) = \\|x - \\hat{x}\\|_2^2$ (MSE)  o  Entropía Cruzada Binaria (BCE)\n"
        "Con capas lineales equivale a PCA; con no linealidades aprende variedades curvas.",
        PALETTE["red_light"], PALETTE["red"], PALETTE["navy"], fontsize=7.6, bold=False
    )

    # Panel 2: 4 Variants in 2x2 conceptual cards
    ax = axes[1]
    ax.set_xlim(0, 12.0)
    ax.set_ylim(0, 7.2)
    ax.axis("off")
    ax.set_title("2. Variantes de Autoencoder (cómo forzar aprendizaje útil)", color=PALETTE["navy"])

    cards = [
        (
            0.2, 3.85, 5.65, 2.95, PALETTE["sky"], PALETTE["blue"],
            "A) Subcompleto (Undercomplete)",
            "dim(h) < dim(x)  →  cuello de botella físico",
            "• Fuerza a conservar solo la información más\n  saliente (compresión con pérdida específica).\n• Riesgo: si Encoder/Decoder tienen excesiva\n  capacidad, memorizan los índices del dataset."
        ),
        (
            6.15, 3.85, 5.65, 2.95, PALETTE["purple_light"], PALETTE["purple"],
            "B) Disperso (Sparse AE)",
            "dim(h) ≥ dim(x)  +  penalización L1 en código",
            "• Añade $+\\lambda \\|f_\\theta(x)\\|_1$ a la pérdida.\n• Solo unas pocas neuronas latentes se activan\n  por muestra (representación especializada).\n• Evita copiar la entrada sin reducir dim(h)."
        ),
        (
            0.2, 0.45, 5.65, 2.95, PALETTE["teal_light"], PALETTE["teal"],
            "C) Eliminación de Ruido (Denoising AE)",
            "Entrada corrupta $\\tilde{x}$  →  objetivo limpio $x$",
            "• Corrompe $x$ (ruido gaussiano o enmascarado).\n• Exige reconstruir $x$ original: $\\|x - g(f(\\tilde{x}))\\|^2$.\n• Aprende a proyectar puntos ruidosos sobre\n  la variedad real de los datos (robusto)."
        ),
        (
            6.15, 0.45, 5.65, 2.95, PALETTE["amber_light"], PALETTE["amber"],
            "D) Convolutivo (CAE) y Profundo (Stacked)",
            "Sustituye capas densas por Conv + ConvTranspose",
            "• CAE preserva la estructura espacial 2D de\n  imágenes (reduciendo drásticamente pesos).\n• Deep/Stacked AE apila varias capas para\n  capturar rasgos jerárquicos cada vez más ricos."
        ),
    ]

    for x0, y0, w, h, fc, ec, title, sub, body in cards:
        box = patches.FancyBboxPatch(
            (x0, y0), w, h, boxstyle="round,pad=0.04,rounding_size=0.14",
            facecolor=PALETTE["white"], edgecolor=ec, lw=1.6, zorder=2
        )
        ax.add_patch(box)
        draw_box(ax, x0 + 0.08, y0 + h - 0.68, w - 0.16, 0.60, title, fc, ec, PALETTE["navy"], fontsize=8.3, bold=True, lw=1.0, zorder=3)
        ax.text(x0 + w / 2, y0 + h - 0.96, sub, ha="center", va="center", fontsize=7.6, fontweight="bold", color=ec, zorder=4)
        ax.text(x0 + 0.22, y0 + 0.18, body, ha="left", va="bottom", fontsize=7.55, color=PALETTE["gray_dark"], linespacing=1.35, zorder=4)

    fig.tight_layout()
    save_fig(fig, "12_autoencoder_arquitectura_y_variantes.png")


def fig_12_ae_vae_reparam():
    apply_style()
    fig, axes = plt.subplots(1, 3, figsize=(14.6, 4.8), gridspec_kw={"width_ratios": [1.0, 1.05, 1.15]})
    fig.suptitle("Autoencoders (AE) vs. Autoencoders Variacionales (VAE) y Truco de la Reparametrización", fontsize=12.8, fontweight="bold", color=PALETTE["navy"], y=1.02)

    # Panel 1: AE discontinuous latent space vs VAE smooth Gaussian
    ax = axes[0]
    ax.set_title("1. Espacio latente: AE (huecos) vs. VAE (continuo)", color=PALETTE["navy"])
    rng = np.random.default_rng(7)
    # Top half: AE clusters with big empty holes; bottom: VAE overlapping around N(0,I)
    for center, col, lbl in [((-2.5, 2.4), PALETTE["blue"], "Clase A"), ((2.3, 2.7), PALETTE["amber"], "Clase B"), ((0.1, 0.7), PALETTE["teal"], "Clase C")]:
        pts = rng.normal(center, 0.32, size=(28, 2))
        ax.scatter(pts[:, 0], pts[:, 1], s=22, color=col, alpha=0.8)
    ax.scatter([0.0], [2.4], s=95, marker="X", color=PALETTE["red"], zorder=6)
    ax.text(0.0, 1.78, "Hueco vacío\n(AE genera basura)", ha="center", fontsize=7.6, fontweight="bold", color=PALETTE["red"])
    ax.axhline(-0.2, color=PALETTE["gray"], ls="--", lw=1.2)
    ax.text(-3.7, 3.25, "AE estándar (solo reconstrucción)", fontsize=8.0, fontweight="bold", color=PALETTE["navy"])

    # Bottom half: VAE N(0,I) centered around (0, -2.1)
    for center, col in [((-0.8, -1.8), PALETTE["blue"]), ((0.85, -1.85), PALETTE["amber"]), ((0.0, -2.55), PALETTE["teal"])]:
        pts = rng.normal(center, 0.52, size=(32, 2))
        ax.scatter(pts[:, 0], pts[:, 1], s=22, color=col, alpha=0.65)
    circ = patches.Circle((0, -2.05), 1.65, fill=False, edgecolor=PALETTE["green"], lw=1.6, ls="--")
    ax.add_patch(circ)
    ax.text(-3.7, -0.75, "VAE (Reconstrucción + KL hacia $\\mathcal{N}(0,I)$)", fontsize=8.0, fontweight="bold", color=PALETTE["green"])
    ax.text(2.45, -2.6, "Continuo y\nsuave →\ninterpola bien", ha="center", fontsize=7.7, fontweight="bold", color=PALETTE["green"])
    ax.set_xlim(-3.9, 3.9)
    ax.set_ylim(-3.9, 3.7)
    ax.set_xticks([])
    ax.set_yticks([])

    # Panel 2: VAE architecture
    ax = axes[1]
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 8)
    ax.axis("off")
    ax.set_title("2. Arquitectura VAE y función de pérdida", color=PALETTE["navy"])

    draw_box(ax, 0.2, 3.6, 1.3, 1.4, "Entrada\n$x$", PALETTE["gray_light"], PALETTE["gray"], fontsize=8.8, bold=True)
    draw_arrow(ax, 1.55, 4.3, 2.05, 4.3, color=PALETTE["navy"])
    draw_box(ax, 2.1, 3.2, 1.9, 2.2, "Encoder\n$q_\\theta(z|x)$\n(Red de\ninferencia)", PALETTE["sky"], PALETTE["blue"], fontsize=8.0, bold=True)
    draw_arrow(ax, 4.05, 4.7, 4.55, 5.15, color=PALETTE["blue"])
    draw_arrow(ax, 4.05, 3.9, 4.55, 3.45, color=PALETTE["blue"])
    draw_box(ax, 4.6, 4.75, 1.25, 0.85, "$\\mu(x)$", PALETTE["purple_light"], PALETTE["purple"], fontsize=8.8, bold=True)
    draw_box(ax, 4.6, 3.0, 1.25, 0.85, "$\\log\\sigma(x)$", PALETTE["purple_light"], PALETTE["purple"], fontsize=8.3, bold=True)
    draw_arrow(ax, 5.9, 5.15, 6.4, 4.55, color=PALETTE["purple"])
    draw_arrow(ax, 5.9, 3.45, 6.4, 4.05, color=PALETTE["purple"])
    draw_box(ax, 6.45, 3.7, 0.95, 1.2, "$z$", PALETTE["amber_light"], PALETTE["amber"], fontsize=9.5, bold=True)
    draw_arrow(ax, 7.45, 4.3, 7.85, 4.3, color=PALETTE["navy"])
    draw_box(ax, 7.9, 3.2, 1.9, 2.2, "Decoder\n$p_\\phi(x|z)$\n(Red\ngenerativa)", PALETTE["teal_light"], PALETTE["teal"], fontsize=8.0, bold=True)

    draw_box(ax, 0.05, 0.25, 9.9, 2.15,
             "Pérdida por dato ($-\\mathrm{ELBO}_i$):\n"
             "$l_i(\\theta,\\phi) = -\\mathbb{E}_{q_\\theta}[\\log p_\\phi(x_i|z)] + \\beta \\cdot D_{KL}(q_\\theta(z|x_i)\\,\\|\\,\\mathcal{N}(0,I))$\n"
             "Recon. (BCE/MSE) + Reg. ($\\beta=1$: VAE; $\\beta>1$: $\\beta$-VAE)",
             PALETTE["green_light"], PALETTE["green"], fontsize=7.0, bold=True)

    # Panel 3: Reparameterization Trick
    ax = axes[2]
    ax.set_xlim(0, 10.4)
    ax.set_ylim(0, 8)
    ax.axis("off")
    ax.set_title("3. Truco de la Reparametrización (Backprop)", color=PALETTE["navy"])

    # Top: Without reparameterization (blocked)
    ax.text(5.2, 7.5, "SIN reparametrización: gradiente BLOQUEADO", ha="center", fontsize=8.2, fontweight="bold", color=PALETTE["red"])
    draw_box(ax, 0.25, 5.65, 1.9, 1.15, "$\\mu, \\sigma$", PALETTE["sky"], PALETTE["blue"], fontsize=9, bold=True)
    draw_arrow(ax, 2.2, 6.22, 3.1, 6.22, color=PALETTE["navy"])
    draw_box(ax, 3.15, 5.5, 3.65, 1.45, "Muestreo estocástico\n$z \\sim \\mathcal{N}(\\mu, \\sigma^2)$", PALETTE["red_light"], PALETTE["red"], fontsize=7.5, bold=True)
    draw_arrow(ax, 6.85, 6.22, 7.75, 6.22, color=PALETTE["navy"])
    draw_box(ax, 7.8, 5.65, 2.2, 1.15, "Loss $\\mathcal{L}$", PALETTE["gray_light"], PALETTE["gray"], fontsize=8.6, bold=True)
    draw_arrow(ax, 7.8, 5.25, 5.5, 5.25, color=PALETTE["red"], lw=1.7, ls="--")
    ax.text(5.1, 5.23, "✕", fontsize=14, fontweight="bold", color=PALETTE["red"], ha="center", va="center")
    ax.text(2.4, 5.15, "No fluye $\\nabla_{\\mu,\\sigma}$", fontsize=7.6, color=PALETTE["red"], fontweight="bold")

    ax.plot([0.2, 10.1], [4.65, 4.65], color=PALETTE["border"], ls=":")

    # Bottom: With reparameterization (unblocked)
    ax.text(5.2, 4.2, "CON reparametrización: $z = \\mu + \\sigma \\odot \\epsilon$", ha="center", fontsize=8.4, fontweight="bold", color=PALETTE["green"])
    draw_box(ax, 0.25, 1.75, 1.9, 1.15, "$\\mu, \\sigma$", PALETTE["sky"], PALETTE["blue"], fontsize=9, bold=True)
    draw_box(ax, 3.25, 3.12, 3.45, 0.78, "$\\epsilon \\sim \\mathcal{N}(0, I)$ (externo)", PALETTE["amber_light"], PALETTE["amber"], fontsize=7.4, bold=True)
    draw_arrow(ax, 2.2, 2.32, 3.1, 2.32, color=PALETTE["navy"])
    draw_arrow(ax, 4.98, 3.08, 4.98, 2.86, color=PALETTE["amber"], lw=1.5)
    draw_box(ax, 3.15, 1.75, 3.65, 1.08, "Nodo determinista\n$z = \\mu + \\sigma \\odot \\epsilon$", PALETTE["green_light"], PALETTE["green"], fontsize=7.8, bold=True)
    draw_arrow(ax, 6.85, 2.32, 7.75, 2.32, color=PALETTE["navy"])
    draw_box(ax, 7.8, 1.75, 2.2, 1.15, "Loss $\\mathcal{L}$", PALETTE["gray_light"], PALETTE["gray"], fontsize=8.6, bold=True)
    draw_arrow(ax, 7.8, 1.25, 1.3, 1.25, color=PALETTE["green"], lw=2.0, ls="--")
    ax.text(5.1, 0.65, "Gradiente exacto: $\\frac{\\partial z}{\\partial \\mu} = 1$,   $\\frac{\\partial z}{\\partial \\sigma} = \\epsilon$ (aleatoriedad externa)",
            ha="center", fontsize=7.5, fontweight="bold", color=PALETTE["green"])

    fig.tight_layout()
    save_fig(fig, "12_ae_vs_vae_latente_y_reparam.png")


def fig_13_gan_minimax_y_nash():
    apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 4.7), gridspec_kw={"width_ratios": [1.18, 1.0]})
    fig.suptitle("Redes Generativas Adversarias (GAN): Arquitectura Minimax y No-Convergencia en Equilibrio de Nash", fontsize=12.6, fontweight="bold", color=PALETTE["navy"], y=1.02)

    # Panel 1: GAN flow
    ax = axes[0]
    ax.set_xlim(0, 11.5)
    ax.set_ylim(0, 7.4)
    ax.axis("off")
    ax.set_title("1. Juego adversarial Generador ($G$) vs. Discriminador ($D$)", color=PALETTE["navy"])

    draw_box(ax, 0.3, 4.9, 2.1, 1.25, "Ruido latente\n$z \\sim \\mathcal{N}(0,I)$\n(ej. dim 100)", PALETTE["purple_light"], PALETTE["purple"], fontsize=8.1, bold=True)
    draw_arrow(ax, 2.45, 5.52, 3.05, 5.52, color=PALETTE["purple"], lw=1.6)
    draw_box(ax, 3.1, 4.75, 2.45, 1.55, "Generador $G_\\alpha(z)$\n(ConvTranspose +\nBN + ReLU + tanh)", PALETTE["sky"], PALETTE["blue"], fontsize=7.9, bold=True)
    draw_arrow(ax, 5.6, 5.52, 6.25, 4.75, color=PALETTE["blue"], lw=1.6)
    ax.text(6.05, 5.55, "Falsa $\\tilde{x}$", fontsize=8.1, fontweight="bold", color=PALETTE["blue"])

    draw_box(ax, 0.3, 2.45, 2.3, 1.25, "Datos reales\n$x \\sim p_{\\mathrm{data}}$", PALETTE["green_light"], PALETTE["green"], fontsize=8.3, bold=True)
    draw_arrow(ax, 2.65, 3.08, 6.25, 3.85, color=PALETTE["green"], lw=1.6)
    ax.text(4.45, 3.18, "Real $x$", fontsize=8.1, fontweight="bold", color=PALETTE["green"])

    draw_box(ax, 6.3, 3.5, 2.6, 1.7, "Discriminador\n$D_\\theta(x)$\n(Conv + LeakyReLU\n+ Sigmoid)", PALETTE["amber_light"], PALETTE["amber"], fontsize=7.8, bold=True)
    draw_arrow(ax, 8.95, 4.35, 9.5, 4.35, color=PALETTE["amber"], lw=1.6)
    draw_box(ax, 9.55, 3.7, 1.75, 1.3, "$D(x)\\in[0,1]$\n1 = Real\n0 = Falsa", PALETTE["red_light"], PALETTE["red"], fontsize=8.0, bold=True)

    draw_box(ax, 0.3, 0.3, 11.0, 1.8,
             "Juego Minimax:  $\\min_G \\max_D V(D,G) = \\mathbb{E}_{x}[\\log D(x)] + \\mathbb{E}_{z}[\\log(1 - D(G(z)))]$\n"
             "• En la práctica, $G$ maximiza $\\log D(G(z))$ (pérdida no saturante) para evitar gradientes nulos.\n"
             "• Equilibrio ideal: $p_g = p_{\\mathrm{data}}$ y $D^*(x) = 0,5$ (incapaz de distinguir reales de falsas).",
             PALETTE["gray_light"], PALETTE["border"], fontsize=7.9, bold=False)

    # Panel 2: Exact simulation of V = xy with gradient descent/ascent (GAN slides pp. 80-84)
    ax = axes[1]
    ax.set_title("2. Contraejemplo $V(x,y)=xy$: oscilación divergente", color=PALETTE["navy"])
    alpha = 0.12
    x_v, y_v = 1.0, 1.0
    xs, ys, vs = [x_v], [y_v], [x_v * y_v]
    for _ in range(140):
        dx = alpha * y_v
        dy = -alpha * x_v
        x_v += dx
        y_v += dy
        xs.append(x_v)
        ys.append(y_v)
        vs.append(x_v * y_v)
    t = np.arange(len(xs))
    ax.plot(t, xs, color=PALETTE["blue"], lw=1.8, label="$x(t)$ (maximiza: $\\Delta x = +\\alpha y$)")
    ax.plot(t, ys, color=PALETTE["amber"], lw=1.8, label="$y(t)$ (minimiza: $\\Delta y = -\\alpha x$)")
    ax.axhline(0, color=PALETTE["green"], lw=1.4, ls="--", label="Equilibrio de Nash $(0, 0)$")
    ax.set_xlabel("Iteración $t$")
    ax.set_ylabel("Valor de los parámetros")
    ax.set_ylim(-3.6, 3.6)
    ax.text(70, -3.15, "SGD simultáneo NO converge al equilibrio $(0,0)$:\namplitud creciente → ilustra inestabilidad de GAN.",
            ha="center", fontsize=8.0, fontweight="bold", color=PALETTE["red"],
            bbox=dict(boxstyle="round,pad=0.24", facecolor=PALETTE["red_light"], edgecolor=PALETTE["red"], lw=0.7))
    ax.legend(loc="upper left", fontsize=8.0, framealpha=0.95)

    fig.tight_layout()
    save_fig(fig, "13_gan_minimax_y_nash.png")


def fig_13_conv_transpuesta():
    apply_style()
    fig, ax = plt.subplots(figsize=(13.0, 4.3))
    ax.set_xlim(0, 15.2)
    ax.set_ylim(0, 5.5)
    ax.axis("off")
    ax.set_title("Capa Convolutiva Transpuesta (ConvTranspose2d): ejemplo oficial resuelto paso a paso (s=1, p=0)", fontsize=12.4, fontweight="bold", color=PALETTE["navy"], pad=8)

    def draw_mat(m, x0, y0, cell=0.75, fc=PALETTE["white"], ec=PALETTE["gray"], title="", hi_all=False):
        r_n, c_n = m.shape
        for r in range(r_n):
            for c in range(c_n):
                rect = patches.Rectangle((x0 + c * cell, y0 + (r_n - 1 - r) * cell), cell, cell, facecolor=fc, edgecolor=ec, lw=1.3 if hi_all else 0.95)
                ax.add_patch(rect)
                ax.text(x0 + (c + 0.5) * cell, y0 + (r_n - 1 - r + 0.5) * cell, f"{m[r, c]}", ha="center", va="center", fontsize=10, fontweight="bold", color=PALETTE["navy"])
        ax.text(x0 + c_n * cell / 2, y0 + r_n * cell + 0.2, title, ha="center", fontsize=9.0, fontweight="bold", color=PALETTE["navy"])

    inp = np.array([[0, 1], [2, 3]])
    ker = np.array([[4, 1], [2, 3]])
    out = np.array([[0, 4, 1], [8, 16, 6], [4, 12, 9]])

    draw_mat(inp, 0.3, 2.35, cell=0.82, fc=PALETTE["sky"], ec=PALETTE["blue"], title="Entrada (2×2)", hi_all=True)
    ax.text(2.45, 3.17, "⊛ᵀ", ha="center", va="center", fontsize=17, fontweight="bold", color=PALETTE["navy"])
    draw_mat(ker, 2.95, 2.35, cell=0.82, fc=PALETTE["amber_light"], ec=PALETTE["amber"], title="Kernel (2×2)", hi_all=True)
    draw_arrow(ax, 4.8, 3.17, 5.5, 3.17, color=PALETTE["navy"], lw=1.8)

    # Intermediate scaled contributions box
    draw_box(ax, 5.55, 1.75, 5.3, 2.9,
             "Cada píxel $x_{ij}$ escala el kernel 2×2\ny se suma en su ventana desplazada (s=1):\n\n"
             "• $0 \\cdot K$ en [0:2, 0:2]  +  $1 \\cdot K$ en [0:2, 1:3]\n"
             "• $2 \\cdot K$ en [1:3, 0:2]  +  $3 \\cdot K$ en [1:3, 1:3]\n\n"
             "Ej. centro (1,1): $0\\cdot3 + 1\\cdot2 + 2\\cdot1 + 3\\cdot4 = 16$",
             PALETTE["gray_light"], PALETTE["border"], fontsize=8.3)
    draw_arrow(ax, 10.95, 3.17, 11.65, 3.17, color=PALETTE["navy"], lw=1.8)

    draw_mat(out, 11.8, 1.95, cell=0.85, fc=PALETTE["green_light"], ec=PALETTE["green"], title="Salida (3×3)", hi_all=True)

    draw_box(ax, 0.3, 0.18, 14.5, 1.25,
             "Fórmula de dimensiones:   $O_h = (I_h - 1)\\cdot s_h + K_h - 2p$,   $O_w = (I_w - 1)\\cdot s_w + K_w - 2p$   (aquí: $(2-1)\\cdot 1 + 2 - 0 = 3$)\n"
             "Matiz clave de examen: NO es una deconvolución exacta (no invierte los valores originales; solo invierte las dimensiones haciendo upsampling aprendible).",
             PALETTE["sky"], PALETTE["blue"], fontsize=8.4, bold=False)

    fig.tight_layout()
    save_fig(fig, "13_convolucion_transpuesta.png")


def fig_14_difusion_ddpm_y_ldm():
    apply_style()
    fig, axes = plt.subplots(2, 1, figsize=(14.2, 6.4), gridspec_kw={"height_ratios": [1.05, 1.0]})
    fig.suptitle("Modelos de Difusión: Cadena de Markov DDPM (Ho et al., 2020) y Difusión Latente / Stable Diffusion (Rombach et al., 2022)", fontsize=12.4, fontweight="bold", color=PALETTE["navy"], y=1.01)

    # Top: DDPM Forward & Reverse + schedule mini-inset
    ax = axes[0]
    ax.set_xlim(0, 15.5)
    ax.set_ylim(0, 4.7)
    ax.axis("off")
    ax.set_title("1. DDPM en espacio de píxeles: proceso directo fijo $q$ y proceso inverso aprendido $p_\\theta$ (U-Net)", loc="left", fontsize=10.3, color=PALETTE["navy"])

    nodes = [
        (0.5, "$\\mathbf{x}_0$\nDato real", PALETTE["green_light"], PALETTE["green"]),
        (3.4, "$\\mathbf{x}_{t-1}$\nRuido parcial", PALETTE["sky"], PALETTE["blue"]),
        (6.4, "$\\mathbf{x}_t$\nMás ruido", PALETTE["amber_light"], PALETTE["amber"]),
        (9.5, "$\\mathbf{x}_T$\n$\\mathcal{N}(\\mathbf{0},\\mathbf{I})$", PALETTE["red_light"], PALETTE["red"]),
    ]
    for nx, txt, fc, ec in nodes:
        draw_box(ax, nx, 1.45, 1.9, 1.25, txt, fc, ec, fontsize=8.6, bold=True)

    # Forward arrows (top)
    for x1, x2, lbl in [(2.45, 3.35, "···"), (5.35, 6.35, "$q(\\mathbf{x}_t|\\mathbf{x}_{t-1})$"), (8.35, 9.45, "···")]:
        draw_arrow(ax, x1, 2.38, x2, 2.38, color=PALETTE["red"], lw=1.8)
        ax.text((x1 + x2) / 2, 2.68, lbl, ha="center", fontsize=8.2, fontweight="bold", color=PALETTE["red"])

    # Closed-form jump arrow
    ax.annotate("", xy=(7.35, 2.75), xytext=(1.45, 2.75),
                arrowprops=dict(arrowstyle="-|>", connectionstyle="arc3,rad=-0.16", color=PALETTE["purple"], lw=1.9, ls="--"))
    ax.text(5.3, 4.08, "Forma cerrada en 1 paso: $\\mathbf{x}_t = \\sqrt{\\bar{\\alpha}_t}\\,\\mathbf{x}_0 + \\sqrt{1-\\bar{\\alpha}_t}\\,\\boldsymbol{\\epsilon}$   ($\\alpha_t = 1-\\beta_t,\\; \\bar{\\alpha}_t = \\prod_{i=1}^t \\alpha_i$)",
            ha="center", fontsize=8.3, fontweight="bold", color=PALETTE["purple"])

    # Reverse arrows (bottom)
    for x1, x2, lbl in [(9.45, 8.35, "···"), (6.35, 5.35, "$p_\\theta(\\mathbf{x}_{t-1}|\\mathbf{x}_t)$"), (3.35, 2.45, "···")]:
        draw_arrow(ax, x1, 1.72, x2, 1.72, color=PALETTE["blue"], lw=1.8)
        ax.text((x1 + x2) / 2, 1.25, lbl, ha="center", fontsize=8.2, fontweight="bold", color=PALETTE["blue"])

    # Training box on right
    draw_box(ax, 11.75, 0.35, 3.55, 3.35,
             "Entrenamiento DDPM\n(U-Net + Time Embedding)\n\n"
             "1. Muestrear $\\mathbf{x}_0, t, \\boldsymbol{\\epsilon}$\n"
             "2. Calcular $\\mathbf{x}_t$ en 1 paso\n"
             "3. Minimizar pérdida:\n"
             "$\\|\\boldsymbol{\\epsilon} - \\boldsymbol{\\epsilon}_\\theta(\\mathbf{x}_t, t)\\|_2^2$\n"
             "4. Paso descenso (signo −!)\n\n"
             "Plan: $\\beta_1 < \\dots < \\beta_T$\n"
             "$\\Rightarrow \\bar{\\alpha}_1 > \\dots > \\bar{\\alpha}_T \\to 0$",
             PALETTE["gray_light"], PALETTE["navy"], fontsize=7.9)

    ax.text(5.8, 0.48, "Muestreo (Generación): partir de $\\mathbf{x}_T \\sim \\mathcal{N}(0,I)$ e iterar $t=T\\dots 1$ restando el ruido predicho $\\boldsymbol{\\epsilon}_\\theta(\\mathbf{x}_t,t)$ (con $\\boldsymbol{\\epsilon}=0$ en $t=1$).",
            ha="center", fontsize=8.1, color=PALETTE["navy"], fontweight="bold")

    # Bottom: Latent Diffusion Model (Stable Diffusion)
    ax = axes[1]
    ax.set_xlim(0, 15.5)
    ax.set_ylim(0, 4.1)
    ax.axis("off")
    ax.set_title("2. Difusión Latente / Stable Diffusion (difusión acelerada en espacio latente + condicionamiento multimodal)", loc="left", fontsize=10.3, color=PALETTE["navy"])

    draw_box(ax, 0.3, 1.55, 1.45, 1.15, "Imagen\n$\\mathbf{x}_0$", PALETTE["green_light"], PALETTE["green"], fontsize=8.5, bold=True)
    draw_arrow(ax, 1.8, 2.12, 2.25, 2.12, color=PALETTE["navy"])
    draw_box(ax, 2.3, 1.55, 1.45, 1.15, "Encoder\n$E$", PALETTE["sky"], PALETTE["blue"], fontsize=8.6, bold=True)
    draw_arrow(ax, 3.8, 2.12, 4.25, 2.12, color=PALETTE["navy"])

    # Latent space box
    lat = patches.FancyBboxPatch((4.25, 1.0), 6.95, 2.45, boxstyle="round,pad=0.05,rounding_size=0.22",
                                 facecolor="#F5F3FF", edgecolor=PALETTE["purple"], lw=1.6, ls="--")
    ax.add_patch(lat)
    ax.text(7.72, 3.22, "ESPACIO LATENTE DE BAJA DIMENSIÓN (mucho más rápido que en píxeles)", ha="center", fontsize=8.0, fontweight="bold", color=PALETTE["purple"])

    draw_box(ax, 4.5, 1.55, 1.15, 1.15, "$\\mathbf{z}_0$", PALETTE["purple_light"], PALETTE["purple"], fontsize=9.2, bold=True)
    draw_arrow(ax, 5.7, 2.12, 6.25, 2.12, color=PALETTE["red"], lw=1.6)
    ax.text(5.98, 2.42, "Dif.\ndir.", ha="center", fontsize=7.0, color=PALETTE["red"])
    draw_box(ax, 6.3, 1.55, 1.15, 1.15, "$\\mathbf{z}_T$", PALETTE["red_light"], PALETTE["red"], fontsize=9.2, bold=True)
    draw_arrow(ax, 7.5, 2.12, 8.0, 2.12, color=PALETTE["blue"], lw=1.6)
    draw_box(ax, 8.05, 1.35, 2.9, 1.55, "Denoising U-Net $\\boldsymbol{\\epsilon}_\\theta$\n(T pasos + Time Emb.)\nCross-Attention (Q, K, V)\no Concatenación", PALETTE["sky"], PALETTE["blue"], fontsize=7.7, bold=True)

    draw_arrow(ax, 11.2, 2.12, 11.7, 2.12, color=PALETTE["navy"])
    draw_box(ax, 11.75, 1.55, 1.45, 1.15, "Decoder\n$D$", PALETTE["teal_light"], PALETTE["teal"], fontsize=8.6, bold=True)
    draw_arrow(ax, 13.25, 2.12, 13.7, 2.12, color=PALETTE["navy"])
    draw_box(ax, 13.75, 1.55, 1.5, 1.15, "Imagen\n$\\hat{\\mathbf{x}}_0$", PALETTE["green_light"], PALETTE["green"], fontsize=8.5, bold=True)

    # Conditioning encoder below
    draw_box(ax, 4.5, 0.08, 3.1, 0.72, "Condición: Texto / Mapa semántico / Img.", PALETTE["amber_light"], PALETTE["amber"], fontsize=7.6, bold=True)
    draw_arrow(ax, 7.65, 0.44, 8.15, 0.44, color=PALETTE["amber"], lw=1.5)
    draw_box(ax, 8.2, 0.08, 2.6, 0.72, "Codificador dominio $\\tau_\\theta$", PALETTE["amber_light"], PALETTE["amber"], fontsize=7.9, bold=True)
    draw_arrow(ax, 9.5, 0.83, 9.5, 1.32, color=PALETTE["amber"], lw=1.8)

    fig.tight_layout()
    save_fig(fig, "14_difusion_ddpm_y_ldm.png")


def fig_14_unet_arquitectura():
    apply_style()
    fig, ax = plt.subplots(figsize=(14.0, 5.4))
    ax.set_xlim(0, 15.6)
    ax.set_ylim(0, 7.6)
    ax.axis("off")
    ax.set_title(
        "Arquitectura U-Net en Modelos de Difusión: Ruta Contractiva, Cuello de Botella, Ruta Expansiva y Conexiones de Salto",
        fontsize=12.4,
        fontweight="bold",
        color=PALETTE["navy"],
        pad=10,
    )

    # Column labels
    ax.text(3.3, 7.18, "RUTA CONTRACTIVA (ENCODER)\nCaptura contexto global (↓ resolución, ↑ canales)", ha="center", va="center", fontsize=8.8, fontweight="bold", color=PALETTE["blue"])
    ax.text(7.8, 7.18, "CUELLO DE BOTELLA\nRepresentación más abstracta", ha="center", va="center", fontsize=8.5, fontweight="bold", color=PALETTE["purple"])
    ax.text(12.3, 7.18, "RUTA EXPANSIVA (DECODER)\nRecupera resolución espacial (↑ resolución, ↓ canales)", ha="center", va="center", fontsize=8.8, fontweight="bold", color=PALETTE["teal"])

    # Input & Output boxes
    draw_box(ax, 0.2, 5.35, 1.55, 1.05, "Entrada\n$\\mathbf{x}_t$\n(imagen\nruidosa)", PALETTE["amber_light"], PALETTE["amber"], fontsize=8.1, bold=True)
    draw_arrow(ax, 1.8, 5.88, 2.25, 5.88, color=PALETTE["navy"], lw=1.7)

    draw_box(ax, 13.85, 5.35, 1.55, 1.05, "Salida\n$\\boldsymbol{\\epsilon}_\\theta(\\mathbf{x}_t,t)$\n(ruido\npredicho)", PALETTE["green_light"], PALETTE["green"], fontsize=8.1, bold=True)

    # Contracting levels (left descending)
    enc_levels = [
        (2.3, 5.35, 2.2, 1.05, "Nivel 1 (H × W)\n2×[Conv 3×3 + BN + ReLU]\n64 canales"),
        (3.15, 3.65, 2.2, 1.05, "Nivel 2 (H/2 × W/2)\n2×[Conv 3×3 + BN + ReLU]\n128 canales"),
        (4.0, 1.95, 2.2, 1.05, "Nivel 3 (H/4 × W/4)\n2×[Conv 3×3 + BN + ReLU]\n256 canales"),
    ]
    for x0, y0, w, h, txt in enc_levels:
        draw_box(ax, x0, y0, w, h, txt, PALETTE["sky"], PALETTE["blue"], fontsize=7.6, bold=True)

    # Downsampling arrows (MaxPool)
    draw_arrow(ax, 3.4, 5.32, 3.85, 4.74, color=PALETTE["red"], lw=1.8)
    ax.text(2.45, 4.98, "MaxPool 2×2\n(↓ resolución)", ha="center", fontsize=7.3, fontweight="bold", color=PALETTE["red"])
    draw_arrow(ax, 4.25, 3.62, 4.7, 3.04, color=PALETTE["red"], lw=1.8)
    ax.text(3.3, 3.28, "MaxPool 2×2\n(↓ resolución)", ha="center", fontsize=7.3, fontweight="bold", color=PALETTE["red"])
    draw_arrow(ax, 5.1, 1.92, 6.45, 1.12, color=PALETTE["red"], lw=1.8)
    ax.text(5.1, 1.28, "MaxPool 2×2", ha="center", fontsize=7.3, fontweight="bold", color=PALETTE["red"])

    # Bottleneck
    draw_box(ax, 6.5, 0.55, 2.6, 1.08, "Bottleneck (H/8 × W/8)\nConv 3×3 + Atención\n512 canales", PALETTE["purple_light"], PALETTE["purple"], fontsize=7.8, bold=True)

    # Expansive levels (right ascending)
    dec_levels = [
        (9.4, 1.95, 2.25, 1.05, "Nivel 3 (H/4 × W/4)\nConcat + 2×Conv 3×3\n256 canales"),
        (10.25, 3.65, 2.25, 1.05, "Nivel 2 (H/2 × W/2)\nConcat + 2×Conv 3×3\n128 canales"),
        (11.1, 5.35, 2.25, 1.05, "Nivel 1 (H × W)\nConcat + Conv 1×1\n64 → canales img."),
    ]
    for x0, y0, w, h, txt in dec_levels:
        draw_box(ax, x0, y0, w, h, txt, PALETTE["teal_light"], PALETTE["teal"], fontsize=7.6, bold=True)

    # Upsampling arrows
    draw_arrow(ax, 9.15, 1.12, 10.45, 1.92, color=PALETTE["green"], lw=1.8)
    ax.text(10.55, 1.28, "Upsampling /\nConvTransp.", ha="center", fontsize=7.3, fontweight="bold", color=PALETTE["green"])
    draw_arrow(ax, 10.85, 3.04, 11.3, 3.62, color=PALETTE["green"], lw=1.8)
    ax.text(12.25, 3.28, "Upsampling 2×\n(↑ resolución)", ha="center", fontsize=7.3, fontweight="bold", color=PALETTE["green"])
    draw_arrow(ax, 11.7, 4.74, 12.15, 5.32, color=PALETTE["green"], lw=1.8)
    ax.text(13.1, 4.98, "Upsampling 2×\n(↑ resolución)", ha="center", fontsize=7.3, fontweight="bold", color=PALETTE["green"])
    draw_arrow(ax, 13.4, 5.88, 13.8, 5.88, color=PALETTE["navy"], lw=1.7)

    # Horizontal Skip Connections (concatenation)
    skips = [
        (4.55, 5.88, 11.05, 5.88, "Skip Connection (concatenación) — preserva bordes y detalles finos"),
        (5.40, 4.18, 10.20, 4.18, "Skip Connection (concatenación de mapas de rasgos)"),
        (6.25, 2.48, 9.35, 2.48, "Skip Connection"),
    ]
    for x1, y1, x2, y2, lbl in skips:
        draw_arrow(ax, x1, y1, x2, y2, color=PALETTE["navy"], lw=1.8, ls="--", zorder=3)
        ax.text((x1 + x2) / 2, y1 + 0.16, lbl, ha="center", va="bottom", fontsize=7.55, fontweight="bold", color=PALETTE["navy"],
                bbox=dict(boxstyle="round,pad=0.18", facecolor=PALETTE["white"], edgecolor="none", alpha=0.96), zorder=6)

    # Time Embedding & Conditioning injection badge
    draw_box(
        ax, 5.55, 4.82, 4.5, 0.72,
        "Inyección en cada bloque:\nTime Embedding $t$ (+ Cross-Attention texto en LDM)",
        PALETTE["amber_light"], PALETTE["amber"], PALETTE["navy"], fontsize=7.55, bold=True, zorder=5
    )
    draw_arrow(ax, 7.8, 4.8, 7.8, 1.66, color=PALETTE["amber"], lw=1.5, ls=":", zorder=2)

    # Key takeaway footer
    draw_box(
        ax, 0.25, 0.02, 15.1, 0.42,
        "Clave de examen: la forma en «U» asegura misma resolución de entrada y salida; las Skip Connections fusionan el «qué» (contexto profundo) con el «dónde» (detalles locales).",
        PALETTE["gray_light"], PALETTE["border"], PALETTE["navy"], fontsize=7.9, bold=True, lw=0.9
    )

    fig.tight_layout()
    save_fig(fig, "14_unet_arquitectura.png")


if __name__ == "__main__":
    fig_11_disc_gen_y_kl()
    fig_12_autoencoder_arquitectura_y_variantes()
    fig_12_ae_vae_reparam()
    fig_13_gan_minimax_y_nash()
    fig_13_conv_transpuesta()
    fig_14_difusion_ddpm_y_ldm()
    fig_14_unet_arquitectura()
    print("Bloque 4: 7 figuras generadas (incluyendo AE variantes y U-Net).")
