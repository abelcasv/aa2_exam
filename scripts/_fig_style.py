"""Estilo visual unificado para todas las figuras de referencia de AA2."""

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches

# Paleta académica sobria y de alto contraste (apta para pantalla e impresión)
PALETTE = {
    "navy": "#1B365D",
    "blue": "#2B6CB0",
    "sky": "#EBF4FF",
    "teal": "#0D9488",
    "teal_light": "#CCFBF1",
    "amber": "#D97706",
    "amber_light": "#FEF3C7",
    "red": "#DC2626",
    "red_light": "#FEE2E2",
    "purple": "#7C3AED",
    "purple_light": "#EDE9FE",
    "green": "#15803D",
    "green_light": "#DCFCE7",
    "gray_dark": "#1F2937",
    "gray": "#4B5563",
    "gray_mid": "#9CA3AF",
    "gray_light": "#F3F4F6",
    "border": "#CBD5E1",
    "white": "#FFFFFF",
}

ROOT_DIR = Path(__file__).resolve().parent.parent
IMG_DIR = ROOT_DIR / "assets" / "img"
IMG_DIR.mkdir(parents=True, exist_ok=True)


def apply_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "axes.edgecolor": PALETTE["border"],
        "axes.linewidth": 0.9,
        "axes.grid": True,
        "grid.color": "#E5E7EB",
        "grid.linestyle": "--",
        "grid.linewidth": 0.6,
        "xtick.color": PALETTE["gray"],
        "ytick.color": PALETTE["gray"],
        "text.color": PALETTE["gray_dark"],
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.16,
    })


def draw_box(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    text: str,
    facecolor: str = PALETTE["sky"],
    edgecolor: str = PALETTE["blue"],
    textcolor: str = PALETTE["gray_dark"],
    fontsize: float = 9.5,
    bold: bool = False,
    lw: float = 1.4,
    rounding: float = 0.08,
    zorder: int = 3,
):
    patch = patches.FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.02,rounding_size={rounding}",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=lw,
        zorder=zorder,
    )
    ax.add_patch(patch)
    ax.text(
        x + w / 2,
        y + h / 2,
        text,
        ha="center",
        va="center",
        color=textcolor,
        fontsize=fontsize,
        fontweight="bold" if bold else "normal",
        zorder=zorder + 1,
        linespacing=1.25,
    )
    return patch


def draw_arrow(
    ax,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    color: str = PALETTE["gray_dark"],
    lw: float = 1.4,
    style: str = "-|>",
    rad: float = 0.0,
    ls: str = "-",
    zorder: int = 2,
):
    ax.annotate(
        "",
        xy=(x2, y2),
        xytext=(x1, y1),
        arrowprops=dict(
            arrowstyle=style,
            color=color,
            lw=lw,
            linestyle=ls,
            connectionstyle=f"arc3,rad={rad}",
            shrinkA=1,
            shrinkB=1,
        ),
        zorder=zorder,
    )


def save_fig(fig, filename: str) -> Path:
    out = IMG_DIR / filename
    fig.savefig(out, dpi=200, bbox_inches="tight", pad_inches=0.16, facecolor="white")
    plt.close(fig)
    return out
