"""Compilador maestro para AA2:
1. Genera los 4 Markdowns por bloque y el Markdown maestro unificado en `compilados/`.
2. Convierte a PDF profesional (vía XeLaTeX offline) los 4 bloques, el maestro completo,
   el dossier de repaso de examen y (opcionalmente con `--modules`) los 14 módulos individuales.
"""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
APUNTES_DIR = ROOT / "apuntes"
ANEXOS_DIR = ROOT / "anexos"
REPASO_DIR = ROOT / "repaso-examen"
COMPILADOS_DIR = ROOT / "compilados"
PDF_DIR = ROOT / "pdf"
BUILD_DIR = ROOT / "build"
IMG_DIR = ROOT / "assets" / "img"

BLOCKS = [
    (
        "bloque-1-fundamentos",
        "Bloque 1 · Fundamentos y Entrenamiento de Redes Neuronales",
        [
            APUNTES_DIR / "bloque-1-fundamentos" / "01-historia-fundamentos-y-mlp.md",
            APUNTES_DIR / "bloque-1-fundamentos" / "02-funciones-de-activacion.md",
            APUNTES_DIR / "bloque-1-fundamentos" / "03-optimizacion-y-gradientes.md",
            APUNTES_DIR / "bloque-1-fundamentos" / "04-regularizacion-y-batch-norm.md",
            ANEXOS_DIR / "articulos-clasicos-resumen.md",
        ],
    ),
    (
        "bloque-2-vision-cnn",
        "Bloque 2 · Visión Artificial y Redes Convolutivas (CNN)",
        [
            APUNTES_DIR / "bloque-2-vision-cnn" / "05-redes-convolutivas.md",
            APUNTES_DIR / "bloque-2-vision-cnn" / "06-arquitecturas-cnn.md",
            APUNTES_DIR / "bloque-2-vision-cnn" / "07-transfer-learning.md",
        ],
    ),
    (
        "bloque-3-secuencias-pln-transformers",
        "Bloque 3 · Secuencias, Lenguaje Natural y Transformers",
        [
            APUNTES_DIR / "bloque-3-secuencias-pln-transformers" / "08-word-embeddings-y-lm.md",
            APUNTES_DIR / "bloque-3-secuencias-pln-transformers" / "09-rnn-lstm-gru-y-bilstm.md",
            APUNTES_DIR / "bloque-3-secuencias-pln-transformers" / "10-transformers-y-llms.md",
        ],
    ),
    (
        "bloque-4-modelos-generativos",
        "Bloque 4 · Modelos Generativos Profundos",
        [
            APUNTES_DIR / "bloque-4-modelos-generativos" / "11-fundamentos-generativos-y-kl.md",
            APUNTES_DIR / "bloque-4-modelos-generativos" / "12-autoencoders-y-vae.md",
            APUNTES_DIR / "bloque-4-modelos-generativos" / "13-gan-y-conv-transpuesta.md",
            APUNTES_DIR / "bloque-4-modelos-generativos" / "14-modelos-de-difusion-y-ldm.md",
        ],
    ),
]

REPASO_FILES = [
    REPASO_DIR / "formulario-maestro.md",
    REPASO_DIR / "tablas-comparativas.md",
    REPASO_DIR / "erratas-y-trampas-diapositivas.md",
    REPASO_DIR / "preguntas-y-ejercicios-tipo.md",
]


def _read_md(path: Path) -> str:
    return path.read_text(encoding="utf-8").strip()


def _rewrite_paths_for_compilados(text: str) -> str:
    # From apuntes/bloque-X/*.md -> compilados/*.md
    text = text.replace("../../assets/img/", "../assets/img/")
    text = text.replace("../../anexos/", "../anexos/")
    text = text.replace("../../repaso-examen/", "../repaso-examen/")
    return text


def build_compiled_markdowns() -> dict[str, Path]:
    COMPILADOS_DIR.mkdir(parents=True, exist_ok=True)
    outputs: dict[str, Path] = {}

    # 1. Four block Markdowns
    for slug, title, files in BLOCKS:
        parts = [f"# {title}\n\n> Compilación automática por bloque — Aprendizaje Automático II (ULPGC).\n\n---\n"]
        for f in files:
            parts.append(_rewrite_paths_for_compilados(_read_md(f)))
        out_path = COMPILADOS_DIR / f"{slug}.md"
        out_path.write_text("\n\n---\n\n".join(parts) + "\n", encoding="utf-8")
        outputs[slug] = out_path

    # 2. Master unified Markdown
    master_parts = [
        "# Aprendizaje Automático II — Apuntes Maestros Completos\n\n"
        "> **Grado en Ciencia e Ingeniería de Datos (EII-ULPGC)** — Documento unificado con los 4 bloques temáticos (14 módulos), "
        "anexo de los 3 artículos clásicos, formulario maestro, tablas comparativas, registro de erratas y preguntas de desarrollo.\n\n---"
    ]
    for _, title, files in BLOCKS:
        master_parts.append(f"# {title}")
        for f in files:
            master_parts.append(_rewrite_paths_for_compilados(_read_md(f)))
    master_parts.append("# Repaso Final de Examen")
    for rf in REPASO_FILES:
        master_parts.append(_rewrite_paths_for_compilados(_read_md(rf)))

    master_path = COMPILADOS_DIR / "AA2-apuntes-completos.md"
    master_path.write_text("\n\n---\n\n".join(master_parts) + "\n", encoding="utf-8")
    outputs["master"] = master_path

    # 3. Exam review compiled Markdown
    repaso_parts = [
        "# Dossier de Repaso Final — Aprendizaje Automático II\n\n"
        "> Formulario maestro unificado, tablas comparativas de decisión rápida, registro de erratas de las diapositivas y banco de preguntas de desarrollo resueltas.\n\n---"
    ]
    for rf in REPASO_FILES:
        repaso_parts.append(_rewrite_paths_for_compilados(_read_md(rf)))
    repaso_path = COMPILADOS_DIR / "repaso-examen-completo.md"
    repaso_path.write_text("\n\n---\n\n".join(repaso_parts) + "\n", encoding="utf-8")
    outputs["repaso"] = repaso_path

    return outputs


# ---------------- Markdown -> XeLaTeX converter ----------------

UNICODE_MATH_MAP = {
    "→": r"$\rightarrow$",
    "←": r"$\leftarrow$",
    "↔": r"$\leftrightarrow$",
    "⇒": r"$\Rightarrow$",
    "⊃": r"$\supset$",
    "×": r"$\times$",
    "·": r"\textperiodcentered{}",
    "≤": r"$\leq$",
    "≥": r"$\geq$",
    "≠": r"$\neq$",
    "≈": r"$\approx$",
    "±": r"$\pm$",
    "−": r"$-$",
    "∞": r"$\infty$",
    "∈": r"$\in$",
    "∉": r"$\notin$",
    "√": r"$\sqrt{}$",
    "⌊": r"$\lfloor$",
    "⌋": r"$\rfloor$",
    "⊗": r"$\otimes$",
    "⊙": r"$\odot$",
    "α": r"$\alpha$",
    "β": r"$\beta$",
    "γ": r"$\gamma$",
    "δ": r"$\delta$",
    "ε": r"$\varepsilon$",
    "ϵ": r"$\epsilon$",
    "η": r"$\eta$",
    "θ": r"$\theta$",
    "λ": r"$\lambda$",
    "μ": r"$\mu$",
    "ρ": r"$\rho$",
    "σ": r"$\sigma$",
    "τ": r"$\tau$",
    "φ": r"$\varphi$",
    "Φ": r"$\Phi$",
    "Σ": r"$\Sigma$",
    "Ω": r"$\Omega$",
    "²": r"$^2$",
    "³": r"$^3$",
    "⚠️": r"\textbf{[ATENCIÓN]}",
    "⚠": r"\textbf{[ATENCIÓN]}",
    "—": "---",
    "–": "--",
    "«": "«",
    "»": "»",
}


def _escape_prose(text: str) -> str:
    """Escapa caracteres especiales LaTeX en texto normal (fuera de matemáticas/código)."""
    # Replace backslashes first with a token
    text = text.replace("\\", "TEXBACKSLASHTOKEN")
    for ch, rep in [
        ("&", r"\&"),
        ("%", r"\%"),
        ("#", r"\#"),
        ("_", r"\_"),
        ("{", r"\{"),
        ("}", r"\}"),
        ("~", r"\textasciitilde{}"),
        ("^", r"\textasciicircum{}"),
    ]:
        text = text.replace(ch, rep)
    text = text.replace("TEXBACKSLASHTOKEN", r"\textbackslash{}")
    for uni, rep in UNICODE_MATH_MAP.items():
        if uni in text:
            text = text.replace(uni, rep)
    return text


def _convert_inline(text: str) -> str:
    """Convierte inline Markdown ($math$, `code`, [link](url), **bold**, *italic*) a LaTeX."""
    placeholders: list[str] = []

    def stash(latex_frag: str) -> str:
        idx = len(placeholders)
        placeholders.append(latex_frag)
        return f"@@PH{idx}@@"

    # 1. Stash inline math $...$ (not $$)
    def repl_math(m):
        inner = m.group(1)
        # Clean stray unicode inside inline math if any
        inner = inner.replace("−", "-").replace("·", r"\cdot ").replace("×", r"\times ")
        return stash(f"${inner}$")

    text = re.sub(r"(?<!\$)\$(?!\$)(.+?)(?<!\\)\$(?!\$)", repl_math, text)

    # 2. Stash inline code `...`
    def repl_code(m):
        code = _escape_prose(m.group(1))
        return stash(rf"\texttt{{{code}}}")

    text = re.sub(r"`([^`]+)`", repl_code, text)

    # 3. Stash links [label](target)
    def repl_link(m):
        lbl = _convert_inline(m.group(1))
        tgt = m.group(2)
        if tgt.startswith("http"):
            return stash(rf"\href{{{tgt}}}{{{lbl}}}")
        return stash(lbl)

    text = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", repl_link, text)

    # 4. Handle HTML <br> inside table cells
    text = re.sub(r"<br\s*/?>", lambda _: stash(r"\newline "), text)

    # 5. Bold+italic, bold, italic (protect placeholders)
    # Escape prose BEFORE applying bold/italic markup so asterisks stay intact
    # Temporarily stash ** and * markers
    parts = re.split(r"(@@PH\d+@@)", text)
    escaped_parts = []
    for p in parts:
        if p.startswith("@@PH") and p.endswith("@@"):
            escaped_parts.append(p)
        else:
            escaped_parts.append(_escape_prose(p))
    text = "".join(escaped_parts)

    text = re.sub(r"\*\*\*(.+?)\*\*\*", r"\\textbf{\\textit{\1}}", text)
    text = re.sub(r"\*\*(.+?)\*\*", r"\\textbf{\1}", text)
    text = re.sub(r"(?<!\*)\*(?!\*)(.+?)(?<!\*)\*(?!\*)", r"\\textit{\1}", text)

    # Restore placeholders (iteratively in case of nesting)
    for _ in range(3):
        if "@@PH" not in text:
            break
        text = re.sub(r"@@PH(\d+)@@", lambda m: placeholders[int(m.group(1))], text)

    return text


def _split_table_row(line: str) -> list[str]:
    r"""Divide una fila Markdown respetando `\|` escapados dentro de matemáticas."""
    s = line.strip()
    if s.startswith("|"):
        s = s[1:]
    if s.endswith("|"):
        s = s[:-1]
    cells: list[str] = []
    buf: list[str] = []
    in_math = False
    in_code = False
    i = 0
    while i < len(s):
        ch = s[i]
        if ch == "`" and not in_math:
            in_code = not in_code
            buf.append(ch)
        elif ch == "$" and not in_code and (i == 0 or s[i - 1] != "\\"):
            in_math = not in_math
            buf.append(ch)
        elif ch == "\\" and i + 1 < len(s) and s[i + 1] == "|":
            buf.append(r"\|" if in_math else "|")
            i += 1
        elif ch == "|" and not in_math and not in_code:
            cells.append("".join(buf).strip())
            buf = []
        else:
            buf.append(ch)
        i += 1
    cells.append("".join(buf).strip())
    return cells


def _render_table(lines: list[str]) -> str:
    rows = [_split_table_row(ln) for ln in lines]
    if len(rows) < 2:
        return ""
    header = rows[0]
    body = rows[2:]  # skip separator row
    ncols = len(header)

    # Heuristic column widths based on average text length (ignoring math commands)
    def clean_len(s: str) -> int:
        s2 = re.sub(r"\\[a-zA-Z]+", "xx", s)
        return max(4, min(42, len(s2)))

    col_scores = [clean_len(h) for h in header]
    for r in body:
        for j in range(min(ncols, len(r))):
            col_scores[j] = max(col_scores[j], min(42, clean_len(r[j])))
    # Soften extreme ratios with sqrt
    weights = [s ** 0.72 for s in col_scores]
    total_w = sum(weights)
    # Available width ~ 0.94\textwidth minus tabcolsep
    avail = 0.96 - 0.022 * ncols
    col_specs = [f">{{\\raggedright\\arraybackslash}}p{{{avail * w / total_w:.3f}\\textwidth}}" for w in weights]

    out = [
        r"\begin{small}",
        rf"\begin{{longtable}}{{{''.join(col_specs)}}}",
        r"\toprule",
        " & ".join(rf"\textbf{{{_convert_inline(h)}}}" for h in header) + r" \\",
        r"\midrule",
        r"\endfirsthead",
        r"\toprule",
        " & ".join(rf"\textbf{{{_convert_inline(h)}}}" for h in header) + r" \\",
        r"\midrule",
        r"\endhead",
        r"\bottomrule",
        r"\endfoot",
    ]
    for r in body:
        padded = r + [""] * (ncols - len(r))
        out.append(" & ".join(_convert_inline(c) for c in padded[:ncols]) + r" \\")
        out.append(r"\addlinespace[2pt]")
    out.append(r"\end{longtable}")
    out.append(r"\end{small}")
    return "\n".join(out)


def _resolve_image_path(rel_path: str, base_dir: Path) -> Path:
    cand = (base_dir / rel_path).resolve()
    if cand.exists():
        return cand
    # Fallback by basename in IMG_DIR
    cand2 = IMG_DIR / Path(rel_path).name
    if cand2.exists():
        return cand2
    raise FileNotFoundError(f"Imagen no encontrada: {rel_path} (desde {base_dir})")


def _render_code_block(code_lines: list[str]) -> str:
    rendered = []
    for cl in code_lines:
        esc = _escape_prose(cl).replace(" ", r"\ ")
        rendered.append(esc if esc else r"\mbox{}")
    body = " \\\\\n".join(rendered)
    return "\\begin{codebox}\n{\\ttfamily\\small\\noindent " + body + "}\n\\end{codebox}"


def markdown_to_latex_body(md_text: str, base_dir: Path, is_book: bool = False) -> str:
    lines = md_text.splitlines()
    out: list[str] = []
    i = 0
    n = len(lines)
    seen_first_section = False
    just_emitted_banner = False

    def next_content_idx(start: int) -> int:
        j = start
        while j < n and (not lines[j].strip() or re.fullmatch(r"-{3,}|\*{3,}", lines[j].strip())):
            j += 1
        return j

    while i < n:
        line = lines[i]
        stripped = line.strip()

        # Blank line
        if not stripped:
            i += 1
            continue

        # Horizontal rule (skip right before an H1 page-break or at the very end of the document)
        if re.fullmatch(r"-{3,}|\*{3,}", stripped):
            j = next_content_idx(i + 1)
            if j >= n or (is_book and re.match(r"^#\s+", lines[j].strip())):
                i += 1
                continue
            out.append(r"\vspace{3pt}\noindent\textcolor{bordergray}{\rule{\linewidth}{0.45pt}}\vspace{3pt}")
            i += 1
            continue

        # Fenced code block
        if stripped.startswith("```"):
            code_lines = []
            i += 1
            while i < n and not lines[i].strip().startswith("```"):
                code_lines.append(lines[i])
                i += 1
            i += 1  # skip closing ```
            out.append(_render_code_block(code_lines))
            continue

        # Display math $$ ... $$
        if stripped.startswith("$$"):
            if stripped.endswith("$$") and len(stripped) > 4:
                math_body = stripped[2:-2].strip()
                i += 1
            else:
                math_lines = [stripped[2:]] if len(stripped) > 2 else []
                i += 1
                while i < n:
                    if lines[i].strip().endswith("$$"):
                        tail = lines[i].strip()[:-2]
                        if tail:
                            math_lines.append(tail)
                        i += 1
                        break
                    math_lines.append(lines[i])
                    i += 1
                math_body = "\n".join(math_lines).strip()
            math_body = math_body.replace("−", "-")
            out.append(f"\\[\n{math_body}\n\\]")
            continue

        # Image ![caption](path) — smooth floating [htbp] prevents giant half-empty page voids
        m_img = re.fullmatch(r"!\[([^\]]*)\]\(([^)]+)\)", stripped)
        if m_img:
            cap = _convert_inline(m_img.group(1))
            img_abs = _resolve_image_path(m_img.group(2), base_dir).as_posix()
            out.append(
                "\\begin{figure}[htbp]\n"
                "  \\centering\n"
                f"  \\includegraphics[width=0.98\\linewidth,height=0.36\\textheight,keepaspectratio]{{{img_abs}}}\n"
                f"  \\caption{{{cap}}}\n"
                "\\end{figure}"
            )
            i += 1
            continue

        # Headings
        m_h = re.match(r"^(#{1,4})\s+(.+)$", stripped)
        if m_h:
            lvl = len(m_h.group(1))
            title_tex = _convert_inline(m_h.group(2).strip())
            if lvl == 1:
                nxt = next_content_idx(i + 1)
                is_block_divider = is_book and nxt < n and bool(re.match(r"^#\s+", lines[nxt].strip()))
                if is_block_divider:
                    # Render block divider as a full-width navy banner right above the next module (ZERO orphan pages!)
                    prefix = "\\FloatBarrier\\clearpage\n" if seen_first_section else ""
                    out.append(
                        f"{prefix}\\phantomsection\n"
                        f"\\addcontentsline{{toc}}{{section}}{{\\textbf{{{title_tex}}}}}\n"
                        f"\\blockbanner{{{title_tex}}}"
                    )
                    seen_first_section = True
                    just_emitted_banner = True
                else:
                    if is_book and seen_first_section and not just_emitted_banner:
                        out.append(rf"\FloatBarrier\clearpage\section{{{title_tex}}}")
                    else:
                        out.append(rf"\section{{{title_tex}}}")
                    seen_first_section = True
                    just_emitted_banner = False
            elif lvl == 2:
                out.append(rf"\needspace{{5\baselineskip}}\subsection{{{title_tex}}}")
            elif lvl == 3:
                out.append(rf"\needspace{{4\baselineskip}}\subsubsection{{{title_tex}}}")
            else:
                out.append(rf"\needspace{{3\baselineskip}}\paragraph{{{title_tex}}}\mbox{{}}\\")
            i += 1
            continue

        # Blockquote (> ...)
        if stripped.startswith(">"):
            q_lines = []
            while i < n and lines[i].strip().startswith(">"):
                q_lines.append(re.sub(r"^>\s?", "", lines[i].strip()))
                i += 1
            q_md = "\n".join(q_lines)
            q_tex = markdown_to_latex_body(q_md, base_dir, is_book=False)
            out.append("\\begin{calloutbox}\n" + q_tex + "\n\\end{calloutbox}")
            continue

        # Markdown Table
        if stripped.startswith("|") and i + 1 < n and re.match(r"^\|[\s:\-|]+\|$", lines[i + 1].strip()):
            t_lines = []
            while i < n and lines[i].strip().startswith("|"):
                t_lines.append(lines[i])
                i += 1
            out.append(_render_table(t_lines))
            continue

        # Lists (unordered or ordered, preserving starting numbers and handling embedded display math)
        if re.match(r"^(\*|-|\d+\.)\s+", stripped):
            base_indent = len(line) - len(line.lstrip(" "))
            m_ord = re.match(r"^(\d+)\.\s+", stripped)
            is_ordered = bool(m_ord)
            env = "enumerate" if is_ordered else "itemize"
            start_opt = f"start={int(m_ord.group(1))}, " if (is_ordered and int(m_ord.group(1)) != 1) else ""
            out.append(rf"\begin{{{env}}}[{start_opt}leftmargin=1.6em, itemsep=2pt, topsep=3pt]")
            sub_open: str | None = None
            has_outer_item = False
            while i < n:
                cur = lines[i]
                cur_s = cur.strip()
                if not cur_s:
                    # Peek ahead to next non-blank line
                    j = i + 1
                    while j < n and not lines[j].strip():
                        j += 1
                    if j < n:
                        nxt = lines[j]
                        nxt_s = nxt.strip()
                        nxt_indent = len(nxt) - len(nxt.lstrip(" "))
                        same_list_item = (
                            nxt_indent == base_indent
                            and (bool(re.match(r"^\d+\.\s+", nxt_s)) if is_ordered else bool(re.match(r"^(\*|-)\s+", nxt_s)))
                        )
                        if same_list_item or nxt_indent > base_indent or (has_outer_item and nxt_s.startswith("$$")):
                            i += 1
                            continue
                    break

                indent = len(cur) - len(cur.lstrip(" "))

                # Embedded display math inside a list item
                if cur_s.startswith("$$") and has_outer_item:
                    if cur_s.endswith("$$") and len(cur_s) > 4:
                        math_body = cur_s[2:-2].strip()
                        i += 1
                    else:
                        math_lines = [cur_s[2:]] if len(cur_s) > 2 else []
                        i += 1
                        while i < n:
                            if lines[i].strip().endswith("$$"):
                                tail = lines[i].strip()[:-2]
                                if tail:
                                    math_lines.append(tail)
                                i += 1
                                break
                            math_lines.append(lines[i])
                            i += 1
                        math_body = "\n".join(math_lines).strip()
                    math_body = math_body.replace("−", "-")
                    out.append(f"\\[\n{math_body}\n\\]")
                    continue

                m_sub = re.match(r"^(\*|-|\d+\.)\s+(.+)$", cur_s)
                if indent > base_indent and m_sub and has_outer_item:
                    sub_env = "enumerate" if re.match(r"^\d+\.", m_sub.group(1)) else "itemize"
                    if sub_open != sub_env:
                        if sub_open:
                            out.append(rf"\end{{{sub_open}}}")
                        out.append(rf"\begin{{{sub_env}}}[leftmargin=1.4em, itemsep=1pt, topsep=1pt]")
                        sub_open = sub_env
                    out.append(rf"\item {_convert_inline(m_sub.group(2))}")
                    i += 1
                elif indent == base_indent and m_sub and (bool(re.match(r"^\d+\.", m_sub.group(1))) == is_ordered):
                    if sub_open:
                        out.append(rf"\end{{{sub_open}}}")
                        sub_open = None
                    out.append(rf"\item {_convert_inline(m_sub.group(2))}")
                    has_outer_item = True
                    i += 1
                elif indent > base_indent and cur_s.startswith("```"):
                    code_lines = []
                    i += 1
                    while i < n and not lines[i].strip().startswith("```"):
                        code_lines.append(lines[i].strip())
                        i += 1
                    i += 1
                    out.append(_render_code_block(code_lines))
                elif indent > base_indent and has_outer_item:
                    out.append(_convert_inline(cur_s))
                    i += 1
                else:
                    break
            if sub_open:
                out.append(rf"\end{{{sub_open}}}")
            out.append(rf"\end{{{env}}}")
            continue

        # Regular paragraph
        p_lines = []
        while i < n:
            cur_s = lines[i].strip()
            if (
                not cur_s
                or cur_s.startswith(("#", ">", "|", "```", "$$", "!["))
                or re.fullmatch(r"-{3,}|\*{3,}", cur_s)
                or re.match(r"^(\*|-|\d+\.)\s+", cur_s)
            ):
                break
            p_lines.append(cur_s)
            i += 1
        out.append(_convert_inline(" ".join(p_lines)))

    return "\n\n".join(out)


LATEX_TEMPLATE = r"""\documentclass[10.5pt,a4paper]{article}
\usepackage[a4paper, top=2.1cm, bottom=2.1cm, left=2.0cm, right=2.0cm]{geometry}
\usepackage{fontspec}
\usepackage{amsmath,amssymb}
\usepackage{graphicx}
\usepackage{placeins}
\usepackage{needspace}
\usepackage{booktabs}
\usepackage{longtable}
\usepackage{array}
\usepackage{enumitem}
\usepackage{parskip}
\usepackage{xcolor}
\usepackage{tcolorbox}
\tcbuselibrary{breakable}
\usepackage{fancyhdr}
\usepackage{fancyvrb}
\usepackage{titlesec}
\usepackage{caption}
\usepackage[hidelinks,bookmarks=true,bookmarksopen=true]{hyperref}

\setmainfont{Calibri}[Scale=0.98]
\setmonofont{Consolas}[Scale=0.86]

\definecolor{navy}{HTML}{1B365D}
\definecolor{accentblue}{HTML}{2B6CB0}
\definecolor{skybg}{HTML}{F0F6FC}
\definecolor{codebg}{HTML}{F8FAFC}
\definecolor{bordergray}{HTML}{CBD5E1}
\definecolor{textgray}{HTML}{1F2937}

\color{textgray}
\renewcommand{\contentsname}{Índice General}
\renewcommand{\figurename}{Figura}
\renewcommand{\tablename}{Tabla}

% Permisividad equilibrada para combinar texto y figuras sin crear páginas casi vacías
\renewcommand{\topfraction}{0.88}
\renewcommand{\bottomfraction}{0.75}
\renewcommand{\textfraction}{0.10}
\renewcommand{\floatpagefraction}{0.78}

\captionsetup{font={small,it}, labelfont={bf,color=navy}, skip=4pt}

\titleformat{\section}{\Large\bfseries\color{navy}}{}{0em}{}[\vspace{-4pt}\textcolor{accentblue}{\rule{\linewidth}{1.1pt}}]
\titleformat{\subsection}{\large\bfseries\color{accentblue}}{}{0em}{}
\titleformat{\subsubsection}{\normalsize\bfseries\color{navy}}{}{0em}{}

\newtcolorbox{calloutbox}{
  breakable,
  colback=skybg,
  colframe=accentblue,
  boxrule=0.6pt,
  leftrule=3pt,
  arc=2pt,
  top=5pt, bottom=5pt, left=8pt, right=8pt,
  before skip=6pt, after skip=6pt
}

\newtcolorbox{codebox}{
  breakable,
  colback=codebg,
  colframe=bordergray,
  boxrule=0.6pt,
  arc=2pt,
  top=4pt, bottom=4pt, left=8pt, right=8pt,
  before skip=5pt, after skip=5pt
}

\newcommand{\blockbanner}[1]{%
  \begin{tcolorbox}[
    colback=navy,
    colframe=navy,
    coltext=white,
    boxrule=0pt,
    arc=3pt,
    top=7pt, bottom=7pt, left=12pt, right=12pt,
    before skip=0pt, after skip=10pt
  ]
  {\large\bfseries #1}
  \end{tcolorbox}%
}

\pagestyle{fancy}
\fancyhf{}
\fancyhead[L]{\small\textcolor{gray}{Aprendizaje Automático II — GCID (ULPGC)}}
\fancyhead[R]{\small\textcolor{gray}{DOC_SHORT_TITLE}}
\fancyfoot[C]{\small\textcolor{gray}{\thepage}}
\renewcommand{\headrulewidth}{0.4pt}
\renewcommand{\footrulewidth}{0pt}

\setcounter{secnumdepth}{0}
\setcounter{tocdepth}{2}
\setlength{\LTpre}{6pt}
\setlength{\LTpost}{6pt}
\setlength{\tabcolsep}{5pt}
\sloppy

\begin{document}

\begin{titlepage}
\thispagestyle{empty}
\vspace*{2.2cm}
{\color{accentblue}\rule{\linewidth}{2.2pt}}\\[0.7cm]
{\Huge\bfseries\color{navy} DOC_TITLE \par}
\vspace{0.5cm}
{\Large\color{gray} DOC_SUBTITLE \par}
\vspace{0.6cm}
{\color{accentblue}\rule{\linewidth}{1.2pt}}\\[1.5cm]
\begin{calloutbox}
\textbf{Asignatura:} Aprendizaje Automático II (AA2)\\
\textbf{Titulación:} Grado en Ciencia e Ingeniería de Datos — EII (ULPGC)\\
\textbf{Orientación:} Apuntes narrativos unificados para examen de desarrollo, con explicaciones conceptuales claras, analogías, fórmulas traducidas a palabras, 23 figuras de referencia, 2 simulacros de examen y corrección de erratas de las diapositivas originales.
\end{calloutbox}
\vfill
{\small\color{gray} Generado automáticamente desde el repositorio Markdown \texttt{aa2\_exam} mediante XeLaTeX.}
\end{titlepage}

\tableofcontents
\clearpage

DOC_BODY

\end{document}
"""


def compile_pdf(
    md_path: Path,
    pdf_name: str,
    title: str,
    subtitle: str,
    short_title: str,
    is_book: bool = True,
) -> Path:
    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    PDF_DIR.mkdir(parents=True, exist_ok=True)

    md_text = _read_md(md_path)
    # Strip leading H1 + intro compilation blockquote/hr already presented on titlepage
    lines = md_text.splitlines()
    idx = 0
    if idx < len(lines) and lines[idx].startswith("# "):
        idx += 1
        while idx < len(lines) and (
            not lines[idx].strip()
            or lines[idx].strip().startswith(">")
            or re.fullmatch(r"-{3,}", lines[idx].strip())
        ):
            idx += 1
        md_text = "\n".join(lines[idx:]).lstrip()

    body = markdown_to_latex_body(md_text, md_path.parent, is_book=is_book)
    tex_src = (
        LATEX_TEMPLATE
        .replace("DOC_TITLE", _escape_prose(title))
        .replace("DOC_SUBTITLE", _escape_prose(subtitle))
        .replace("DOC_SHORT_TITLE", _escape_prose(short_title))
        .replace("DOC_BODY", body)
    )

    stem = Path(pdf_name).stem
    tex_path = BUILD_DIR / f"{stem}.tex"
    tex_path.write_text(tex_src, encoding="utf-8")

    # Run xelatex twice for TOC & references
    for pass_num in (1, 2):
        res = subprocess.run(
            ["xelatex", "-interaction=nonstopmode", "-halt-on-error", f"-output-directory={BUILD_DIR}", str(tex_path)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if res.returncode != 0:
            log_tail = "\n".join((res.stdout or "").splitlines()[-40:])
            raise RuntimeError(f"XeLaTeX falló en {stem} (pasada {pass_num}):\n{log_tail}")

    built_pdf = BUILD_DIR / f"{stem}.pdf"
    dest_pdf = PDF_DIR / pdf_name
    shutil.copy2(built_pdf, dest_pdf)
    return dest_pdf


def audit_pdf_no_blank_pages(pdf_path: Path, short_title: str) -> tuple[int, list[tuple[int, int, str]]]:
    """Verifica con pdftotext que ninguna página del PDF esté en blanco ni sea una cabecera huérfana."""
    if not shutil.which("pdftotext"):
        return -1, []
    txt = subprocess.check_output(
        ["pdftotext", str(pdf_path), "-"],
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    pages = txt.split("\x0c")
    if pages and not pages[-1].strip():
        pages = pages[:-1]
    issues: list[tuple[int, int, str]] = []
    norm_short = short_title.replace("·", "∙")
    for idx, pg in enumerate(pages, 1):
        if idx == 1:
            continue  # portada
        lines = [ln.strip() for ln in pg.splitlines() if ln.strip()]
        body_lines = [
            ln
            for ln in lines
            if not ln.startswith("Aprendizaje Automático II — GCID")
            and not re.fullmatch(r"\d+", ln)
            and ln not in (short_title, norm_short)
        ]
        chars = sum(len(ln) for ln in body_lines)
        has_figure = any(ln.startswith("Figura ") for ln in body_lines)
        if chars == 0 or (chars < 110 and not has_figure and idx < len(pages)):
            issues.append((idx, chars, " | ".join(body_lines)[:100]))
    return len(pages), issues


def main() -> int:
    parser = argparse.ArgumentParser(description="Compila Markdowns unificados y PDFs de AA2.")
    parser.add_argument("--modules", action="store_true", help="Compila también PDFs individuales de los 14 módulos.")
    parser.add_argument("--no-pdf", action="store_true", help="Genera solo los compilados Markdown.")
    parser.add_argument("--keep-build", action="store_true", help="Conserva la carpeta temporal build/.")
    args = parser.parse_args()

    md_outs = build_compiled_markdowns()
    print(f"Markdowns compilados ({len(md_outs)}):")
    for k, p in md_outs.items():
        print(f"  - {k}: {p.relative_to(ROOT)}")

    if args.no_pdf:
        return 0

    pdf_jobs = [
        (
            md_outs["master"],
            "AA2-apuntes-completos.pdf",
            "Aprendizaje Automático II",
            "Apuntes Maestros Completos (Bloques 1–4, Artículos Clásicos y Repaso Final)",
            "Apuntes Completos",
            True,
        ),
        (
            md_outs["bloque-1-fundamentos"],
            "bloque-1-fundamentos.pdf",
            "Bloque 1 · Fundamentos de Redes Neuronales",
            "Historia, MLP, Activaciones, Optimización, Regularización, BatchNorm y Artículos Clásicos",
            "Bloque 1 · Fundamentos",
            True,
        ),
        (
            md_outs["bloque-2-vision-cnn"],
            "bloque-2-vision-cnn.pdf",
            "Bloque 2 · Visión Artificial y CNNs",
            "Redes Convolutivas, LeNet-5, VGG-16, ResNet y Transfer Learning",
            "Bloque 2 · Visión y CNN",
            True,
        ),
        (
            md_outs["bloque-3-secuencias-pln-transformers"],
            "bloque-3-secuencias-pln-transformers.pdf",
            "Bloque 3 · Secuencias, PLN y Transformers",
            "Word Embeddings, RNN, BPTT, GRU, LSTM, Bi-LSTM y Transformers/LLMs",
            "Bloque 3 · PLN y Transformers",
            True,
        ),
        (
            md_outs["bloque-4-modelos-generativos"],
            "bloque-4-modelos-generativos.pdf",
            "Bloque 4 · Modelos Generativos Profundos",
            "Modelado Generativo, Divergencia KL, Autoencoders, VAE, GAN y Difusión",
            "Bloque 4 · Modelos Generativos",
            True,
        ),
        (
            md_outs["repaso"],
            "repaso-examen-completo.pdf",
            "Dossier de Repaso Final — AA2",
            "Formulario Maestro, Tablas Comparativas, Erratas y Preguntas de Desarrollo",
            "Repaso Final de Examen",
            True,
        ),
    ]

    if args.modules:
        for _, btitle, files in BLOCKS:
            for f in files:
                first_h1 = _read_md(f).splitlines()[0].lstrip("# ").strip()
                pdf_jobs.append((f, f"modulos/{f.stem}.pdf", first_h1, btitle, f.stem, False))
        (PDF_DIR / "modulos").mkdir(parents=True, exist_ok=True)

    print(f"\nCompilando {len(pdf_jobs)} PDFs vía XeLaTeX...")
    all_issues: list[str] = []
    for md_p, out_name, title, sub, short, is_bk in pdf_jobs:
        dest = compile_pdf(md_p, out_name, title, sub, short, is_book=is_bk)
        size_kb = dest.stat().st_size / 1024
        n_pages, issues = audit_pdf_no_blank_pages(dest, short)
        page_info = f"{n_pages} págs" if n_pages > 0 else "N/A"
        status = "OK · 0 páginas vacías" if not issues else f"AVISO · {len(issues)} pág(s) sospechosas"
        print(f"  [{status}] {dest.relative_to(ROOT)} ({size_kb:.0f} KB, {page_info})")
        for pno, ch, prev in issues:
            msg = f"    -> {out_name} pág. {pno}: {ch} chars ({prev!r})"
            print(msg)
            all_issues.append(msg)

    if not args.keep_build and BUILD_DIR.exists():
        shutil.rmtree(BUILD_DIR)

    if all_issues:
        raise RuntimeError("Se detectaron páginas vacías o huérfanas:\n" + "\n".join(all_issues))

    return 0


if __name__ == "__main__":
    sys.exit(main())
