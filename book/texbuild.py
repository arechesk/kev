#!/usr/bin/env python3
"""Convert the book's Markdown chapters to LaTeX.

The book has two source formats:

* ``book/src/*.md`` -- the maintained Markdown manuscript;
* ``book/tex/src/*.tex`` -- the LaTeX rendering used by the PDF build.

Keeping both lets the HTML/WeasyPrint build stay available while the primary
output moves to XeLaTeX.  This module owns the Markdown -> LaTeX conversion so
that adding a chapter is still a one-command operation.

Usage (from ``book/`` or the repository root):

    python book/texbuild.py --only 01-decision-models
    python book/texbuild.py --all

The converter deliberately does not try to be a general-purpose Markdown
engine.  It covers the constructs the book uses: headings, pipe tables, lists,
fenced code, inline code, inline/display math, callouts, formula cards,
figures, include/snippet directives and ordinary Markdown inline markup.
"""
from __future__ import annotations

import argparse
import html
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import yaml
from pygments import highlight
from pygments.formatters import LatexFormatter
from pygments.lexers import TextLexer, get_lexer_by_name
from pygments.style import Style
from pygments.token import (
    Comment,
    Error,
    Generic,
    Keyword,
    Name,
    Number,
    Operator,
    Punctuation,
    String,
    Token,
)

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
TEX = ROOT / "tex"
TEX_SRC = TEX / "src"
CONFIG = ROOT / "book.yaml"


class KevStyle(Style):
    """A quiet, light-theme palette for code snippets."""

    background_color = "#F6F8FA"
    default_style = ""

    styles = {
        Comment: "italic #6B7280",
        Comment.Single: "italic #6B7280",
        Comment.Multiline: "italic #6B7280",
        Keyword: "bold #1D4ED8",
        Keyword.Constant: "bold #1D4ED8",
        Keyword.Namespace: "bold #1D4ED8",
        Keyword.Type: "#7C3AED",
        Name: "#111827",
        Name.Builtin: "#7C3AED",
        Name.Class: "bold #111827",
        Name.Function: "bold #111827",
        Name.Tag: "#1D4ED8",
        Name.Attribute: "#7C3AED",
        Name.Variable: "#111827",
        String: "#047857",
        String.Double: "#047857",
        String.Single: "#047857",
        String.Escape: "#B45309",
        Number: "#B45309",
        Number.Integer: "#B45309",
        Number.Float: "#B45309",
        Operator: "#374151",
        Punctuation: "#6B7280",
        Generic.Deleted: "#B91C1C",
        Generic.Inserted: "#047857",
        Error: "#B91C1C",
    }


LANG_BY_SUFFIX = {
    ".py": "python", ".sh": "bash", ".bash": "bash", ".js": "javascript",
    ".mjs": "javascript", ".ts": "typescript", ".tsx": "tsx", ".json": "json",
    ".yaml": "yaml", ".yml": "yaml", ".toml": "toml", ".sql": "sql",
    ".md": "markdown", ".html": "html", ".css": "css", ".txt": "text",
}

LANG_LABELS = {
    "py": "Python", "python": "Python", "bash": "Bash", "sh": "Bash",
    "shell": "Bash", "json": "JSON", "json5": "JSON", "yaml": "YAML",
    "yml": "YAML", "toml": "TOML", "javascript": "JavaScript", "js": "JavaScript",
    "typescript": "TypeScript", "ts": "TypeScript", "tsx": "TSX",
    "html": "HTML", "css": "CSS", "sql": "SQL", "markdown": "Markdown",
    "md": "Markdown", "text": "Текст", "txt": "Текст", "dockerfile": "Dockerfile",
    "http": "HTTP", "diff": "Diff", "diagram": "Схема", "tree": "Дерево",
    "console": "Вывод", "pseudocode": "Псевдокод", "csv": "CSV",
}

CALLOUT_COLORS = {
    "Ловушка": "trap",
    "Практика": "practice",
    "Под капотом": "accent",
    "Снимок": "muted",
    "Резюме": "accent",
    "Определение": "accent",
    "Правило": "practice",
    "Оговорка": "muted",
    "Оговорка про модальность": "muted",
}

PLACEHOLDER = "KEVBOOKPLACEHOLDER{:03d}"


@dataclass
class Chapter:
    number: str
    title: str
    kicker: str
    md: Path
    tex: Path
    appendix: bool = False


def lang_label(lang: str) -> str:
    key = (lang or "text").strip().lower()
    return LANG_LABELS.get(key, key.upper() if len(key) <= 4 else key.capitalize())


def pygments_tex(code: str, lang: str) -> str:
    key = (lang or "text").strip().lower()
    try:
        lexer = get_lexer_by_name(key)
    except Exception:
        lexer = TextLexer()
    return highlight(
        code.rstrip("\n"),
        lexer,
        LatexFormatter(style=KevStyle, commandprefix="PYG", texcomments=False),
    ).strip()


def code_block(lang: str, code: str) -> str:
    label = lang_label(lang)
    body = pygments_tex(code, lang)
    return (
        f"\\begin{{kevcodebox}}{{{label}}}\n"
        f"{body}\n"
        f"\\end{{kevcodebox}}"
    )


def included_code(path: str, lang: str | None = None) -> str:
    rel = Path(path)
    full = (ROOT / rel).resolve()
    if not full.is_file():
        raise FileNotFoundError(f"included file not found: {rel}")
    language = lang or LANG_BY_SUFFIX.get(full.suffix.lower(), "text")
    code = full.read_text(encoding="utf-8")
    return code_block(language, code)


def inline_tex(text: str) -> str:
    """Convert a short Markdown fragment (heading, caption, note) to LaTeX."""
    return pandoc_fragment(protect_angle_brackets(text), text_mode=True).strip()


def protect_angle_brackets(text: str) -> str:
    """Make ``<state>`` and friends literal text instead of raw HTML.

    Raw HTML is only used for figure divs, which are extracted before this
    function runs.  Code spans, math spans and blockquote markers (``> ...``)
    must keep their original characters.
    """
    out: list[str] = []
    for line in text.splitlines(keepends=True):
        prefix = ""
        m = re.match(r"^(\s*>+\s?)(.*)$", line, re.S)
        if m:
            prefix, body = m.group(1), m.group(2)
        else:
            body = line
        chunks = re.split(r"(`+[^`]*`+|\$[^$\n]*\$)", body)
        for chunk in chunks:
            if chunk.startswith("`") or (chunk.startswith("$") and chunk.endswith("$")):
                out.append(chunk)
            else:
                out.append(chunk.replace("<", "&lt;").replace(">", "&gt;"))
        if prefix:
            # The prefix was emitted as part of the first chunk above only if
            # it was not split; rebuild it explicitly.
            joined = "".join(out[-len(chunks):])
            out[-len(chunks):] = [prefix + joined]
    return "".join(out)


def pandoc_fragment(text: str, text_mode: bool = False) -> str:
    args = [
        "pandoc",
        "-f", "markdown+pipe_tables+tex_math_dollars+raw_tex",
        "-t", "latex",
        "--wrap=none",
        "--no-highlight",
    ]
    if text_mode:
        args += ["--top-level-division=section"]
    proc = subprocess.run(
        args, input=text, text=True, capture_output=True, cwd=ROOT
    )
    if proc.returncode:
        raise RuntimeError(proc.stderr.strip() or "pandoc failed")
    return proc.stdout


def strip_heading_number(text: str) -> tuple[str, bool]:
    """Return (title, numbered) for an H2/H3 heading."""
    text = text.strip()
    m = re.match(r"^(?:\d+|[A-Z])\.\d+(?:\.\d+)?\s+(.*)$", text)
    if m:
        return m.group(1).strip(), True
    return text, False


def heading_tex(level: int, text: str) -> str:
    title, numbered = strip_heading_number(text)
    title_tex = inline_tex(title)
    command = {1: "chapter", 2: "section", 3: "subsection"}.get(level, "subsubsection")
    star = "" if numbered or level == 1 else "*"
    return f"\\{command}{star}{{{title_tex}}}"


def figure_tex(match: re.Match[str]) -> str:
    src = match.group(1).strip()
    alt = html.unescape(match.group(2).strip())
    caption = match.group(3)
    caption = re.sub(r"^\s*Рисунок\s+[0-9A-Z]+\.[0-9]+\.\s*", "", caption)
    caption_tex = inline_tex(caption.strip())
    return (
        "\\begin{figure}[htbp]\n"
        "\\centering\n"
        f"\\includegraphics[width=\\linewidth]{{{src}}}\n"
        f"\\caption{{{caption_tex}}}\n"
        "\\end{figure}"
    )


def formula_tex(match: re.Match[str]) -> str:
    title = inline_tex(match.group(1).strip())
    body = match.group(2).strip()
    note = ""
    parts = re.split(r"\n\s*(?:Note:|Примечание:)\s*\n?", body, maxsplit=1)
    formula = parts[0].strip()
    if len(parts) > 1:
        note = parts[1].strip()
    # Some newer chapters use escaped LaTeX (\\mathrm) in formula cards.
    formula = re.sub(r"\\\\(?=[A-Za-z!,.])", r"\\", formula)
    note = re.sub(r"\\\\(?=[A-Za-z!,.])", r"\\", note)
    note_tex = inline_tex(note) if note else ""
    note_block = f"\n\\kevformulanote{{{note_tex}}}" if note_tex else ""
    return (
        f"\\begin{{kevformula}}{{{title}}}\n"
        f"\\[\n{formula}\n\\]{note_block}\n"
        "\\end{kevformula}"
    )


def callout_tex(body: str) -> str:
    """Turn pandoc ``quote`` blocks with a bold lead into a tcolorbox."""
    pattern = re.compile(
        r"\\begin\{quote\}\s*\\textbf\{([^{}]+)\}\s*(.*?)\\end\{quote\}",
        re.S,
    )

    def repl(m: re.Match[str]) -> str:
        label = m.group(1).strip().rstrip(".").strip()
        content = m.group(2).strip()
        color = CALLOUT_COLORS.get(label, "accent")
        return f"\\begin{{kevcallout}}{{{label}}}{{{color}}}\n{content}\n\\end{{kevcallout}}"

    return pattern.sub(repl, body)


def preprocess(text: str, chapter: Chapter) -> tuple[str, list[str]]:
    """Replace block constructs with placeholders and return their LaTeX."""
    blocks: list[str] = []

    def store(tex: str) -> str:
        token = PLACEHOLDER.format(len(blocks))
        blocks.append(tex)
        return token

    # Fenced code blocks.
    out_lines: list[str] = []
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i]
        m = re.match(r"^\s*```([^\s`]*)\s*$", line)
        if m:
            lang = m.group(1)
            code_lines: list[str] = []
            i += 1
            while i < len(lines) and not re.match(r"^\s*```\s*$", lines[i]):
                code_lines.append(lines[i])
                i += 1
            i += 1  # closing fence
            out_lines.append(store(code_block(lang, "\n".join(code_lines))))
            continue
        out_lines.append(line)
        i += 1
    text = "\n".join(out_lines)

    # :::formula ... ::: cards.
    def repl_formula(m: re.Match[str]) -> str:
        return store(formula_tex(m))

    text = re.sub(
        r"(?ms)^:::formula[ \t]+(.+?)\n(.*?)\n:::[ \t]*$",
        repl_formula,
        text,
    )

    # HTML figure divs.
    def repl_figure(m: re.Match[str]) -> str:
        return store(figure_tex(m))

    text = re.sub(
        r'(?s)<div class="figure">\s*<img src="([^"]+)" alt="([^"]*)"\s*/?>'
        r'\s*<div class="figure-caption">(.*?)</div>\s*</div>',
        repl_figure,
        text,
    )

    # Include/snippet directives.
    def repl_include(m: re.Match[str]) -> str:
        return store(included_code(m.group(1).strip()))

    def repl_snippet(m: re.Match[str]) -> str:
        rel = (ROOT / m.group(1).strip()).resolve()
        if not rel.is_file():
            raise FileNotFoundError(f"included markdown not found: {rel}")
        snippet = convert_fragment(rel.read_text(encoding="utf-8"))
        return store(snippet)

    text = re.sub(r"<!--\s*include:\s*([^\s]+)\s*-->", repl_include, text)
    text = re.sub(r"<!--\s*snippet:\s*([^\s]+)\s*-->", repl_snippet, text)

    # Headings.  Do this before pandoc so section numbering is ours and
    # LaTeX, not pandoc's hypertargets, owns the TOC.
    def repl_heading(m: re.Match[str]) -> str:
        level = len(m.group(1))
        if level == 1:
            return ""  # the chapter title comes from book.yaml
        return store(heading_tex(level, m.group(2)))

    text = re.sub(r"(?m)^(#{2,4})[ \t]+(.+?)[ \t]*$", repl_heading, text)

    text = protect_angle_brackets(text)
    text = normalize_math_escapes(text)
    return text, blocks


def normalize_math_escapes(text: str) -> str:
    """Collapse doubled backslashes inside math spans.

    Some manuscript chapters spell commands as ``$\\pi$`` (two backslashes),
    which is valid in the HTML/JS pipeline but a LaTeX line break.  Formula
    cards already normalize their body; this covers inline and display math.
    """
    def repl_inline(m: re.Match[str]) -> str:
        return "$" + m.group(1).replace("\\\\", "\\") + "$"

    def repl_display(m: re.Match[str]) -> str:
        return "$$" + m.group(1).replace("\\\\", "\\") + "$$"

    text = re.sub(
        r"(?<!\$)\$(?!\$)([^\n$]+?)(?<!\$)\$(?!\$)",
        repl_inline,
        text,
    )
    return re.sub(r"\$\$(.+?)\$\$", repl_display, text, flags=re.S)


def convert_fragment(text: str) -> str:
    """Convert a standalone Markdown fragment (a snippet table)."""
    text = protect_angle_brackets(text)
    text = normalize_math_escapes(text)
    return pandoc_fragment(text)


def convert_chapter(chapter: Chapter) -> str:
    raw = chapter.md.read_text(encoding="utf-8")
    # Drop the H1: book.yaml owns the chapter title.
    raw = re.sub(r"\A\s*#\s+.*?\n", "", raw, count=1)
    text, blocks = preprocess(raw, chapter)
    tex = pandoc_fragment(text)
    tex = callout_tex(tex)
    # Placeholders may have been wrapped in a paragraph; keep the LaTeX block
    # as its own paragraph.
    for idx, block in enumerate(blocks):
        token = PLACEHOLDER.format(idx)
        tex = tex.replace(token, block)
    # Pandoc leaves a few harmless empty groups after raw blocks.
    tex = re.sub(r"\n{3,}", "\n\n", tex).strip() + "\n"
    return tex


def load_config() -> tuple[dict, list[Chapter]]:
    config = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    chapters: list[Chapter] = []
    for part in config["parts"]:
        for ch in part["chapters"]:
            md = ROOT / ch["file"]
            tex_rel = Path("tex") / "src" / (md.stem + ".tex")
            chapters.append(
                Chapter(
                    number=str(ch["number"]),
                    title=ch["title"],
                    kicker=ch.get("kicker", ""),
                    md=md,
                    tex=ROOT / tex_rel,
                    appendix=str(ch["number"]).isalpha(),
                )
            )
    return config, chapters


def write_pygments_defs() -> None:
    formatter = LatexFormatter(style=KevStyle, commandprefix="PYG")
    defs = formatter.get_style_defs()
    (TEX / "pygments.tex").write_text(
        "% Generated by texbuild.py -- do not edit.\n" + defs.rstrip() + "\n",
        encoding="utf-8",
    )


def tex_escape(text: str) -> str:
    """Escape plain-text book.yaml values for LaTeX."""
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    return "".join(replacements.get(ch, ch) for ch in text)


def part_title(name: str) -> tuple[str, bool]:
    """Split ``I. Decision models`` into (title, numbered)."""
    m = re.match(r"^[IVX]+\.\s+(.*)$", name.strip())
    if m:
        return m.group(1).strip(), True
    return name.strip(), False


def write_main(config: dict) -> Path:
    """Render the full-book main.tex from book.yaml."""
    lines = [
        "% Generated by texbuild.py --main from book.yaml -- do not edit.",
        "\\input{tex/preamble}",
        "",
        "\\begin{document}",
        "",
        "% ---- cover ---------------------------------------------------------------",
        "\\newgeometry{margin=0pt}",
        "\\thispagestyle{empty}",
        "\\noindent",
        "\\includegraphics[width=\\paperwidth,height=\\paperheight]{assets/cover-user.png}",
        "\\restoregeometry",
        "\\clearpage",
        "",
        "% ---- front matter --------------------------------------------------------",
        "\\pagenumbering{roman}",
        "\\tableofcontents",
        "\\clearpage",
        "\\pagenumbering{arabic}",
        "",
    ]
    for part in config["parts"]:
        name = tex_escape(part["name"])
        title, numbered = part_title(part["name"])
        title = tex_escape(title)
        if name == "Приложения":
            lines += ["% ---- appendices ----------------------------------------------------------",
                      "\\appendix", ""]
        lines.append(f"\\part{'' if numbered else '*'}{{{title}}}")
        lines.append("")
        for ch in part["chapters"]:
            stem = Path(ch["file"]).stem
            kicker = ch.get("kicker") or f"Глава {ch['number']}"
            title = tex_escape(ch["title"])
            if str(ch["number"]) == "0":
                # The preface is unnumbered so that chapter 1 is chapter 1.
                lines.append(f"\\kevchapterstar{{{tex_escape(kicker)}}}{{{title}}}")
                lines.append("\\phantomsection")
                lines.append(f"\\addcontentsline{{toc}}{{chapter}}{{{title}}}")
                lines.append(f"\\markboth{{{title}}}{{}}")
            else:
                lines.append(f"\\kevchapter{{{tex_escape(kicker)}}}{{{title}}}")
            lines.append(f"\\input{{tex/src/{stem}}}")
            lines.append("")
    lines += ["\\end{document}", ""]
    path = TEX / "main.tex"
    path.write_text("\n".join(lines), encoding="utf-8")
    print(f"book.yaml -> {path.relative_to(ROOT)}")
    return path


def build_pdf() -> None:
    """Run XeLaTeX twice so the table of contents and links settle."""
    for _ in range(2):
        subprocess.run(
            ["xelatex", "-interaction=nonstopmode", "-halt-on-error",
             "-output-directory=out", "tex/main.tex"],
            cwd=ROOT,
            check=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", help="stem of one chapter, e.g. 01-decision-models")
    parser.add_argument("--all", action="store_true", help="convert every chapter")
    parser.add_argument("--list", action="store_true", help="list chapter stems")
    parser.add_argument("--main", action="store_true",
                        help="write the full-book tex/main.tex from book.yaml")
    parser.add_argument("--pdf", action="store_true",
                        help="write tex/main.tex and build out/kev-book.pdf with XeLaTeX")
    args = parser.parse_args()

    config, chapters = load_config()
    if args.list:
        for ch in chapters:
            print(ch.md.stem)
        return
    if not args.only and not args.all and not args.main and not args.pdf:
        parser.error("pass --only <stem>, --all, --main or --pdf")

    TEX_SRC.mkdir(parents=True, exist_ok=True)
    write_pygments_defs()
    if args.main or args.pdf:
        write_main(config)
    if args.pdf:
        build_pdf()
        src = ROOT / "out" / "main.pdf"
        pdf = ROOT / "out" / "kev-book.pdf"
        shutil.copyfile(src, pdf)
        print(f"built {pdf.relative_to(ROOT)}")
        return
    if args.main:
        return
    selected = [ch for ch in chapters if args.all or ch.md.stem == args.only]
    if not selected:
        raise SystemExit(f"chapter not found: {args.only}")
    for ch in selected:
        tex = convert_chapter(ch)
        ch.tex.write_text(tex, encoding="utf-8")
        print(f"{ch.md.relative_to(ROOT)} -> {ch.tex.relative_to(ROOT)}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"conversion failed: {exc}", file=sys.stderr)
        raise
