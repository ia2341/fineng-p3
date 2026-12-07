"""Build the report and the deck from the outputs the scripts wrote.

    python report/build.py            drafts: missing numbers show as ??key??, \\todo text shows
    python report/build.py --final    submission: any missing number, figure, table or \\todo
                                      stops the build
    python report/build.py --no-latex write the generated files only (no TeX installation needed)

Run `python run_all.py` first: it writes outputs/numbers.csv and report/numbers.tex.

Writes:
    report/generated/mode.tex          \\finaltrue or \\finalfalse
    report/generated/number_map.tex    every registered number with its script (report appendix)
    report/generated/ai_notebook.tex   the ai_notebook/ entries, converted from Markdown
    report/generated/missing_keys.txt  number keys the .tex files use that no script registered
    report/report.pdf, slides/deck.pdf (with latexmk and a TeX distribution, e.g. MacTeX)
"""
from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
KEY_PATTERN = re.compile(r"\\(?:pn|pv|pnum|pse)\{([^}]+)\}")

# ------------------------------------------------------------------------------------------
# LaTeX escaping
# ------------------------------------------------------------------------------------------
_SPECIAL = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#",
            "_": r"\_", "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}",
            "^": r"\textasciicircum{}"}
_UNICODE = {"σ": r"$\sigma$", "δ": r"$\delta$", "γ": r"$\gamma$", "Γ": r"$\Gamma$",
            "τ": r"$\tau$", "Δ": r"$\Delta$", "μ": r"$\mu$", "ν": r"$\nu$", "π": r"$\pi$",
            "φ": r"$\phi$", "ϕ": r"$\phi$", "×": r"$\times$", "±": r"$\pm$", "≤": r"$\le$",
            "≥": r"$\ge$", "≈": r"$\approx$", "→": r"$\to$", "−": r"$-$", "·": r"$\cdot$",
            "–": "--", "—": "---", "‘": "`", "’": "'", "“": "``", "”": "''", "…": r"\dots{}",
            "\u00a0": "~"}


def escape(text: str) -> str:
    """Escape LaTeX specials and map the Unicode the notebooks use; other non-ASCII passes
    through (T1 encoding covers accented Latin letters)."""
    out = []
    for ch in text:
        if ch in _SPECIAL:
            out.append(_SPECIAL[ch])
        elif ch in _UNICODE:
            out.append(_UNICODE[ch])
        else:
            out.append(ch)
    return "".join(out)


# ------------------------------------------------------------------------------------------
# Markdown (the subset the notebook uses) to LaTeX
# ------------------------------------------------------------------------------------------
_INLINE = re.compile(r"`([^`]+)`|\[([^\]]+)\]\(([^)\s]+)\)|\*\*(.+?)\*\*|(https?://[^\s)\]>,;]+)")


def inline(text: str) -> str:
    """Code spans, links, bold and bare URLs; everything else escaped."""
    out, pos = [], 0
    for m in _INLINE.finditer(text):
        out.append(escape(text[pos:m.start()]))
        code, label, url, bold, bare = m.groups()
        if code is not None:
            out.append(r"\texttt{" + escape(code) + "}")
        elif label is not None:
            out.append(r"\href{" + url.replace("%", r"\%").replace("#", r"\#") + "}{"
                       + escape(label) + "}")
        elif bold is not None:
            out.append(r"\textbf{" + inline(bold) + "}")
        else:
            out.append(r"\url{" + bare.replace("%", r"\%").replace("#", r"\#") + "}")
        pos = m.end()
    out.append(escape(text[pos:]))
    return "".join(out)


_HEADING = {1: r"\subsection*", 2: r"\subsubsection*", 3: r"\paragraph*"}
_ITEM = re.compile(r"^( *)(?:[-*]|(\d+)\.) +(.*)$")


def markdown_to_latex(md: str) -> str:
    lines = md.splitlines()
    out: list[str] = []
    stack: list[tuple[int, str]] = []     # (indent, "itemize" | "enumerate")
    para: list[str] = []
    in_code = False

    def flush_para():
        if para:
            out.append(inline(" ".join(s.strip() for s in para)))
            out.append("")
            para.clear()

    def close_lists(to_indent: int = -1):
        while stack and stack[-1][0] > to_indent:
            out.append(r"\end{" + stack.pop()[1] + "}")

    for raw in lines:
        if raw.strip().startswith("```"):
            flush_para()
            close_lists()
            out.append(r"\end{verbatim}}" if in_code else r"{\footnotesize\begin{verbatim}")
            in_code = not in_code
            continue
        if in_code:
            out.append(raw)
            continue
        if not raw.strip():
            flush_para()
            continue
        h = re.match(r"^(#{1,3}) +(.*)$", raw)
        if h:
            flush_para()
            close_lists()
            out.append(_HEADING[len(h.group(1))] + "{" + inline(h.group(2).strip()) + "}")
            continue
        m = _ITEM.match(raw)
        if m:
            flush_para()
            indent = len(m.group(1))
            kind = "enumerate" if m.group(2) else "itemize"
            close_lists(indent)
            if not stack or stack[-1][0] < indent:
                out.append(r"\begin{" + kind + "}[nosep,leftmargin=*]")
                stack.append((indent, kind))
            out.append(r"\item " + inline(m.group(3).strip()))
            continue
        if stack and raw.startswith(" "):     # continuation of the current item
            out[-1] += " " + inline(raw.strip())
            continue
        close_lists()
        para.append(raw)
    flush_para()
    close_lists()
    if in_code:
        out.append(r"\end{verbatim}}")
    return "\n".join(out).strip() + "\n"


def notebook_tex(root: Path = ROOT) -> str:
    files = sorted(p for p in (root / "ai_notebook").glob("*.md") if p.name != "README.md")
    parts = [f"% Generated by report/build.py from {len(files)} ai_notebook entries. Do not edit.\n"]
    for f in files:
        parts.append(f"% --- {f.name}\n" + markdown_to_latex(f.read_text(encoding="utf-8")))
    return "\n".join(parts)


# ------------------------------------------------------------------------------------------
# Number map and missing keys
# ------------------------------------------------------------------------------------------
def load_numbers(root: Path = ROOT) -> pd.DataFrame:
    path = root / "outputs" / "numbers.csv"
    if not path.exists():
        raise SystemExit("outputs/numbers.csv is missing: run `python run_all.py` first")
    return pd.read_csv(path, dtype={"fmt": str}, keep_default_na=False,
                       na_values={"se": [""], "value": [""]})


def _fmt(v, spec) -> str:
    return "" if pd.isna(v) else format(float(v), spec or ".2f")


def number_map_tex(numbers: pd.DataFrame) -> str:
    rows = [r"% Generated by report/build.py from outputs/numbers.csv. Do not edit.",
            r"{\footnotesize",
            r"\begin{longtable}{@{}p{0.3\linewidth} r r l p{0.2\linewidth}@{}}",
            r"\toprule Key & Value & SE & Unit & Script \\ \midrule \endhead",
            r"\bottomrule \endfoot"]
    for r in numbers.sort_values("key").itertuples(index=False):
        rows.append(r"\texttt{" + escape(r.key) + "} & $" + _fmt(r.value, r.fmt) + "$ & "
                    + (("$" + _fmt(r.se, r.fmt) + "$") if not pd.isna(r.se) else "") + " & "
                    + escape(str(r.unit)) + r" & \texttt{" + escape(str(r.script)) + r"} \\")
    rows += [r"\end{longtable}", "}"]
    return "\n".join(rows) + "\n"


def used_keys(root: Path = ROOT) -> set[str]:
    keys = set()
    for tex in [*(root / "report").rglob("*.tex"), *(root / "slides").rglob("*.tex")]:
        if "generated" in tex.parts or tex.name in {"numbers.tex", "macros.tex"}:
            continue
        keys.update(KEY_PATTERN.findall(tex.read_text(encoding="utf-8")))
    return keys


# ------------------------------------------------------------------------------------------
# Build
# ------------------------------------------------------------------------------------------
def write_generated(root: Path = ROOT, final: bool = False) -> list[str]:
    gen = root / "report" / "generated"
    gen.mkdir(parents=True, exist_ok=True)
    numbers = load_numbers(root)
    (gen / "mode.tex").write_text("\\finaltrue\n" if final else "\\finalfalse\n")
    (gen / "number_map.tex").write_text(number_map_tex(numbers))
    (gen / "ai_notebook.tex").write_text(notebook_tex(root), encoding="utf-8")
    missing = sorted(used_keys(root) - set(numbers["key"]))
    (gen / "missing_keys.txt").write_text("\n".join(missing) + ("\n" if missing else ""))
    return missing


def latexmk(workdir: Path, source: str, jobname: str) -> None:
    cmd = ["latexmk", "-pdf", "-interaction=nonstopmode", "-halt-on-error", "-file-line-error",
           f"-jobname={jobname}", source]
    res = subprocess.run(cmd, cwd=workdir, capture_output=True, text=True)
    if res.returncode != 0:
        log = (workdir / f"{jobname}.log")
        tail = log.read_text(errors="replace").splitlines()[-40:] if log.exists() else []
        raise SystemExit(f"LaTeX failed for {workdir.name}/{source}:\n" + "\n".join(tail))


def build(root: Path = ROOT, final: bool = False, latex: bool = True) -> list[str]:
    missing = write_generated(root, final)
    if missing:
        print(f"{len(missing)} number keys not registered yet (report/generated/missing_keys.txt)")
    if final and missing:
        raise SystemExit("final build refused: unregistered keys:\n  " + "\n  ".join(missing))
    if latex:
        if shutil.which("latexmk") is None:
            print("latexmk not found: install a TeX distribution (MacTeX) to build the PDFs")
            return missing
        latexmk(root / "report", "main.tex", "report")
        latexmk(root / "slides", "deck.tex", "deck")
        print("built report/report.pdf and slides/deck.pdf")
    return missing


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--no-latex", action="store_true")
    args = ap.parse_args()
    build(final=args.final, latex=not args.no_latex)


if __name__ == "__main__":
    sys.exit(main())
