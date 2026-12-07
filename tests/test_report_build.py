"""report/build.py: LaTeX escaping, the Markdown converter for the AI notebook, the number map,
the missing-key list, and (where TeX is installed) a full build of the report and the deck."""
import importlib.util
import re
import shutil
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("report_build", ROOT / "report" / "build.py")
rb = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rb)


def _balanced(tex: str) -> bool:
    stack = []
    for kind, env in re.findall(r"\\(begin|end)\{(\w+)\}", tex):
        if kind == "begin":
            stack.append(env)
        elif not stack or stack.pop() != env:
            return False
    return not stack


def test_escape_specials_and_unicode():
    assert rb.escape("a_b & 5% #1 $x {y}") == r"a\_b \& 5\% \#1 \$x \{y\}"
    assert rb.escape("~^\\") == r"\textasciitilde{}\textasciicircum{}\textbackslash{}"
    assert rb.escape("σ = 1% · c − d") == r"$\sigma$ = 1\% $\cdot$ c $-$ d"


def test_inline_markup():
    out = rb.inline("see `src/engine.py` and **bold_text** at https://x.org/a_b, [doc](https://y.org/p#q)")
    assert r"\texttt{src/engine.py}" in out
    assert r"\textbf{bold\_text}" in out
    assert r"\url{https://x.org/a_b}" in out
    assert r"\href{https://y.org/p\#q}{doc}" in out


def test_markdown_lists_headings_and_continuations():
    md = "# Title\n\n- Run by: A.\n- Output:\n  - `a.py`\n  - `b_c.py`\n    continued\n- Checks.\n\nA paragraph\nover two lines.\n## Sub\n1. one\n2. two\n"
    tex = rb.markdown_to_latex(md)
    assert tex.startswith(r"\subsection*{Title}")
    assert tex.count(r"\begin{itemize}") == 2 and tex.count(r"\end{itemize}") == 2
    assert r"\texttt{b\_c.py} continued" in tex
    assert "A paragraph over two lines." in tex
    assert r"\begin{enumerate}" in tex and tex.count(r"\item") == 7
    assert _balanced(tex)


def test_every_notebook_entry_converts_to_balanced_latex():
    tex = rb.notebook_tex(ROOT)
    files = [p for p in (ROOT / "ai_notebook").glob("*.md") if p.name != "README.md"]
    assert tex.count(r"\subsection*{") == len(files)
    assert _balanced(tex)
    body = "\n".join(line for line in tex.splitlines() if not line.startswith("%"))
    # code blocks become verbatim, where special characters are printed as typed
    body = re.sub(r"\\begin\{verbatim\}.*?\\end\{verbatim\}", "", body, flags=re.S)
    # no unescaped special character outside URLs and verbatim blocks
    assert not re.search(r"(?<!\\)[_&%#]", re.sub(r"\\(url|href)\{[^}]*\}", "", body))


def test_number_map_formats_values_and_errors():
    df = pd.DataFrame({"key": ["VTI.hedged.Pstar", "data.checks.n"], "value": [3.4567, 54.0],
                       "se": [0.0123, float("nan")], "unit": ["USD", "checks"], "fmt": [".2f", ".0f"],
                       "description": ["", ""], "script": ["07_hedge_selection", "01_check_data"],
                       "source_file": ["", ""]})
    tex = rb.number_map_tex(df)
    assert r"\texttt{VTI.hedged.Pstar} & $3.46$ & $0.01$ & USD" in tex
    assert r"\texttt{data.checks.n} & $54$ &  & checks" in tex
    assert _balanced(tex)


def test_used_keys_cover_report_and_deck():
    keys = rb.used_keys(ROOT)
    for k in ("VTI.hedged.Pstar", "book.Pstar", "book.premium", "XLK.garch.sigma1_ann",
              "GLD.backtest.mean_X", "contract.K"):
        assert k in keys


def _copy_tree(tmp_path: Path) -> Path:
    root = tmp_path / "repo"
    for d in ("report", "slides", "ai_notebook"):
        shutil.copytree(ROOT / d, root / d, ignore=shutil.ignore_patterns(
            "generated", "*.pdf", "*.aux", "*.log", "*.fls", "*.fdb_latexmk", "*.out", "*.nav",
            "*.snm", "*.toc", "*.vrb"))
    (root / "outputs").mkdir()
    shutil.copy(ROOT / "outputs" / "numbers.csv", root / "outputs" / "numbers.csv")
    for d in ("figures", "tables"):
        if (ROOT / "outputs" / d).exists():
            shutil.copytree(ROOT / "outputs" / d, root / "outputs" / d)
    return root


@pytest.mark.skipif(not (ROOT / "outputs" / "numbers.csv").exists(), reason="run run_all.py first")
def test_final_build_refuses_unregistered_keys(tmp_path):
    root = _copy_tree(tmp_path)
    missing = rb.write_generated(root, final=False)
    assert (root / "report" / "generated" / "mode.tex").read_text() == "\\finalfalse\n"
    if missing:
        with pytest.raises(SystemExit, match="unregistered keys"):
            rb.build(root, final=True, latex=False)


@pytest.mark.skipif(shutil.which("latexmk") is None or not (ROOT / "outputs" / "numbers.csv").exists(),
                    reason="needs latexmk and outputs/numbers.csv")
def test_report_and_deck_compile(tmp_path):
    root = _copy_tree(tmp_path)
    rb.build(root, final=False, latex=True)
    assert (root / "report" / "report.pdf").stat().st_size > 10_000
    assert (root / "slides" / "deck.pdf").stat().st_size > 10_000
