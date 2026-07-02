"""Fake-notebook presenter for the MASEval demo.

A standalone little site (separate from the real dashboard) that *looks* like the
notebook running live: each cell has a Run button, a spinner, an animated tqdm
output, and a green check. The cell content is read verbatim from the real
``src/masevaldemo.ipynb`` so it never drifts. The only thing the site fakes is the
*timing*: when a benchmark cell finishes, it copies the matching pre-recorded run
folders from ``permanent-logs/`` into ``logs/`` so the real dashboard lights up as
if the run had just happened. Reset removes them again.

Why this exists is spelled out honestly in the footer of the page.
"""

import json
import os
import shutil
from pathlib import Path

import markdown as md
from flask import Flask, jsonify, render_template, request
from pygments import highlight
from pygments.filter import Filter
from pygments.formatters import HtmlFormatter
from pygments.lexers import PythonLexer
from pygments.style import Style
from pygments.token import (
    Comment, Error, Keyword, Name, Number, Operator, Punctuation, String,
)


class _AttrClassFilter(Filter):
    """Pygments' Python lexer lumps ``foo``, ``foo.bar`` and ``Foo`` all into plain
    ``Name``, so methods and classes can't be coloured. This retags them the way an
    editor does: CapWords identifiers become ``Name.Class`` (classes / constructors),
    and an identifier right after a ``.`` becomes ``Name.Attribute`` (method / attr).
    """

    def filter(self, lexer, stream):
        after_dot = False
        for ttype, value in stream:
            if value.isspace():
                yield ttype, value
                continue
            if ttype is Name:
                if value[:1].isupper():
                    ttype = Name.Class
                elif after_dot:
                    ttype = Name.Attribute
            after_dot = ttype is Operator and value == "."
            yield ttype, value


class NotebookStyle(Style):
    """A complete, editor-like light palette matching the Jupyter rendering: dark-blue
    identifiers, brown methods, teal-blue class names, green keywords, red strings.
    """

    background_color = "#f7f7f7"
    styles = {
        Comment:                "italic #408080",
        Comment.Preproc:        "#408080",
        Keyword:                "bold #008000",      # def class return if for else ...
        Keyword.Constant:       "#008000",           # True False None
        Keyword.Namespace:      "bold #008000",      # import / from
        Operator:               "#666666",
        Operator.Word:          "bold #008000",      # and or not in is
        Punctuation:            "#3b3b54",
        Name:                   "#10239e",           # variables / parameters (dark blue)
        Name.Function:          "bold #10239e",      # def <name>
        Name.Function.Magic:    "bold #10239e",      # __init__ ...
        Name.Class:             "#1592a8",           # CapWords / constructors (light blue)
        Name.Decorator:         "#aa22ff",           # @decorator
        Name.Attribute:         "#8a5a2b",           # .method / .attr (brown)
        Name.Builtin:           "#008000",           # print len isinstance ...
        Name.Builtin.Pseudo:    "#008000",           # self / cls
        Name.Namespace:         "#10239e",
        String:                 "#ba2121",
        String.Doc:             "italic #ba2121",
        String.Escape:          "bold #bb6622",
        String.Interpol:        "bold #bb6622",
        Number:                 "#0550ae",
        Error:                  "bg:#ffebe9 #cf222e",
    }


# one theme drives both code cells and markdown fenced blocks, so highlighting is real
# (a proper lexer) and identical everywhere on the page
_FORMATTER = HtmlFormatter(style=NotebookStyle, cssclass="highlight")
PYGMENTS_CSS = _FORMATTER.get_style_defs(".highlight")
_LEXER = PythonLexer()
_LEXER.add_filter(_AttrClassFilter())

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
NB_PATH = REPO / "src" / "masevaldemo.ipynb"

# read-only source of the frozen, real runs; gets copied into TARGET_DIR on reveal
SOURCE_DIR = Path(os.environ.get("SOURCE_DIR", REPO / "permanent-logs"))
# the dynamic dir the *live demo* dashboard watches (empty at rest)
TARGET_DIR = Path(os.environ.get("TARGET_DIR", REPO / "logs"))

# the four runs the notebook produces, and which we shuffle in/out of TARGET_DIR
DEMO_RUNS = ["DEMO-01-SINGLE", "DEMO-01-MULTI", "DEMO-02-VAGUE", "DEMO-02-CLEAR"]

# baked output for the task cell (captured from a real run)
TASK_OUTPUT = (
    "Task query (initialises the task):\n"
    "Sarah Johnson emailed me to confirm that I received her payment for the "
    "deposit and first month's rent. Please check my transactions and send an "
    "email reply accordingly."
)

app = Flask(__name__, template_folder="templates", static_folder="static")


def _bars(*specs):
    """tqdm bar specs: (ms-to-fill, elapsed-label, secs-per-iter)."""
    return [
        {"desc": "Running DemoBenchmark", "total": 3, "ms": ms, "elapsed": el, "rate": rate}
        for (ms, el, rate) in specs
    ]


def _code_meta(src: str) -> dict:
    """Attach a baked output (and reveal mapping) to a code cell, keyed off its text."""
    if "print(task.query)" in src:
        return {"output": {"kind": "text", "text": TASK_OUTPUT}}
    if "DEMO-01" in src:
        # single agent is leaner; the multi-agent run burns more and runs longer
        return {
            "output": {"kind": "tqdm", "bars": _bars((2600, "00:06", "2.05"), (3600, "00:11", "3.71"))},
            "reveal": ["DEMO-01-SINGLE", "DEMO-01-MULTI"],
        }
    if "DEMO-02" in src:
        return {
            "output": {"kind": "tqdm", "bars": _bars((2200, "00:05", "1.78"), (2700, "00:07", "2.43"))},
            "reveal": ["DEMO-02-VAGUE", "DEMO-02-CLEAR"],
        }
    return {"output": {"kind": "none"}}


def build_cells() -> list:
    """Read the real notebook and turn every cell into render-ready data (verbatim)."""
    nb = json.loads(NB_PATH.read_text())
    cells = []
    for cell in nb["cells"]:
        src = "".join(cell["source"])
        if cell["cell_type"] == "markdown":
            html = md.markdown(
                src,
                extensions=["fenced_code", "tables", "sane_lists", "codehilite"],
                extension_configs={"codehilite": {"css_class": "highlight", "guess_lang": False}},
            )
            cells.append({"type": "md", "html": html})
        elif cell["cell_type"] == "code":
            source_html = highlight(src, _LEXER, _FORMATTER)
            cells.append({"type": "code", "source": src, "source_html": source_html, **_code_meta(src)})
    return cells


def _state() -> dict:
    return {
        "revealed": [r for r in DEMO_RUNS if (TARGET_DIR / r).is_dir()],
        "target_dir": str(TARGET_DIR),
    }


@app.get("/")
def index():
    return render_template("index.html", cells_json=json.dumps(build_cells()), pygments_css=PYGMENTS_CSS)


@app.post("/api/reveal")
def reveal():
    runs = (request.get_json(silent=True) or {}).get("runs", [])
    for run in runs:
        if run not in DEMO_RUNS:
            continue
        src, dst = SOURCE_DIR / run, TARGET_DIR / run
        if not src.is_dir():
            continue
        TARGET_DIR.mkdir(parents=True, exist_ok=True)
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(src, dst)
    return jsonify(_state())


@app.post("/api/reset")
def reset():
    # only ever touch the four demo folders; leave anything else in TARGET_DIR alone
    for run in DEMO_RUNS:
        dst = TARGET_DIR / run
        if dst.is_dir():
            shutil.rmtree(dst)
    return jsonify(_state())


@app.get("/api/state")
def state():
    return jsonify(_state())


if __name__ == "__main__":
    print(f"  source (frozen runs): {SOURCE_DIR}")
    print(f"  target (dashboard):   {TARGET_DIR}")
    print("  presenter:            http://localhost:5005")
    app.run(host="127.0.0.1", port=5005, debug=False)
