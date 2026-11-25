"""The Python code in README.md and docs/ runs.

Convention for authors: a fenced block whose info string is exactly ``python`` is executed;
the blocks of one file run in order in one shared namespace, so later blocks may use names
defined earlier. Fence a block with ``py`` instead to show code that is not meant to run on
its own (a fragment, pseudo-code, or a long production run). Keep executed runs short.
"""

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
FILES = [ROOT / "README.md", *sorted((ROOT / "docs").rglob("*.md"))]
FENCE = re.compile(
    r"^(?P<indent> *)(?P<fence>```+)python[ \t]*\n(?P<body>.*?)^(?P=indent)(?P=fence)[ \t]*$",
    re.M | re.S,
)


def python_blocks(path: Path) -> list[str]:
    blocks = []
    for match in FENCE.finditer(path.read_text()):
        indent = len(match["indent"])
        lines = match["body"].splitlines()
        blocks.append("\n".join(line[indent:] for line in lines))
    return blocks


DOCUMENTS = [p for p in FILES if python_blocks(p)]


@pytest.mark.slow
@pytest.mark.parametrize("path", DOCUMENTS, ids=[str(p.relative_to(ROOT)) for p in DOCUMENTS])
def test_documented_code_runs(path: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)  # anything a block writes lands in a temporary directory
    namespace: dict[str, object] = {"__name__": "__docs__"}
    for k, block in enumerate(python_blocks(path)):
        code = compile(block, f"{path.name}[block {k}]", "exec")
        exec(code, namespace)
