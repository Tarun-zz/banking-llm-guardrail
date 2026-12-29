"""Contract test enforcing the thin 5-cell Colab runner rule (DESIGN.md §1.4)."""

from __future__ import annotations

import ast
import json

from tests.conftest import REPO_ROOT

NOTEBOOK_PATH = REPO_ROOT / "notebooks" / "colab_runner.ipynb"


def _strip_magics(source: str) -> str:
    return "\n".join(
        line for line in source.splitlines() if not line.lstrip().startswith(("!", "%"))
    )


def test_colab_runner_contract() -> None:
    nb = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4

    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) == 5

    for idx, cell in enumerate(code_cells, start=1):
        assert cell["execution_count"] is None, f"Cell {idx} must be cleared"
        assert cell["outputs"] == [], f"Cell {idx} must have no stored outputs"
        source = "".join(cell["source"])
        tree = ast.parse(_strip_magics(source), filename=f"colab_cell_{idx}.py")
        forbidden = [
            node
            for node in ast.walk(tree)
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
        ]
        assert forbidden == [], f"Cell {idx} must not define functions/classes: {forbidden}"

    cell2 = "".join(code_cells[1]["source"])
    assert "GIT_COMMIT_SHA" in cell2
    assert "len(GIT_COMMIT_SHA) == 40" in cell2
    assert "uv sync --frozen --extra train" in cell2

    cell3 = "".join(code_cells[2]["source"])
    assert "tests/test_zero_leakage.py" in cell3
