import ast
import io
from pathlib import Path
import re
import tokenize

import nbformat

from lab_2.config import paths

EMOJI_PATTERN = re.compile(
    "[\U0001F300-\U0001FAFF\u2600-\u27BF]"
)


def _check_python_hygiene(source, label):
    tree = ast.parse(source, filename=label)
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if ast.get_docstring(node, clean=False) is not None:
                raise AssertionError(f"Docstring found in {label}")
        if isinstance(node, ast.ImportFrom) and any(alias.name == "*" for alias in node.names):
            raise AssertionError(f"Wildcard import found in {label}")
    tokens = tokenize.generate_tokens(io.StringIO(source).readline)
    for tok in tokens:
        if tok.type == tokenize.COMMENT:
            raise AssertionError(f"Comment found in {label} line {tok.start[0]}")
    if EMOJI_PATTERN.search(source):
        raise AssertionError(f"Emoji/icon found in {label}")


def test_notebook_structure_and_tags():
    nb = nbformat.read(paths.NOTEBOOK_FILE, as_version=4)
    nbformat.validate(nb)
    code_cells = [c for c in nb.cells if c.cell_type == "code"]
    tags = [c.metadata.get("tags", [None])[0] for c in code_cells]
    expected = [f"C{i:02d}" for i in range(1, 13)]
    assert tags == expected
    for cell, tag in zip(code_cells, tags):
        _check_python_hygiene(cell.source, f"notebook:{tag}")


def test_all_lab2_code_and_css_hygiene():
    lab_dir = paths.LAB_DIR
    for py_file in sorted(lab_dir.rglob("*.py")):
        if "__pycache__" in py_file.parts:
            continue
        _check_python_hygiene(py_file.read_text(encoding="utf-8"), str(py_file))
    for css_file in sorted(lab_dir.rglob("*.css")):
        content = css_file.read_text(encoding="utf-8")
        assert "/*" not in content and "*/" not in content
        assert ".lab2-table" in content
        assert not EMOJI_PATTERN.search(content)
