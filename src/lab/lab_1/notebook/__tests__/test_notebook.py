import ast
import io
import tokenize
import nbformat

from lab_1.config import paths

EXPECTED_TAGS = [f"C{i:02d}" for i in range(1, 13)]


def _has_emoji_or_icon(text):
    for ch in text:
        code = ord(ch)
        if 0x1F300 <= code <= 0x1FAFF or 0x2600 <= code <= 0x27BF:
            return True
    return False


def _has_docstring(tree):
    nodes = [tree]
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            nodes.append(node)
    for node in nodes:
        if node.body and isinstance(node.body[0], ast.Expr):
            val = node.body[0].value
            if isinstance(val, ast.Constant) and isinstance(val.value, str):
                return True
    return False


def _assert_clean_python_source(source, origin):
    assert not _has_emoji_or_icon(source), f"Icon/emoji found in {origin}"
    tree = ast.parse(source, filename=str(origin))
    assert not _has_docstring(tree), f"Docstring found in {origin}"
    tokens = tokenize.generate_tokens(io.StringIO(source).readline)
    for tok in tokens:
        assert tok.type != tokenize.COMMENT, f"Comment found in {origin}: {tok.string}"
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            for alias in node.names:
                assert alias.name != "*", f"Wildcard import in {origin}"


def test_notebook_structure_tags_and_clean_code():
    nb = nbformat.read(paths.NOTEBOOK_FILE, as_version=4)
    nbformat.validate(nb)
    code_cells = [c for c in nb.cells if c.cell_type == "code"]
    tags = []
    for idx, cell in enumerate(code_cells, start=1):
        cell_tags = cell.metadata.get("tags", [])
        c_tags = [t for t in cell_tags if t.startswith("C")]
        assert len(c_tags) == 1, f"Code cell {idx} must have exactly one C-tag"
        tags.append(c_tags[0])
        _assert_clean_python_source(cell.source, f"notebook_lab1.ipynb:{c_tags[0]}")
    assert tags == EXPECTED_TAGS


def test_all_lab1_python_and_css_files_have_no_comments_docstrings_or_icons():
    for py_file in sorted(paths.LAB_DIR.rglob("*.py")):
        if "output" in py_file.parts:
            continue
        source = py_file.read_text(encoding="utf-8")
        _assert_clean_python_source(source, py_file)
    for css_file in sorted(paths.LAB_DIR.rglob("*.css")):
        text = css_file.read_text(encoding="utf-8")
        assert "/*" not in text and "*/" not in text, f"CSS comment found in {css_file}"
        assert not _has_emoji_or_icon(text), f"Icon/emoji found in {css_file}"
