import html
from pathlib import Path

THEME_PATH = Path(__file__).resolve().parent / "theme.css"
STATUS_TOKENS = {"PASS", "SKIP", "FAIL", "UNVERIFIED"}


def load_theme_css():
    return THEME_PATH.read_text(encoding="utf-8")


def _render_cell(value):
    text = str(value)
    if text in STATUS_TOKENS:
        cls = f"lab1-badge lab1-badge-{text.lower()}"
        return f'<span class="{cls}">{html.escape(text, quote=True)}</span>'
    return html.escape(text, quote=True)


def render_table(title, columns, rows):
    css = load_theme_css()
    safe_title = html.escape(str(title), quote=True)
    header_cells = "".join(
        f"<th>{html.escape(str(col), quote=True)}</th>" for col in columns
    )
    body_rows = []
    for row in rows:
        if isinstance(row, dict):
            values = [row.get(col, "") for col in columns]
        else:
            values = list(row)
        tds = "".join(f"<td>{_render_cell(val)}</td>" for val in values)
        body_rows.append(f"<tr>{tds}</tr>")
    body_html = "".join(body_rows)
    return (
        f"<style>{css}</style>"
        f'<div class="lab1-table">'
        f'<div class="lab1-table-title">{safe_title}</div>'
        f'<div class="lab1-table-wrap">'
        f"<table><thead><tr>{header_cells}</tr></thead>"
        f"<tbody>{body_html}</tbody></table>"
        f"</div></div>"
    )
