import html
from pathlib import Path

THEME_PATH = Path(__file__).resolve().parent / "theme.css"
STATUS_BADGES = {
    "PASS": "badge-pass",
    "SKIP": "badge-skip",
    "FAIL": "badge-fail",
    "UNVERIFIED": "badge-unverified",
}


def load_theme_css():
    return THEME_PATH.read_text(encoding="utf-8")


def _format_cell(value):
    text = str(value)
    escaped = html.escape(text, quote=True)
    badge_cls = STATUS_BADGES.get(text)
    if badge_cls is not None:
        return f'<span class="badge {badge_cls}">{escaped}</span>'
    return escaped


def render_table(title, columns, rows):
    css = load_theme_css()
    title_html = html.escape(str(title), quote=True)
    header_cells = "".join(f"<th>{html.escape(str(col), quote=True)}</th>" for col in columns)
    body_rows = []
    for row in rows:
        cells = "".join(f"<td>{_format_cell(val)}</td>" for val in row)
        body_rows.append(f"<tr>{cells}</tr>")
    body_html = "".join(body_rows)
    return (
        f"<style>{css}</style>"
        f'<div class="lab2-table">'
        f'<div class="lab2-table-title">{title_html}</div>'
        f"<table><thead><tr>{header_cells}</tr></thead>"
        f"<tbody>{body_html}</tbody></table>"
        f"</div>"
    )
