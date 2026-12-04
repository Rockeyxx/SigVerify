"""Named colour themes, built into one stylesheet applied at QApplication level.

`colors` is the live palette. apply_theme() changes it in place, so code that paints or builds
a stylesheet must read it when it does so, never copy a colour at import.
"""

from PyQt5.QtWidgets import QApplication

# Keys are roles; the names come from Jade, the first theme (PRIMARY_DARK is the page background in every theme).
THEMES = {
    "Jade": {                         # Teal + Ink, the original
        "PRIMARY_DARK":  "#0B1A17",   # page/window background
        "PRIMARY":       "#122822",   # panel/card background
        "PRIMARY_LIGHT": "#1A362E",   # nested card / hover background
        "ACCENT":        "#1D9E75",   # primary buttons, active nav
        "ACCENT_HOVER":  "#28B98A",
        "ACCENT_DARK":   "#085041",   # secondary button hover (capture window)
        "TEXT_LIGHT":    "#EAF7F2",   # body text
        "TEXT_MUTED":    "#8FAFA6",
        "BORDER":        "#1E3D34",
        "SUCCESS":       "#1D9E75",
        "SUCCESS_BG":    "#DCF3EA",   # Genuine result
        "SUCCESS_TEXT":  "#085041",
        "DANGER":        "#D8544E",
        "DANGER_BG":     "#FBE4E2",   # Forged result
        "DANGER_TEXT":   "#7A241F",
        "WARNING":       "#D89A3D",
        "ON_ACCENT":     "#06231C",   # text on primary buttons
    },
    "Dark": {                         # neutral charcoal, soft blue accent
        "PRIMARY_DARK":  "#17181C",
        "PRIMARY":       "#202227",
        "PRIMARY_LIGHT": "#2A2D34",
        "ACCENT":        "#5B9DF9",
        "ACCENT_HOVER":  "#7AB0FA",
        "ACCENT_DARK":   "#1E3A5F",
        "TEXT_LIGHT":    "#E6E8EB",
        "TEXT_MUTED":    "#9BA1AB",
        "BORDER":        "#33363D",
        "SUCCESS":       "#4CC38A",
        "SUCCESS_BG":    "#173D2B",
        "SUCCESS_TEXT":  "#7EE2B0",
        "DANGER":        "#F0706A",
        "DANGER_BG":     "#4A1D1F",
        "DANGER_TEXT":   "#FFA8A3",
        "WARNING":       "#E5B454",
        "ON_ACCENT":     "#0B1526",
    },
    "Tokyo Night": {                  # the Tokyo Night colour scheme (night and storm backgrounds)
        "PRIMARY_DARK":  "#1A1B26",
        "PRIMARY":       "#1F2335",
        "PRIMARY_LIGHT": "#292E42",
        "ACCENT":        "#7AA2F7",
        "ACCENT_HOVER":  "#7DCFFF",
        "ACCENT_DARK":   "#3D59A1",
        "TEXT_LIGHT":    "#C0CAF5",
        "TEXT_MUTED":    "#9AA5CE",
        "BORDER":        "#3B4261",
        "SUCCESS":       "#9ECE6A",
        "SUCCESS_BG":    "#9ECE6A",
        "SUCCESS_TEXT":  "#1A1B26",
        "DANGER":        "#F7768E",
        "DANGER_BG":     "#F7768E",
        "DANGER_TEXT":   "#1A1B26",
        "WARNING":       "#E0AF68",
        "ON_ACCENT":     "#1A1B26",
    },
    "Light": {
        "PRIMARY_DARK":  "#F3F7F5",
        "PRIMARY":       "#FFFFFF",
        "PRIMARY_LIGHT": "#E1EDE8",
        "ACCENT":        "#13785A",
        "ACCENT_HOVER":  "#0E6247",
        "ACCENT_DARK":   "#C4E6D8",
        "TEXT_LIGHT":    "#10221D",
        "TEXT_MUTED":    "#4D6A62",
        "BORDER":        "#C5D9D1",
        "SUCCESS":       "#13785A",
        "SUCCESS_BG":    "#DCF3EA",
        "SUCCESS_TEXT":  "#085041",
        "DANGER":        "#B3362F",
        "DANGER_BG":     "#FBE4E2",
        "DANGER_TEXT":   "#7A241F",
        "WARNING":       "#8F5A00",
        "ON_ACCENT":     "#FFFFFF",
    },
}
DEFAULT_THEME = "Jade"
colors = dict(THEMES[DEFAULT_THEME])
_active = DEFAULT_THEME

_TEMPLATE = """
QWidget {{
    background-color: {PRIMARY_DARK};
    color: {TEXT_LIGHT};
    font-family: "Segoe UI", Arial, sans-serif;
    font-size: 15px;
}}

QLabel {{
    background: transparent;
}}

/* ---- Typography roles ---- */
QLabel[role="hero-title"] {{
    font-size: 28px;
    font-weight: 800;
    color: {TEXT_LIGHT};
    letter-spacing: 0.3px;
}}

QLabel[role="hero-subtitle"] {{
    font-size: 12px;
    color: {TEXT_MUTED};
    letter-spacing: 1px;
}}

QLabel[role="title"] {{
    font-size: 20px;
    font-weight: 700;
    color: {TEXT_LIGHT};
}}

QLabel[role="section"] {{
    font-size: 11px;
    font-weight: 700;
    color: {TEXT_MUTED};
    letter-spacing: 0.5px;
    margin-top: 4px;
}}

QLabel[role="muted"] {{
    color: {TEXT_MUTED};
    font-size: 12px;
}}

QLabel[role="warning"] {{
    color: {WARNING};
    font-weight: 700;
    font-size: 12px;
}}

QLabel[role="status-success"] {{
    color: {SUCCESS};
    font-weight: 700;
}}

QLabel[role="status-error"] {{
    color: {DANGER};
    font-weight: 700;
}}

QLabel[role="hint-good"] {{
    color: {SUCCESS};
}}

QLabel[role="hint-bad"] {{
    color: {DANGER};
}}

/* ---- Inputs ---- */
QLineEdit, QComboBox {{
    background-color: {PRIMARY};
    border: 1px solid {BORDER};
    border-radius: 8px;
    padding: 9px 12px;
    color: {TEXT_LIGHT};
}}

QLineEdit:focus, QComboBox:focus {{
    border: 1px solid {ACCENT};
}}

QComboBox::drop-down {{
    border: none;
}}

QComboBox QAbstractItemView {{
    background-color: {PRIMARY};
    color: {TEXT_LIGHT};
    selection-background-color: {ACCENT};
}}

/* ---- Buttons ---- */
QPushButton {{
    background-color: {PRIMARY};
    border: 1px solid {BORDER};
    border-radius: 8px;
    padding: 10px 14px;
    color: {TEXT_LIGHT};
    font-weight: 600;
}}

QPushButton:hover {{
    background-color: {PRIMARY_LIGHT};
}}

QPushButton:disabled {{
    color: {TEXT_MUTED};
    background-color: {PRIMARY_DARK};
}}

QPushButton[role="primary"] {{
    background-color: {ACCENT};
    border: none;
    color: {ON_ACCENT};
    font-size: 14px;
    padding: 12px 14px;
}}

QPushButton[role="primary"]:hover {{
    background-color: {ACCENT_HOVER};
}}

QPushButton[role="ghost"] {{
    background-color: transparent;
    border: none;
    color: {TEXT_MUTED};
    text-align: left;
    font-weight: 500;
}}

QPushButton[role="ghost"]:hover {{
    color: {ACCENT};
}}

QPushButton[role="danger"] {{
    background-color: transparent;
    border: 1px solid {DANGER};
    color: {DANGER};
    border-radius: 8px;
    padding: 10px 14px;
    font-weight: 600;
}}

QPushButton[role="danger"]:hover {{
    background-color: {DANGER_BG};
    color: {DANGER_TEXT};
}}

/* ---- Sidebar (card-focused: distinct panel, no heavy border) ---- */
QWidget[role="sidebar"] {{
    background-color: {PRIMARY};
    border-right: 1px solid {BORDER};
}}

QLabel[role="sidebar-name"] {{
    font-size: 15px;
    font-weight: 700;
    color: {TEXT_LIGHT};
}}

QPushButton[role="sidebar-nav"] {{
    background-color: transparent;
    border: none;
    text-align: left;
    padding: 10px 12px;
    color: {TEXT_LIGHT};
    font-weight: 600;
    border-radius: 8px;
}}

QPushButton[role="sidebar-nav"]:hover {{
    background-color: {PRIMARY_LIGHT};
}}

QPushButton[role="sidebar-nav-danger"] {{
    background-color: transparent;
    border: none;
    text-align: left;
    padding: 10px 12px;
    color: {DANGER};
    font-weight: 600;
}}

QPushButton[role="sidebar-toggle"] {{
    background-color: transparent;
    border: none;
    color: {TEXT_LIGHT};
    font-size: 16px;
    padding: 4px;
    border-radius: 6px;
}}

QPushButton[role="sidebar-toggle"]:hover {{
    background-color: {PRIMARY_LIGHT};
}}

/* ---- Cards (bento-style stat tiles) ---- */
QFrame[role="stat-card"] {{
    background-color: {PRIMARY};
    border: none;
    border-radius: 14px;
}}

QLabel[role="stat-icon"] {{
    font-size: 16px;
    color: {ACCENT};
}}

QLabel[role="stat-value"] {{
    font-size: 26px;
    font-weight: 800;
    color: {TEXT_LIGHT};
}}

QLabel[role="stat-value-accent"] {{
    font-size: 26px;
    font-weight: 800;
    color: {ACCENT};
}}

QLabel[role="stat-title"] {{
    font-size: 10px;
    font-weight: 700;
    color: {TEXT_MUTED};
    letter-spacing: 0.5px;
}}

/* ---- Result display ---- */
QLabel[role="result-idle"] {{
    font-size: 15px;
    font-weight: 600;
    padding: 16px;
    border-radius: 14px;
    background-color: {PRIMARY};
    color: {TEXT_MUTED};
}}

QLabel[role="result-genuine"] {{
    font-size: 20px;
    font-weight: 800;
    padding: 16px;
    border-radius: 14px;
    background-color: {SUCCESS_BG};
    color: {SUCCESS_TEXT};
}}

QLabel[role="result-forged"] {{
    font-size: 20px;
    font-weight: 800;
    padding: 16px;
    border-radius: 14px;
    background-color: {DANGER_BG};
    color: {DANGER_TEXT};
}}

/* ---- Lists / Tables ---- */
QListWidget {{
    background-color: {PRIMARY};
    border: none;
    border-radius: 10px;
    color: {TEXT_LIGHT};
}}

QTableWidget {{
    background-color: {PRIMARY};
    border: none;
    border-radius: 10px;
    gridline-color: {BORDER};
    color: {TEXT_LIGHT};
}}

QHeaderView::section {{
    background-color: {PRIMARY_DARK};
    color: {TEXT_MUTED};
    padding: 8px;
    border: none;
    font-weight: 700;
}}

/* ---- Scroll bars (the pages scroll on small screens) ---- */
QScrollBar:vertical {{
    background: {PRIMARY_DARK};
    width: 10px;
    margin: 0;
}}

QScrollBar:horizontal {{
    background: {PRIMARY_DARK};
    height: 10px;
    margin: 0;
}}

QScrollBar::handle:vertical {{
    background: {TEXT_MUTED};
    border-radius: 5px;
    min-height: 30px;
}}

QScrollBar::handle:horizontal {{
    background: {TEXT_MUTED};
    border-radius: 5px;
    min-width: 30px;
}}

QScrollBar::handle:hover {{
    background: {ACCENT};
}}

QScrollBar::add-line, QScrollBar::sub-line {{
    width: 0;
    height: 0;
    border: none;
    background: none;
}}

QScrollBar::add-page, QScrollBar::sub-page {{
    background: none;
}}

QAbstractScrollArea::corner {{
    background: {PRIMARY_DARK};
}}
"""

def stylesheet(theme=None):
    """The app stylesheet for `theme`, or for the active theme."""
    return _TEMPLATE.format(**(THEMES[theme] if theme else colors))


STYLE = stylesheet(DEFAULT_THEME)   # what the app starts in, before anyone logs in


def apply_theme(name):
    """Switch the running app to theme `name`: open screens restyle and repaint at once."""
    global _active
    if name == _active:
        return
    _active = name
    colors.update(THEMES[name])
    QApplication.instance().setStyleSheet(stylesheet())
