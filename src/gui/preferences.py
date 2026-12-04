"""Per-member display choices (#70), kept beside the vaults and outside them: none is secret."""

import os

from PyQt5.QtCore import QSettings

import src.gui.storage as storage
from src.gui.styles import DEFAULT_THEME, THEMES


def _settings():
    return QSettings(os.path.join(storage._data_dir(), "preferences.ini"), QSettings.IniFormat)


def _key(username, name):
    return f"{storage.current_company()}/{username}/{name}"


def theme_for(username):
    """The theme `username` chose in the open vault: the default if none, or if it is no longer offered."""
    theme = _settings().value(_key(username, "theme"), DEFAULT_THEME)
    return theme if theme in THEMES else DEFAULT_THEME


def remember_theme(username, theme):
    settings = _settings()
    settings.setValue(_key(username, "theme"), theme)
    settings.sync()
