"""Shared, working-directory-independent project and user data paths."""

import os
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def resource_path(*parts):
    """Return an absolute path to a file shipped with the application."""
    return PROJECT_ROOT.joinpath(*parts)


def user_data_dir():
    """Return (and create) a per-user writable directory for application data."""
    if os.name == "nt":
        base = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Application Support"
    else:
        base = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share")

    directory = base / "YuEEG"
    directory.mkdir(parents=True, exist_ok=True)
    return directory
