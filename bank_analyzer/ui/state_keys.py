"""Session-state keys and paths shared by app.py and the UI.

Kept in a module with no heavy imports: ``app.py`` needs these before it
imports pandas and the rest of the project, so it can draw the page right
away. ``ui.common`` re-exports them, so other UI files keep importing them
from there.
"""

from __future__ import annotations

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent  # bank_analyzer/
USER_STATE_KEY = "user"
LANGUAGE_STATE_KEY = "language"
PENDING_LANGUAGE_KEY = "pending_language"
