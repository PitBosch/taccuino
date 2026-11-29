"""Compatibility: Linux/Windows differences live in `taccuino/platforms/`; this module re-exports them."""
from .platforms import IS_WIN, NO_WINDOW, command, try_lock  # noqa: F401
