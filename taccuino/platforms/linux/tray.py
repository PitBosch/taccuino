"""Linux: no tray icon (the daemon is controlled with `taccuino pause|resume|skip` and the console)."""
from __future__ import annotations

import sys

tray_supported = False


def run_tray(controller) -> None:
    sys.exit("The tray icon is only available on Windows: use `taccuino pause`, `resume`, `skip` and `status`.")
