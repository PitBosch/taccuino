"""Types shared by the per-OS implementations."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class MicUser:
    node_id: int
    app: str
    binary: str
    pid: int | None
