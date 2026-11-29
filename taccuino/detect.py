"""Detects when an app (Meet, Teams, Zoom, Slack…) is using the microphone.

The implementation depends on the OS (`taccuino/platforms/`): PipeWire on Linux,
the "microphone privacy" registry on Windows.
"""
from __future__ import annotations

from .platforms import mic_users  # noqa: F401
from .platforms.base import MicUser  # noqa: F401
