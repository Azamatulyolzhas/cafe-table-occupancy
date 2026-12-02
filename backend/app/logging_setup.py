"""Logging configuration (standard library logging, no print)."""

from __future__ import annotations

import logging
import re

_FORMAT = "%(asctime)s %(levelname)-7s %(name)s: %(message)s"
_SECRET_IN_URL = re.compile(r"(://[^:/@\s]+):[^@/\s]*@")


def redact(text: str) -> str:
    """Hide passwords in URLs such as rtsp://user:pass@host/ before logging them."""
    return _SECRET_IN_URL.sub(r"\1:***@", text)


def setup_logging(level: str = "INFO") -> None:
    """Configure the root logger once; safe to call repeatedly."""
    root = logging.getLogger()
    if not any(getattr(handler, "_tocc", False) for handler in root.handlers):
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter(_FORMAT, datefmt="%H:%M:%S"))
        handler._tocc = True  # type: ignore[attr-defined]
        root.addHandler(handler)
    root.setLevel(level.upper())
    # Third-party libraries are noisy at INFO.
    for name in ("httpx", "urllib3", "PIL", "matplotlib", "aiogram.event"):
        logging.getLogger(name).setLevel(logging.WARNING)
