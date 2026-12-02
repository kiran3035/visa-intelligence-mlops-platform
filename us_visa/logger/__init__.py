"""Application logging.

Importing this module configures the root logger once. Callers keep using
``from us_visa.logger import logging`` and then ``logging.info(...)``.
"""

from __future__ import annotations

import logging
import sys
from logging.handlers import RotatingFileHandler

from us_visa.constants import PROJECT_ROOT, log_level

LOG_DIR = PROJECT_ROOT / "logs"
LOG_FILE = LOG_DIR / "us_visa.log"
_CONFIGURED = False


def configure_logging() -> None:
    """Attach console and rotating file handlers when they are not present."""
    global _CONFIGURED
    if _CONFIGURED:
        return

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    level = getattr(logging, log_level(), logging.INFO)
    formatter = logging.Formatter(
        "[ %(asctime)s ] %(name)s - %(levelname)s - %(message)s"
    )

    root = logging.getLogger()
    root.setLevel(level)

    file_handler = RotatingFileHandler(
        LOG_FILE, maxBytes=2_000_000, backupCount=5, encoding="utf-8"
    )
    file_handler.setFormatter(formatter)
    file_handler.setLevel(level)

    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)
    stream_handler.setLevel(level)

    root.addHandler(file_handler)
    root.addHandler(stream_handler)
    _CONFIGURED = True


configure_logging()
