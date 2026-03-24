"""
File: src/utils/logger.py

Purpose:
- Provide a single, reusable logger setup for the application.
- Prevent scattered print statements and inconsistent log formatting.
- Ensure handlers are not added multiple times across repeated imports.

Phase 1 Scope:
- Console logging only
- Configurable logger name and log level
- Safe repeated access to the same logger instance

Out of Scope:
- File logging
- Structured JSON logging
- External logging integrations
"""

from __future__ import annotations

import logging
import sys


LOG_FORMAT = (
    "[%(asctime)s] [%(levelname)s] [%(name)s] "
    "%(filename)s:%(lineno)d - %(message)s"
)
DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


def _normalize_log_level(log_level: str) -> int:
    """
    Convert a text log level into a valid logging module constant.

    Why this exists:
    - The settings file stores the log level as text, such as 'INFO'.
    - The logging module uses integer constants internally.
    - This function safely translates one into the other.

    Fallback behavior:
    - If the provided value is invalid, default to logging.INFO.
    """
    normalized = log_level.strip().upper()
    return getattr(logging, normalized, logging.INFO)


def get_logger(logger_name: str, log_level: str = "INFO") -> logging.Logger:
    """
    Create or return a configured logger instance.

    What this does:
    - Creates one stream handler that writes to the console.
    - Applies a consistent formatter.
    - Prevents duplicate handlers when the logger is requested many times.
    - Disables propagation so messages are not printed twice by parent loggers.

    Args:
        logger_name:
            The logical application logger name.
        log_level:
            Text log level such as 'DEBUG', 'INFO', 'WARNING', or 'ERROR'.

    Returns:
        A configured logging.Logger instance.
    """
    logger = logging.getLogger(logger_name)
    resolved_log_level = _normalize_log_level(log_level)

    logger.setLevel(resolved_log_level)
    logger.propagate = False

    if not logger.handlers:
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(resolved_log_level)
        console_handler.setFormatter(logging.Formatter(LOG_FORMAT, DATE_FORMAT))
        logger.addHandler(console_handler)
    else:
        for handler in logger.handlers:
            handler.setLevel(resolved_log_level)

    return logger