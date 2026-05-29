"""Centralized logging setup with color-coded console output and file handler."""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Optional


# ANSI color codes for terminal output
_LEVEL_COLORS = {
    "DEBUG": "\033[36m",    # Cyan
    "INFO": "\033[32m",     # Green
    "WARNING": "\033[33m",  # Yellow
    "ERROR": "\033[31m",    # Red
    "CRITICAL": "\033[35m", # Magenta
}
_RESET = "\033[0m"


class ColorFormatter(logging.Formatter):
    """Log formatter that colorizes the level name for TTY output."""

    def format(self, record: logging.LogRecord) -> str:
        levelname = record.levelname
        color = _LEVEL_COLORS.get(levelname, "")
        record.levelname = f"{color}{levelname:<8}{_RESET}"
        formatted = super().format(record)
        record.levelname = levelname  # Restore for any other handlers
        return formatted


def setup_logger(
    name: str = "bamboo_fsl",
    log_file: Optional[str | Path] = None,
    level: int = logging.INFO,
    use_color: bool = True,
) -> logging.Logger:
    """Create (or retrieve) a logger with console + optional file handlers.

    Calling this function multiple times with the same ``name`` returns the
    same logger without adding duplicate handlers.

    Args:
        name: Logger name. Use the root name for the whole project.
        log_file: If provided, also write to this file path.
        level: Logging level (e.g. logging.DEBUG).
        use_color: Colorize console output when True.

    Returns:
        Configured logger.
    """
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger  # Already configured

    logger.setLevel(level)
    logger.propagate = False

    fmt = "%(asctime)s  %(levelname)s  %(name)s -- %(message)s"
    date_fmt = "%Y-%m-%d %H:%M:%S"

    # Console handler
    console = logging.StreamHandler(sys.stdout)
    console.setLevel(level)
    if use_color and sys.stdout.isatty():
        console.setFormatter(ColorFormatter(fmt=fmt, datefmt=date_fmt))
    else:
        console.setFormatter(logging.Formatter(fmt=fmt, datefmt=date_fmt))
    logger.addHandler(console)

    # File handler
    if log_file is not None:
        log_file = Path(log_file)
        log_file.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file, encoding="utf-8")
        file_handler.setLevel(level)
        file_handler.setFormatter(logging.Formatter(fmt=fmt, datefmt=date_fmt))
        logger.addHandler(file_handler)

    return logger
