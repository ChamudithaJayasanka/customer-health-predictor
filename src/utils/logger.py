"""Centralized logging configuration for Customer Health Predictor."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

from src.config import CONFIG

LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


def get_logger(
    name: str,
    level: str | None = None,
    log_to_file: bool = False,
    log_file: Path | None = None,
) -> logging.Logger:
    """Return a configured logger without duplicating handlers.

    Args:
        name: Logger name (typically ``__name__``).
        level: Optional log level override (e.g., ``"DEBUG"``, ``"INFO"``).
        log_to_file: Whether to also write log records to a file.
        log_file: Optional path for file logging (defaults to ``CONFIG.paths.log_file``).

    Returns:
        Configured ``logging.Logger`` instance.
    """
    logger = logging.getLogger(name)
    resolved_level = getattr(logging, (level or CONFIG.log_level).upper(), logging.INFO)
    logger.setLevel(resolved_level)

    if not logger.handlers:
        formatter = logging.Formatter(fmt=LOG_FORMAT, datefmt=DATE_FORMAT)

        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(resolved_level)
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)

    if log_to_file:
        target_file = log_file or CONFIG.paths.log_file
        target_file.parent.mkdir(parents=True, exist_ok=True)
        has_file_handler = any(
            isinstance(h, logging.FileHandler) and Path(h.baseFilename) == target_file.resolve()
            for h in logger.handlers
        )
        if not has_file_handler:
            file_handler = logging.FileHandler(target_file, encoding="utf-8")
            file_handler.setLevel(resolved_level)
            file_handler.setFormatter(logging.Formatter(fmt=LOG_FORMAT, datefmt=DATE_FORMAT))
            logger.addHandler(file_handler)

    logger.propagate = False
    return logger
