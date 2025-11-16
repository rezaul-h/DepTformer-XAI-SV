# src/depressor/utils/logging.py
import logging
import sys
from pathlib import Path
from typing import Optional


def _colored(level: str, s: str) -> str:
    colors = {
        "DEBUG": "\033[36m",      # cyan
        "INFO": "\033[32m",       # green
        "WARNING": "\033[33m",    # yellow
        "ERROR": "\033[31m",      # red
        "CRITICAL": "\033[35m",   # magenta
    }
    reset = "\033[0m"
    c = colors.get(level, "")
    return f"{c}{s}{reset}" if sys.stderr.isatty() else s


class ColorFormatter(logging.Formatter):
    def format(self, record):
        record.levelname = _colored(record.levelname, record.levelname)
        return super().format(record)


def get_logger(name: str = "depressor", log_dir: Optional[Path] = None, level: int = logging.INFO) -> logging.Logger:
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    logger.setLevel(level)

    fmt = "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
    datefmt = "%H:%M:%S"

    sh = logging.StreamHandler(sys.stderr)
    sh.setLevel(level)
    sh.setFormatter(ColorFormatter(fmt=fmt, datefmt=datefmt))
    logger.addHandler(sh)

    if log_dir:
        log_dir.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(log_dir / f"{name}.log", encoding="utf-8")
        fh.setLevel(level)
        fh.setFormatter(logging.Formatter(fmt=fmt, datefmt=datefmt))
        logger.addHandler(fh)

    logger.propagate = False
    return logger
