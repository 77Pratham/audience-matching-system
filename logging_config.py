# logging_config.py
# Structured logging setup. Plain text for local dev, JSON for production
# log aggregators (CloudWatch, Datadog, ELK, etc).
#
# Usage in any module:
#   from logging_config import get_logger
#   logger = get_logger(__name__)
#   logger.info("film_matched", extra={"film_id": "F001", "decision": "ACCEPT"})

import logging
import json
import sys
import time
from config import settings


class JSONFormatter(logging.Formatter):
    """Formats log records as single-line JSON for log aggregators."""

    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(record.created)),
            "level": record.levelname,
            "service": settings.service_name,
            "logger": record.name,
            "message": record.getMessage(),
        }
        # Include any extra fields passed via `extra={...}`
        standard_keys = set(logging.LogRecord("", 0, "", 0, "", (), None).__dict__.keys())
        extras = {k: v for k, v in record.__dict__.items() if k not in standard_keys}
        if extras:
            payload.update(extras)

        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)

        return json.dumps(payload)


class PlainFormatter(logging.Formatter):
    """Human-readable formatter for local development."""

    def format(self, record: logging.LogRecord) -> str:
        # Capture extras BEFORE calling super().format(), which mutates the
        # record by adding `message` and `asctime` attributes as a side effect.
        standard_keys = set(logging.LogRecord("", 0, "", 0, "", (), None).__dict__.keys())
        extras = {k: v for k, v in record.__dict__.items() if k not in standard_keys}

        base = super().format(record)
        if extras:
            base += f"  {extras}"
        return base


def configure_logging():
    """Call once at startup. Configures the root logger handler/format/level."""
    root = logging.getLogger()
    root.setLevel(settings.log_level.upper())

    # Remove any default handlers to avoid duplicate log lines
    root.handlers.clear()

    handler = logging.StreamHandler(sys.stdout)
    if settings.log_json:
        handler.setFormatter(JSONFormatter())
    else:
        handler.setFormatter(
            PlainFormatter("%(asctime)s | %(levelname)-8s | %(name)s | %(message)s")
        )
    root.addHandler(handler)

    # Quiet down noisy third-party loggers
    logging.getLogger("uvicorn.access").setLevel(logging.WARNING)
    logging.getLogger("sentence_transformers").setLevel(logging.WARNING)


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)
