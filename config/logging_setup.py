"""Structured (JSON-lines) logging with secret redaction."""
from __future__ import annotations

import json
import logging
import logging.handlers
import os
import re
from datetime import datetime, timezone

from config.settings import LOG_DIR

_SECRET_ENV = ("ALPACA_API_KEY", "ALPACA_SECRET_KEY", "ANTHROPIC_API_KEY",
               "TELEGRAM_BOT_TOKEN", "SMTP_PASSWORD")
# Alpaca key ids look like PK/AK + 16-20 alnum; Anthropic keys start with sk-ant-
_PATTERNS = [re.compile(r"\b(?:PK|AK|CK)[A-Z0-9]{14,30}\b"), re.compile(r"sk-ant-[A-Za-z0-9_\-]{10,}")]


def redact(text: str) -> str:
    for name in _SECRET_ENV:
        val = os.environ.get(name)
        if val and len(val) >= 6:
            text = text.replace(val, "***REDACTED***")
    for p in _PATTERNS:
        text = p.sub("***REDACTED***", text)
    return text


class RedactingFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        try:
            msg = record.getMessage()
        except Exception:
            return True
        record.msg = redact(msg)
        record.args = ()
        return True


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        if record.exc_info:
            payload["exc"] = redact(self.formatException(record.exc_info))
        for key in ("agent", "strategy_id", "event"):
            if hasattr(record, key):
                payload[key] = getattr(record, key)
        return json.dumps(payload, default=str)


_configured = False


def setup_logging(level: str = "INFO", filename: str = "engine.log") -> None:
    global _configured
    if _configured:
        return
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    root = logging.getLogger()
    root.setLevel(level)
    redactor = RedactingFilter()

    fh = logging.handlers.RotatingFileHandler(LOG_DIR / filename, maxBytes=10_000_000,
                                              backupCount=5, encoding="utf-8")
    fh.setFormatter(JsonFormatter())
    fh.addFilter(redactor)
    root.addHandler(fh)

    ch = logging.StreamHandler()
    ch.setFormatter(logging.Formatter("%(asctime)s %(levelname)-7s %(name)s: %(message)s", "%H:%M:%S"))
    ch.addFilter(redactor)
    root.addHandler(ch)
    for noisy in ("urllib3", "apscheduler.executors", "httpx", "httpcore"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    _configured = True
