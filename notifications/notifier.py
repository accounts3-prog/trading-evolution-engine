"""Notifications: always to the application log + database (shown in the dashboard);
optionally to email (SMTP) and Telegram when configured in .env."""
from __future__ import annotations

import logging
import smtplib
import threading
import time
from email.message import EmailMessage
from typing import Dict, List, Optional

from config.logging_setup import redact
from database.database import Database
from database.models import Notification

log = logging.getLogger("notifications")

CATEGORIES = {"champion", "elimination", "performance", "daily_summary", "risk_breach",
              "system_failure", "api_disconnect", "emergency", "info"}


class Notifier:
    def __init__(self, db: Database, secrets=None, dedupe_seconds: int = 600):
        self.db = db
        self.secrets = secrets
        self.dedupe_seconds = dedupe_seconds
        self._recent: Dict[str, float] = {}
        self._lock = threading.Lock()

    def _channels(self) -> List[str]:
        ch = ["log", "dashboard"]
        s = self.secrets
        if s and s.smtp_host and s.notify_email_to:
            ch.append("email")
        if s and s.telegram_bot_token and s.telegram_chat_id:
            ch.append("telegram")
        return ch

    def notify(self, level: str, category: str, message: str) -> None:
        category = category if category in CATEGORIES else "info"
        message = redact(message)
        key = f"{category}:{message}"
        with self._lock:
            now = time.monotonic()
            if now - self._recent.get(key, -1e9) < self.dedupe_seconds:
                return
            self._recent[key] = now
        lvl = {"critical": logging.CRITICAL, "error": logging.ERROR, "warning": logging.WARNING}.get(level, logging.INFO)
        log.log(lvl, "[%s] %s", category, message)
        channels = self._channels()
        try:
            with self.db.session() as s:
                s.add(Notification(level=level, category=category, message=message, channels=channels))
        except Exception as exc:  # noqa: BLE001 - notifications must never crash the engine
            log.error("could not persist notification: %s", exc)
        if "email" in channels or "telegram" in channels:
            threading.Thread(target=self._external, args=(level, category, message, channels), daemon=True).start()

    def _external(self, level: str, category: str, message: str, channels: List[str]) -> None:
        s = self.secrets
        subject = f"[TradingEngine] {level.upper()} {category}"
        if "email" in channels:
            try:
                msg = EmailMessage()
                msg["Subject"], msg["From"], msg["To"] = subject, s.smtp_user or "engine@localhost", s.notify_email_to
                msg.set_content(message)
                with smtplib.SMTP(s.smtp_host, s.smtp_port, timeout=15) as smtp:
                    smtp.starttls()
                    if s.smtp_user and s.smtp_password:
                        smtp.login(s.smtp_user, s.smtp_password.get_secret_value())
                    smtp.send_message(msg)
            except Exception as exc:  # noqa: BLE001
                log.warning("email notification failed: %s", type(exc).__name__)
        if "telegram" in channels:
            try:
                import requests
                token = s.telegram_bot_token.get_secret_value()
                requests.post(f"https://api.telegram.org/bot{token}/sendMessage",
                              json={"chat_id": s.telegram_chat_id, "text": f"{subject}\n{message}"}, timeout=10)
            except Exception as exc:  # noqa: BLE001
                log.warning("telegram notification failed: %s", type(exc).__name__)


class NullNotifier(Notifier):
    def __init__(self):  # noqa: D401 - used in tests
        self.sent: List[tuple] = []

    def notify(self, level: str, category: str, message: str) -> None:
        self.sent.append((level, category, message))


__all__ = ["Notifier", "NullNotifier", "Optional"]
