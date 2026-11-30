"""Alert delivery helpers for Luna."""

from __future__ import annotations

import logging
from collections.abc import Callable
from threading import Thread
from typing import Literal

logger = logging.getLogger(__name__)

_firebase_initialized = False


def initialize_firebase(credentials_path: str | None) -> bool:
    """Initialize Firebase when credentials are configured."""

    global _firebase_initialized

    if not credentials_path:
        logger.info("Firebase credentials not configured; alerts remain local-only.")
        return False

    if _firebase_initialized:
        return True

    try:
        import firebase_admin
        from firebase_admin import credentials

        cred = credentials.Certificate(credentials_path)
        firebase_admin.initialize_app(cred, {"httpTimeout": 5})
        _firebase_initialized = True
        logger.info("Firebase initialized.")
        return True
    except Exception:
        logger.error("Firebase initialization failed.")
        return False


def send_alert(
    parent_token: str,
    alert_msg: str,
    *,
    enabled: bool,
    send_message: Callable[[str, str], None] | None = None,
) -> Literal["unavailable", "provider_accepted", "unconfirmed"]:
    """Report whether the provider acknowledged this notification attempt."""
    if not enabled or not parent_token.strip():
        logger.warning("Notification unavailable; suppressed without logging message body.")
        return "unavailable"

    try:
        if send_message is None:
            from firebase_admin import messaging

            message = messaging.Message(
                notification=messaging.Notification(title="Luna Alert!", body=alert_msg),
                token=parent_token,
            )
            messaging.send(message)
        else:
            send_message(parent_token, alert_msg)
    except Exception:
        # A timeout can occur after provider acceptance. Avoid leaking SDK details.
        logger.warning("Notification provider acknowledgement unavailable.")
        return "unconfirmed"
    return "provider_accepted"


def send_alert_async(
    parent_token: str,
    alert_msg: str,
    *,
    send_message: Callable[[str, str], None] | None = None,
) -> None:
    """Compatibility helper for callers that do not consume a delivery result."""
    Thread(
        target=send_alert,
        args=(parent_token, alert_msg),
        kwargs={
            "enabled": _firebase_initialized or send_message is not None,
            "send_message": send_message,
        },
        daemon=True,
    ).start()
