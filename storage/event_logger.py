from __future__ import annotations

import json
import logging
from collections import deque
from datetime import datetime, timezone
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import TYPE_CHECKING, Any

from config.validator import SecretRedactor, TradingMode

if TYPE_CHECKING:
    from storage.db import DatabaseManager


class EventLogger:
    def __init__(
        self,
        mode: TradingMode,
        log_path: Path,
        redactor: SecretRedactor,
        max_bytes: int = 10 * 1024 * 1024,
        backup_count: int = 5,
        db: DatabaseManager | None = None,
        recent_limit: int = 200,
    ) -> None:
        self.mode = mode
        self.log_path = log_path
        self.redactor = redactor
        self._db = db
        self.recent_events: deque[dict[str, Any]] = deque(maxlen=recent_limit)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        logger_name = f"indodax_bot.{mode}.{id(self)}"
        self._logger = logging.getLogger(logger_name)
        self._logger.setLevel(logging.INFO)
        self._logger.propagate = False
        self._handler = RotatingFileHandler(
            filename=str(self.log_path),
            maxBytes=max_bytes,
            backupCount=backup_count,
            encoding="utf-8",
        )
        self._handler.setFormatter(logging.Formatter("%(message)s"))
        self._logger.addHandler(self._handler)

    def attach_db(self, db: DatabaseManager) -> None:
        self._db = db

    def close(self) -> None:
        self._handler.flush()
        self._handler.close()
        self._logger.removeHandler(self._handler)

    def _build_entry(
        self,
        level: str,
        event: str,
        data: dict[str, Any] | None = None,
    ) -> tuple[int, dict[str, Any]]:
        now = datetime.now(timezone.utc)
        now_ms = int(now.timestamp() * 1000)
        safe_event = self.redactor.redact(event)
        safe_data = self.redactor.redact_obj(data or {})
        if not isinstance(safe_data, dict):
            safe_data = {"value": str(safe_data)}
        payload = {
            "timestamp": now.isoformat(),
            "level": level.upper(),
            "event": safe_event,
            "data": safe_data,
        }
        return now_ms, payload

    def log_sync(
        self,
        level: str,
        event: str,
        data: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        _, payload = self._build_entry(level, event, data)
        line = json.dumps(payload, separators=(",", ":"), ensure_ascii=False, default=str)
        line = self.redactor.redact(line)
        self._logger.info(line)
        self.recent_events.append(payload)
        return payload

    async def emit(
        self,
        level: str,
        event: str,
        data: dict[str, Any] | None = None,
        persist_db: bool = True,
    ) -> dict[str, Any]:
        now_ms, payload = self._build_entry(level, event, data)
        line = json.dumps(payload, separators=(",", ":"), ensure_ascii=False, default=str)
        line = self.redactor.redact(line)
        self._logger.info(line)
        self.recent_events.append(payload)
        if persist_db and self._db is not None and self._db.is_connected:
            try:
                await self._db.insert_event(
                    timestamp_ms=now_ms,
                    level=payload["level"],
                    event=payload["event"],
                    data=payload["data"],
                )
            except Exception as exc:
                err_msg = self.redactor.redact(str(exc))
                err_payload = {
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "level": "ERROR",
                    "event": "event_db_write_failed",
                    "data": {"error": err_msg},
                }
                self._logger.info(
                    self.redactor.redact(
                        json.dumps(err_payload, separators=(",", ":"), ensure_ascii=False)
                    )
                )
        return payload
