"""Centralized structured logging and in-memory log buffer for RED AI."""
from __future__ import annotations

from collections import deque
from datetime import datetime, timezone
import json
import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path
import threading
from typing import Any, Deque, Dict, List


class RingBufferHandler(logging.Handler):
    """Thread-safe ring buffer capturing recent structured log records for UI & diagnostics."""

    def __init__(self, capacity: int = 1000):
        super().__init__()
        self._records: Deque[Dict[str, Any]] = deque(maxlen=capacity)
        self._lock = threading.Lock()

    def emit(self, record: logging.LogRecord) -> None:
        entry = {
            "timestamp": datetime.fromtimestamp(record.created, tz=timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": self.format(record),
        }
        with self._lock:
            self._records.append(entry)

    def tail(self, limit: int = 200, level: str | None = None) -> List[Dict[str, Any]]:
        with self._lock:
            items = list(self._records)
        if level:
            lvl = level.upper()
            items = [item for item in items if item["level"] == lvl]
        return items[-max(1, limit):]

    def clear(self) -> None:
        with self._lock:
            self._records.clear()


class LogManager:
    """Configures root RED AI file/console logging and provides structured event access."""

    def __init__(self, log_dir: Path, level: str = "INFO"):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.log_file = self.log_dir / "red_ai.log"
        self.events_file = self.log_dir / "red_ai_events.jsonl"
        self.ring_buffer = RingBufferHandler(capacity=1500)
        self._lock = threading.Lock()
        self.logger = logging.getLogger("red_ai")
        self._configure(level)

    def _configure(self, level: str) -> None:
        numeric_level = getattr(logging, level.upper(), logging.INFO)
        self.logger.setLevel(numeric_level)
        self.logger.propagate = False

        # Avoid duplicating handlers if reinitialized in the same process
        for handler in list(self.logger.handlers):
            self.logger.removeHandler(handler)
            try:
                handler.close()
            except Exception:
                pass

        formatter = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")

        file_handler = RotatingFileHandler(self.log_file, maxBytes=5 * 1024 * 1024, backupCount=5, encoding="utf-8")
        file_handler.setLevel(numeric_level)
        file_handler.setFormatter(formatter)

        stream_handler = logging.StreamHandler()
        stream_handler.setLevel(numeric_level)
        stream_handler.setFormatter(formatter)

        self.ring_buffer.setLevel(numeric_level)
        self.ring_buffer.setFormatter(logging.Formatter("%(message)s"))

        self.logger.addHandler(file_handler)
        self.logger.addHandler(stream_handler)
        self.logger.addHandler(self.ring_buffer)

    def get_logger(self, name: str) -> logging.Logger:
        if name.startswith("red_ai"):
            return logging.getLogger(name)
        return logging.getLogger(f"red_ai.{name}")

    def record_event(self, category: str, action: str, status: str, payload: Dict[str, Any] | None = None) -> None:
        record = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "category": category,
            "action": action,
            "status": status,
            "payload": payload or {},
        }
        with self._lock:
            with self.events_file.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, default=str) + "\n")

    def recent_logs(self, limit: int = 150, level: str | None = None) -> List[Dict[str, Any]]:
        return self.ring_buffer.tail(limit=limit, level=level)

    def recent_events(self, limit: int = 100) -> List[Dict[str, Any]]:
        if not self.events_file.is_file():
            return []
        lines = self.events_file.read_text(encoding="utf-8").splitlines()[-max(1, limit):]
        events: List[Dict[str, Any]] = []
        for line in lines:
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                continue
        return events
