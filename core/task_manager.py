"""Task tracking and async execution manager for RED AI CORE."""
from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import logging
import threading
import uuid
from typing import Any, Callable, Dict, List, Optional

log = logging.getLogger("red_ai.tasks")


@dataclass
class TaskRecord:
    task_id: str
    task_type: str
    description: str
    status: str = "queued"  # queued | running | completed | failed | cancelled
    progress: float = 0.0
    stage: str = "initialized"
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    started_at: Optional[str] = None
    finished_at: Optional[str] = None
    result: Optional[Dict[str, Any]] = None
    error: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class TaskManager:
    """Manages synchronous and background tasks with live progress and history."""

    def __init__(self, max_workers: int = 2, max_history: int = 200):
        self._executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="redai-task")
        self._tasks: Dict[str, TaskRecord] = {}
        self._futures: Dict[str, Future] = {}
        self._max_history = max_history
        self._lock = threading.RLock()

    def create_task(self, task_type: str, description: str, metadata: Optional[Dict[str, Any]] = None) -> TaskRecord:
        task_id = f"task_{uuid.uuid4().hex[:12]}"
        rec = TaskRecord(task_id=task_id, task_type=task_type, description=description, metadata=metadata or {})
        with self._lock:
            self._tasks[task_id] = rec
            if len(self._tasks) > self._max_history:
                oldest = next(iter(self._tasks))
                self._tasks.pop(oldest, None)
                self._futures.pop(oldest, None)
        return rec

    def update_progress(self, task_id: str, progress: float, stage: Optional[str] = None) -> None:
        with self._lock:
            rec = self._tasks.get(task_id)
            if not rec:
                return
            rec.progress = max(0.0, min(100.0, float(progress)))
            if stage:
                rec.stage = stage

    def submit(
        self,
        task_type: str,
        description: str,
        fn: Callable[..., Dict[str, Any]],
        *args: Any,
        metadata: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> TaskRecord:
        rec = self.create_task(task_type=task_type, description=description, metadata=metadata)

        def _runner() -> Dict[str, Any]:
            with self._lock:
                rec.status = "running"
                rec.started_at = datetime.now(timezone.utc).isoformat()
                rec.stage = "running"
            try:
                output = fn(*args, task_id=rec.task_id, **kwargs)
                with self._lock:
                    rec.status = "completed"
                    rec.progress = 100.0
                    rec.stage = "completed"
                    rec.result = output
                    rec.finished_at = datetime.now(timezone.utc).isoformat()
                return output
            except Exception as exc:
                log.exception("Background task %s failed", rec.task_id)
                with self._lock:
                    rec.status = "failed"
                    rec.stage = "failed"
                    rec.error = f"{type(exc).__name__}: {exc}"
                    rec.finished_at = datetime.now(timezone.utc).isoformat()
                raise

        future = self._executor.submit(_runner)
        with self._lock:
            self._futures[rec.task_id] = future
        return rec

    def run_sync(
        self,
        task_type: str,
        description: str,
        fn: Callable[..., Dict[str, Any]],
        *args: Any,
        metadata: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> TaskRecord:
        rec = self.create_task(task_type=task_type, description=description, metadata=metadata)
        with self._lock:
            rec.status = "running"
            rec.started_at = datetime.now(timezone.utc).isoformat()
            rec.stage = "running"
        try:
            output = fn(*args, task_id=rec.task_id, **kwargs)
            with self._lock:
                rec.status = "completed"
                rec.progress = 100.0
                rec.stage = "completed"
                rec.result = output
                rec.finished_at = datetime.now(timezone.utc).isoformat()
        except Exception as exc:
            log.exception("Task %s failed", rec.task_id)
            with self._lock:
                rec.status = "failed"
                rec.stage = "failed"
                rec.error = f"{type(exc).__name__}: {exc}"
                rec.finished_at = datetime.now(timezone.utc).isoformat()
            raise
        return rec

    def get(self, task_id: str) -> Optional[TaskRecord]:
        with self._lock:
            return self._tasks.get(task_id)

    def list_tasks(self, limit: int = 50) -> List[Dict[str, Any]]:
        with self._lock:
            items = list(self._tasks.values())[-max(1, limit):]
        return [item.to_dict() for item in reversed(items)]

    def shutdown(self) -> None:
        self._executor.shutdown(wait=False)
