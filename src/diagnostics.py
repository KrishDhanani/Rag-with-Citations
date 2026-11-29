"""Request-local diagnostics for question answering."""
import json
import logging
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from uuid import uuid4

_record = ContextVar("rag_diagnostic_record", default=None)
_lock = Lock()
LOG_PATH = Path(__file__).resolve().parent.parent / "logs" / "questions.jsonl"
logger = logging.getLogger(__name__)


def record_event(stage, **fields):
    record = _record.get()
    if record is not None:
        record["events"].append({"stage": stage, **fields})


@contextmanager
def question_log(question, mode):
    record = {"request_id": uuid4().hex,
              "timestamp": datetime.now(timezone.utc).isoformat(),
              "question": question, "mode": mode, "events": []}
    token = _record.set(record)
    try:
        yield
    except Exception as exc:
        record_event("error", error_type=type(exc).__name__, detail=str(exc))
        raise
    finally:
        _record.reset(token)
        try:
            line = json.dumps(record, ensure_ascii=False, default=str) + "\n"
            with _lock:
                LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
                with LOG_PATH.open("a", encoding="utf-8") as output:
                    output.write(line)
        except Exception:
            logger.exception("Could not write question diagnostics")
