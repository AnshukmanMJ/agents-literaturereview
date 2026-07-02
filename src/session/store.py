"""File-based session store — persists across restarts, no DB required."""
from __future__ import annotations

import json
import os
import re
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

import structlog

log = structlog.get_logger(__name__)

_SESSIONS_DIR = Path(os.environ.get("SESSIONS_DIR", Path.home() / ".lit_review_sessions"))

_SESSION_ID_RE = re.compile(r"^[a-f0-9]{8}$")


def _validate_session_id(session_id: str) -> None:
    """Reject session IDs that could cause path traversal."""
    if not _SESSION_ID_RE.match(session_id):
        raise ValueError(f"Invalid session_id: {session_id!r}")


def _ensure_dir() -> None:
    _SESSIONS_DIR.mkdir(parents=True, exist_ok=True)


def _session_path(session_id: str) -> Path:
    _validate_session_id(session_id)
    return _SESSIONS_DIR / f"{session_id}.json"


def _load_raw(session_id: str) -> Optional[Dict[str, Any]]:
    p = _session_path(session_id)
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text())
    except Exception as exc:
        log.error("session.load_error", session_id=session_id, error=str(exc))
        return None


def _save_raw(session_id: str, data: Dict[str, Any]) -> None:
    """Write atomically via a temp file + rename to prevent partial writes."""
    _ensure_dir()
    target = _session_path(session_id)
    fd, tmp_path = tempfile.mkstemp(dir=_SESSIONS_DIR, suffix=".json.tmp")
    try:
        with os.fdopen(fd, "w") as f:
            f.write(json.dumps(data, indent=2, default=str))
        os.replace(tmp_path, target)
    except Exception:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise


# ── Public API ───────────────────────────────────────────────────────────────

def create_session(title: str = "") -> str:
    _ensure_dir()
    session_id = str(uuid.uuid4())[:8]
    _save_raw(session_id, {
        "session_id": session_id,
        "title": title or f"Session {session_id}",
        "created_at": time.time(),
        "batches": [],
        "papers": {},
        "chat_history": [],
    })
    log.info("session.created", session_id=session_id)
    return session_id


def get_session(session_id: str) -> Optional[Dict[str, Any]]:
    return _load_raw(session_id)


def list_sessions() -> List[Dict[str, Any]]:
    _ensure_dir()
    sessions = []
    for p in sorted(_SESSIONS_DIR.glob("*.json"), key=lambda x: x.stat().st_mtime, reverse=True):
        if not _SESSION_ID_RE.match(p.stem):
            continue
        try:
            data = json.loads(p.read_text())
            sessions.append({
                "session_id": data["session_id"],
                "title": data.get("title", "Untitled"),
                "created_at": data.get("created_at", 0),
                "paper_count": len(data.get("papers", {})),
                "message_count": len(data.get("chat_history", [])),
                "batch_count": len(data.get("batches", [])),
            })
        except Exception:
            continue
    return sessions


def add_papers_to_session(
    session_id: str,
    papers: List[Dict[str, Any]],
) -> bool:
    """Append a new batch of papers. Returns False if session not found."""
    data = _load_raw(session_id)
    if data is None:
        return False

    batch_id = str(uuid.uuid4())[:8]
    paper_ids = []
    for paper in papers:
        pid = paper["paper_id"]
        data["papers"][pid] = paper
        paper_ids.append(pid)

    data["batches"].append({
        "batch_id": batch_id,
        "uploaded_at": time.time(),
        "paper_ids": paper_ids,
    })
    _save_raw(session_id, data)
    log.info("session.papers_added", session_id=session_id, count=len(papers))
    return True


def append_chat_message(session_id: str, role: str, content: str) -> bool:
    data = _load_raw(session_id)
    if data is None:
        return False
    data["chat_history"].append({
        "role": role,
        "content": content,
        "timestamp": time.time(),
    })
    _save_raw(session_id, data)
    return True


def get_all_papers(session_id: str) -> List[Dict[str, Any]]:
    data = _load_raw(session_id)
    if data is None:
        return []
    return list(data.get("papers", {}).values())


def get_chat_history(session_id: str) -> List[Dict[str, Any]]:
    data = _load_raw(session_id)
    if data is None:
        return []
    return data.get("chat_history", [])


def delete_session(session_id: str) -> bool:
    p = _session_path(session_id)
    if p.exists():
        p.unlink()
        return True
    return False
