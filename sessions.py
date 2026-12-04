"""Session management for Sukoon chatbot.

Tracks per-session conversation history and crisis_locked state.
"""

from __future__ import annotations

import time
import uuid
from typing import Optional


class Session:
    """A single chat session."""

    def __init__(self, session_id: str) -> None:
        self.session_id = session_id
        self.history: list[dict] = []  # {"role": "user"/"assistant", "content": str}
        self.crisis_locked: bool = False
        self.crisis_started_at: float | None = None  # timestamp when crisis started
        self.created_at: float = time.time()
        self.last_activity: float = time.time()

    def add_user(self, content: str) -> None:
        self.history.append({"role": "user", "content": content})
        self.last_activity = time.time()

    def add_assistant(self, content: str) -> None:
        self.history.append({"role": "assistant", "content": content})
        self.last_activity = time.time()

    def get_history(self) -> list[dict]:
        """Return last 2 turns (max 4 messages) for Stage 3 context window."""
        return self.history[-4:]


class SessionStore:
    """In-memory session store. Use Redis in production."""

    def __init__(self) -> None:
        self._sessions: dict[str, Session] = {}

    def get_or_create(self, session_id: Optional[str] = None) -> Session:
        if session_id and session_id in self._sessions:
            return self._sessions[session_id]
        sid = session_id or str(uuid.uuid4())
        self._sessions[sid] = Session(sid)
        return self._sessions[sid]
