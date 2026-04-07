"""
session_manager.py
------------------
Thread-safe, in-memory FSM session store keyed by WhatsApp phone number.
Sessions expire after SESSION_TTL_SECONDS of inactivity.

States:
    GREETING          → initial contact, collecting symptoms
    GATHERING_AGE     → have symptoms, need age
    GATHERING_GENDER  → have age, need gender
    GATHERING_LOCATION → ML classified, showing specialties, need city
    RECOMMENDING      → doctors shown, session complete
    DONE              → terminal state (auto-resets on next message)
"""

import threading
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

SESSION_TTL_SECONDS = 30 * 60  # 30 minutes


class State(str, Enum):
    GREETING = "GREETING"
    GATHERING_AGE = "GATHERING_AGE"
    GATHERING_GENDER = "GATHERING_GENDER"
    GATHERING_LOCATION = "GATHERING_LOCATION"
    RECOMMENDING = "RECOMMENDING"
    DONE = "DONE"


@dataclass
class Session:
    phone: str
    state: State = State.GREETING
    symptoms: Optional[str] = None
    age: Optional[int] = None
    gender: Optional[str] = None
    specialties: list = field(default_factory=list)
    location: Optional[str] = None
    last_active: float = field(default_factory=time.time)

    def touch(self) -> None:
        self.last_active = time.time()

    def is_expired(self) -> bool:
        return (time.time() - self.last_active) > SESSION_TTL_SECONDS

    def to_dict(self) -> dict:
        return {
            "phone": self.phone,
            "state": self.state.value,
            "symptoms": self.symptoms,
            "age": self.age,
            "gender": self.gender,
            "specialties": self.specialties,
            "location": self.location,
            "last_active": self.last_active,
        }


class SessionManager:
    """Thread-safe in-memory store for triage sessions."""

    def __init__(self) -> None:
        self._sessions: dict[str, Session] = {}
        self._lock = threading.Lock()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def get_or_create(self, phone: str) -> Session:
        """Return existing session or create a fresh one.

        If the session is expired or in the DONE state, it is reset.
        """
        with self._lock:
            session = self._sessions.get(phone)
            if session is None or session.is_expired() or session.state == State.DONE:
                session = Session(phone=phone)
                self._sessions[phone] = session
            session.touch()
            return session

    def update(self, phone: str, **kwargs) -> None:
        """Bulk-update fields on an existing session."""
        with self._lock:
            session = self._sessions.get(phone)
            if session is None:
                return
            for key, value in kwargs.items():
                if hasattr(session, key):
                    setattr(session, key, value)
            session.touch()

    def clear(self, phone: str) -> None:
        """Delete a session (force restart)."""
        with self._lock:
            self._sessions.pop(phone, None)

    def active_count(self) -> int:
        """Return number of non-expired sessions (for monitoring)."""
        with self._lock:
            return sum(1 for s in self._sessions.values() if not s.is_expired())

    def purge_expired(self) -> int:
        """Remove all expired sessions. Returns number removed."""
        with self._lock:
            expired = [p for p, s in self._sessions.items() if s.is_expired()]
            for p in expired:
                del self._sessions[p]
            return len(expired)


# Singleton instance used across the app
session_manager = SessionManager()
