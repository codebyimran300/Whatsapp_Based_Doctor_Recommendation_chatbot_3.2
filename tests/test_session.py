"""
test_session.py
---------------
Unit tests for the SessionManager FSM:
  - Session creation / retrieval
  - State transitions
  - Expiry and auto-reset
  - Thread safety (basic)
"""

import time
import threading
import pytest
from app.session_manager import Session, SessionManager, State, SESSION_TTL_SECONDS


@pytest.fixture
def mgr():
    return SessionManager()


class TestSessionManager:

    def test_creates_new_session(self, mgr):
        s = mgr.get_or_create("+9190000001")
        assert isinstance(s, Session)
        assert s.state == State.GREETING

    def test_returns_same_session_on_second_call(self, mgr):
        s1 = mgr.get_or_create("+9190000002")
        s1.symptoms = "fever"
        mgr.update("+9190000002", symptoms="fever")
        s2 = mgr.get_or_create("+9190000002")
        assert s2.symptoms == "fever"

    def test_full_state_transition(self, mgr):
        phone = "+9190000003"
        # GREETING
        s = mgr.get_or_create(phone)
        assert s.state == State.GREETING

        mgr.update(phone, symptoms="headache", state=State.GATHERING_AGE)
        s = mgr.get_or_create(phone)
        assert s.state == State.GATHERING_AGE

        mgr.update(phone, age=35, state=State.GATHERING_GENDER)
        s = mgr.get_or_create(phone)
        assert s.state == State.GATHERING_GENDER
        assert s.age == 35

        mgr.update(phone, gender="Female", specialties=["General Medicine"], state=State.GATHERING_LOCATION)
        s = mgr.get_or_create(phone)
        assert s.state == State.GATHERING_LOCATION
        assert s.gender == "Female"

        mgr.update(phone, location="Kohima", state=State.DONE)
        # Read internal state directly — get_or_create auto-resets DONE sessions by design
        with mgr._lock:
            internal = mgr._sessions[phone]
            assert internal.state == State.DONE, f"Expected DONE internally, got {internal.state}"
            assert internal.location == "Kohima"

    def test_done_state_resets_on_next_get(self, mgr):
        """DONE sessions must auto-reset to GREETING on the next get_or_create call."""
        phone = "+9190000004"
        mgr.get_or_create(phone)
        mgr.update(phone, state=State.DONE)
        # Verify DONE is stored internally before the reset
        with mgr._lock:
            assert mgr._sessions[phone].state == State.DONE
        # get_or_create triggers the auto-reset (this IS the expected behavior)
        s = mgr.get_or_create(phone)
        assert s.state == State.GREETING, (
            "DONE sessions must auto-reset to GREETING — this enables WhatsApp restart UX"
        )

    def test_clear_removes_session(self, mgr):
        phone = "+9190000005"
        mgr.get_or_create(phone)
        mgr.update(phone, symptoms="test")
        mgr.clear(phone)
        s = mgr.get_or_create(phone)
        assert s.symptoms is None  # fresh session

    def test_active_count(self, mgr):
        for i in range(5):
            mgr.get_or_create(f"+91900000{10+i}")
        count = mgr.active_count()
        assert count >= 5

    def test_expired_session_resets(self, mgr):
        phone = "+9190000020"
        s = mgr.get_or_create(phone)
        mgr.update(phone, symptoms="old symptom", state=State.GATHERING_AGE)

        # Manually expire the session
        with mgr._lock:
            mgr._sessions[phone].last_active = time.time() - SESSION_TTL_SECONDS - 1

        # Should get a fresh session
        s2 = mgr.get_or_create(phone)
        assert s2.state == State.GREETING
        assert s2.symptoms is None

    def test_purge_expired(self, mgr):
        phone = "+9190000030"
        mgr.get_or_create(phone)
        with mgr._lock:
            mgr._sessions[phone].last_active = time.time() - SESSION_TTL_SECONDS - 1
        removed = mgr.purge_expired()
        assert removed >= 1

    def test_thread_safety(self, mgr):
        errors = []

        def worker(phone_suffix):
            try:
                phone = f"+919{phone_suffix:07d}"
                for _ in range(10):
                    mgr.get_or_create(phone)
                    mgr.update(phone, age=25)
            except Exception as e:
                errors.append(e)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(20)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert not errors, f"Thread safety errors: {errors}"
