"""
test_e2e.py
-----------
End-to-end conversation simulation tests using FastAPI's TestClient.
No Twilio account required — mocks the incoming webhook POST body.

Each test simulates a complete conversation from GREETING → DONE.
"""

import pytest
from fastapi.testclient import TestClient
from app.main import app
from app.session_manager import session_manager


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def post_message(client, phone: str, body: str):
    """Helper: simulate a WhatsApp message from *phone* with text *body*."""
    return client.post(
        "/webhook",
        data={"From": phone, "Body": body},
        headers={"Content-Type": "application/x-www-form-urlencoded"},
    )


def extract_text(response) -> str:
    """Extract the message text from a TwiML XML response."""
    import re
    match = re.search(r"<Message>(.*?)</Message>", response.text, re.DOTALL)
    return match.group(1) if match else ""


class TestHealthEndpoints:

    def test_root(self, client):
        r = client.get("/")
        assert r.status_code == 200
        assert "Nagaland" in r.json()["name"]

    def test_health(self, client):
        r = client.get("/health")
        assert r.status_code == 200
        assert r.json()["status"] == "ok"


class TestEmergencyBypass:

    def test_chest_pain_triggers_emergency(self, client):
        phone = "whatsapp:+919800000001"
        session_manager.clear(phone)
        r = post_message(client, phone, "I have severe chest pain")
        assert r.status_code == 200
        text = extract_text(r)
        assert "112" in text or "emergency" in text.lower()

    def test_difficulty_breathing_triggers_emergency(self, client):
        phone = "whatsapp:+919800000002"
        session_manager.clear(phone)
        r = post_message(client, phone, "I am having difficulty breathing")
        text = extract_text(r)
        assert "112" in text or "emergency" in text.lower()

    def test_unconscious_triggers_emergency(self, client):
        phone = "whatsapp:+919800000003"
        session_manager.clear(phone)
        r = post_message(client, phone, "My father is unconscious")
        text = extract_text(r)
        assert "112" in text or "emergency" in text.lower()


class TestFullConversationFlow:

    def _clear(self, phone):
        session_manager.clear(phone)

    def test_complete_flow_adult_male_kohima(self, client):
        """Standard flow: adult male, fever+cough, Kohima."""
        phone = "whatsapp:+919800010001"
        self._clear(phone)

        # Step 1: Send symptoms
        r = post_message(client, phone, "I have fever, cough and headache")
        assert r.status_code == 200
        text = extract_text(r)
        assert "age" in text.lower(), f"Expected age prompt, got: {text}"

        # Step 2: Send age
        r = post_message(client, phone, "34")
        text = extract_text(r)
        assert "gender" in text.lower(), f"Expected gender prompt, got: {text}"

        # Step 3: Send gender
        r = post_message(client, phone, "Male")
        text = extract_text(r)
        # Should show specialties and ask for location
        assert any(kw in text.lower() for kw in ["specialist", "district", "city", "locat"]), (
            f"Expected specialty/location prompt, got: {text}"
        )

        # Step 4: Send location
        r = post_message(client, phone, "Kohima")
        text = extract_text(r)
        assert "Dr." in text, f"Expected doctor names, got: {text}"
        assert "experience" in text.lower() or "yr" in text.lower()

    def test_complete_flow_child_female_dimapur(self, client):
        """Child patient: 8-year-old female with stomach pain."""
        phone = "whatsapp:+919800010002"
        self._clear(phone)

        post_message(client, phone, "stomach ache, vomiting and diarrhea")
        post_message(client, phone, "8")
        r = post_message(client, phone, "Female")
        text = extract_text(r)
        # Pediatrics should be among specialties for an 8-year-old
        assert any(kw in text.lower() for kw in ["pediatric", "paediatric", "general", "district"]), (
            f"Expected pediatrics or general for child, got: {text}"
        )

        r = post_message(client, phone, "Dimapur")
        text = extract_text(r)
        assert "Dr." in text

    def test_invalid_age_reprompts(self, client):
        phone = "whatsapp:+919800010003"
        self._clear(phone)

        post_message(client, phone, "I have back pain and dizziness")
        r = post_message(client, phone, "hello not a number")
        text = extract_text(r)
        assert "age" in text.lower() or "number" in text.lower()

    def test_invalid_gender_reprompts(self, client):
        phone = "whatsapp:+919800010004"
        self._clear(phone)

        post_message(client, phone, "I have joint pain and swelling")
        post_message(client, phone, "45")
        r = post_message(client, phone, "purple")   # nonsense gender
        text = extract_text(r)
        assert "male" in text.lower() or "female" in text.lower() or "gender" in text.lower()

    def test_invalid_location_reprompts(self, client):
        phone = "whatsapp:+919800010005"
        self._clear(phone)

        post_message(client, phone, "headache and nausea")
        post_message(client, phone, "50")
        post_message(client, phone, "Other")
        r = post_message(client, phone, "Mars")    # invalid location
        text = extract_text(r)
        assert "district" in text.lower() or "nagaland" in text.lower() or "city" in text.lower()

    def test_restart_mid_conversation(self, client):
        phone = "whatsapp:+919800010006"
        self._clear(phone)

        post_message(client, phone, "fever and cough")
        post_message(client, phone, "25")
        # User types 'restart' before completing
        r = post_message(client, phone, "restart")
        text = extract_text(r)
        # Should go back to greeting
        assert any(
            kw in text.lower()
            for kw in ["symptoms", "health", "describe", "hello", "navigator"]
        ), f"Expected greeting after restart, got: {text}"

    def test_done_state_resets_on_next_message(self, client):
        """After completing a session (DONE), the next message must start a fresh session."""
        phone = "whatsapp:+919800010007"
        self._clear(phone)

        post_message(client, phone, "back pain and fever")
        post_message(client, phone, "60")
        post_message(client, phone, "Male")
        post_message(client, phone, "Mokokchung")   # completes → DONE

        # Sending "hi" triggers explicit restart (keyword in restart list) → full greeting
        r = post_message(client, phone, "hi")
        text = extract_text(r)
        # After DONE reset, "hi" is a restart keyword → should show the greeting message
        assert any(
            kw in text.lower()
            for kw in ["symptoms", "health", "describe", "hello", "navigator", "age", "concern"]
        ), f"Expected fresh start after done, got: {text}"

    def test_empty_body_returns_greeting(self, client):
        phone = "whatsapp:+919800010008"
        self._clear(phone)
        r = post_message(client, phone, "")
        text = extract_text(r)
        assert len(text) > 10
