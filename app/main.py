"""
main.py
-------
FastAPI application — Twilio WhatsApp webhook dispatcher.

Endpoint:
    POST /webhook   ← Twilio sends inbound WhatsApp messages here

Flow (FSM per session):
    GREETING          → collect symptoms → GATHERING_AGE
    GATHERING_AGE     → validate age     → GATHERING_GENDER
    GATHERING_GENDER  → validate gender  → GATHERING_LOCATION
    GATHERING_LOCATION→ validate city, run ATRA + rank doctors → DONE
    DONE              → auto-reset on next message → GREETING
"""

import logging
import os
from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import FastAPI, Form, Request
from fastapi.responses import Response

from .classifier import get_classifier
from .doctor_ranker import get_ranker
from .emergency import get_emergency_response, is_emergency
from .medicine_guard import check_medicine_request
from .specialist_detector import detect_specialist_request
from .response_builder import (
    ask_age,
    ask_gender,
    doctor_recommendation_message,
    generic_error_message,
    greeting_message,
    invalid_age_message,
    invalid_gender_message,
    invalid_location_message,
    parse_age,
    parse_gender,
    parse_location,
    specialty_and_location_message,
    direct_specialist_location_message,
    specialist_mismatch_message,
    thank_you_message,
)
from .session_manager import State, session_manager

load_dotenv()
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# App lifespan: warm up ML models at startup
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Warming up ATRA classifier …")
    get_classifier()          # trains on Healthcare.csv
    logger.info("Loading Nagaland Doctors dataset …")
    get_ranker()              # loads doctors CSV
    logger.info("✅ Startup complete. Ready to serve WhatsApp requests.")
    yield
    logger.info("Shutting down …")


app = FastAPI(
    title="Nagaland Pre-Hospital Triage Chatbot",
    description=(
        "WhatsApp-based healthcare navigation assistant for Nagaland. "
        "Routes patients to the top 3 specialists and recommends local doctors."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


# ---------------------------------------------------------------------------
# Utility: build TwiML response
# ---------------------------------------------------------------------------

def twiml_reply(message: str) -> Response:
    """Return a TwiML MessagingResponse that WhatsApp/Twilio will send."""
    from twilio.twiml.messaging_response import MessagingResponse

    resp = MessagingResponse()
    resp.message(message)

    twiml_str = str(resp)
    logger.info("Outbound TwiML (%d chars): %s", len(twiml_str), twiml_str[:200])

    return Response(content=twiml_str, media_type="application/xml")


# ---------------------------------------------------------------------------
# Main webhook handler
# ---------------------------------------------------------------------------

@app.post("/webhook")
@app.post("/webhook/whatsapp")
async def whatsapp_webhook(
    request: Request,
    Body: str = Form(default=""),
    From: str = Form(default=""),
):
    """
    Twilio posts inbound WhatsApp messages here.
    `From` is the sender's WhatsApp number (e.g. 'whatsapp:+919876543210').
    `Body` is the raw message text.
    """
    phone = From.strip()
    text = Body.strip()

    logger.info("Inbound [%s]: %s", phone, text[:120])

    # Guard against empty messages
    if not text:
        return twiml_reply(greeting_message())

    # -----------------------------------------------------------------------
    # STEP 0: Emergency check — bypass all FSM states
    # -----------------------------------------------------------------------
    if is_emergency(text):
        logger.info("[%s] Emergency keyword detected.", phone)
        session_manager.clear(phone)   # reset session
        return twiml_reply(get_emergency_response())

    # -----------------------------------------------------------------------
    # STEP 0.5: Medicine request guardrail — intercept before triage
    # -----------------------------------------------------------------------
    guard = check_medicine_request(text)
    if guard.Medicine_Request_Detected:
        logger.info(
            "[%s] Medicine request blocked. Symptoms: %s",
            phone, guard.Extracted_Symptoms,
        )
        return twiml_reply(guard.Standardized_Reply)

    # -----------------------------------------------------------------------
    # Get or create session (auto-resets expired / DONE sessions)
    # -----------------------------------------------------------------------
    session = session_manager.get_or_create(phone)
    state = session.state
    logger.info("[%s] State: %s", phone, state)

    # Handle explicit restart intent
    if text.lower() in {"restart", "reset", "start over", "start", "hi", "hello", "hey"}:
        if state not in {State.GREETING}:
            session_manager.clear(phone)
            session = session_manager.get_or_create(phone)
            state = session.state

    try:
        reply = _handle_state(phone, state, text)
    except Exception as exc:
        logger.exception("[%s] Unhandled error: %s", phone, exc)
        reply = generic_error_message()

    return twiml_reply(reply)


def _handle_state(phone: str, state: State, text: str) -> str:
    """Route the message to the correct FSM handler and return a reply."""

    # ── GREETING: first contact or restart ─────────────────────────────
    if state == State.GREETING:
        text_lower = text.lower()
        
        # Check for gratitude/thank you from a previous session completion
        if any(kw in text_lower for kw in ["thank", "thanks", "dhanyawad", "tq", "thnx"]):
            return thank_you_message()

        # Check for direct specialist request (e.g. "I need a neurologist")
        spec_result = detect_specialist_request(text)
        if spec_result.Direct_Specialist_Request:
            logger.info(
                "[%s] Direct specialist request: %s (Validation: %s)",
                phone, spec_result.Requested_Specialist, spec_result.Validation,
            )

            # Determine which specialty to use
            if spec_result.Validation == "Mismatch" and spec_result.Suggested_Specialist:
                effective_specialist = spec_result.Suggested_Specialist
                reply_msg = specialist_mismatch_message(
                    requested=spec_result.Requested_Specialist,
                    suggested=spec_result.Suggested_Specialist,
                    symptoms=spec_result.Symptoms_or_Diagnosis,
                )
            else:
                effective_specialist = spec_result.Requested_Specialist
                reply_msg = direct_specialist_location_message(effective_specialist)

            # If location was already detected in the same message, fast-track to DONE
            if spec_result.Location_Context != "None":
                location = parse_location(spec_result.Location_Context)
                if location:
                    specialties = [effective_specialist, "General Medicine"]
                    ranker = get_ranker()
                    doctors = ranker.rank(specialties=specialties, city_district=location)
                    session_manager.update(
                        phone, symptoms=text, specialties=specialties,
                        location=location, state=State.DONE,
                    )
                    return doctor_recommendation_message(
                        doctors=doctors, location=location, specialties=specialties,
                    )

            # No location yet → skip to GATHERING_LOCATION
            session_manager.update(
                phone, symptoms=text,
                specialties=[effective_specialist, "General Medicine"],
                state=State.GATHERING_LOCATION,
            )
            return reply_msg

        # User has typed something — treat it as symptoms
        if len(text.split()) < 2 and not any(
            kw in text.lower()
            for kw in ["pain", "ache", "fever", "cough", "vomit", "bleed",
                        "dizzy", "tired", "fatigue", "nausea", "rash", "sore",
                        "swelling", "breathe", "head"]
        ):
            # Very short text that doesn't look like symptoms → prompt greeting
            return greeting_message()

        # Store symptoms and move to next state
        session_manager.update(phone, symptoms=text, state=State.GATHERING_AGE)
        return ask_age()

    # ── GATHERING_AGE ───────────────────────────────────────────────────
    if state == State.GATHERING_AGE:
        age = parse_age(text)
        if age is None:
            return invalid_age_message()
        session_manager.update(phone, age=age, state=State.GATHERING_GENDER)
        return ask_gender()

    # ── GATHERING_GENDER ────────────────────────────────────────────────
    if state == State.GATHERING_GENDER:
        gender = parse_gender(text)
        if gender is None:
            return invalid_gender_message()

        # Run ATRA classification now that we have all 3 inputs
        session = session_manager.get_or_create(phone)
        classifier = get_classifier()
        specialties = classifier.predict_specialties(
            symptoms_text=session.symptoms or "",
            age=session.age or 25,
            gender=gender,
        )
        session_manager.update(
            phone,
            gender=gender,
            specialties=specialties,
            state=State.GATHERING_LOCATION,
        )
        logger.info("[%s] ATRA specialties: %s", phone, specialties)
        return specialty_and_location_message(specialties)

    # ── GATHERING_LOCATION ──────────────────────────────────────────────
    if state == State.GATHERING_LOCATION:
        location = parse_location(text)
        if location is None:
            return invalid_location_message(text)

        session = session_manager.get_or_create(phone)
        specialties = session.specialties or ["General Medicine"]

        ranker = get_ranker()
        doctors = ranker.rank(specialties=specialties, city_district=location)

        logger.info(
            "[%s] Ranked %d doctors for %s with specialties %s",
            phone, len(doctors), location, specialties,
        )

        session_manager.update(
            phone, location=location, state=State.DONE
        )
        return doctor_recommendation_message(
            doctors=doctors,
            location=location,
            specialties=specialties,
        )

    # ── DONE ────────────────────────────────────────────────────────────
    # Any message after completion restarts the session
    session_manager.clear(phone)
    return greeting_message()


# ---------------------------------------------------------------------------
# Health check
# ---------------------------------------------------------------------------

@app.get("/health")
async def health():
    return {
        "status": "ok",
        "active_sessions": session_manager.active_count(),
    }


@app.get("/")
async def root():
    return {
        "name": "Nagaland Pre-Hospital Triage Chatbot",
        "version": "1.0.0",
        "docs": "/docs",
    }
