"""
response_builder.py
-------------------
Formats all outbound WhatsApp messages.

WhatsApp plain-text best practices:
  - Use *bold* with single asterisks
  - Use numbered lists for options
  - Keep messages under ~1500 chars for readability
  - No markdown headers (#) — use emoji + ALL-CAPS instead
"""

from typing import Optional

# Supported gender variants for normalisation
GENDER_MAP: dict[str, str] = {
    "male": "Male", "m": "Male", "boy": "Male", "man": "Male", "he": "Male",
    "female": "Female", "f": "Female", "girl": "Female", "woman": "Female",
    "she": "Female", "her": "Female",
    "other": "Other", "others": "Other", "non-binary": "Other",
    "prefer not to say": "Other", "na": "Other",
}

# Known Nagaland districts for location validation
NAGALAND_DISTRICTS: set[str] = {
    "dimapur", "kohima", "mokokchung", "tuensang", "wokha", "zunheboto",
    "mon", "phek", "kiphire", "longleng", "peren", "noklak", "shamator",
    "tseminyu", "chümoukedima", "chumoukedima", "niuland", "meluri",
    "aghunato", "pughoboto", "impur", "changtongya", "tuli", "mangkolemba",
    "jalukie", "pfutsero", "chozuba", "viswema", "chiephobozou",
    "bhandari", "medziphema",
}


# ---------------------------------------------------------------------------
# Greeting / Symptom collection
# ---------------------------------------------------------------------------

def greeting_message() -> str:
    return (
        "👋 Hello! I am your *Nagaland Health Navigator*.\n\n"
        "I can help you find the right doctor quickly and easily.\n\n"
        "Please describe your symptoms or health concern. "
        "For example:\n"
        "_\"I have fever, headache and cough\"_\n\n"
        "🚨 If you are experiencing a *medical emergency* (e.g. chest pain, "
        "heavy bleeding, difficulty breathing), please call *112* immediately."
    )


def thank_you_message() -> str:
    return (
        "You're very welcome! 🙏\n\n"
        "I'm glad I could help you find a doctor today. "
        "Take care, stay safe, and I hope you feel much better soon.\n\n"
        "_Send a message anytime to start a new consultation._"
    )


def ask_age() -> str:
    return (
        "Thank you for sharing that. 🙏\n\n"
        "To find the most appropriate specialist, could you please tell me "
        "your *age*? (Just the number, e.g. _28_)"
    )


def ask_gender() -> str:
    return (
        "Got it! One more quick question — what is your *gender*?\n\n"
        "Please reply with:\n"
        "  • _Male_\n"
        "  • _Female_\n"
        "  • _Other_"
    )


# ---------------------------------------------------------------------------
# Specialty display + location ask
# ---------------------------------------------------------------------------

def specialty_and_location_message(specialties: list[str]) -> str:
    lines = ["Based on what you've shared, the most relevant specialists for you are:\n"]
    icons = ["1️⃣", "2️⃣", "3️⃣"]
    for i, spec in enumerate(specialties[:3]):
        icon = icons[i] if i < len(icons) else f"{i+1}."
        lines.append(f"  {icon} *{spec}*")
    lines.append(
        "\nTo find the best doctors near you, which *district or city* "
        "in Nagaland are you currently located in?\n"
        "_(e.g. Kohima, Dimapur, Mokokchung, Mon, Phek …)_"
    )
    return "\n".join(lines)


def direct_specialist_location_message(specialist: str) -> str:
    return (
        f"Sure! I'll help you find a *{specialist}*. 🩺\n\n"
        "Which *district or city* in Nagaland are you currently located in?\n"
        "_(e.g. Kohima, Dimapur, Mokokchung, Mon, Phek …)_"
    )


def specialist_mismatch_message(
    requested: str, suggested: str, symptoms: list[str]
) -> str:
    symptom_display = ", ".join(f"*{s}*" for s in symptoms if s != "None")
    return (
        f"You mentioned you'd like an *{requested}*, but based on your "
        f"symptoms ({symptom_display}), a *{suggested}* would typically be "
        f"the more appropriate specialist.\n\n"
        f"I'll look for a *{suggested}* for you instead. 🩺\n\n"
        "Which *district or city* in Nagaland are you located in?\n"
        "_(e.g. Kohima, Dimapur, Mokokchung, Mon, Phek …)_"
    )


# ---------------------------------------------------------------------------
# Doctor recommendation
# ---------------------------------------------------------------------------

def doctor_recommendation_message(
    doctors: list[dict],
    location: str,
    specialties: list[str],
) -> str:
    if not doctors:
        return no_doctors_message(location)

    loc_display = location.title()
    lines = [
        f"✅ Here are the top recommended doctors near *{loc_display}*:\n"
    ]

    for i, doc in enumerate(doctors[:3], start=1):
        exp_label = f"{doc['experience']} yr{'s' if doc['experience'] != 1 else ''}"
        city_note = ""
        if doc.get("distance_km", 0) > 0:
            city_note = f" (in {doc['city']})"
        lines.append(
            f"{i}. *{doc['name']}*\n"
            f"   🩺 {doc['specialty']} | 📅 {exp_label} experience{city_note}\n"
            f"   🏥 {doc['hospital']}"
        )

    lines.append(
        "\nPlease visit the hospital at your earliest convenience "
        "for a proper medical evaluation.\n\n"
        "🙏 *Take care and get well soon!*\n\n"
        "_Type anything to start a new consultation._"
    )
    return "\n".join(lines)


def no_doctors_message(location: str) -> str:
    return (
        f"I'm sorry, I could not find specialist doctors listed for "
        f"*{location.title()}* in our directory right now.\n\n"
        "I recommend visiting your nearest *District Hospital* or "
        "*Community Health Centre (CHC)* for a General Physician consultation.\n\n"
        "🚨 If it is urgent, please call *112*.\n\n"
        "_Type anything to start a new consultation._"
    )


# ---------------------------------------------------------------------------
# Error / fallback messages
# ---------------------------------------------------------------------------

def invalid_age_message() -> str:
    return (
        "I didn't quite get that. Could you please share your *age* "
        "as a number? (e.g. _35_)"
    )


def invalid_gender_message() -> str:
    return (
        "Please reply with one of the following:\n"
        "  • *Male*\n"
        "  • *Female*\n"
        "  • *Other*"
    )


def invalid_location_message(city_input: str) -> str:
    return (
        f"I'm not sure about \"_{city_input}_\" as a Nagaland district.\n\n"
        "Could you please try again? Common districts include:\n"
        "_Kohima, Dimapur, Mokokchung, Mon, Wokha, Phek, Tuensang, "
        "Zunheboto, Kiphire, Longleng, Peren_"
    )


def generic_error_message() -> str:
    return (
        "Sorry, something went wrong on my end. 😔\n\n"
        "Please try again, or type *restart* to begin a new consultation."
    )


# ---------------------------------------------------------------------------
# Utility: parse & validate inputs
# ---------------------------------------------------------------------------

def parse_age(text: str) -> Optional[int]:
    """Extract integer age from free text. Returns None if not parseable."""
    import re
    match = re.search(r"\b(\d{1,3})\b", text.strip())
    if match:
        age = int(match.group(1))
        if 0 <= age <= 120:
            return age
    return None


def parse_gender(text: str) -> Optional[str]:
    """Normalise gender input. Returns 'Male', 'Female', 'Other', or None."""
    key = text.strip().lower().rstrip(".")
    return GENDER_MAP.get(key)


def parse_location(text: str) -> Optional[str]:
    """
    Validate location input against known Nagaland districts.
    Returns the title-cased district name, or None if unrecognised.
    """
    key = text.strip().lower()
    if key in NAGALAND_DISTRICTS:
        return text.strip().title()
    # Allow partial match for common abbreviations
    for district in NAGALAND_DISTRICTS:
        if key in district or district in key:
            return district.title()
    return None
