"""
emergency.py
------------
Detects life-threatening symptom keywords and returns an immediate
emergency bypass message — skipping the full triage flow entirely.
"""

import re

# Keywords that indicate a medical emergency
_EMERGENCY_PATTERNS: list[str] = [
    r"\bchest\s*pain\b",
    r"\bheavy\s*bleeding\b",
    r"\bbleeding\s*(heavily|profusely|a\s*lot)\b",
    r"\bunconscious\b",
    r"\bnot\s*breathing\b",
    r"\bcan'?t\s*breathe\b",
    r"\bdifficulty\s+breathing\b",
    r"\bshortness\s+of\s+breath\b",
    r"\bstroke\b",
    r"\bseizure\b",
    r"\bfainted\b",
    r"\bpassing\s*out\b",
    r"\bheart\s*attack\b",
    r"\bsevere\s+chest\b",
    r"\bcollapsed\b",
    r"\bparalys(is|ed)\b",
    r"\bsuicide\b",
    r"\bkill\s*(myself|himself|herself|themselves)\b",
    r"\boverdos(e|ed)\b",
]

_COMPILED = [re.compile(p, re.IGNORECASE) for p in _EMERGENCY_PATTERNS]

EMERGENCY_RESPONSE = (
    "🚨 *EMERGENCY ALERT* 🚨\n\n"
    "Based on what you've described, this sounds like a medical emergency. "
    "Please take immediate action:\n\n"
    "📞 *Call Emergency Services: 112* (India National Emergency)\n"
    "🏥 Go to the *nearest Emergency Room* immediately.\n\n"
    "If someone is with you, ask them to help you get there now. "
    "Do NOT wait for an appointment. Your safety is the top priority. 🙏"
)


def is_emergency(text: str) -> bool:
    """Return True if *text* contains any life-threatening keyword."""
    for pattern in _COMPILED:
        if pattern.search(text):
            return True
    return False


def get_emergency_response() -> str:
    """Return the pre-formatted emergency message."""
    return EMERGENCY_RESPONSE
