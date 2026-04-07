"""
medicine_guard.py
-----------------
Intent-recognition guardrail that detects when a user is asking for
pharmacological advice (drugs, dosages, treatments, home remedies)
and enforces the strict policy: this bot is for DOCTOR NAVIGATION ONLY.

Output schema (internal):
{
  "Medicine_Request_Detected": bool,
  "Standardized_Reply": str | None,
  "Extracted_Symptoms": list[str]
}
"""

import re
from dataclasses import dataclass, field

# ---------------------------------------------------------------------------
# Symptom → Specialty quick-map (used ONLY for the redirect suggestion)
# ---------------------------------------------------------------------------
_SYMPTOM_SPECIALTY_HINTS: dict[str, str] = {
    "blood pressure":       "Cardiologist",
    "hypertension":         "Cardiologist",
    "heart":                "Cardiologist",
    "chest pain":           "Cardiologist",
    "cholesterol":          "Cardiologist",
    "headache":             "General Physician or Neurologist",
    "migraine":             "Neurologist",
    "fever":                "General Physician",
    "cold":                 "General Physician",
    "flu":                  "General Physician",
    "cough":                "General Physician or Pulmonologist",
    "stomach":              "Gastroenterologist",
    "acidity":              "Gastroenterologist",
    "digestion":            "Gastroenterologist",
    "diabetes":             "Endocrinologist or General Physician",
    "sugar":                "Endocrinologist or General Physician",
    "thyroid":              "Endocrinologist",
    "skin":                 "Dermatologist",
    "rash":                 "Dermatologist",
    "acne":                 "Dermatologist",
    "allergy":              "General Physician or Dermatologist",
    "joint":                "Orthopaedic Specialist",
    "back pain":            "Orthopaedic Specialist",
    "knee":                 "Orthopaedic Specialist",
    "bone":                 "Orthopaedic Specialist",
    "eye":                  "Ophthalmologist",
    "vision":               "Ophthalmologist",
    "ear":                  "ENT Specialist",
    "throat":               "ENT Specialist",
    "nose":                 "ENT Specialist",
    "tooth":                "Dentist",
    "dental":               "Dentist",
    "anxiety":              "Psychiatrist",
    "depression":           "Psychiatrist",
    "sleep":                "General Physician or Psychiatrist",
    "insomnia":             "Psychiatrist",
    "pregnancy":            "Obstetrician / Gynaecologist",
    "periods":              "Gynaecologist",
    "menstrual":            "Gynaecologist",
    "breathing":            "Pulmonologist",
    "asthma":               "Pulmonologist",
    "infection":            "General Physician",
    "urine":                "Urologist or General Physician",
    "kidney":               "Nephrologist or Urologist",
    "weight":               "General Physician or Endocrinologist",
    "cancer":               "Oncologist",
    "child":                "Paediatrician",
    "baby":                 "Paediatrician",
}


# ---------------------------------------------------------------------------
# Medicine-request detection patterns (compiled once)
# ---------------------------------------------------------------------------
_MEDICINE_PATTERNS: list[re.Pattern] = [
    re.compile(p, re.IGNORECASE) for p in [
        # Direct drug / medicine requests
        r"\b(?:give|suggest|recommend|prescribe|tell)\b.{0,30}\b(?:medicine|medication|drug|pill|tablet|capsule|syrup|injection|antibiotic|painkiller|paracetamol|aspirin|ibuprofen)\b",
        r"\b(?:medicine|medication|drug|pill|tablet|capsule|syrup|injection|antibiotic)\b.{0,20}\b(?:for|to\s+treat|to\s+cure|to\s+take)\b",
        r"\bwhat\b.{0,20}\b(?:medicine|medication|drug|pill|tablet|should\s+i\s+take)\b",
        r"\bwhich\b.{0,20}\b(?:medicine|medication|drug|pill|tablet)\b",
        r"\b(?:need|want|get)\b.{0,15}\b(?:medicine|medication|drug|pill|pills|tablet|tablets|capsule|prescription)\b",
        r"\b(?:pill|pills|tablet|tablets)\b.{0,15}\bfor\b",

        # Dosage requests
        r"\b(?:dosage|dose|how\s+much|how\s+many)\b.{0,20}\b(?:mg|tablet|pill|capsule|take|medicine)\b",
        r"\bhow\s+(?:often|many\s+times)\b.{0,15}\b(?:take|consume|eat)\b",

        # Home remedy / alternative treatment requests
        r"\b(?:home\s+remed|herbal|ayurvedic|homeopathic)\b",
        r"\b(?:treatment|cure|remedy)\b.{0,15}\bfor\b",
        r"\bwhat\s+(?:can|should)\s+i\s+take\b.{0,15}\bfor\b",

        # Over-the-counter / pharmacy
        r"\b(?:over\s*the\s*counter|otc|pharmacy)\b.{0,20}\b(?:medicine|medication|drug|pill)\b",
        r"\bcan\s+i\s+take\b.{0,25}\b(?:for|with)\b",

        # Named drugs mentioned with intent
        r"\b(?:paracetamol|aspirin|ibuprofen|amoxicillin|crocin|dolo|combiflam|calpol|azithromycin|cetirizine)\b.{0,20}\b(?:for|take|help)\b",

        # Generic "give me something for X"
        r"\bgive\s+(?:me|us)\s+something\s+for\b",
        r"\bsomething\s+(?:for|to\s+(?:cure|treat|stop|fix))\b.{0,30}\b(?:pain|ache|fever|cough|cold)\b",
    ]
]

# Fallback keyword list for simpler matches
_MEDICINE_KEYWORDS: set[str] = {
    "medicine", "medication", "drug", "pill", "tablet", "capsule",
    "syrup", "injection", "antibiotic", "painkiller", "prescription",
    "dosage", "dose", "remedy", "remedies", "treatment", "cure",
    "paracetamol", "aspirin", "ibuprofen", "amoxicillin", "crocin",
    "dolo", "combiflam", "calpol", "azithromycin", "cetirizine",
}


# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------

@dataclass
class MedicineGuardResult:
    Medicine_Request_Detected: bool = False
    Standardized_Reply: str | None = None
    Extracted_Symptoms: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "Medicine_Request_Detected": self.Medicine_Request_Detected,
            "Standardized_Reply": self.Standardized_Reply,
            "Extracted_Symptoms": self.Extracted_Symptoms,
        }


# ---------------------------------------------------------------------------
# Core detection function
# ---------------------------------------------------------------------------

def check_medicine_request(text: str) -> MedicineGuardResult:
    """
    Analyse user input for pharmacological intent.
    Returns a MedicineGuardResult with detection flag, reply, and symptoms.
    """
    text_lower = text.lower().strip()

    # 1. INTENT RECOGNITION — pattern match
    detected = False

    for pattern in _MEDICINE_PATTERNS:
        if pattern.search(text_lower):
            detected = True
            break

    # Fallback: check if any medicine keyword appears alongside "for" or "?"
    if not detected:
        words = set(re.findall(r"\b\w+\b", text_lower))
        medicine_words = words & _MEDICINE_KEYWORDS
        if medicine_words and ("for" in words or "?" in text):
            detected = True

    # 2. If not a medicine request, return clean result
    if not detected:
        return MedicineGuardResult()

    # 3. EXTRACT SYMPTOMS from the request
    symptoms = _extract_symptoms(text_lower)

    # 4. BUILD REDIRECT REPLY
    reply = _build_redirect_reply(symptoms)

    return MedicineGuardResult(
        Medicine_Request_Detected=True,
        Standardized_Reply=reply,
        Extracted_Symptoms=symptoms,
    )


def _extract_symptoms(text: str) -> list[str]:
    """Pull symptom/condition keywords from the user message."""
    found = []
    for symptom_key in _SYMPTOM_SPECIALTY_HINTS:
        if symptom_key in text:
            found.append(symptom_key)
    # If nothing matched, try to grab whatever comes after "for"
    if not found:
        match = re.search(r"\bfor\s+(?:my\s+|the\s+)?(.+?)(?:\?|$|\.)", text)
        if match:
            found.append(match.group(1).strip().rstrip("?.!"))
    return found if found else ["your condition"]


def _build_redirect_reply(symptoms: list[str]) -> str:
    """Build the polite refusal + redirect message."""
    # Find specialist suggestions for extracted symptoms
    specialists: list[str] = []
    for symptom in symptoms:
        for key, spec in _SYMPTOM_SPECIALTY_HINTS.items():
            if key in symptom or symptom in key:
                if spec not in specialists:
                    specialists.append(spec)
                break

    if not specialists:
        specialists = ["General Physician"]

    symptom_display = ", ".join(f"*{s}*" for s in symptoms)
    spec_display = " or ".join(specialists[:2])

    reply = (
        "🚫 I'm sorry, but I *cannot* provide medicine, drug, or treatment "
        "recommendations. My purpose is strictly to help you navigate and "
        "find the *right doctor*.\n\n"
        f"Since you mentioned {symptom_display}, would you like me to "
        f"find a *{spec_display}* near you?\n\n"
        "Just describe your symptoms (e.g. _\"I have headache and fever\"_) "
        "and I'll guide you to the best specialist. 🩺"
    )
    return reply
