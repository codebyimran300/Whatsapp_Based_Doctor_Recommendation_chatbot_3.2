"""
specialist_detector.py
----------------------
Detects when a user explicitly requests a specific medical specialist,
extracts relevant context (symptoms, location), and clinically validates
whether the requested specialist matches the mentioned symptoms.

Output schema (internal):
{
  "Direct_Specialist_Request": bool,
  "Requested_Specialist": str,
  "Symptoms_or_Diagnosis": list[str],
  "Location_Context": str,
  "Validation": "Matched" | "Mismatch" | "Unknown",
  "Suggested_Specialist": str | None
}
"""

import re
from dataclasses import dataclass, field


# ---------------------------------------------------------------------------
# Specialist name normalisation
# ---------------------------------------------------------------------------
_SPECIALIST_ALIASES: dict[str, str] = {
    # Cardiology
    "cardiologist": "Cardiologist",
    "heart doctor": "Cardiologist",
    "heart specialist": "Cardiologist",
    "cardiac": "Cardiologist",
    # Neurology
    "neurologist": "Neurologist",
    "neuro": "Neurologist",
    "brain doctor": "Neurologist",
    "brain specialist": "Neurologist",
    "nerve doctor": "Neurologist",
    # ENT
    "ent": "ENT Specialist",
    "ent specialist": "ENT Specialist",
    "ear nose throat": "ENT Specialist",
    "ear doctor": "ENT Specialist",
    "throat doctor": "ENT Specialist",
    # Gastroenterology
    "gastroenterologist": "Gastroenterologist",
    "gastro": "Gastroenterologist",
    "gastrologist": "Gastroenterologist",
    "stomach doctor": "Gastroenterologist",
    "liver doctor": "Gastroenterologist",
    "gi doctor": "Gastroenterologist",
    # Dermatology
    "dermatologist": "Dermatologist",
    "skin doctor": "Dermatologist",
    "skin specialist": "Dermatologist",
    # Orthopaedics
    "orthopedic": "Orthopaedic Specialist",
    "orthopaedic": "Orthopaedic Specialist",
    "orthopedist": "Orthopaedic Specialist",
    "bone doctor": "Orthopaedic Specialist",
    "bone specialist": "Orthopaedic Specialist",
    "joint doctor": "Orthopaedic Specialist",
    # Ophthalmology
    "ophthalmologist": "Ophthalmologist",
    "eye doctor": "Ophthalmologist",
    "eye specialist": "Ophthalmologist",
    # Gynaecology
    "gynecologist": "Gynaecologist",
    "gynaecologist": "Gynaecologist",
    "gynae": "Gynaecologist",
    "obstetrician": "Gynaecologist",
    "ob-gyn": "Gynaecologist",
    "obgyn": "Gynaecologist",
    "women doctor": "Gynaecologist",
    # Paediatrics
    "pediatrician": "Paediatrician",
    "paediatrician": "Paediatrician",
    "child doctor": "Paediatrician",
    "child specialist": "Paediatrician",
    "kids doctor": "Paediatrician",
    # Pulmonology
    "pulmonologist": "Pulmonologist",
    "lung doctor": "Pulmonologist",
    "lung specialist": "Pulmonologist",
    "chest specialist": "Pulmonologist",
    # Psychiatry
    "psychiatrist": "Psychiatrist",
    "mental health": "Psychiatrist",
    "psychologist": "Psychiatrist",
    # Urology
    "urologist": "Urologist",
    "kidney doctor": "Urologist",
    # Dentistry
    "dentist": "Dentist",
    "dental": "Dentist",
    "tooth doctor": "Dentist",
    # General
    "general physician": "General Physician",
    "general doctor": "General Physician",
    "gp": "General Physician",
    "physician": "General Physician",
    "family doctor": "General Physician",
    # Surgery
    "surgeon": "General Surgeon",
    "general surgeon": "General Surgeon",
    # Endocrinology
    "endocrinologist": "Endocrinologist",
    "diabetes doctor": "Endocrinologist",
    "thyroid doctor": "Endocrinologist",
    "hormone doctor": "Endocrinologist",
    # Oncology
    "oncologist": "Oncologist",
    "cancer doctor": "Oncologist",
    "cancer specialist": "Oncologist",
    # Nephrology
    "nephrologist": "Nephrologist",
}


# ---------------------------------------------------------------------------
# Specialist → Clinical domain mapping (symptoms that belong to each)
# ---------------------------------------------------------------------------
_SPECIALIST_DOMAINS: dict[str, set[str]] = {
    "Cardiologist": {
        "chest pain", "heart", "palpitation", "blood pressure", "hypertension",
        "cholesterol", "cardiac", "heartbeat", "heart attack", "angina",
    },
    "Neurologist": {
        "headache", "migraine", "seizure", "numbness", "tingling",
        "dizziness", "vertigo", "nerve", "brain", "stroke", "paralysis",
        "memory loss", "tremor", "epilepsy",
    },
    "ENT Specialist": {
        "ear", "nose", "throat", "sore throat", "hearing", "tonsil",
        "sinus", "sinusitis", "nasal", "voice", "hoarseness", "earache",
        "ear pain", "tinnitus", "snoring", "adenoid",
    },
    "Gastroenterologist": {
        "stomach", "abdomen", "abdominal pain", "nausea", "vomiting",
        "diarrhea", "constipation", "acid reflux", "acidity", "liver",
        "liver stone", "gallstone", "gallbladder", "jaundice", "hepatitis",
        "ulcer", "gastritis", "digestion", "bloating", "indigestion",
    },
    "Dermatologist": {
        "skin", "rash", "acne", "eczema", "psoriasis", "itching",
        "allergy", "hives", "fungal", "dermatitis", "pigmentation",
        "hair loss", "dandruff",
    },
    "Orthopaedic Specialist": {
        "bone", "joint", "fracture", "back pain", "knee", "spine",
        "arthritis", "sprain", "muscle pain", "shoulder", "hip",
        "ligament", "tendon", "osteoporosis", "scoliosis",
    },
    "Ophthalmologist": {
        "eye", "vision", "blurry", "cataract", "glaucoma", "redness",
        "eye pain", "watery eyes", "dry eyes",
    },
    "Gynaecologist": {
        "pregnancy", "periods", "menstrual", "gynae", "pcos", "pcod",
        "ovarian", "uterus", "cervical", "vaginal", "breast", "menopause",
        "fertility", "irregular periods",
    },
    "Paediatrician": {
        "child", "baby", "infant", "newborn", "toddler", "paediatric",
        "pediatric", "vaccination", "growth",
    },
    "Pulmonologist": {
        "breathing", "lung", "asthma", "cough", "wheezing", "pneumonia",
        "bronchitis", "chest tightness", "shortness of breath", "tb",
        "tuberculosis",
    },
    "Psychiatrist": {
        "anxiety", "depression", "stress", "insomnia", "sleep",
        "panic", "mental", "mood", "bipolar", "ocd", "ptsd",
    },
    "Urologist": {
        "urine", "urinary", "bladder", "prostate", "kidney stone",
        "uti", "urination",
    },
    "Dentist": {
        "tooth", "teeth", "dental", "gum", "cavity", "braces",
        "toothache", "wisdom tooth", "oral",
    },
    "General Physician": {
        "fever", "cold", "flu", "fatigue", "weakness", "body ache",
        "infection", "weight",
    },
    "Endocrinologist": {
        "diabetes", "thyroid", "hormone", "sugar", "insulin",
        "metabolic", "pituitary", "adrenal",
    },
    "Oncologist": {
        "cancer", "tumor", "tumour", "lump", "malignant", "chemo",
        "chemotherapy", "radiation",
    },
    "Nephrologist": {
        "kidney", "renal", "dialysis", "kidney failure",
    },
    "General Surgeon": {
        "surgery", "hernia", "appendix", "appendicitis", "surgical",
    },
}


# ---------------------------------------------------------------------------
# Nagaland location keywords
# ---------------------------------------------------------------------------
_LOCATION_KEYWORDS: set[str] = {
    "dimapur", "kohima", "mokokchung", "tuensang", "wokha", "zunheboto",
    "mon", "phek", "kiphire", "longleng", "peren", "noklak", "shamator",
    "tseminyu", "chumoukedima", "niuland", "near me", "around me",
    "nearby", "close to me", "in my area",
}

# Patterns that signal a direct specialist request
_REQUEST_PATTERNS: list[re.Pattern] = [
    re.compile(p, re.IGNORECASE) for p in [
        r"\b(?:i\s+)?(?:need|want|looking\s+for|find|searching\s+for|require)\s+(?:a\s+|an\s+)?(.+?)(?:\s+(?:near|around|in|for|doctor|specialist)|\s*$|\.|\?)",
        r"\b(?:can\s+you\s+)?(?:find|recommend|suggest|refer|get)\s+(?:me\s+)?(?:a\s+|an\s+)?(.+?)(?:\s+(?:near|around|in|for|doctor)|\s*$|\.|\?)",
        r"\b(?:i\s+want\s+to\s+)?(?:see|visit|consult|go\s+to)\s+(?:a\s+|an\s+)?(.+?)(?:\s+(?:near|around|in|for|doctor)|\s*$|\.|\?)",
        r"\bshow\s+(?:me\s+)?(.+?)\s+(?:near|around|in|doctor)",
        r"\b(?:is\s+there\s+)?(?:any|a|an)\s+(.+?)\s+(?:near|around|in|available|here)",
    ]
]


# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------

@dataclass
class SpecialistDetectorResult:
    Direct_Specialist_Request: bool = False
    Requested_Specialist: str = "None"
    Symptoms_or_Diagnosis: list[str] = field(default_factory=lambda: ["None"])
    Location_Context: str = "None"
    Validation: str = "Unknown"          # "Matched" | "Mismatch" | "Unknown"
    Suggested_Specialist: str | None = None

    def to_dict(self) -> dict:
        return {
            "Direct_Specialist_Request": self.Direct_Specialist_Request,
            "Requested_Specialist": self.Requested_Specialist,
            "Symptoms_or_Diagnosis": self.Symptoms_or_Diagnosis,
            "Location_Context": self.Location_Context,
            "Validation": self.Validation,
            "Suggested_Specialist": self.Suggested_Specialist,
        }


# ---------------------------------------------------------------------------
# Core detection
# ---------------------------------------------------------------------------

def detect_specialist_request(text: str) -> SpecialistDetectorResult:
    """
    Analyse user input for a direct specialist request.
    Returns a full SpecialistDetectorResult.
    """
    text_lower = text.lower().strip()
    result = SpecialistDetectorResult()

    # 1) ENTITY EXTRACTION — Specialist
    specialist = _extract_specialist(text_lower)
    if specialist is None:
        return result  # Not a specialist request

    result.Direct_Specialist_Request = True
    result.Requested_Specialist = specialist

    # 2) ENTITY EXTRACTION — Symptoms / Diagnosis
    symptoms = _extract_symptoms(text_lower, specialist)
    if symptoms:
        result.Symptoms_or_Diagnosis = symptoms

    # 3) ENTITY EXTRACTION — Location Context
    location = _extract_location(text_lower)
    result.Location_Context = location

    # 4) CLINICAL VALIDATION
    if symptoms and symptoms != ["None"]:
        matched_specialist = _validate_specialist(specialist, symptoms)
        if matched_specialist is None:
            result.Validation = "Matched"
        else:
            result.Validation = "Mismatch"
            result.Suggested_Specialist = matched_specialist
    else:
        result.Validation = "Unknown"

    return result


# ---------------------------------------------------------------------------
# Internal extraction helpers
# ---------------------------------------------------------------------------

def _extract_specialist(text: str) -> str | None:
    """
    Check if the text contains a recognisable specialist name.
    Returns the normalised specialist name, or None.
    """
    # Direct keyword scan (longest match first to avoid partial hits)
    for alias in sorted(_SPECIALIST_ALIASES, key=len, reverse=True):
        if alias in text:
            return _SPECIALIST_ALIASES[alias]

    # Pattern-based extraction from request phrases
    for pattern in _REQUEST_PATTERNS:
        match = pattern.search(text)
        if match:
            candidate = match.group(1).strip().lower()
            # Check if the extracted candidate matches a known specialist
            for alias in sorted(_SPECIALIST_ALIASES, key=len, reverse=True):
                if alias in candidate or candidate in alias:
                    return _SPECIALIST_ALIASES[alias]

    return None


def _extract_symptoms(text: str, specialist: str) -> list[str]:
    """Extract symptom/diagnosis mentions from the text."""
    found: list[str] = []

    # Scan all specialist domains for symptom keywords
    for _spec, symptoms_set in _SPECIALIST_DOMAINS.items():
        for symptom in sorted(symptoms_set, key=len, reverse=True):
            # Use word-boundary regex to avoid partial matches (e.g. "ear" in "near")
            if re.search(r"\b" + re.escape(symptom) + r"\b", text) and symptom not in found:
                # Avoid picking up the specialist name itself as a symptom
                if symptom not in specialist.lower():
                    found.append(symptom)

    # Also try to extract from "for <condition>" pattern
    for_match = re.search(
        r"\bfor\s+(?:my\s+|the\s+)?(.+?)(?:\s+(?:near|around|in)\b|$|\.|\?)", text
    )
    if for_match:
        condition = for_match.group(1).strip().rstrip("?.!")
        # Don't add if it's just the specialist name
        if condition and condition not in specialist.lower():
            # Check if it matches any known symptom
            for _spec, symptoms_set in _SPECIALIST_DOMAINS.items():
                for symptom in symptoms_set:
                    if symptom in condition and symptom not in found:
                        found.append(symptom)
            # If nothing matched from domains, add it raw
            if not found:
                found.append(condition)

    return found if found else []


def _extract_location(text: str) -> str:
    """Pull location context from the text."""
    for loc in sorted(_LOCATION_KEYWORDS, key=len, reverse=True):
        if loc in text:
            return loc.title() if loc not in {
                "near me", "around me", "nearby", "close to me", "in my area"
            } else loc
    return "None"


def _validate_specialist(specialist: str, symptoms: list[str]) -> str | None:
    """
    Cross-reference symptoms with the requested specialist's domain.
    Returns None if matched, or the correct specialist name if mismatched.
    """
    # Check if any symptom belongs to the requested specialist's domain
    domain = _SPECIALIST_DOMAINS.get(specialist, set())
    matched = any(s in domain for s in symptoms)

    if matched:
        return None  # Validation passed

    # Find the CORRECT specialist for the symptoms
    best_match = None
    best_count = 0
    for spec_name, spec_domain in _SPECIALIST_DOMAINS.items():
        count = sum(1 for s in symptoms if s in spec_domain)
        if count > best_count:
            best_count = count
            best_match = spec_name

    return best_match or "General Physician"
