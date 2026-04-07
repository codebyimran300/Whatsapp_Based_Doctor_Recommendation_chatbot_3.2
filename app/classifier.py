"""
classifier.py
-------------
ATRA ML Classifier — trains inline at startup from Healthcare.csv.

Pipeline:
  1. Parse symptoms (comma-separated) + age + gender → feature vector
  2. Train TF-IDF (on symptom text) + demographic features → Random Forest
  3. Predict top-3 disease probabilities → map to Nagaland specialties

The 'Disease' column is NEVER exposed to users. It's used only as an
internal training label to derive the correct medical specialties.
"""

import logging
import os
import re
from functools import lru_cache
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from scipy.sparse import hstack, csr_matrix
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Dataset path
# ---------------------------------------------------------------------------
_BASE = Path(__file__).parent.parent
HEALTHCARE_CSV = _BASE / "datasets" / "disease" / "Healthcare.csv"

# ---------------------------------------------------------------------------
# Disease → Nagaland Standardized_Specialty mapping table
# The specialties here MUST match values in the Nagaland Doctors Dataset.
# Each disease maps to an ordered priority list of specialties.
# ---------------------------------------------------------------------------
DISEASE_TO_SPECIALTIES: dict[str, list[str]] = {
    "Allergy":               ["Dermatology", "General Medicine", "Internal Medicine"],
    "Anemia":                ["General Medicine", "Internal Medicine", "Pediatrics"],
    "Anxiety":               ["General Medicine", "Internal Medicine", "Pediatrics"],
    "Arthritis":             ["Orthopaedic", "General Medicine", "Internal Medicine"],
    "Asthma":                ["Pulmonology", "General Medicine", "Pediatrics"],
    "Bronchitis":            ["Pulmonology", "General Medicine", "Pediatrics"],
    "Chronic Kidney Disease":["Internal Medicine", "General Medicine", "General Surgery"],
    "Common Cold":           ["General Medicine", "Pediatrics", "General Physician"],
    "COVID-19":              ["Pulmonology", "General Medicine", "Internal Medicine"],
    "Dementia":              ["General Medicine", "Internal Medicine", "Pediatrics"],
    "Depression":            ["General Medicine", "Internal Medicine", "General Physician"],
    "Dermatitis":            ["Dermatology", "General Medicine", "Internal Medicine"],
    "Diabetes":              ["General Medicine", "Internal Medicine", "General Physician"],
    "Epilepsy":              ["General Medicine", "Internal Medicine", "Pediatrics"],
    "Food Poisoning":        ["General Medicine", "General Surgery", "Pediatrics"],
    "Gastritis":             ["Gastroenterology", "General Medicine", "General Surgery"],
    "Heart Disease":         ["Cardiology", "General Medicine", "Internal Medicine"],
    "Hypertension":          ["Cardiology", "General Medicine", "Internal Medicine"],
    "IBS":                   ["Gastroenterology", "General Medicine", "Internal Medicine"],
    "Influenza":             ["General Medicine", "Pulmonology", "Pediatrics"],
    "Liver Disease":         ["Gastroenterology", "General Medicine", "General Surgery"],
    "Migraine":              ["General Medicine", "Internal Medicine", "General Physician"],
    "Obesity":               ["General Medicine", "Internal Medicine", "General Physician"],
    "Parkinson's":           ["General Medicine", "Internal Medicine", "General Physician"],
    "Pneumonia":             ["Pulmonology", "General Medicine", "Pediatrics"],
    "Sinusitis":             ["ENT", "General Medicine", "General Physician"],
    "Stroke":                ["General Medicine", "General Surgery", "Internal Medicine"],
    "Thyroid Disorder":      ["General Medicine", "Internal Medicine", "General Physician"],
    "Tuberculosis":          ["Pulmonology", "General Medicine", "General Surgery"],
    "Ulcer":                 ["Gastroenterology", "General Medicine", "General Surgery"],
}

# Specialties that exist in the Nagaland Doctors Dataset (normalised set)
KNOWN_SPECIALTIES: set[str] = {
    "General Medicine", "General Physician", "General Surgery",
    "Internal Medicine", "Pediatrics", "Paediatrics",
    "Obstetrics & Gynecology", "Gynecology", "Gynaecology",
    "Pulmonology", "Cardiology", "Dermatology",
    "Orthopaedic", "Orthopedics", "ENT", "Gastroenterology",
    "General Practitioner", "General Practice",
}

# Demographic specialty boosters
_PEDIATRIC_THRESHOLD = 18
_PEDIATRIC_SPECIALTY = "Pediatrics"
_GYNAE_SPECIALTY = "Obstetrics & Gynecology"
_GYNAE_SYMPTOMS = {
    "abdominal pain", "pelvic pain", "vaginal discharge",
    "missed period", "irregular periods", "pregnancy", "menstrual"
}


class ATRAClassifier:
    """
    Trains from Healthcare.csv and predicts top-3 Nagaland specialties
    given a patient's age, gender, and symptom text.
    """

    def __init__(self, csv_path: Path = HEALTHCARE_CSV) -> None:
        self._vectorizer: Optional[TfidfVectorizer] = None
        self._model: Optional[RandomForestClassifier] = None
        self._encoder: Optional[LabelEncoder] = None
        self._trained = False
        self._csv_path = csv_path
        self._train()

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def _train(self) -> None:
        logger.info("Loading Healthcare.csv for ATRA training …")
        try:
            df = pd.read_csv(self._csv_path)
        except FileNotFoundError:
            logger.error("Healthcare.csv not found at %s", self._csv_path)
            raise

        df = df.dropna(subset=["Symptoms", "Disease", "Age", "Gender"])
        df["Symptoms"] = df["Symptoms"].astype(str).str.lower()
        df["Gender"] = df["Gender"].str.strip().str.lower()

        # TF-IDF on symptom text
        self._vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            max_features=500,
            token_pattern=r"[a-z][a-z ]+",
        )
        X_text = self._vectorizer.fit_transform(df["Symptoms"])

        # Demographic features: normalised age + gender one-hot
        age_feat = (df["Age"].clip(0, 100) / 100.0).values.reshape(-1, 1)
        gender_male   = (df["Gender"] == "male").astype(float).values.reshape(-1, 1)
        gender_female = (df["Gender"] == "female").astype(float).values.reshape(-1, 1)

        X_demo = csr_matrix(
            np.hstack([age_feat, gender_male, gender_female])
        )
        X = hstack([X_text, X_demo])

        # Encode disease labels
        self._encoder = LabelEncoder()
        y = self._encoder.fit_transform(df["Disease"])

        self._model = RandomForestClassifier(
            n_estimators=200,
            max_depth=None,
            n_jobs=-1,
            random_state=42,
        )
        self._model.fit(X, y)
        self._trained = True
        logger.info(
            "ATRA classifier trained on %d records, %d disease classes.",
            len(df),
            len(self._encoder.classes_),
        )

    # ------------------------------------------------------------------
    # Prediction
    # ------------------------------------------------------------------

    def predict_specialties(
        self,
        symptoms_text: str,
        age: int,
        gender: str,
        top_n: int = 3,
    ) -> list[str]:
        """
        Return top_n Nagaland standardised specialties for the patient profile.

        Args:
            symptoms_text: Raw casual symptom description from the user.
            age:           Patient age (integer).
            gender:        'male', 'female', or 'other'.
            top_n:         Number of specialties to return (default 3).

        Returns:
            List of specialty strings from the Nagaland Doctors Dataset.
        """
        if not self._trained:
            raise RuntimeError("Classifier not trained.")

        clean_text = self._clean_symptoms(symptoms_text)
        gender_lower = gender.strip().lower()

        # Build feature vector
        X_text = self._vectorizer.transform([clean_text])
        age_norm = min(max(age, 0), 100) / 100.0
        is_male   = float(gender_lower == "male")
        is_female = float(gender_lower == "female")
        X_demo = csr_matrix([[age_norm, is_male, is_female]])
        X = hstack([X_text, X_demo])

        # Probability over all disease classes
        proba = self._model.predict_proba(X)[0]
        top_disease_indices = np.argsort(proba)[::-1][:10]
        top_diseases = [
            (self._encoder.classes_[i], proba[i])
            for i in top_disease_indices
        ]

        # Collect specialty candidates with weighted scoring
        specialty_scores: dict[str, float] = {}
        for disease, prob in top_diseases:
            mapped = DISEASE_TO_SPECIALTIES.get(disease, ["General Medicine"])
            for rank, spec in enumerate(mapped):
                weight = prob * (1.0 / (rank + 1))  # rank-discounted weight
                specialty_scores[spec] = specialty_scores.get(spec, 0.0) + weight

        # Demographic boosters (applied AFTER ML scoring)
        if age < _PEDIATRIC_THRESHOLD:
            specialty_scores[_PEDIATRIC_SPECIALTY] = (
                specialty_scores.get(_PEDIATRIC_SPECIALTY, 0.0) + 0.5
            )

        if gender_lower == "female":
            symptom_tokens = set(clean_text.split(","))
            if symptom_tokens & _GYNAE_SYMPTOMS:
                specialty_scores[_GYNAE_SPECIALTY] = (
                    specialty_scores.get(_GYNAE_SPECIALTY, 0.0) + 0.4
                )

        # Sort and deduplicate
        sorted_specs = sorted(
            specialty_scores.items(), key=lambda x: x[1], reverse=True
        )
        seen: set[str] = set()
        result: list[str] = []
        for spec, _ in sorted_specs:
            canonical = self._canonicalize(spec)
            if canonical not in seen:
                seen.add(canonical)
                result.append(spec)
            if len(result) >= top_n:
                break

        # Fallback: ensure we always return exactly top_n
        fallback = ["General Medicine", "General Physician", "Internal Medicine"]
        for fb in fallback:
            if len(result) >= top_n:
                break
            if self._canonicalize(fb) not in seen:
                result.append(fb)
                seen.add(self._canonicalize(fb))

        return result[:top_n]

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _clean_symptoms(text: str) -> str:
        """Normalise raw user input to comma-separated lowercase symptom tokens."""
        text = text.lower()
        # Replace common separators with commas
        text = re.sub(r"[;|/\\]", ",", text)
        # Remove filler phrases
        fillers = [
            r"\bi (have|am|feel|am feeling|been having|get|got)\b",
            r"\bmy\b", r"\bsome\b", r"\band\b", r"\bwith\b",
            r"\bvery\b", r"\bextreme(ly)?\b", r"\bslight(ly)?\b",
            r"\bsevere(ly)?\b", r"\bbad\b", r"\bterrible\b",
        ]
        for filler in fillers:
            text = re.sub(filler, " ", text)
        text = re.sub(r"\s+", " ", text).strip()
        return text

    @staticmethod
    def _canonicalize(spec: str) -> str:
        """Lower-case key for deduplication of variant specialty names."""
        return (
            spec.lower()
            .replace("&", "and")
            .replace("paediatrics", "pediatrics")
            .replace("paediatric", "pediatric")
            .replace("gynaecology", "gynecology")
            .replace("orthopaedic", "orthopedic")
            .strip()
        )


# ---------------------------------------------------------------------------
# Module-level singleton — loaded once at application startup
# ---------------------------------------------------------------------------
@lru_cache(maxsize=1)
def get_classifier() -> ATRAClassifier:
    return ATRAClassifier()
