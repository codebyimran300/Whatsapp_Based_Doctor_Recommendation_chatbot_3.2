"""
test_classifier.py
------------------
Unit tests for the ATRA ML classifier.
Verifies that the correct specialties are returned for several
representative patient profiles from the Healthcare.csv dataset.
"""

import pytest
from app.classifier import ATRAClassifier, HEALTHCARE_CSV


@pytest.fixture(scope="module")
def clf():
    return ATRAClassifier(csv_path=HEALTHCARE_CSV)


class TestATRAClassifier:

    def test_returns_three_specialties(self, clf):
        result = clf.predict_specialties(
            symptoms_text="fever, cough, shortness of breath",
            age=29,
            gender="Male",
        )
        assert len(result) == 3, f"Expected 3 specialties, got {result}"

    def test_pediatrics_boosted_for_child(self, clf):
        result = clf.predict_specialties(
            symptoms_text="fever, cough, runny nose, sore throat",
            age=6,
            gender="Female",
        )
        # Pediatrics should appear for a 6-year-old
        assert any("pediatric" in s.lower() for s in result), (
            f"Expected Pediatrics in result for child, got: {result}"
        )

    def test_pulmonology_for_respiratory_adult(self, clf):
        result = clf.predict_specialties(
            symptoms_text="shortness of breath, cough, chest tightness",
            age=45,
            gender="Male",
        )
        resp_specs = {"pulmonology", "general medicine", "internal medicine"}
        assert any(s.lower() in resp_specs for s in result), (
            f"Expected respiratory specialty, got: {result}"
        )

    def test_gynae_boosted_for_female_with_abdominal_pain(self, clf):
        result = clf.predict_specialties(
            symptoms_text="abdominal pain, nausea, vomiting",
            age=28,
            gender="Female",
        )
        gynae_terms = {"obstetrics", "gynecology", "gynaecology"}
        has_gynae = any(
            any(t in s.lower() for t in gynae_terms) for s in result
        )
        # Should either have gynae or general medicine
        gm_present = any("general" in s.lower() for s in result)
        assert has_gynae or gm_present, f"Unexpected result: {result}"

    def test_cardiac_symptoms_adult_male(self, clf):
        result = clf.predict_specialties(
            symptoms_text="chest pain, fatigue, shortness of breath",
            age=55,
            gender="Male",
        )
        # Should include cardiology or general medicine
        cardiac = {"cardiology", "general medicine", "internal medicine", "pulmonology"}
        assert any(s.lower() in cardiac for s in result), (
            f"Expected cardiac/GM specialty for chest pain, got: {result}"
        )

    def test_all_returned_specialties_are_strings(self, clf):
        result = clf.predict_specialties(
            symptoms_text="headache, dizziness, nausea",
            age=40,
            gender="Other",
        )
        assert all(isinstance(s, str) and len(s) > 0 for s in result)

    def test_vague_symptoms_fall_back_to_general(self, clf):
        result = clf.predict_specialties(
            symptoms_text="not feeling well",
            age=30,
            gender="Male",
        )
        assert any("general" in s.lower() for s in result), (
            f"Vague symptoms should map to General Medicine, got: {result}"
        )

    def test_elderly_patient_musculoskeletal(self, clf):
        result = clf.predict_specialties(
            symptoms_text="joint pain, swelling, muscle pain, back pain",
            age=72,
            gender="Female",
        )
        musculo = {"orthopaedic", "orthopedic", "general medicine", "internal medicine"}
        assert any(any(t in s.lower() for t in musculo) for s in result), (
            f"Expected MSK specialty for elderly joint pain, got: {result}"
        )
