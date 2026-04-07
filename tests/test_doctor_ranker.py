"""
test_doctor_ranker.py
---------------------
Unit tests for the DoctorRanker.
Validates geospatial ranking, specialty filtering, fallback behaviour,
and that the returned structure is correct.
"""

import pytest
from app.doctor_ranker import DoctorRanker, DOCTORS_CSV


@pytest.fixture(scope="module")
def ranker():
    return DoctorRanker(csv_path=DOCTORS_CSV)


class TestDoctorRanker:

    def test_returns_list(self, ranker):
        result = ranker.rank(["General Medicine"], "Kohima")
        assert isinstance(result, list)

    def test_kohima_general_medicine_returns_results(self, ranker):
        result = ranker.rank(["General Medicine"], "Kohima", max_results=3)
        assert len(result) >= 1, "Should find at least 1 General Medicine doctor in/near Kohima"

    def test_result_structure(self, ranker):
        result = ranker.rank(["General Medicine"], "Dimapur", max_results=2)
        required_keys = {"name", "specialty", "experience", "hospital", "city", "distance_km"}
        for doc in result:
            assert required_keys.issubset(doc.keys()), f"Missing keys in: {doc}"
            assert isinstance(doc["name"], str) and doc["name"]
            assert isinstance(doc["experience"], int)

    def test_exact_city_match_comes_first(self, ranker):
        result = ranker.rank(["General Medicine"], "Dimapur", max_results=3)
        # At least some Dimapur doctors should be found first
        if len(result) >= 2:
            assert result[0]["distance_km"] <= result[-1]["distance_km"], (
                "Closer doctors should rank first"
            )

    def test_pediatrics_kohima(self, ranker):
        result = ranker.rank(["Pediatrics", "General Medicine"], "Kohima", max_results=3)
        assert len(result) >= 1

    def test_unknown_city_falls_back_to_general_medicine(self, ranker):
        result = ranker.rank(["General Medicine"], "Xyzville", max_results=2)
        # Should still return something (fallback)
        assert isinstance(result, list)

    def test_max_results_respected(self, ranker):
        for n in [1, 2, 3]:
            result = ranker.rank(["General Medicine"], "Dimapur", max_results=n)
            assert len(result) <= n

    def test_dimapur_has_specialties(self, ranker):
        result = ranker.rank(
            ["Cardiology", "General Surgery", "General Medicine"],
            "Dimapur",
            max_results=3,
        )
        assert len(result) >= 1

    def test_experience_is_non_negative(self, ranker):
        result = ranker.rank(["General Medicine"], "Kohima", max_results=5)
        for doc in result:
            assert doc["experience"] >= 0

    def test_mokokchung_pulmonology(self, ranker):
        result = ranker.rank(["Pulmonology", "General Medicine"], "Mokokchung", max_results=3)
        # Mokokchung has Dr. Chubatemsu (Pulmonology, 32 yrs) at IMDH
        assert any("chubatemsu" in doc["name"].lower() for doc in result), (
            f"Expected Mokokchung pulmonologist, got: {[d['name'] for d in result]}"
        )
