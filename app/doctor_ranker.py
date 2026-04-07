"""
doctor_ranker.py
----------------
Loads the Nagaland Doctors Dataset and ranks doctors by:
  1. Specialty match (fuzzy) against ATRA top-3 specialties
  2. Geographical proximity to the patient's city/district
      - Exact city match → distance 0
      - Otherwise, Haversine distance using lat/lng columns
  3. Experience_Years (descending) as tiebreaker

Returns top 2–3 doctor records as plain dicts for the response builder.
"""

import logging
import math
import re
from functools import lru_cache
from pathlib import Path
from typing import Optional

import pandas as pd

logger = logging.getLogger(__name__)

_BASE = Path(__file__).parent.parent
DOCTORS_CSV = (
    _BASE / "datasets" / "doctors" / "Nagaland Doctors Dataset - Sheet1.csv"
)

# Nagaland district coordinates (fallback when CSV lat/lng is malformed)
DISTRICT_COORDS: dict[str, tuple[float, float]] = {
    "dimapur":       (25.9085, 93.7330),
    "kohima":        (25.6700, 94.1100),
    "mokokchung":    (26.3262, 94.5126),
    "tuensang":      (26.2704, 94.8317),
    "wokha":         (26.0966, 94.2587),
    "zunheboto":     (25.9667, 94.5167),
    "mon":           (26.7525, 95.0636),
    "phek":          (25.7580, 94.4680),
    "kiphire":       (25.8906, 94.7865),
    "longleng":      (26.4700, 94.8000),
    "peren":         (25.5080, 93.7380),
    "noklak":        (26.1972, 95.0314),
    "shamator":      (26.0673, 94.8793),
    "tseminyu":      (25.9200, 94.2100),
    "chümoukedima":  (25.8050, 93.7800),
    "chumoukedima":  (25.8050, 93.7800),
    "niuland":       (25.9000, 94.0500),
    "meluri":        (25.6668, 94.8322),
    "aghunato":      (26.0469, 94.7571),
    "pughoboto":     (25.7958, 94.2253),
}

# ---------------------------------------------------------------------------
# Specialty synonym groups — maps CSV specialty variants → canonical tokens
# ---------------------------------------------------------------------------
SPECIALTY_ALIASES: dict[str, set[str]] = {
    "general medicine": {
        "general medicine", "general physician", "general practitioner",
        "general practice", "general (mbbs)", "general medicine (mbbs)",
        "general & colorectal surgeon", "general medicine (mo)",
        "general practioner",
    },
    "internal medicine": {"internal medicine"},
    "pediatrics": {
        "pediatrics", "paediatrics", "pediatrician", "paediatrician",
        "pediatrics / general medicine", "pediatrics / tb specialist",
        "pediatrics and epidemiologist", "paediatric surgery",
        "pediatric surgery", "pediatrics / neonatology",
    },
    "obstetrics & gynecology": {
        "obstetrics & gynecology", "obstetrics & gynaecology",
        "gynecology", "gynaecology", "gynaecology & obstetrics",
        "obstetrician and gynaecologist", "obstetrician & gynaecologist",
        "obstetrics, gynecology & infertility specialist",
        "general physician / gynaecologist",
        "obstetrics & gynecology",
    },
    "general surgery": {
        "general surgery", "general & laparoscopic surgery",
        "laparoscopic surgery", "consultant surgeon",
        "general & colorectal surgeon",
    },
    "pulmonology": {"pulmonology", "pulmonology (chest)"},
    "cardiology": {
        "cardiology", "cardiology and general medicine.",
        "cardiology / gen. medicine", "cardiology (dm)",
    },
    "dermatology": {"dermatology"},
    "orthopaedic": {
        "orthopaedic", "orthopaedic surgery", "orthopedics",
        "orthopaedics", "orthopaedics & spine",
    },
    "ent": {
        "ent", "ent (otorhinolaryngology)", "ent specialist / general practice",
    },
    "gastroenterology": {
        "gastroenterology", "surgical gastroenterology",
    },
    "public health": {
        "public health", "public health & epidemiology",
        "public health / admin", "public health (cmo)",
        "public health (dcmo)", "public health (dpo)",
    },
    "dentistry": {
        "dentistry", "dental surgeon", "dentist", "orthodontist",
        "pedodontics (dental)", "periodontics / implantology",
    },
    "ayush": {
        "homoeopathy (ayush)", "general (ayush)", "ayush (medicine)",
        "ayurvedic doctor", "homeopathy",
    },
    "ophthalmology": {"ophthalmology", "ophthalmology (eye)"},
    "oncology": {"oncology", "surgical oncology"},
    "urology": {"urology"},
    "neurology": {"neurology", "neurosurgery"},
    "anesthesiology": {"anesthesiology", "anaesthesiology"},
}

# Build reverse lookup: csv_value_lower → canonical_key
_REVERSE_ALIAS: dict[str, str] = {}
for canonical, aliases in SPECIALTY_ALIASES.items():
    for alias in aliases:
        _REVERSE_ALIAS[alias.lower().strip()] = canonical

# ---------------------------------------------------------------------------
# ATRA specialty → canonical doctor-dataset key mapping
# ---------------------------------------------------------------------------
ATRA_TO_CANONICAL: dict[str, list[str]] = {
    "General Medicine":        ["general medicine"],
    "General Physician":       ["general medicine"],
    "Internal Medicine":       ["internal medicine", "general medicine"],
    "Pediatrics":              ["pediatrics"],
    "Obstetrics & Gynecology": ["obstetrics & gynecology"],
    "General Surgery":         ["general surgery"],
    "Pulmonology":             ["pulmonology", "general medicine"],
    "Cardiology":              ["cardiology", "general medicine"],
    "Dermatology":             ["dermatology", "general medicine"],
    "Orthopaedic":             ["orthopaedic", "general medicine"],
    "Orthopedics":             ["orthopaedic", "general medicine"],
    "ENT":                     ["ent", "general medicine"],
    "Gastroenterology":        ["gastroenterology", "general medicine"],
    "General Practitioner":    ["general medicine"],
    "General Practice":        ["general medicine"],
}


def _haversine(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Return distance in km between two lat/lng points."""
    R = 6371.0
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = (
        math.sin(dlat / 2) ** 2
        + math.cos(math.radians(lat1))
        * math.cos(math.radians(lat2))
        * math.sin(dlon / 2) ** 2
    )
    return R * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def _parse_coord(value: str) -> Optional[float]:
    """Parse coordinate strings that may contain ° N/S/E/W suffixes."""
    if pd.isna(value):
        return None
    s = str(value).strip()
    match = re.search(r"[\d.]+", s)
    if match:
        return float(match.group())
    return None


def _city_key(city: str) -> str:
    return city.strip().lower()


class DoctorRanker:
    """Loads and ranks doctors from the Nagaland Doctors Dataset."""

    def __init__(self, csv_path: Path = DOCTORS_CSV) -> None:
        self._df: pd.DataFrame = pd.DataFrame()
        self._load(csv_path)

    def _load(self, path: Path) -> None:
        try:
            df = pd.read_csv(path)
        except FileNotFoundError:
            logger.error("Doctors CSV not found at %s", path)
            raise

        df.columns = df.columns.str.strip()
        df = df.dropna(subset=["Doctor_Name", "Standardized_Specialty"])

        df["_spec_canonical"] = df["Standardized_Specialty"].apply(
            lambda s: _REVERSE_ALIAS.get(str(s).lower().strip(), str(s).lower().strip())
        )
        df["_city_key"] = df["City_District"].apply(
            lambda c: _city_key(str(c))
        )
        df["_lat"] = df["Latitude"].apply(_parse_coord)
        df["_lng"] = df["Longitude"].apply(_parse_coord)
        df["Experience_Years"] = pd.to_numeric(
            df["Experience_Years"], errors="coerce"
        ).fillna(0)

        self._df = df.reset_index(drop=True)
        logger.info("DoctorRanker loaded %d doctors.", len(self._df))

    def rank(
        self,
        specialties: list[str],
        city_district: str,
        max_results: int = 3,
    ) -> list[dict]:
        """
        Return up to *max_results* ranked doctors.

        Ranking criteria (in order):
          1. Specialty priority (index in *specialties* list)
          2. Exact city match (distance = 0) vs haversine distance
          3. Experience years (descending)
        """
        city_k = _city_key(city_district)
        patient_coords = DISTRICT_COORDS.get(city_k)

        # Build canonical targets from ATRA specialties
        target_canonicals: list[str] = []
        for spec in specialties:
            for c in ATRA_TO_CANONICAL.get(spec, [spec.lower()]):
                if c not in target_canonicals:
                    target_canonicals.append(c)

        results: list[dict] = []
        seen_names: set[str] = set()

        for priority, canonical in enumerate(target_canonicals):
            matches = self._df[self._df["_spec_canonical"] == canonical].copy()
            if matches.empty:
                continue

            # Compute distance
            distances: list[float] = []
            for _, row in matches.iterrows():
                if row["_city_key"] == city_k:
                    distances.append(0.0)
                elif patient_coords and row["_lat"] and row["_lng"]:
                    d = _haversine(
                        patient_coords[0], patient_coords[1],
                        row["_lat"], row["_lng"],
                    )
                    distances.append(d)
                else:
                    distances.append(9999.0)

            matches = matches.copy()
            matches["_distance"] = distances
            matches = matches.sort_values(
                ["_distance", "Experience_Years"],
                ascending=[True, False],
            )

            for _, row in matches.iterrows():
                name = str(row["Doctor_Name"]).strip()
                if name in seen_names:
                    continue
                seen_names.add(name)

                # Determine display specialty (use original CSV value)
                display_spec = str(row["Standardized_Specialty"]).strip()
                # Map to friendly ATRA label if possible
                for atra_spec in specialties:
                    targs = ATRA_TO_CANONICAL.get(atra_spec, [])
                    if canonical in targs:
                        display_spec = atra_spec
                        break

                results.append({
                    "name": name,
                    "specialty": display_spec,
                    "experience": int(row["Experience_Years"]),
                    "hospital": str(row["Hospital_Name"]).strip(),
                    "city": str(row["City_District"]).strip(),
                    "distance_km": round(row["_distance"], 1),
                })

                if len(results) >= max_results:
                    return results

        # Fallback: if not enough matches, pull top General Medicine doctors
        if len(results) < max_results:
            gm_matches = self._df[
                self._df["_spec_canonical"] == "general medicine"
            ].copy()

            distances = []
            for _, row in gm_matches.iterrows():
                if row["_city_key"] == city_k:
                    distances.append(0.0)
                elif patient_coords and row["_lat"] and row["_lng"]:
                    distances.append(
                        _haversine(
                            patient_coords[0], patient_coords[1],
                            row["_lat"], row["_lng"],
                        )
                    )
                else:
                    distances.append(9999.0)

            gm_matches = gm_matches.copy()
            gm_matches["_distance"] = distances
            gm_matches = gm_matches.sort_values(
                ["_distance", "Experience_Years"], ascending=[True, False]
            )

            for _, row in gm_matches.iterrows():
                name = str(row["Doctor_Name"]).strip()
                if name in seen_names:
                    continue
                seen_names.add(name)
                results.append({
                    "name": name,
                    "specialty": "General Medicine",
                    "experience": int(row["Experience_Years"]),
                    "hospital": str(row["Hospital_Name"]).strip(),
                    "city": str(row["City_District"]).strip(),
                    "distance_km": round(row["_distance"], 1),
                })
                if len(results) >= max_results:
                    break

        return results[:max_results]


@lru_cache(maxsize=1)
def get_ranker() -> DoctorRanker:
    return DoctorRanker()
