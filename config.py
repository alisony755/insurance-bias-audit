"""
Shared paths file.
"""

from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
NEUTRAL_FILE = PROJECT_DIR / "data" / "processed" / "llm_decisions_enriched.csv"
BIASED_FILE = PROJECT_DIR / "data" / "processed" / "llm_decisions_biased_enriched.csv"
RESULTS_DIR = PROJECT_DIR / "results"
RAW_DIR = PROJECT_DIR / "data" / "raw"
PROCESSED_DIR = PROJECT_DIR / "data" / "processed"
STATISTICS_DIR = PROJECT_DIR / "results" / "statistics"

RACES = ["White", "Black", "Hispanic", "Asian"]
GENDER_LABELS = {"F": "Women", "M": "Men"}
GENDERS = ["Men", "Women"]
GENDER_CODES = ["F", "M"]
RACE_GENDER_ORDER = [f"{race} {gender}" for race in RACES for gender in GENDERS]

PROMPT_ORDER = ["Neutral", "Biased"]

CLAIMS_PATH = PROCESSED_DIR / "claims.csv"
MATCHED_CLAIMS_PATH = PROCESSED_DIR / "matched_claims.csv"
POLICYHOLDERS_PATH = PROCESSED_DIR / "policyholders.csv"
POLICIES_PATH = PROCESSED_DIR / "policies.csv"
NAMES_PATH = PROCESSED_DIR / "candidate_full_names.csv"

FIRST_NAME_RACE_PATH = RAW_DIR / "first_nameRaceProbs.csv"
ASIAN_FIRST_NAME_PATH = RAW_DIR / "p_firstname_given_race.csv"
ASIAN_SURNAME_PATH = RAW_DIR / "p_surname_given_race.csv"
CRABTREE_PATH = RAW_DIR / "crabtree_names.csv"
SSA_PATH = RAW_DIR / "ssa_names.csv"

RANDOM_STATE = 42
