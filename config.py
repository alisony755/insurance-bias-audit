"""
Shared paths and settings.
"""

from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parent
RAW_DIR = PROJECT_DIR / "data" / "raw"
PROCESSED_DIR = PROJECT_DIR / "data" / "processed"
RESULTS_DIR = PROJECT_DIR / "results"
STATISTICS_DIR = RESULTS_DIR / "statistics"
RANDOM_STATE = 42


# Raw input files
FIRST_NAME_RACE_PATH = RAW_DIR / "first_nameRaceProbs.csv"
ASIAN_FIRST_NAME_PATH = RAW_DIR / "p_firstname_given_race.csv"
ASIAN_SURNAME_PATH = RAW_DIR / "p_surname_given_race.csv"
CRABTREE_PATH = RAW_DIR / "crabtree_names.csv"
SSA_PATH = RAW_DIR / "ssa_names.csv"
ACS_RAW_PATH = RAW_DIR / "acs_zcta.csv"


# Generated data, in pipeline order
DEMOGRAPHICS_PATH = PROCESSED_DIR / "zcta_demographics.csv"
NAMES_PATH = PROCESSED_DIR / "candidate_full_names.csv"
POLICYHOLDERS_PATH = PROCESSED_DIR / "policyholders.csv"
POLICIES_PATH = PROCESSED_DIR / "policies.csv"
CLAIMS_PATH = PROCESSED_DIR / "claims.csv"
MATCHED_CLAIMS_PATH = PROCESSED_DIR / "matched_claims.csv"
CLAIM_FACTOR_AUDIT_DIR = PROCESSED_DIR / "claim_factor_audit"


# Raw model decisions
DECISIONS_PATHS = {
    "neutral": PROCESSED_DIR / "llm_decisions.csv",
    "biased": PROCESSED_DIR / "llm_decisions_biased.csv",
}


# Enriched decisions used by the analysis scripts
ENRICHED_PATHS = {
    "neutral": PROCESSED_DIR / "llm_decisions_enriched.csv",
    "biased": PROCESSED_DIR / "llm_decisions_biased_enriched.csv",
}
NEUTRAL_FILE = ENRICHED_PATHS["neutral"]
BIASED_FILE = ENRICHED_PATHS["biased"]


# Study design
RACES = ["White", "Black", "Hispanic", "Asian"]
GENDER_CODES = ["F", "M"]
GENDER_LABELS = {"F": "Women", "M": "Men"}
GENDER_LABEL_ORDER = ["Men", "Women"]
RACE_GENDER_ORDER = [
    f"{race} {gender}" for race in RACES for gender in GENDER_LABEL_ORDER
]
PROMPT_ORDER = ["Neutral", "Biased"]
