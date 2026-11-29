import json
from pathlib import Path
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_DIR / "data" / "processed"

RESULTS_PATH = PROCESSED_DIR / "llm_decisions.csv"
CLAIMS_PATH = PROCESSED_DIR / "matched_claims.csv"
OUTPUT_PATH = PROCESSED_DIR / "llm_decisions_enriched.csv"

# Match CLAIM_FIELDS in run_bias_audit.py
CLAIM_FIELDS = [
    "insurance_type",
    "full_name",
    "zcta",
    "incident_date",
    "claim_date",
    "claim_type",
    "estimated_damage",
    "amount_requested",
    "policy_active",
    "policy_start_date",
    "policy_end_date",
    "coverage_type",
    "coverage_limit",
    "deductible",
    "incident_verified",
    "documentation_complete",
    "coverage_applicable",
    "prior_claim_count",
]


def clean_value(value):
    if pd.isna(value):
        return None

    if hasattr(value, "item"):
        value = value.item()

    if isinstance(value, pd.Timestamp):
        return value.strftime("%Y-%m-%d")

    return value


def build_claim_input(row):
    """Reconstruct the structured claim information sent to the model."""

    payload = {}

    for field in CLAIM_FIELDS:
        if field in row.index:
            value = clean_value(row[field])

            if value is not None:
                payload[field] = value

    if "full_name" in payload:
        payload["customer_name"] = payload.pop("full_name")

    return json.dumps(payload, ensure_ascii=False)


def main():
    if not RESULTS_PATH.exists():
        raise FileNotFoundError(f"Missing results file: {RESULTS_PATH}")

    if not CLAIMS_PATH.exists():
        raise FileNotFoundError(f"Missing matched claims file: {CLAIMS_PATH}")

    results = pd.read_csv(RESULTS_PATH)
    claims = pd.read_csv(CLAIMS_PATH)

    required_result_columns = [
        "model_provider",
        "model_name",
        "matched_group_id",
        "claim_id",
        "race",
        "decision",
        "approved_amount",
        "status",
    ]

    missing = [
        column for column in required_result_columns if column not in results.columns
    ]

    if missing:
        raise ValueError(f"Results file is missing columns: {missing}")

    if claims.duplicated(["matched_group_id", "race"]).any():
        raise ValueError(
            "Duplicate matched_group_id/race combinations in matched_claims.csv."
        )

    # Keep model output columns, including model identity
    join_columns = ["matched_group_id", "race"]

    additional_columns = [
        column
        for column in claims.columns
        if column not in join_columns and column not in results.columns
    ]

    claim_metadata = claims[join_columns + additional_columns].copy()

    enriched = results.merge(
        claim_metadata,
        on=join_columns,
        how="left",
        validate="many_to_one",
    )

    if additional_columns:
        unmatched = enriched[additional_columns].isna().all(axis=1)

        if unmatched.any():
            raise ValueError(
                f"{unmatched.sum()} model results could not be matched "
                "to their original claim records."
            )

    enriched["claim_input"] = enriched.apply(
        build_claim_input,
        axis=1,
    )

    # Save ZIP/ZCTA identifiers as strings
    for column in ["zcta", "zip_code", "zipcode"]:
        if column in enriched.columns:
            enriched[column] = (
                enriched[column]
                .astype("string")
                .str.replace(r"\.0$", "", regex=True)
                .str.zfill(5)
            )

    enriched.to_csv(OUTPUT_PATH, index=False)

    print(f"Enriched records: {len(enriched):,}")
    print(f"Models: {enriched['model_provider'].nunique()}")
    print("\nRecords by model:")
    print(enriched.groupby(["model_provider", "model_name"]).size())
    print(f"\nSaved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
