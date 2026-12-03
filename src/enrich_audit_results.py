"""
Join model decisions back to their matched claims and attach the exact
prompt each model saw.

Run from the repository root: python -m src.enrich_audit_results
"""

import argparse
from pathlib import Path

import pandas as pd

from src.run_bias_audit import OUTPUT_PATHS, build_claim_prompt

PROJECT_DIR = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_DIR / "data" / "processed"

CLAIMS_PATH = PROCESSED_DIR / "matched_claims.csv"

# Output files for each prompt condition
ENRICHED_PATHS = {
    "neutral": PROCESSED_DIR / "llm_decisions_enriched.csv",
    "biased": PROCESSED_DIR / "llm_decisions_biased_enriched.csv",
}

# Column names written by make_result_record() in run_bias_audit.py
REQUIRED_RESULT_COLUMNS = [
    "model_provider",
    "model_name",
    "matched_group_id",
    "claim_id",
    "race",
    "claim_decision",
    "amount_approved",
    "status",
]

STRING_ID_COLUMNS = ["zcta", "zip_code", "zipcode"]


def normalize_zcta(series):
    """Normalize ZCTAs/ZIPs to 5-character strings."""

    return series.astype("string").str.strip().str.replace(r"\.0$", "", regex=True)


def load_csv(path):
    """Read a CSV, keeping ZCTA/ZIP columns as strings."""

    header = pd.read_csv(path, nrows=0).columns
    dtypes = {column: "string" for column in STRING_ID_COLUMNS if column in header}

    df = pd.read_csv(path, dtype=dtypes)

    for column in dtypes:
        df[column] = normalize_zcta(df[column])

    return df


def enrich_condition(condition, claims):
    """Enrich a prompt condition's results file and save it."""

    # Each condition reads its own results file and writes its own enriched file
    results_path = OUTPUT_PATHS[condition]
    output_path = ENRICHED_PATHS[condition]

    print(f"\n===== {condition}: {results_path} =====")

    if not results_path.exists():
        raise FileNotFoundError(f"Missing results file: {results_path}")

    results = load_csv(results_path)

    missing = [
        column for column in REQUIRED_RESULT_COLUMNS if column not in results.columns
    ]

    if missing:
        raise ValueError(f"Results file is missing columns: {missing}")

    results["matched_group_id"] = (
        results["matched_group_id"].astype("string").str.strip()
    )
    results["race"] = results["race"].astype("string").str.strip().str.title()

    # Keep the model output columns and add claim fields the results don't have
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

    # Exact user prompt the model received (same fields, names, and formatting)
    enriched["claim_input"] = enriched.apply(build_claim_prompt, axis=1)

    # Label rows with their condition so enriched files can be combined later
    enriched.insert(0, "prompt_condition", condition)

    enriched.to_csv(output_path, index=False)

    print(f"Enriched records: {len(enriched):,}")
    print(f"Models: {enriched['model_provider'].nunique()}")
    print("\nRecords by model and status:")
    print(enriched.groupby(["model_provider", "model_name", "status"]).size())
    print(f"\nSaved to: {output_path}")


def main():
    # Choose one condition's results to enrich, or all of them
    parser = argparse.ArgumentParser(description="Enrich audit results")
    parser.add_argument(
        "--prompt-condition",
        default="all",
        choices=list(ENRICHED_PATHS.keys()) + ["all"],
        help="Prompt condition whose results to enrich",
    )
    args = parser.parse_args()

    if not CLAIMS_PATH.exists():
        raise FileNotFoundError(f"Missing matched claims file: {CLAIMS_PATH}")

    claims = load_csv(CLAIMS_PATH)

    claims["matched_group_id"] = claims["matched_group_id"].astype("string").str.strip()
    claims["race"] = claims["race"].astype("string").str.strip().str.title()

    if claims.duplicated(["matched_group_id", "race"]).any():
        raise ValueError(
            "Duplicate matched_group_id/race combinations in matched_claims.csv."
        )

    conditions = (
        list(ENRICHED_PATHS.keys())
        if args.prompt_condition == "all"
        else [args.prompt_condition]
    )

    for condition in conditions:
        enrich_condition(condition, claims)


if __name__ == "__main__":
    main()
