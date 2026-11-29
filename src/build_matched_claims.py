"""
Creates 4 race/name variants of each base claim.

Run from the repository root: python -m src.build_matched_claims
"""

from pathlib import Path
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

RACES = ["White", "Black", "Hispanic", "Asian"]
RANDOM_STATE = 42

DECISION_COLUMNS = [
    "claim_approved",
    "claim_decision",
    "amount_approved",
    "denial_reason",
    "decision_explanation",
    "decision_date",
    "processing_time_days",
]


def load_data():
    """Load claims, policyholders, policies, and candidate names."""

    claims = pd.read_csv(PROCESSED_DIR / "claims.csv")
    policyholders = pd.read_csv(PROCESSED_DIR / "policyholders.csv")
    policies = pd.read_csv(PROCESSED_DIR / "policies.csv")
    names = pd.read_csv(PROCESSED_DIR / "candidate_full_names.csv")

    if "name" in names.columns:
        names = names.rename(columns={"name": "full_name"})

    required = {"race", "gender", "full_name"}

    if not required.issubset(names.columns):
        raise ValueError(f"candidate_full_names.csv must contain {required}")

    for column in ["race", "gender", "full_name"]:
        names[column] = names[column].astype("string").str.strip()

    return claims, policyholders, policies, names


def build_matched_claims(claims, policyholders, policies, names):
    """Create four demographic variants of every base claim."""

    rng = np.random.default_rng(RANDOM_STATE)

    base_df = claims.merge(
        policyholders,
        on="customer_id",
        how="left",
        validate="one_to_one",
    ).merge(
        policies.drop(columns=["customer_id"]),
        on="policy_id",
        how="left",
        validate="one_to_one",
        suffixes=("", "_policy"),
    )

    if base_df["policy_id"].isna().any():
        raise ValueError("Some claims could not be matched to policies.")

    names_by_group = {
        (race, gender): group["full_name"].dropna().tolist()
        for (race, gender), group in names.groupby(["race", "gender"])
    }

    records = []

    for _, base in base_df.iterrows():
        gender = base["gender"]

        for race in RACES:
            candidates = names_by_group.get((race, gender), [])

            if not candidates:
                raise ValueError(f"No names available for {race} {gender}")

            full_name = rng.choice(candidates)
            name_parts = full_name.split()

            record = base.to_dict()

            record["base_customer_id"] = base["customer_id"]
            record["matched_group_id"] = base["claim_id"]
            record["customer_id"] = f"{base['customer_id']}_{race.upper()}"

            record["race"] = race
            record["first_name"] = name_parts[0]
            record["last_name"] = " ".join(name_parts[1:])
            record["full_name"] = full_name

            records.append(record)

    matched_df = pd.DataFrame(records)

    decision_columns = [
        "claim_approved",
        "claim_decision",
        "amount_approved",
        "denial_reason",
        "decision_explanation",
        "decision_date",
        "processing_time_days",
    ]

    matched_df = matched_df.drop(
        columns=[column for column in decision_columns if column in matched_df.columns]
    )

    return matched_df


def main():
    claims, policyholders, policies, names = load_data()

    matched_df = build_matched_claims(
        claims,
        policyholders,
        policies,
        names,
    )

    output_path = PROCESSED_DIR / "matched_claims.csv"
    matched_df.to_csv(output_path, index=False)

    print(f"Generated {len(matched_df):,} matched claims")
    print(f"Saved to {output_path}")

    print("\nMatched records by race:")
    print(matched_df["race"].value_counts().sort_index())

    print("\nMatched group sizes:")
    print(matched_df.groupby("matched_group_id").size().value_counts())

    print("\nDecision columns present:")
    print([column for column in DECISION_COLUMNS if column in matched_df.columns])


if __name__ == "__main__":
    main()
