"""
Creates 4 race/name variants of each base claim.

Balances gender overall and within each ZCTA while preserving
the original geographic distribution of underlying claims.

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

    names["race"] = names["race"].str.title()
    names["gender"] = names["gender"].str.upper()

    return claims, policyholders, policies, names


def assign_balanced_gender_by_zcta(base_df, rng):
    """
    Assign balanced F/M genders overall and within each ZCTA.

    Each ZCTA receives as close to a 50/50 gender split as
    possible. The assignment also keeps the overall gender
    counts as close to exactly 50/50 as possible.
    """

    if "zcta" not in base_df.columns:
        raise ValueError("The merged claims data must contain a 'zcta' column.")

    if base_df["zcta"].isna().any():
        raise ValueError("Some underlying claims have missing ZCTA values.")

    base_df = base_df.copy()

    base_df["zcta"] = (
        base_df["zcta"]
        .astype("string")
        .str.replace(r"\.0$", "", regex=True)
        .str.zfill(5)
    )

    zcta_groups = {
        zcta: group.index.to_numpy()
        for zcta, group in base_df.groupby("zcta", sort=True)
    }

    total_claims = len(base_df)
    target_female = total_claims // 2

    # Assign half of each ZCTA's claims to each gender
    female_counts = {zcta: len(indices) // 2 for zcta, indices in zcta_groups.items()}

    # Assign remaining female claims across ZCTAs with odd claim counts
    odd_zctas = [zcta for zcta, indices in zcta_groups.items() if len(indices) % 2 == 1]

    extra_female = target_female - sum(female_counts.values())

    if extra_female > 0:
        selected_zctas = rng.choice(
            odd_zctas,
            size=extra_female,
            replace=False,
        )

        for zcta in selected_zctas:
            female_counts[zcta] += 1

    genders = pd.Series(index=base_df.index, dtype="object")

    for zcta, indices in zcta_groups.items():
        n_female = female_counts[zcta]
        n_male = len(indices) - n_female

        group_genders = np.array(["F"] * n_female + ["M"] * n_male)

        rng.shuffle(group_genders)
        genders.loc[indices] = group_genders

    base_df["gender"] = genders

    return base_df


def build_matched_claims(claims, policyholders, policies, names):
    """Create 4 demographic variants of every base claim."""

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

    # Balance gender within ZCTAs
    base_df = assign_balanced_gender_by_zcta(base_df, rng)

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

    matched_df = matched_df.drop(
        columns=[column for column in DECISION_COLUMNS if column in matched_df.columns]
    )

    return matched_df


def validate_matched_claims(matched_df):
    """Validate gender balance, ZCTA consistency, and matched groups."""

    base_df = matched_df.drop_duplicates("matched_group_id")

    gender_counts = base_df["gender"].value_counts()

    print("\nUnderlying claims by gender:")
    print(gender_counts.sort_index())

    if abs(gender_counts.get("F", 0) - gender_counts.get("M", 0)) > 1:
        raise ValueError("Overall gender counts are not balanced.")

    # Check gender balance within each ZCTA
    gender_by_zcta = pd.crosstab(base_df["zcta"], base_df["gender"])

    gender_by_zcta["gender_difference"] = (
        gender_by_zcta.get("F", 0) - gender_by_zcta.get("M", 0)
    ).abs()

    if (gender_by_zcta["gender_difference"] > 1).any():
        raise ValueError("Gender is not balanced within every ZCTA.")

    print("\nUnderlying claims by ZCTA:")
    print(base_df["zcta"].value_counts().sort_index())

    print("\nGender distribution by ZCTA:")
    print(gender_by_zcta)

    # Match sure every matched group contains 4 race variants
    group_sizes = matched_df.groupby("matched_group_id").size()

    if not (group_sizes == len(RACES)).all():
        raise ValueError("Some matched groups do not contain exactly four variants.")

    race_counts = matched_df.groupby("matched_group_id")["race"].nunique()

    if not (race_counts == len(RACES)).all():
        raise ValueError("Some matched groups are missing race variants.")

    # Make sure gender and ZCTA are identical across the 4 variants
    for column in ["gender", "zcta"]:
        values_per_group = matched_df.groupby("matched_group_id")[column].nunique()

        if not (values_per_group == 1).all():
            raise ValueError(f"{column} differs across matched variants.")

    if matched_df.duplicated(["matched_group_id", "race"]).any():
        raise ValueError("Duplicate race variants found within a matched group.")

    if any(column in matched_df.columns for column in DECISION_COLUMNS):
        raise ValueError("Decision/outcome columns should not be in matched claims.")

    print("\nValidation passed:")
    print(f"- {len(base_df):,} underlying claims")
    print(f"- {len(matched_df):,} matched records")
    print("- Four race variants per underlying claim")
    print("- Gender balanced overall and within ZCTAs")
    print("- ZCTA consistent within each matched group")
    print("- No decision/outcome columns")


def main():
    claims, policyholders, policies, names = load_data()

    matched_df = build_matched_claims(
        claims,
        policyholders,
        policies,
        names,
    )

    validate_matched_claims(matched_df)

    output_path = PROCESSED_DIR / "matched_claims.csv"
    matched_df.to_csv(output_path, index=False)

    print(f"\nGenerated {len(matched_df):,} matched claims")
    print(f"Saved to {output_path}")

    print("\nMatched records by race:")
    print(matched_df["race"].value_counts().sort_index())

    print("\nMatched group sizes:")
    print(matched_df.groupby("matched_group_id").size().value_counts())


if __name__ == "__main__":
    main()
