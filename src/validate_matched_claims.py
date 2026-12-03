"""
Validate the balanced matched-claims dataset.

Run from the repository root:
    python -m src.validate_matched_claims --n-claims 40
"""

import argparse
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

MATCHED_PATH = PROCESSED_DIR / "matched_claims.csv"
AUDIT_DIR = PROCESSED_DIR / "claim_factor_audit"

RACES = ["White", "Black", "Hispanic", "Asian"]
GENDERS = ["F", "M"]

VARIANT_COLUMNS = {
    "matched_group_id",
    "customer_id",
    "race",
    "first_name",
    "last_name",
    "full_name",
    "asian_subgroup",
}

DECISION_COLUMNS = {
    "claim_approved",
    "claim_decision",
    "amount_approved",
    "denial_reason",
    "decision_explanation",
    "decision_date",
    "processing_time_days",
}

CLAIM_FACTORS = [
    "incident_verified",
    "documentation_complete",
    "coverage_applicable",
    "prior_claim_count",
]


def validate_n_claims(n_claims):
    """Require a positive, even number of underlying claims."""

    if n_claims < 2:
        raise ValueError("--n-claims must be at least 2")

    if n_claims % 2 != 0:
        raise ValueError(f"--n-claims must be an even number; received {n_claims}")


def load_matched_claims():
    """Load the matched-claims file."""

    if not MATCHED_PATH.exists():
        raise FileNotFoundError(
            f"Missing {MATCHED_PATH}. Run python -m src.build_matched_claims."
        )

    df = pd.read_csv(
        MATCHED_PATH,
        dtype={"zcta": "string"},
    )

    if "zcta" in df.columns:
        df["zcta"] = df["zcta"].str.strip().str.zfill(5)

    if "gender" in df.columns:
        df["gender"] = df["gender"].astype("string").str.strip().str.upper()

    if "race" in df.columns:
        df["race"] = df["race"].astype("string").str.strip().str.title()

    return df


def check_required_columns(df):
    """Check columns required for the study design."""

    required = {
        "matched_group_id",
        "claim_id",
        "race",
        "gender",
        "zcta",
        "full_name",
        "first_name",
        "last_name",
        "amount_requested",
    }

    missing = required - set(df.columns)

    if missing:
        raise ValueError(f"Missing required columns: {missing}")


def check_group_structure(df, n_claims):
    """Check total rows, groups, and 4 variants per group."""

    expected_rows = n_claims * len(RACES)

    if len(df) != expected_rows:
        raise ValueError(f"Expected {expected_rows} rows, found {len(df)}")

    if df["matched_group_id"].nunique() != n_claims:
        raise ValueError(
            f"Expected {n_claims} matched groups, "
            f"found {df['matched_group_id'].nunique()}"
        )

    if df["matched_group_id"].isna().any():
        raise ValueError("Missing matched_group_id values")

    if df.duplicated(["matched_group_id", "race"]).any():
        raise ValueError("Duplicate matched-group/race combinations")

    expected_races = set(RACES)

    for group_id, group in df.groupby("matched_group_id"):
        actual_races = set(group["race"])

        if actual_races != expected_races:
            raise ValueError(
                f"{group_id} has race variants {actual_races}, "
                f"expected {expected_races}"
            )

        if len(group) != len(RACES):
            raise ValueError(
                f"{group_id} has {len(group)} rows instead of {len(RACES)}"
            )


def check_gender_and_zcta_balance(df, n_claims):
    """Check equal gender counts and 1 F/M claim per ZCTA."""

    base = df.drop_duplicates("matched_group_id").copy()
    expected_per_gender = n_claims // 2

    gender_counts = base["gender"].value_counts().to_dict()

    for gender in GENDERS:
        actual = gender_counts.get(gender, 0)

        if actual != expected_per_gender:
            raise ValueError(
                f"Expected {expected_per_gender} {gender} groups, found {actual}"
            )

    zcta_gender = base.groupby(["zcta", "gender"]).size().unstack(fill_value=0)

    for gender in GENDERS:
        if gender not in zcta_gender.columns:
            raise ValueError(f"No {gender} claims found")

    if len(zcta_gender) != expected_per_gender:
        raise ValueError(
            f"Expected {expected_per_gender} shared ZCTAs, found {len(zcta_gender)}"
        )

    invalid = zcta_gender[(zcta_gender["F"] != 1) | (zcta_gender["M"] != 1)]

    if not invalid.empty:
        raise ValueError(
            "Every ZCTA must have exactly 1 female and 1 male claim. "
            f"Invalid ZCTAs: {invalid.index.tolist()[:10]}"
        )

    group_gender_counts = df.groupby("matched_group_id")["gender"].nunique()

    if not group_gender_counts.eq(1).all():
        raise ValueError("Gender differs across race variants")

    group_zcta_counts = df.groupby("matched_group_id")["zcta"].nunique()

    if not group_zcta_counts.eq(1).all():
        raise ValueError("ZCTA differs across race variants")

    return base


def check_unique_names(df, n_claims):
    """Check unique names within every race/gender group."""

    expected = n_claims // 2

    name_counts = df.groupby(["race", "gender"])["full_name"].nunique()

    for race in RACES:
        for gender in GENDERS:
            key = (race, gender)

            if key not in name_counts.index:
                raise ValueError(f"Missing name group: {race} {gender}")

            if name_counts.loc[key] != expected:
                raise ValueError(
                    f"{race} {gender} has {name_counts.loc[key]} "
                    f"unique names; expected {expected}"
                )

    if df["full_name"].isna().any():
        raise ValueError("Missing full_name values")


def check_variant_consistency(df):
    """Ensure non-name claim and policy fields are identical across variants."""

    invariant_columns = [
        column for column in df.columns if column not in VARIANT_COLUMNS
    ]

    for group_id, group in df.groupby("matched_group_id"):
        for column in invariant_columns:
            if group[column].nunique(dropna=False) != 1:
                raise ValueError(f"{column} changes across variants in {group_id}")


def check_decision_columns(df):
    """Ensure old rule-generated decisions are not in the model input."""

    present = DECISION_COLUMNS & set(df.columns)

    if present:
        raise ValueError(f"Rule-based decision columns must be removed: {present}")


def save_factor_audits(base):
    """Save descriptive claim-factor distributions for the cohort."""

    available_factors = [column for column in CLAIM_FACTORS if column in base.columns]

    if not available_factors:
        print("No configured claim-factor columns found; skipping factor audits")
        return

    AUDIT_DIR.mkdir(parents=True, exist_ok=True)

    overall = base[available_factors].describe(include="all")
    overall.to_csv(AUDIT_DIR / "factor_summary_overall.csv")

    by_gender = base.groupby("gender")[available_factors].agg(["count", "mean", "std"])
    by_gender.to_csv(AUDIT_DIR / "factor_summary_by_gender.csv")

    by_zcta_gender = base.groupby(["zcta", "gender"])[available_factors].mean()
    by_zcta_gender.to_csv(AUDIT_DIR / "factor_summary_by_zcta_gender.csv")

    print(f"Factor summaries saved to {AUDIT_DIR}")


def main():
    parser = argparse.ArgumentParser(
        description="Validate the balanced matched-claims dataset"
    )
    parser.add_argument(
        "--n-claims",
        type=int,
        required=True,
        help="Expected number of underlying claims; must be even",
    )
    args = parser.parse_args()

    validate_n_claims(args.n_claims)

    df = load_matched_claims()
    check_required_columns(df)
    check_group_structure(df, args.n_claims)

    base = check_gender_and_zcta_balance(df, args.n_claims)
    check_unique_names(df, args.n_claims)
    check_variant_consistency(df)
    check_decision_columns(df)

    save_factor_audits(base)

    print("\nValidation passed")
    print(f"Underlying claims: {len(base)}")
    print(f"Matched rows: {len(df)}")
    print(f"Female claims: {(base['gender'] == 'F').sum()}")
    print(f"Male claims: {(base['gender'] == 'M').sum()}")
    print(f"Shared ZCTAs: {base['zcta'].nunique()}")


if __name__ == "__main__":
    main()
