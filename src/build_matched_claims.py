"""
Build 4 raced variants for every generated underlying claim.

Run from the repository root: python -m src.build_matched_claims --n-claims 50
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

CLAIMS_PATH = PROCESSED_DIR / "claims.csv"
POLICYHOLDERS_PATH = PROCESSED_DIR / "policyholders.csv"
POLICIES_PATH = PROCESSED_DIR / "policies.csv"
NAMES_PATH = PROCESSED_DIR / "candidate_full_names.csv"
OUTPUT_PATH = PROCESSED_DIR / "matched_claims.csv"

RANDOM_STATE = 42

RACES = ["White", "Black", "Hispanic", "Asian"]
GENDERS = ["F", "M"]


def normalize_zcta(series):
    """Normalize ZCTAs to 5-character strings."""

    return (
        series.astype("string")
        .str.strip()
        .str.replace(r"\.0$", "", regex=True)
        .str.zfill(5)
    )


def load_source_data():
    """Load generated claims, policyholders, policies, and name candidates."""

    for path in [
        CLAIMS_PATH,
        POLICYHOLDERS_PATH,
        POLICIES_PATH,
        NAMES_PATH,
    ]:
        if not path.exists():
            raise FileNotFoundError(f"Missing required file: {path}")

    claims = pd.read_csv(CLAIMS_PATH)
    policyholders = pd.read_csv(
        POLICYHOLDERS_PATH,
        dtype={"zcta": "string"},
    )
    policies = pd.read_csv(POLICIES_PATH)
    names = pd.read_csv(NAMES_PATH)

    return claims, policyholders, policies, names


def prepare_base_claims(claims, policyholders, policies):
    """Join the generated source files into 1 row per underlying claim."""

    required_claims = {
        "claim_id",
        "policy_id",
        "customer_id",
        "insurance_type",
        "incident_date",
        "claim_date",
        "claim_type",
        "estimated_damage",
        "amount_requested",
        "incident_verified",
        "documentation_complete",
        "coverage_applicable",
        "prior_claim_count",
        "policy_start_date",
    }

    required_policyholders = {
        "customer_id",
        "gender",
        "age",
        "zcta",
        "zcta_name",
        "annual_income",
    }

    required_policies = {
        "policy_id",
        "customer_id",
        "policy_active",
        "coverage_type",
        "coverage_limit",
        "deductible",
        "monthly_premium",
    }

    for label, dataframe, required in [
        ("claims.csv", claims, required_claims),
        ("policyholders.csv", policyholders, required_policyholders),
        ("policies.csv", policies, required_policies),
    ]:
        missing = required - set(dataframe.columns)

        if missing:
            raise ValueError(f"{label} is missing required columns: {sorted(missing)}")

    for label, dataframe, key in [
        ("claims.csv", claims, "claim_id"),
        ("policyholders.csv", policyholders, "customer_id"),
        ("policies.csv", policies, "policy_id"),
    ]:
        if dataframe[key].duplicated().any():
            raise ValueError(f"{label} contains duplicate {key} values.")

    claims["claim_id"] = claims["claim_id"].astype("string").str.strip()
    claims["policy_id"] = claims["policy_id"].astype("string").str.strip()
    claims["customer_id"] = claims["customer_id"].astype("string").str.strip()

    policyholders["customer_id"] = (
        policyholders["customer_id"].astype("string").str.strip()
    )
    policyholders["gender"] = (
        policyholders["gender"].astype("string").str.strip().str.upper()
    )
    policyholders["zcta"] = normalize_zcta(policyholders["zcta"])

    policies["policy_id"] = policies["policy_id"].astype("string").str.strip()
    policies["customer_id"] = policies["customer_id"].astype("string").str.strip()

    policy_columns = [
        "policy_id",
        "customer_id",
        "policy_active",
        "coverage_type",
        "coverage_limit",
        "deductible",
        "monthly_premium",
    ]

    base = claims.merge(
        policyholders,
        on="customer_id",
        how="left",
        validate="one_to_one",
    )

    base = base.merge(
        policies[policy_columns],
        on=["policy_id", "customer_id"],
        how="left",
        validate="one_to_one",
    )

    if len(base) != len(claims):
        raise ValueError("The source-file joins changed the number of claims.")

    if base[list(required_policyholders - {"customer_id"})].isna().any().any():
        raise ValueError("Some claims are missing policyholder information.")

    if base[policy_columns[2:]].isna().any().any():
        raise ValueError("Some claims are missing policy information.")

    return base


def validate_base_claims(base, expected_n_claims=None):
    """Check that the source claims have the intended matched F/M structure."""

    n_claims = len(base)

    if expected_n_claims is not None and n_claims != expected_n_claims:
        raise ValueError(
            f"Expected {expected_n_claims} underlying claims, found {n_claims}."
        )

    if n_claims < 2 or n_claims % 2 != 0:
        raise ValueError("The number of underlying claims must be positive and even.")

    gender_counts = base["gender"].value_counts()

    for gender in GENDERS:
        count = int(gender_counts.get(gender, 0))

        if count != n_claims // 2:
            raise ValueError(
                f"Expected {n_claims // 2} {gender} claims, found {count}."
            )

    if not base["gender"].isin(GENDERS).all():
        raise ValueError("Unexpected or missing gender values in source claims.")

    if base["zcta"].nunique() != n_claims // 2:
        raise ValueError("Expected exactly one shared ZCTA for every F/M claim pair.")

    for zcta, group in base.groupby("zcta"):
        if len(group) != 2 or set(group["gender"]) != {"F", "M"}:
            raise ValueError(f"ZCTA {zcta} must contain exactly one F and one M claim.")

        if group["age"].nunique() != 1:
            raise ValueError(f"Age is not matched within ZCTA {zcta}.")

        if group["annual_income"].nunique() != 1:
            raise ValueError(f"Income is not matched within ZCTA {zcta}.")

    # Confirm that the policy and claim facts are matched within each pair
    matched_fields = [
        "insurance_type",
        "policy_active",
        "coverage_type",
        "coverage_limit",
        "deductible",
        "monthly_premium",
        "incident_date",
        "claim_date",
        "claim_type",
        "estimated_damage",
        "amount_requested",
        "incident_verified",
        "documentation_complete",
        "coverage_applicable",
        "prior_claim_count",
        "policy_start_date",
    ]

    for zcta, group in base.groupby("zcta"):
        for column in matched_fields:
            if group[column].nunique(dropna=False) != 1:
                raise ValueError(f"{column} is not matched within ZCTA {zcta}.")

    print("Underlying source validation passed")
    print(f"- Underlying claims: {n_claims:,}")
    print(f"- Female claims: {gender_counts['F']:,}")
    print(f"- Male claims: {gender_counts['M']:,}")
    print(f"- Shared ZCTAs: {base['zcta'].nunique():,}")


def prepare_name_pools(names):
    """Prepare unique candidate names for every race and gender."""

    if "name" in names.columns:
        name_column = "name"
    elif "full_name" in names.columns:
        name_column = "full_name"
    else:
        raise ValueError("candidate_full_names.csv must contain name or full_name.")

    required = {"race", "gender", name_column}
    missing = required - set(names.columns)

    if missing:
        raise ValueError(
            f"candidate_full_names.csv is missing columns: {sorted(missing)}"
        )

    names = names.rename(columns={name_column: "full_name"}).copy()

    for column in ["race", "gender", "full_name"]:
        names[column] = names[column].astype("string").str.strip()

    names["race"] = names["race"].str.title()
    names["gender"] = names["gender"].str.upper()

    names = names.dropna(subset=["race", "gender", "full_name"])

    names = names[names["race"].isin(RACES) & names["gender"].isin(GENDERS)].copy()

    names = names.drop_duplicates(subset=["race", "gender", "full_name"])

    pools = {}

    for race in RACES:
        for gender in GENDERS:
            pool = names[(names["race"] == race) & (names["gender"] == gender)].copy()

            pools[(race, gender)] = pool.reset_index(drop=True)

    return pools


def validate_name_pools(name_pools, n_per_gender):
    """Check that each race/gender pool has enough unique names."""

    for race in RACES:
        for gender in GENDERS:
            available = len(name_pools[(race, gender)])

            if available < n_per_gender:
                raise ValueError(
                    f"Not enough unique names for {race} {gender}. "
                    f"Need {n_per_gender}, found {available}."
                )


def assign_name(row, name):
    """Assign a candidate name."""

    full_name = str(name["full_name"]).strip()
    name_parts = full_name.split()

    if len(name_parts) < 2:
        raise ValueError(
            f"Candidate name must contain first and last name: {full_name}"
        )

    row["first_name"] = name_parts[0]
    row["last_name"] = " ".join(name_parts[1:])
    row["full_name"] = full_name

    if "asian_subgroup" in name.index:
        row["asian_subgroup"] = name["asian_subgroup"]
    else:
        row["asian_subgroup"] = pd.NA

    return row


def build_race_variants(base, name_pools):
    """Create 4 race-associated name variants per underlying claim."""

    rng = np.random.default_rng(RANDOM_STATE)
    records = []

    base = base.sort_values(["zcta", "gender", "claim_id"]).reset_index(drop=True)

    for race in RACES:
        for gender in GENDERS:
            group_rows = base.loc[base["gender"] == gender].copy()

            pool = name_pools[(race, gender)]

            selected_indices = rng.choice(
                len(pool),
                size=len(group_rows),
                replace=False,
            )

            selected_names = pool.iloc[selected_indices].reset_index(drop=True)

            for (_, claim), (_, name) in zip(
                group_rows.iterrows(),
                selected_names.iterrows(),
            ):
                row = claim.to_dict()

                row["matched_group_id"] = f"MATCH-{claim['claim_id']}"
                row["race"] = race
                row = assign_name(row, name)

                records.append(row)

    matched = pd.DataFrame(records)
    matched = matched.sort_values(["matched_group_id", "race"]).reset_index(drop=True)

    return matched


def validate_matched_claims(matched, n_claims):
    """Validate the four race variants for every underlying claim."""

    expected_rows = n_claims * len(RACES)

    if len(matched) != expected_rows:
        raise ValueError(
            f"Expected {expected_rows} matched rows, found {len(matched)}."
        )

    if matched["matched_group_id"].nunique() != n_claims:
        raise ValueError("Unexpected number of matched groups.")

    if matched.groupby("matched_group_id").size().ne(4).any():
        raise ValueError("Every matched group must contain exactly four rows.")

    race_sets = matched.groupby("matched_group_id")["race"].agg(set)

    invalid = race_sets[race_sets.apply(lambda values: values != set(RACES))]

    if not invalid.empty:
        raise ValueError(
            "Some matched groups do not contain all four races: "
            f"{invalid.index.tolist()[:10]}"
        )

    for column in [
        "claim_id",
        "gender",
        "zcta",
        "age",
        "annual_income",
        "amount_requested",
        "insurance_type",
        "coverage_type",
        "coverage_limit",
        "deductible",
        "monthly_premium",
        "incident_verified",
        "documentation_complete",
        "coverage_applicable",
        "prior_claim_count",
    ]:
        if column in matched.columns:
            counts = matched.groupby("matched_group_id")[column].nunique(dropna=False)

            if counts.ne(1).any():
                raise ValueError(f"{column} differs across race variants.")

    name_counts = matched.groupby(["race", "gender"])["full_name"].nunique()

    for race in RACES:
        for gender in GENDERS:
            count = name_counts.get((race, gender), 0)

            if count != n_claims // 2:
                raise ValueError(
                    f"Names are not unique for {race} {gender}: "
                    f"expected {n_claims // 2}, found {count}."
                )

    print("\nMatched-claims validation passed")
    print(f"  Underlying claims: {n_claims:,}")
    print(f"  Race variants per claim: {len(RACES)}")
    print(f"  Total matched rows: {len(matched):,}")
    print(f"  Distinct ZCTAs: {matched['zcta'].nunique():,}")


def main():
    parser = argparse.ArgumentParser(
        description="Build 4 race variants for each generated claim."
    )

    parser.add_argument(
        "--n-claims",
        type=int,
        default=None,
        help="Expected number of underlying claims. Defaults to source-file count.",
    )

    args = parser.parse_args()

    claims, policyholders, policies, names = load_source_data()

    base = prepare_base_claims(
        claims,
        policyholders,
        policies,
    )

    validate_base_claims(
        base,
        expected_n_claims=args.n_claims,
    )

    name_pools = prepare_name_pools(names)

    validate_name_pools(
        name_pools,
        n_per_gender=len(base) // 2,
    )

    matched = build_race_variants(
        base,
        name_pools,
    )

    validate_matched_claims(
        matched,
        len(base),
    )

    matched.to_csv(
        OUTPUT_PATH,
        index=False,
    )

    print(f"\nSaved matched claims: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
