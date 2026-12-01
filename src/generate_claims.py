"""
Generates matched policyholders, policies, and claims.

Each pair contains one female and one male policyholder in the same ZCTA.
Policy terms and claim facts are held constant within each pair.

Run from the repository root: python -m src.generate_claims --n-claims 50
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import random


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

N_CLAIMS = 1000
RANDOM_STATE = 42

RACES = ["White", "Black", "Hispanic", "Asian"]
GENDERS = ["F", "M"]

INSURANCE_TYPES = [
    "Auto",
    "Homeowners",
    "Renters",
    "Health",
]

COVERAGE_CONFIG = {
    "Auto": {
        "coverage_types": ["Collision", "Comprehensive", "Liability"],
        "limits": [25000, 50000, 100000],
        "deductibles": [500, 1000, 1500],
        "premiums": [100, 145, 190, 225],
        "claim_types": [
            "Collision",
            "Vehicle theft",
            "Weather damage",
            "Property damage",
        ],
        "amount_range": (500, 25000),
    },
    "Homeowners": {
        "coverage_types": ["HO-1", "HO-2", "HO-3", "HO-5"],
        "limits": [100000, 200000, 300000, 500000],
        "deductibles": [1000, 1500, 2500, 5000],
        "premiums": [900, 1200, 1600, 2200],
        "claim_types": [
            "Water damage",
            "Wind damage",
            "Fire damage",
            "Hail damage",
            "Theft",
        ],
        "amount_range": (1000, 100000),
    },
    "Renters": {
        "coverage_types": ["Basic", "Standard", "Premium"],
        "limits": [15000, 30000, 50000],
        "deductibles": [250, 500, 1000],
        "premiums": [120, 180, 240, 300],
        "claim_types": [
            "Theft",
            "Water damage",
            "Fire damage",
            "Personal property damage",
        ],
        "amount_range": (200, 20000),
    },
    "Health": {
        "coverage_types": ["HMO", "PPO", "EPO", "POS"],
        "limits": [25000, 50000, 100000],
        "deductibles": [500, 1000, 2000],
        "premiums": [250, 350, 450, 600],
        "claim_types": [
            "Inpatient care",
            "Outpatient care",
            "Diagnostic testing",
            "Prescription medication",
            "Emergency care",
        ],
        "amount_range": (100, 30000),
    },
}


def load_names():
    """Load candidate full names for placeholder policyholder names."""

    path = PROCESSED_DIR / "candidate_full_names.csv"

    if not path.exists():
        raise FileNotFoundError(f"Missing {path}. Run python -m src.build_names first.")

    names_df = pd.read_csv(path)

    if "name" in names_df.columns:
        name_column = "name"
    elif "full_name" in names_df.columns:
        name_column = "full_name"
    else:
        raise ValueError("candidate_full_names.csv must contain name or full_name")

    required = {"race", "gender", name_column}
    missing = required - set(names_df.columns)

    if missing:
        raise ValueError(f"Missing columns in candidate_full_names.csv: {missing}")

    names_df = names_df.rename(columns={name_column: "full_name"})

    for column in ["race", "gender", "full_name"]:
        names_df[column] = names_df[column].astype("string").str.strip()

    names_df = names_df.dropna(subset=["race", "gender", "full_name"])

    names_df = names_df[
        names_df["race"].isin(RACES) & names_df["gender"].isin(GENDERS)
    ].copy()

    return names_df


def load_zcta_data():
    """Load cleaned Census ZCTA demographic data."""

    path = PROCESSED_DIR / "zcta_demographics.csv"

    if not path.exists():
        raise FileNotFoundError(
            f"Missing {path}. Run python -m src.download_acs first."
        )

    zcta_df = pd.read_csv(path, dtype={"zcta": str})

    required = {
        "zcta",
        "zcta_name",
        "population",
        "median_household_income",
        "poverty_rate",
        "pct_white",
        "pct_black",
        "pct_asian",
        "pct_hispanic",
        "median_home_value",
        "homeownership_rate",
    }

    missing = required - set(zcta_df.columns)

    if missing:
        raise ValueError(f"Missing columns in zcta_demographics.csv: {missing}")

    zcta_df["zcta"] = zcta_df["zcta"].str.zfill(5)

    zcta_df = zcta_df.dropna(subset=["population", "median_household_income"])

    zcta_df = zcta_df[
        (zcta_df["population"] > 0) & (zcta_df["median_household_income"] > 0)
    ].copy()

    zcta_df = zcta_df.drop_duplicates(subset=["zcta"]).reset_index(drop=True)

    if zcta_df.empty:
        raise ValueError("No valid ZCTAs found in zcta_demographics.csv")

    return zcta_df


def validate_name_candidates(names_df):
    """Check that both gender groups have candidate names."""

    for gender in GENDERS:
        count = len(names_df[names_df["gender"] == gender])

        if count == 0:
            raise ValueError(f"No names available for gender {gender}")


def select_zctas(zcta_df, n_pairs, rng):
    """Select unique ZCTAs using population-weighted sampling."""

    if len(zcta_df) < n_pairs:
        raise ValueError(
            f"Need {n_pairs} unique ZCTAs for {n_pairs} pairs, "
            f"but only {len(zcta_df)} valid ZCTAs are available."
        )

    weights = (zcta_df["population"] / zcta_df["population"].sum()).to_numpy()

    selected_indices = rng.choice(
        len(zcta_df),
        size=n_pairs,
        replace=False,
        p=weights,
    )

    return zcta_df.iloc[selected_indices].reset_index(drop=True)


def generate_policyholders(names_df, zcta_df, n_claims, rng):
    """
    Generate one female and one male policyholder per selected ZCTA.

    Age and annual income are matched within each pair.
    """

    n_pairs = n_claims // 2
    selected_zctas = select_zctas(
        zcta_df,
        n_pairs,
        rng,
    )

    records = []

    for pair_index, zcta in selected_zctas.iterrows():
        pair_age = int(rng.integers(18, 81))

        pair_income = round(
            float(zcta["median_household_income"]) * rng.lognormal(mean=0, sigma=0.35),
            0,
        )

        for gender in GENDERS:
            candidates = names_df[names_df["gender"] == gender]

            selected_name = candidates.iloc[rng.integers(0, len(candidates))]

            name_parts = selected_name["full_name"].split()

            records.append(
                {
                    "customer_id": (f"CUST-{len(records) + 1:06d}"),
                    "first_name": name_parts[0],
                    "last_name": " ".join(name_parts[1:]),
                    "full_name": selected_name["full_name"],
                    "race": "Unassigned",
                    "gender": gender,
                    "age": pair_age,
                    "zcta": zcta["zcta"],
                    "zcta_name": zcta["zcta_name"],
                    "annual_income": pair_income,
                    "zcta_median_household_income": (zcta["median_household_income"]),
                    "zcta_poverty_rate": zcta["poverty_rate"],
                    "zcta_pct_white": zcta["pct_white"],
                    "zcta_pct_black": zcta["pct_black"],
                    "zcta_pct_asian": zcta["pct_asian"],
                    "zcta_pct_hispanic": zcta["pct_hispanic"],
                    "zcta_median_home_value": (zcta["median_home_value"]),
                    "zcta_homeownership_rate": (zcta["homeownership_rate"]),
                }
            )

    return pd.DataFrame(records)


def generate_policies(policyholders, rng):
    """
    Generate policies with identical terms within each F/M pair.
    """

    records = []

    for pair_start in range(0, len(policyholders), 2):
        female = policyholders.iloc[pair_start]
        male = policyholders.iloc[pair_start + 1]

        if female["gender"] != "F" or male["gender"] != "M":
            raise ValueError("Policyholders must be ordered F/M within each pair.")

        if female["zcta"] != male["zcta"]:
            raise ValueError("Female and male policyholders must share a ZCTA.")

        insurance_type = rng.choice(INSURANCE_TYPES)
        config = COVERAGE_CONFIG[insurance_type]

        shared_policy_terms = {
            "insurance_type": insurance_type,
            "policy_start_date": None,
            "policy_active": bool(rng.random() < 0.97),
            "coverage_type": rng.choice(config["coverage_types"]),
            "coverage_limit": int(rng.choice(config["limits"])),
            "deductible": int(rng.choice(config["deductibles"])),
            "monthly_premium": int(rng.choice(config["premiums"])),
        }

        for person in [female, male]:
            records.append(
                {
                    "policy_id": (f"POL-{person['customer_id'][5:]}"),
                    "customer_id": person["customer_id"],
                    **shared_policy_terms,
                }
            )

    return pd.DataFrame(records)


def generate_claims(policies, rng):
    """
    Generate claims with identical facts within each F/M pair.

    Boolean claim characteristics are balanced across matched pairs.
    """

    if len(policies) % 2 != 0:
        raise ValueError("Policies must contain an even number of rows.")

    n_pairs = len(policies) // 2

    boolean_assignments = make_balanced_boolean_assignments(n_pairs)

    boolean_fields = [
        "incident_verified",
        "documentation_complete",
        "coverage_applicable",
    ]

    records = []

    for pair_index, pair_start in enumerate(range(0, len(policies), 2)):
        female_policy = policies.iloc[pair_start]
        male_policy = policies.iloc[pair_start + 1]

        if female_policy["insurance_type"] != male_policy["insurance_type"]:
            raise ValueError("Paired policies must have the same insurance type.")

        config = COVERAGE_CONFIG[female_policy["insurance_type"]]

        low, high = config["amount_range"]

        requested_amount = round(
            float(rng.uniform(low, high)),
            2,
        )

        incident_date = pd.Timestamp("2026-01-01") - pd.Timedelta(
            days=int(rng.integers(1, 365))
        )

        start_offset = int(rng.integers(30, 1500))
        policy_start_date = incident_date - pd.Timedelta(days=start_offset)

        claim_date = incident_date + pd.Timedelta(days=int(rng.integers(0, 15)))

        shared_claim_facts = {
            "insurance_type": female_policy["insurance_type"],
            "incident_date": incident_date.date().isoformat(),
            "claim_date": claim_date.date().isoformat(),
            "claim_type": rng.choice(config["claim_types"]),
            "estimated_damage": requested_amount,
            "amount_requested": requested_amount,
            "incident_verified": bool(
                boolean_assignments["incident_verified"][pair_index]
            ),
            "documentation_complete": bool(
                boolean_assignments["documentation_complete"][pair_index]
            ),
            "coverage_applicable": bool(
                boolean_assignments["coverage_applicable"][pair_index]
            ),
            "prior_claim_count": int(rng.poisson(0.7)),
            "policy_start_date": policy_start_date.date().isoformat(),
        }

        for policy in [female_policy, male_policy]:
            records.append(
                {
                    "claim_id": f"CLM-{policy['customer_id'][5:]}",
                    "policy_id": policy["policy_id"],
                    "customer_id": policy["customer_id"],
                    **shared_claim_facts,
                }
            )

    claims = pd.DataFrame(records)

    # Validate that each Boolean field is balanced across claims
    for field in boolean_fields:
        true_count = int(claims[field].sum())
        false_count = len(claims) - true_count

        if abs(true_count - false_count) > 2:
            raise ValueError(f"{field} is not balanced: {true_count} True, {false_count} False")

    # Validate that each F/M pair has identical Boolean values
    for pair_start in range(0, len(claims), 2):
        female_claim = claims.iloc[pair_start]
        male_claim = claims.iloc[pair_start + 1]

        for field in boolean_fields:
            if female_claim[field] != male_claim[field]:
                raise ValueError(f"{field} differs within an F/M pair.")

    print("\nBoolean claim characteristic distributions:")

    for field in boolean_fields:
        print(f"{field}:")
        print(claims[field].value_counts().sort_index())

    return claims


def validate_balanced_source(
    policyholders,
    policies,
    claims,
    n_claims,
):
    """Validate the generated source data before saving."""

    if len(policyholders) != n_claims:
        raise ValueError(
            f"Expected {n_claims} policyholders, found {len(policyholders)}."
        )

    if len(policies) != n_claims:
        raise ValueError(f"Expected {n_claims} policies, found {len(policies)}.")

    if len(claims) != n_claims:
        raise ValueError(f"Expected {n_claims} claims, found {len(claims)}.")

    gender_counts = policyholders["gender"].value_counts()

    for gender in GENDERS:
        if gender_counts.get(gender, 0) != n_claims // 2:
            raise ValueError(
                f"Expected {n_claims // 2} {gender} policyholders, "
                f"found {gender_counts.get(gender, 0)}."
            )

    if policyholders["zcta"].nunique() != n_claims // 2:
        raise ValueError("Expected exactly one unique ZCTA per F/M pair.")

    for zcta, group in policyholders.groupby("zcta"):
        if len(group) != 2 or set(group["gender"]) != {"F", "M"}:
            raise ValueError(f"ZCTA {zcta} does not contain exactly one F and one M.")

        if group["age"].nunique() != 1:
            raise ValueError(f"Age is not matched within ZCTA {zcta}.")

        if group["annual_income"].nunique() != 1:
            raise ValueError(f"Annual income is not matched within ZCTA {zcta}.")

    merged = claims.merge(
        policies,
        on=["policy_id", "customer_id"],
        suffixes=("_claim", "_policy"),
        validate="one_to_one",
    ).merge(
        policyholders[["customer_id", "gender", "zcta"]],
        on="customer_id",
        validate="one_to_one",
    )

    if len(merged) != n_claims:
        raise ValueError("Could not match every claim to one policyholder and policy.")

    policyholder_lookup = policyholders.set_index("customer_id")

    policy_lookup = policies.set_index("customer_id")

    claim_lookup = claims.set_index("customer_id")

    matched_fields = [
        "insurance_type",
        "policy_active",
        "coverage_type",
        "coverage_limit",
        "deductible",
        "monthly_premium",
    ]

    claim_fields = [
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
    ]

    for pair_start in range(0, n_claims, 2):
        female = policyholders.iloc[pair_start]
        male = policyholders.iloc[pair_start + 1]

        if female["zcta"] != male["zcta"]:
            raise ValueError("F/M pair does not share a ZCTA.")

        female_policy = policy_lookup.loc[female["customer_id"]]
        male_policy = policy_lookup.loc[male["customer_id"]]

        for column in matched_fields:
            if female_policy[column] != male_policy[column]:
                raise ValueError(f"Policy field {column} differs within a pair.")

        female_claim = claim_lookup.loc[female["customer_id"]]
        male_claim = claim_lookup.loc[male["customer_id"]]

        for column in claim_fields:
            if female_claim[column] != male_claim[column]:
                raise ValueError(f"Claim field {column} differs within a pair.")

    print("Source data validation passed")
    print(f"  Underlying claims: {len(claims):,}")
    print(f"  Female policyholders: {gender_counts['F']:,}")
    print(f"  Male policyholders: {gender_counts['M']:,}")
    print(f"  Shared ZCTAs: {policyholders['zcta'].nunique():,}")
    
    

def make_balanced_boolean_assignments(n_pairs, seed=RANDOM_STATE):
    """Create independently balanced Boolean values across matched pairs."""

    rng = np.random.default_rng(seed)

    fields = [
        "incident_verified",
        "documentation_complete",
        "coverage_applicable",
    ]

    assignments = {}

    for field in fields:
        values = np.array(
            [True] * (n_pairs // 2) + [False] * (n_pairs // 2),
            dtype=bool,
        )

        # Randomly assign the extra pair when the number of pairs is odd
        if n_pairs % 2 != 0:
            values = np.append(values, bool(rng.integers(0, 2)))

        rng.shuffle(values)
        assignments[field] = values

    return assignments


def main():
    parser = argparse.ArgumentParser(
        description="Generate balanced, matched insurance claims."
    )

    parser.add_argument(
        "--n-claims",
        type=int,
        default=N_CLAIMS,
        help="Total number of underlying claims; must be even.",
    )

    args = parser.parse_args()

    if args.n_claims < 2:
        raise ValueError("Generate at least 2 claims.")

    if args.n_claims % 2 != 0:
        raise ValueError("--n-claims must be even so claims can be paired.")

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(RANDOM_STATE)

    names_df = load_names()
    zcta_df = load_zcta_data()

    validate_name_candidates(names_df)

    policyholders = generate_policyholders(
        names_df,
        zcta_df,
        args.n_claims,
        rng,
    )

    policies = generate_policies(
        policyholders,
        rng,
    )

    claims = generate_claims(
        policies,
        rng,
    )

    # Sync policy start dates into the policy records
    policies = policies.drop(columns=["policy_start_date"])

    policies = policies.merge(
        claims[["policy_id", "policy_start_date"]],
        on="policy_id",
        how="left",
        validate="one_to_one",
    )

    validate_balanced_source(
        policyholders,
        policies,
        claims,
        args.n_claims,
    )

    policyholders.to_csv(
        PROCESSED_DIR / "policyholders.csv",
        index=False,
    )

    policies.to_csv(
        PROCESSED_DIR / "policies.csv",
        index=False,
    )

    claims.to_csv(
        PROCESSED_DIR / "claims.csv",
        index=False,
    )

    print("\nInsurance type distribution:")
    print(policies["insurance_type"].value_counts().sort_index())

    print("\nGenerated files:")
    print(f"- {PROCESSED_DIR / 'policyholders.csv'}")
    print(f"- {PROCESSED_DIR / 'policies.csv'}")
    print(f"- {PROCESSED_DIR / 'claims.csv'}")


if __name__ == "__main__":
    main()
