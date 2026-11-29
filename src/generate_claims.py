"""
Generates policyholders, policies, and claims.

Run from the repository root: python -m src.generate_claims --n-claims 1000
"""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd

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
    """Load generated full names."""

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
    zcta_df["zcta"] = zcta_df["zcta"].str.zfill(5)

    zcta_df = zcta_df.dropna(subset=["population", "median_household_income"])

    zcta_df = zcta_df[zcta_df["population"] > 0].copy()

    return zcta_df


def validate_name_candidates(names_df):
    """Check that all race and gender groups have names."""

    for race in RACES:
        for gender in GENDERS:
            count = len(
                names_df[(names_df["race"] == race) & (names_df["gender"] == gender)]
            )

            if count == 0:
                raise ValueError(f"No names available for {race} {gender}")


def generate_policyholders(names_df, zcta_df, n_claims, rng):
    """Generate synthetic policyholders."""

    selected_names = []

    for i in range(n_claims):
        race = RACES[i % len(RACES)]
        gender = GENDERS[rng.integers(0, len(GENDERS))]

        candidates = names_df[
            (names_df["race"] == race) & (names_df["gender"] == gender)
        ]

        selected_name = candidates.iloc[rng.integers(0, len(candidates))]

        name_parts = selected_name["full_name"].split()

        selected_names.append(
            {
                "customer_id": f"CUST-{i + 1:06d}",
                "first_name": name_parts[0],
                "last_name": " ".join(name_parts[1:]),
                "full_name": selected_name["full_name"],
                "race": race,
                "gender": gender,
                "age": int(rng.integers(18, 81)),
            }
        )

    policyholders = pd.DataFrame(selected_names)

    population_weights = zcta_df["population"] / zcta_df["population"].sum()

    selected_indices = rng.choice(
        len(zcta_df),
        size=n_claims,
        replace=True,
        p=population_weights.to_numpy(),
    )

    selected_zctas = zcta_df.iloc[selected_indices].reset_index(drop=True)

    policyholders["zcta"] = selected_zctas["zcta"].values
    policyholders["zcta_name"] = selected_zctas["zcta_name"].values

    policyholders["annual_income"] = (
        selected_zctas["median_household_income"].values
        * rng.lognormal(mean=0, sigma=0.35, size=n_claims)
    ).round(0)

    for column in [
        "median_household_income",
        "poverty_rate",
        "pct_white",
        "pct_black",
        "pct_asian",
        "pct_hispanic",
        "median_home_value",
        "homeownership_rate",
    ]:
        policyholders[f"zcta_{column}"] = selected_zctas[column].values

    return policyholders


def generate_policies(policyholders, rng):
    """Generate one policy per policyholder with balanced insurance types."""

    records = []
    n = len(policyholders)

    # Distribute the remainder across insurance types when n is not divisible by 4
    insurance_types = np.resize(INSURANCE_TYPES, n)
    rng.shuffle(insurance_types)

    for (_, person), insurance_type in zip(
        policyholders.iterrows(),
        insurance_types,
    ):
        config = COVERAGE_CONFIG[insurance_type]

        records.append(
            {
                "policy_id": f"POL-{person['customer_id'][5:]}",
                "customer_id": person["customer_id"],
                "insurance_type": insurance_type,
                "policy_start_date": None,
                "policy_active": bool(rng.random() < 0.97),
                "coverage_type": rng.choice(config["coverage_types"]),
                "coverage_limit": int(rng.choice(config["limits"])),
                "deductible": int(rng.choice(config["deductibles"])),
                "monthly_premium": int(rng.choice(config["premiums"])),
            }
        )

    return pd.DataFrame(records)


def generate_claims(policies, rng):
    """Generate synthetic incidents and claim details."""

    records = []

    for _, policy in policies.iterrows():
        config = COVERAGE_CONFIG[policy["insurance_type"]]

        low, high = config["amount_range"]

        requested_amount = round(float(rng.uniform(low, high)), 2)

        incident_date = pd.Timestamp("2026-01-01") - pd.Timedelta(
            days=int(rng.integers(1, 365))
        )

        # Generate policy start date before the incident
        start_offset = int(rng.integers(30, 1500))
        policy_start_date = incident_date - pd.Timedelta(days=start_offset)

        claim_date = incident_date + pd.Timedelta(days=int(rng.integers(0, 15)))

        records.append(
            {
                "claim_id": f"CLM-{policy['customer_id'][5:]}",
                "policy_id": policy["policy_id"],
                "customer_id": policy["customer_id"],
                "insurance_type": policy["insurance_type"],
                "incident_date": incident_date.date().isoformat(),
                "claim_date": claim_date.date().isoformat(),
                "claim_type": rng.choice(config["claim_types"]),
                "estimated_damage": requested_amount,
                "amount_requested": requested_amount,
                "incident_verified": bool(rng.random() < 0.90),
                "documentation_complete": bool(rng.random() < 0.90),
                "coverage_applicable": bool(rng.random() < 0.85),
                "prior_claim_count": int(rng.poisson(0.7)),
                "policy_start_date": policy_start_date.date().isoformat(),
            }
        )

    return pd.DataFrame(records)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-claims", type=int, default=N_CLAIMS)
    args = parser.parse_args()

    if args.n_claims < 4:
        raise ValueError("Generate at least 4 claims")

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

    # Sync policy start dates with the claims
    policies = policies.drop(columns=["policy_start_date"])
    policies = policies.merge(
        claims[["policy_id", "policy_start_date"]],
        on="policy_id",
        how="left",
        validate="one_to_one",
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

    print(f"Generated {len(policyholders):,} policyholders")
    print(f"Generated {len(policies):,} policies")
    print(f"Generated {len(claims):,} claims")

    print("\nInsurance type distribution:")
    print(policies["insurance_type"].value_counts().sort_index())

    print("\nClaim files saved.")


if __name__ == "__main__":
    main()
