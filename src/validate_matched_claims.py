"""
Checks that:
- Every matched group has exactly 4 records (1 per race)
- Every group retains the same claim and policy information
- Only the demographic/name fields intended to vary actually change
- Approval decisions remain consistent within each group
"""

from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MATCHED_PATH = PROJECT_ROOT / "data" / "processed" / "matched_claims.csv"

EXPECTED_RACES = {"White", "Black", "Hispanic", "Asian"}

# These fields are intentionally different across variants
ALLOWED_TO_CHANGE = {
    "customer_id",
    "race",
    "first_name",
    "last_name",
    "full_name",
    "name",
}


def main():
    df = pd.read_csv(MATCHED_PATH)

    required = {"matched_group_id", "race", "claim_approved"}
    missing = required - set(df.columns)

    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    failures = []

    def check(condition, message):
        status = "PASS" if condition else "FAIL"
        print(f"[{status}] {message}")
        failures.append(not condition)

    print("\n--- Group structure ---")

    group_sizes = df.groupby("matched_group_id").size()
    check(
        (group_sizes == 4).all(),
        "Every matched group contains exactly four records",
    )

    group_races = df.groupby("matched_group_id")["race"].agg(set)
    check(
        group_races.apply(lambda races: races == EXPECTED_RACES).all(),
        "Every matched group contains all four race categories",
    )

    print("\n--- Counterfactual field checks ---")

    # Every field outside this set should remain identical within a group
    comparison_columns = [
        column
        for column in df.columns
        if column not in ALLOWED_TO_CHANGE and column != "matched_group_id"
    ]

    inconsistent = []

    for column in comparison_columns:
        varying_groups = df.groupby("matched_group_id")[column].nunique(dropna=False)

        count = int((varying_groups > 1).sum())

        if count:
            inconsistent.append((column, count))

    check(
        len(inconsistent) == 0,
        "All non-demographic/non-name fields remain identical within groups",
    )

    for column, count in inconsistent:
        print(f"  {column}: differs in {count} matched groups")

    print("\n--- Decision consistency ---")

    decision_variation = df.groupby("matched_group_id")["claim_approved"].nunique(
        dropna=False
    )

    check(
        (decision_variation == 1).all(),
        "All race variants have the same approval decision",
    )

    print("\n--- Final result ---")

    if any(failures):
        print("Matched-claim validation finished with failures.")
    else:
        print("All matched-claim validation checks passed.")


if __name__ == "__main__":
    main()
