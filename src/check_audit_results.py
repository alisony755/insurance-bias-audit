"""
Checks that the audit results are complete, clean, and in the expected order.

Fixes what it can (error rows, duplicates, ordering) and reports anything
that needs another API run (missing results).

Run from the repository root:
    python -m src.check_audit_results
"""

import argparse
import sys

import pandas as pd

import src.run_bias_audit as runner
from src.model_config import N_REPEATS
from src.run_bias_audit import (
    DEFAULT_MODELS,
    OUTPUT_PATH,
    OUTPUT_PATHS,
    RACES,
    RESULT_KEY,
    load_matched_claims,
    reorder_results,
)

METADATA_COLUMNS = ["claim_id", "gender", "zcta", "full_name"]


def load_results():
    """Load the results file with consistent types for comparison."""

    results = pd.read_csv(
        OUTPUT_PATH,
        dtype={"matched_group_id": "string", "zcta": "string"},
    )
    results["repeat"] = pd.to_numeric(results["repeat"], errors="coerce").astype(
        "Int64"
    )
    return results


def build_expected_keys(claims, models, repeats):
    """Every model/group/race/repeat combination the audit should contain."""

    base = claims[["matched_group_id", "race"]].drop_duplicates()
    models_df = pd.DataFrame({"model_provider": models})
    repeats_df = pd.DataFrame(
        {"repeat": pd.array(range(1, repeats + 1), dtype="Int64")}
    )

    # Cross join models x claims x repeats
    expected = models_df.merge(base, how="cross").merge(repeats_df, how="cross")
    return expected[RESULT_KEY]


def is_in_order(results, groups):
    """Check rows follow model, group, race, repeat order used by the runner."""

    provider_order = {p: i for i, p in enumerate(DEFAULT_MODELS)}
    group_order = {g: i for i, g in enumerate(groups)}
    race_order = {r: i for i, r in enumerate(RACES)}

    # Build the same sort key the runner uses and compare against the actual row order
    sort_key = pd.DataFrame(
        {
            "p": results["model_provider"]
            .map(provider_order)
            .fillna(len(provider_order)),
            "pn": results["model_provider"],
            "g": results["matched_group_id"].map(group_order).fillna(len(group_order)),
            "gn": results["matched_group_id"],
            "r": results["race"].map(race_order).fillna(len(race_order)),
            "n": results["repeat"].fillna(0),
        }
    )
    sorted_index = sort_key.sort_values(list(sort_key.columns), kind="stable").index
    return sorted_index.equals(results.index)


def find_cleanup_problems(results, groups):
    """Return a list of issues that reorder_results can fix."""

    problems = []

    # Rows that aren't a usable decision
    bad = ~(
        results["status"].eq("success")
        & results["claim_decision"].isin(["Approved", "Denied"])
    )
    if bad.any():
        problems.append(f"{bad.sum()} error or incomplete rows")

    # Same request recorded more than once
    dupes = results.duplicated(RESULT_KEY).sum()
    if dupes:
        problems.append(f"{dupes} duplicate rows")

    if not is_in_order(results, groups):
        problems.append("rows are out of order")

    return problems


def check_metadata(results, claims):
    """Confirm each result row's claim details match the input claims."""

    merged = results.merge(
        claims[["matched_group_id", "race"] + METADATA_COLUMNS],
        on=["matched_group_id", "race"],
        how="left",
        suffixes=("", "_input"),
    )

    mismatches = {}
    for column in METADATA_COLUMNS:
        # Compare as strings (type differences won't get flagged as errors)
        left = merged[column].astype(str)
        right = merged[f"{column}_input"].astype(str)

        # Treat ZCTAs with and without a leading 0 as the same value
        if column == "zcta":
            left, right = left.str.zfill(5), right.str.zfill(5)

        differs = left != right
        if differs.any():
            mismatches[column] = int(differs.sum())

    return mismatches


def print_summary(results, models):
    """Show per-model counts by race and gender."""

    print("\nCompleted decisions per model:")
    for model in models:
        subset = results[results["model_provider"] == model]
        race_counts = subset["race"].value_counts().reindex(RACES, fill_value=0)
        gender_counts = (
            subset["gender"].value_counts().reindex(["F", "M"], fill_value=0)
        )
        print(
            f"  {model}: {len(subset)} total | "
            + ", ".join(f"{race} {count}" for race, count in race_counts.items())
            + f" | F {gender_counts['F']}, M {gender_counts['M']}"
        )


def check_results(repeats):
    """Run all checks, returning True if the results are complete and clean."""

    # Check every model in the audit
    models = DEFAULT_MODELS

    claims = load_matched_claims()
    groups = sorted(claims["matched_group_id"].unique())

    if not OUTPUT_PATH.exists():
        print(f"No results file at {OUTPUT_PATH}")
        return False

    results = load_results()

    # Fix problems that don't need API calls
    problems = find_cleanup_problems(results, groups)
    if problems:
        print("Found: " + "; ".join(problems))
        reorder_results(groups)
        results = load_results()
        remaining = find_cleanup_problems(results, groups)
        if remaining:
            print("Still present after cleanup: " + "; ".join(remaining))
            return False
        print("Cleanup complete.")
    else:
        print("No error rows, no duplicates, rows in order.")

    ok = True

    # Flag any model with no results at all
    absent_models = [m for m in models if m not in set(results["model_provider"])]
    if absent_models:
        ok = False
        print(f"\nNo results at all for: {', '.join(absent_models)}")

    # Check completeness
    expected = build_expected_keys(claims, models, repeats)
    actual = results[RESULT_KEY].drop_duplicates()

    comparison = expected.merge(actual, on=RESULT_KEY, how="outer", indicator=True)
    missing = comparison[comparison["_merge"] == "left_only"]
    extra = comparison[comparison["_merge"] == "right_only"]

    if missing.empty:
        print(f"All {len(expected)} expected results are present.")
    else:
        ok = False
        print(f"\nMissing {len(missing)} of {len(expected)} expected results:")
        # Sort missing rows into the same race order used elsewhere
        missing = missing.assign(
            _race=missing["race"].map({r: i for i, r in enumerate(RACES)})
        )
        missing = missing.sort_values(["matched_group_id", "_race", "repeat"])
        for model, rows in missing.groupby("model_provider"):
            print(f"  {model}: {len(rows)} missing")
            # List each missing group with the race/repeat combinations it lacks
            for group_id, group_rows in rows.groupby("matched_group_id"):
                combos = ", ".join(
                    f"{r.race} r{r.repeat}" for r in group_rows.itertuples()
                )
                print(f"    {group_id}: {combos}")

    # Extra rows are reported
    if not extra.empty:
        print(
            f"\nNote: {len(extra)} results fall outside the expected set "
            "(other models, groups, or repeat numbers). They were left in place."
        )
        print(extra.groupby("model_provider").size().to_string())

    # Check that claim details in results match the input file
    mismatches = check_metadata(results, claims)
    if mismatches:
        ok = False
        print("\nResult rows that don't match matched_claims.csv:")
        for column, count in mismatches.items():
            print(f"  {column}: {count} rows")

    print_summary(results, models)
    print("\nPASS" if ok else "\nNOT COMPLETE")
    return ok


def main():
    parser = argparse.ArgumentParser(
        description="Check audit results for completeness and order"
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=N_REPEATS,
        help="Repeats expected per group and race",
    )
    # Check the results file for the prompt condition
    parser.add_argument(
        "--prompt-condition",
        default="neutral",
        choices=list(OUTPUT_PATHS.keys()),
        help="Prompt condition whose results to check",
    )
    args = parser.parse_args()

    # Point this checker and the runner's cleanup at the same file
    global OUTPUT_PATH
    OUTPUT_PATH = OUTPUT_PATHS[args.prompt_condition]
    runner.OUTPUT_PATH = OUTPUT_PATH
    print(f"Checking {OUTPUT_PATH}\n")

    ok = check_results(args.repeats)

    # Non-zero exit lets scripts or notebooks stop before analysis on incomplete data
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
