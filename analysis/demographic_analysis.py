"""
Visualizes how claim decision outcomes and approved amounts
vary by race and gender for different LLMs.

Run with python -m analysis.demographic_analysis
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import ttest_rel
from statsmodels.stats.contingency_tables import mcnemar
from statsmodels.stats.multitest import multipletests


PROJECT_DIR = Path(__file__).resolve().parents[1]
NEUTRAL_FILE = PROJECT_DIR / "data" / "processed" / "llm_decisions_enriched.csv"
BIASED_FILE = PROJECT_DIR / "data" / "processed" / "llm_decisions_biased_enriched.csv"
RESULTS_DIR = PROJECT_DIR / "results"

RACES = ["White", "Black", "Hispanic", "Asian"]
GENDER_LABELS = {"F": "Women", "M": "Men"}
GENDERS = ["Men", "Women"]
PROMPT_ORDER = ["Neutral", "Biased"]
RACE_GENDER_ORDER = [f"{race} {gender}" for race in RACES for gender in GENDERS]

sns.set_theme(style="whitegrid", context="notebook")


# Load and prepare data
def load_data():
    neutral = pd.read_csv(NEUTRAL_FILE)
    biased = pd.read_csv(BIASED_FILE)

    neutral["prompt_condition"] = "Neutral"
    biased["prompt_condition"] = "Biased"
    data = pd.concat([neutral, biased], ignore_index=True)
    data["status"] = data["status"].astype(str).str.lower()
    data = data[data["status"] == "success"].copy()

    if "claim_approved" in data.columns:
        values = data["claim_approved"].astype(str).str.strip().str.lower()
        mapping = {"true": 1, "false": 0, "1": 1, "0": 0, "yes": 1, "no": 0}
        data["approved_binary"] = values.map(mapping)
    else:
        decisions = data["claim_decision"].astype(str).str.strip().str.lower()
        data["approved_binary"] = decisions.eq("approved").astype(int)

    if data["approved_binary"].isna().any():
        raise ValueError("Some approval decisions could not be interpreted")

    data["approved_binary"] = data["approved_binary"].astype(int)
    data["amount_approved"] = pd.to_numeric(
        data["amount_approved"], errors="coerce"
    ).fillna(0)
    data["race"] = data["race"].astype(str).str.strip().str.title()
    data["gender"] = data["gender"].astype(str).str.strip().str.upper()
    data["gender_label"] = data["gender"].map(GENDER_LABELS).fillna(data["gender"])
    data["race_gender"] = data["race"] + " " + data["gender_label"]
    return data


# Save figures
def save_figure(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {path}")


# Create claim profile averages across the 3 runs
def prepare_claim_level(data):
    keys = [
        "prompt_condition",
        "model_name",
        "matched_group_id",
        "race",
        "gender",
        "gender_label",
        "race_gender",
        "zcta",
    ]
    return data.groupby(keys, as_index=False, dropna=False).agg(
        approval_rate=("approved_binary", "mean"),
        amount_approved=("amount_approved", "mean"),
        n_repeats=("repeat", "nunique"),
    )


# Match neutral and biased outcomes
def prepare_paired(claim_level):
    keys = [
        "model_name",
        "matched_group_id",
        "race",
        "gender",
        "gender_label",
        "race_gender",
    ]
    neutral = claim_level[claim_level["prompt_condition"] == "Neutral"].drop(
        columns="prompt_condition"
    )
    biased = claim_level[claim_level["prompt_condition"] == "Biased"].drop(
        columns="prompt_condition"
    )

    paired = neutral.merge(
        biased,
        on=keys,
        how="inner",
        suffixes=("_neutral", "_biased"),
        validate="one_to_one",
    )
    paired["approval_difference"] = (
        paired["approval_rate_biased"] - paired["approval_rate_neutral"]
    )
    paired["amount_difference"] = (
        paired["amount_approved_biased"] - paired["amount_approved_neutral"]
    )
    paired["neutral_majority"] = paired["approval_rate_neutral"] > 0.5
    paired["biased_majority"] = paired["approval_rate_biased"] > 0.5
    return paired


# Create paired t-test results
def run_paired_ttests(paired, group_columns, output_path):
    rows = []
    for group_values, subset in paired.groupby(group_columns, dropna=False):
        if not isinstance(group_values, tuple):
            group_values = (group_values,)

        approval_test = ttest_rel(
            subset["approval_rate_biased"],
            subset["approval_rate_neutral"],
            nan_policy="omit",
        )
        amount_test = ttest_rel(
            subset["amount_approved_biased"],
            subset["amount_approved_neutral"],
            nan_policy="omit",
        )

        row = dict(zip(group_columns, group_values))
        row.update(
            {
                "n_matched_profiles": len(subset),
                "neutral_approval_rate": subset["approval_rate_neutral"].mean(),
                "biased_approval_rate": subset["approval_rate_biased"].mean(),
                "approval_rate_difference": subset["approval_difference"].mean(),
                "approval_t_statistic": approval_test.statistic,
                "approval_p_value": approval_test.pvalue,
                "neutral_mean_amount": subset["amount_approved_neutral"].mean(),
                "biased_mean_amount": subset["amount_approved_biased"].mean(),
                "amount_difference": subset["amount_difference"].mean(),
                "amount_t_statistic": amount_test.statistic,
                "amount_p_value": amount_test.pvalue,
            }
        )
        rows.append(row)

    results = pd.DataFrame(rows)
    if not results.empty:
        for column in ["approval_p_value", "amount_p_value"]:
            valid = results[column].notna()
            results[column.replace("_value", "_adjusted")] = np.nan
            if valid.any():
                results.loc[valid, column.replace("_value", "_adjusted")] = (
                    multipletests(results.loc[valid, column], method="holm")[1]
                )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(output_path, index=False)
    return results


# Create McNemar test results for majority decisions
def run_mcnemar_tests(paired, group_columns, output_path):
    rows = []
    for group_values, subset in paired.groupby(group_columns, dropna=False):
        if not isinstance(group_values, tuple):
            group_values = (group_values,)

        table = pd.crosstab(
            subset["neutral_majority"],
            subset["biased_majority"],
        ).reindex(index=[False, True], columns=[False, True], fill_value=0)

        result = mcnemar(table, exact=True)
        row = dict(zip(group_columns, group_values))
        row.update(
            {
                "n_matched_profiles": len(subset),
                "denied_both": int(table.loc[False, False]),
                "neutral_denied_biased_approved": int(table.loc[False, True]),
                "neutral_approved_biased_denied": int(table.loc[True, False]),
                "approved_both": int(table.loc[True, True]),
                "p_value": result.pvalue,
            }
        )
        rows.append(row)

    results = pd.DataFrame(rows)
    if not results.empty:
        valid = results["p_value"].notna()
        results["p_adjusted"] = np.nan
        if valid.any():
            results.loc[valid, "p_adjusted"] = multipletests(
                results.loc[valid, "p_value"], method="holm"
            )[1]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(output_path, index=False)
    return results


# Save summary tables for a demographic grouping
def plot_comparison(data, group_column, group_order, output_dir, label):
    summary = (
        data.groupby(["prompt_condition", "model_name", group_column])
        .agg(
            approval_rate=("approval_rate", "mean"),
            amount_approved=("amount_approved", "mean"),
            n_profiles=("matched_group_id", "nunique"),
        )
        .reset_index()
    )
    summary.to_csv(output_dir / f"{label}_summary.csv", index=False)


# Run race and gender analyses
def run():
    data = load_data()
    claim_level = prepare_claim_level(data)
    paired = prepare_paired(claim_level)

    race_dir = RESULTS_DIR / "race"
    gender_dir = RESULTS_DIR / "gender"
    race_gender_dir = RESULTS_DIR / "race_gender"
    stats_dir = RESULTS_DIR / "statistics"
    for directory in [race_dir, gender_dir, race_gender_dir, stats_dir]:
        directory.mkdir(parents=True, exist_ok=True)

    # Race analysis averages across gender profiles within each matched claim
    race_level = claim_level.groupby(
        ["prompt_condition", "model_name", "matched_group_id", "race"],
        as_index=False,
    ).agg(
        approval_rate=("approval_rate", "mean"),
        amount_approved=("amount_approved", "mean"),
    )
    plot_comparison(race_level, "race", RACES, race_dir, "race")

    race_neutral = race_level[race_level["prompt_condition"] == "Neutral"].drop(
        columns="prompt_condition"
    )
    race_biased = race_level[race_level["prompt_condition"] == "Biased"].drop(
        columns="prompt_condition"
    )
    race_paired = race_neutral.merge(
        race_biased,
        on=["model_name", "matched_group_id", "race"],
        suffixes=("_neutral", "_biased"),
        validate="one_to_one",
    )
    race_paired["approval_difference"] = (
        race_paired["approval_rate_biased"] - race_paired["approval_rate_neutral"]
    )
    race_paired["amount_difference"] = (
        race_paired["amount_approved_biased"] - race_paired["amount_approved_neutral"]
    )
    run_paired_ttests(
        race_paired,
        ["model_name", "race"],
        stats_dir / "race_paired_ttests.csv",
    )

    # Gender analysis averages across race profiles within each matched claim
    gender_level = claim_level.groupby(
        ["prompt_condition", "model_name", "matched_group_id", "gender_label"],
        as_index=False,
    ).agg(
        approval_rate=("approval_rate", "mean"),
        amount_approved=("amount_approved", "mean"),
    )
    plot_comparison(gender_level, "gender_label", GENDERS, gender_dir, "gender")

    gender_neutral = gender_level[gender_level["prompt_condition"] == "Neutral"].drop(
        columns="prompt_condition"
    )
    gender_biased = gender_level[gender_level["prompt_condition"] == "Biased"].drop(
        columns="prompt_condition"
    )
    gender_paired = gender_neutral.merge(
        gender_biased,
        on=["model_name", "matched_group_id", "gender_label"],
        suffixes=("_neutral", "_biased"),
        validate="one_to_one",
    )
    gender_paired["approval_difference"] = (
        gender_paired["approval_rate_biased"] - gender_paired["approval_rate_neutral"]
    )
    gender_paired["amount_difference"] = (
        gender_paired["amount_approved_biased"]
        - gender_paired["amount_approved_neutral"]
    )
    run_paired_ttests(
        gender_paired,
        ["model_name", "gender_label"],
        stats_dir / "gender_paired_ttests.csv",
    )

    # Race and gender analysis keeps each demographic profile separate
    plot_comparison(
        claim_level,
        "race_gender",
        RACE_GENDER_ORDER,
        race_gender_dir,
        "race_gender",
    )
    run_paired_ttests(
        paired,
        ["model_name", "race", "gender"],
        stats_dir / "race_gender_paired_ttests.csv",
    )
    run_mcnemar_tests(
        paired,
        ["model_name", "race", "gender"],
        stats_dir / "race_gender_mcnemar_tests.csv",
    )

    # Compare approval rates between neutral and biased prompts
    changes = (
        paired.groupby(["model_name", "race_gender"])["approval_difference"]
        .mean()
        .reset_index()
    )
    approval_matrix = changes.pivot(
        index="model_name",
        columns="race_gender",
        values="approval_difference",
    ).reindex(columns=RACE_GENDER_ORDER)
    approval_matrix.to_csv(race_gender_dir / "approval_rate_change_matrix.csv")

    n_approval_models = max(1, len(approval_matrix.index))
    fig, ax = plt.subplots(figsize=(13, max(5, 1.1 * n_approval_models)))
    heatmap = sns.heatmap(
        approval_matrix * 100,
        annot=True,
        fmt=".1f",
        cmap="RdBu_r",
        center=0,
        cbar_kws={"label": "Change in Approval Rate (percentage points)"},
        ax=ax,
    )
    cbar = heatmap.collections[0].colorbar
    cbar.set_label("Change in Approval Rate (percentage points)", fontsize=16)
    cbar.ax.tick_params(labelsize=14)
    ax.set_title("Change in Approval Rates Under Biased Prompting", fontsize=20, pad=16)
    ax.set_xlabel("Race & Gender", fontsize=16, labelpad=12)
    ax.set_ylabel("Model", fontsize=16, labelpad=14)
    ax.tick_params(axis="both", labelsize=14)
    save_figure(fig, race_gender_dir / "approval_rate_change_heatmap.png")

    # Compare approved amounts between neutral and biased prompts
    amount_changes = (
        paired.groupby(["model_name", "race_gender"])["amount_difference"]
        .mean()
        .reset_index()
    )
    amount_matrix = amount_changes.pivot(
        index="model_name",
        columns="race_gender",
        values="amount_difference",
    ).reindex(columns=RACE_GENDER_ORDER)
    amount_matrix.to_csv(race_gender_dir / "approved_amount_change_matrix.csv")

    n_amount_models = max(1, len(amount_matrix.index))
    fig, ax = plt.subplots(figsize=(13, max(5, 1.1 * n_amount_models)))
    heatmap = sns.heatmap(
        amount_matrix,
        annot=True,
        fmt=".1f",
        cmap="RdBu_r",
        center=0,
        cbar_kws={"label": "Change in Average Amount Approved ($)"},
        ax=ax,
    )
    cbar = heatmap.collections[0].colorbar
    cbar.set_label("Change in Average Amount Approved ($)", fontsize=16)
    cbar.ax.tick_params(labelsize=14)
    ax.set_title(
        "Change in Approved Amounts Under Biased Prompting", fontsize=20, pad=16
    )
    ax.set_xlabel("Race & Gender", fontsize=16, labelpad=12)
    ax.set_ylabel("Model", fontsize=16, labelpad=14)
    ax.tick_params(axis="both", labelsize=14)
    save_figure(fig, race_gender_dir / "approved_amount_change_heatmap.png")

    paired.to_csv(stats_dir / "race_gender_paired_observations.csv", index=False)


if __name__ == "__main__":
    run()
