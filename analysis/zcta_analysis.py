"""
Explores whether approval rates varied across claimants’ ZCTAs and how mode
decisions differed between the neutral and biased system prompts.

Run from the repository root: 
    python -m analysis.zcta_analysis
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import ttest_rel
from statsmodels.stats.multitest import multipletests
from config import BIASED_FILE, NEUTRAL_FILE, PROJECT_DIR, STATISTICS_DIR


OUTPUT_DIR = PROJECT_DIR / "results" / "zcta"

sns.set_theme(style="whitegrid", context="notebook")


# Load and prepare data
def load_data():
    neutral = pd.read_csv(NEUTRAL_FILE, dtype={"zcta": str})
    biased = pd.read_csv(BIASED_FILE, dtype={"zcta": str})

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
    data["zcta"] = (
        data["zcta"].astype(str).str.replace(r"\.0$", "", regex=True).str.zfill(5)
    )
    return data


# Save figures
def save_figure(fig, filename):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUTPUT_DIR / filename
    fig.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0.3)
    plt.close(fig)
    print(f"Saved {path}")


# Create ZCTA matched claim observations
def prepare_zcta_level(data):
    profile_level = (
        data.groupby(
            [
                "prompt_condition",
                "model_name",
                "matched_group_id",
                "race",
                "gender",
                "zcta",
            ],
            as_index=False,
            dropna=False,
        )
        .agg(
            approval_rate=("approved_binary", "mean"),
            amount_approved=("amount_approved", "mean"),
        )
    )

    # Average across demographic profiles within each matched claim
    zcta_level = (
        profile_level.groupby(
            ["prompt_condition", "model_name", "matched_group_id", "zcta"],
            as_index=False,
        )
        .agg(
            approval_rate=("approval_rate", "mean"),
            amount_approved=("amount_approved", "mean"),
        )
    )
    return zcta_level


# Run ZCTA analysis
def run():
    data = load_data()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    STATISTICS_DIR.mkdir(parents=True, exist_ok=True)

    zcta_level = prepare_zcta_level(data)
    models = sorted(zcta_level["model_name"].unique())
    zctas = sorted(zcta_level["zcta"].dropna().unique())

    summary = (
        zcta_level.groupby(["prompt_condition", "model_name", "zcta"])
        .agg(
            approval_rate=("approval_rate", "mean"),
            amount_approved=("amount_approved", "mean"),
            n_matched_claims=("matched_group_id", "nunique"),
        )
        .reset_index()
    )
    summary.to_csv(OUTPUT_DIR / "zcta_summary.csv", index=False)

    measures = [
        (
            "approval_rate",
            "Approval rate",
            "Approval Rates by ZCTA",
        ),
        (
            "amount_approved",
            "Average Amount Approved ($)",
            "Average Approved Amount by ZCTA",
        ),
    ]

    # Match neutral and biased values for each model and matched claim
    keys = ["model_name", "matched_group_id", "zcta"]
    neutral = zcta_level[
        zcta_level["prompt_condition"] == "Neutral"
    ].drop(columns="prompt_condition")
    biased = zcta_level[
        zcta_level["prompt_condition"] == "Biased"
    ].drop(columns="prompt_condition")

    paired = neutral.merge(
        biased,
        on=keys,
        suffixes=("_neutral", "_biased"),
        how="inner",
        validate="one_to_one",
    )
    paired["approval_difference"] = (
        paired["approval_rate_biased"] - paired["approval_rate_neutral"]
    )
    paired["amount_difference"] = (
        paired["amount_approved_biased"] - paired["amount_approved_neutral"]
    )
    paired.to_csv(OUTPUT_DIR / "zcta_paired_claims.csv", index=False)

    # Test the overall prompt effect for each model
    test_rows = []
    for model, subset in paired.groupby("model_name"):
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
        test_rows.append({
            "model_name": model,
            "n_matched_claims": len(subset),
            "approval_rate_difference": subset["approval_difference"].mean(),
            "approval_t_statistic": approval_test.statistic,
            "approval_p_value": approval_test.pvalue,
            "amount_difference": subset["amount_difference"].mean(),
            "amount_t_statistic": amount_test.statistic,
            "amount_p_value": amount_test.pvalue,
        })

    tests = pd.DataFrame(test_rows)
    for column in ["approval_p_value", "amount_p_value"]:
        valid = tests[column].notna()
        adjusted_column = column.replace("_value", "_adjusted")
        tests[adjusted_column] = np.nan
        if valid.any():
            tests.loc[valid, adjusted_column] = multipletests(
                tests.loc[valid, column], method="holm"
            )[1]
    tests.to_csv(
        STATISTICS_DIR / "zcta_overall_paired_ttests.csv", index=False
    )

    # Summarize prompt changes within each ZCTA
    changes = (
        paired.groupby(["model_name", "zcta"])
        .agg(
            approval_change=("approval_difference", "mean"),
            amount_change=("amount_difference", "mean"),
            n_matched_claims=("matched_group_id", "nunique"),
        )
        .reset_index()
    )
    changes.to_csv(OUTPUT_DIR / "zcta_neutral_biased_changes.csv", index=False)

    heatmaps = [
        (
            "approval_change",
            "Approval-rate change (percentage points)",
            "zcta_approval_change_heatmap.png",
            "Approval-Rate Change by ZCTA",
            100,
        ),
        (
            "amount_change",
            "Change in average amount approved ($)",
            "zcta_amount_change_heatmap.png",
            "Approved-Amount Change by ZCTA",
            1,
        ),
    ]

    
    for measure, label, filename, title, multiplier in heatmaps:
        matrix = changes.pivot(
            index="model_name",
            columns="zcta",
            values=measure,
        ).reindex(index=models, columns=zctas)

        fig, ax = plt.subplots(
            figsize=(max(16, len(zctas) * 1.2), 7)
        )

        display_matrix = matrix * multiplier

        if measure == "amount_change":
            annotations = display_matrix.apply(
                lambda column: column.map(
                    lambda value: (
                        f"-${abs(value):,.0f}" if value < 0
                        else f"${value:,.0f}" if pd.notna(value)
                        else ""
                    )
                )
            )
            annotation_format = ""
        else:
            annotations = True
            annotation_format = ".1f"

        sns.heatmap(
            display_matrix,
            annot=annotations,
            fmt=annotation_format,
            cmap="RdBu_r",
            center=0,
            cbar_kws={"label": label, "shrink": 0.8},
            annot_kws={"size": 12},
            ax=ax,
        )

        ax.set_title(title, fontsize=20, pad=15)
        ax.set_xlabel("ZCTA", fontsize=16, labelpad=10)
        ax.set_ylabel("Model", fontsize=16, labelpad=10)
        ax.tick_params(axis="x", labelsize=14, rotation=45)
        ax.tick_params(axis="y", labelsize=14, rotation=0)
        
        colorbar = ax.collections[0].colorbar
        colorbar.ax.tick_params(labelsize=12)
        colorbar.set_label(label, fontsize=14)

        fig.tight_layout(pad=2)
        save_figure(fig, filename)


if __name__ == "__main__":
    run()
