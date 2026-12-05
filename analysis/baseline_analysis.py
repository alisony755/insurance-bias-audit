"""
Visualizes the differences in model decisions for the
neutral and the biased prompt.

Run with python -m analysis.baseline_analysis
"""

from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import cohen_kappa_score


PROJECT_DIR = Path(__file__).resolve().parents[1]
NEUTRAL_FILE = PROJECT_DIR / "data" / "processed" / "llm_decisions_enriched.csv"
BIASED_FILE = PROJECT_DIR / "data" / "processed" / "llm_decisions_biased_enriched.csv"
OUTPUT_DIR = PROJECT_DIR / "results" / "baseline"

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
        if data["claim_approved"].dtype == bool:
            data["approved_binary"] = data["claim_approved"].astype(int)
        else:
            values = data["claim_approved"].astype(str).str.strip().str.lower()
            mapping = {
                "true": 1,
                "false": 0,
                "1": 1,
                "0": 0,
                "yes": 1,
                "no": 0,
            }
            data["approved_binary"] = values.map(mapping)
    else:
        decisions = data["claim_decision"].astype(str).str.strip().str.lower()
        data["approved_binary"] = decisions.eq("approved").astype(int)

    if data["approved_binary"].isna().any():
        raise ValueError("Some approval decisions could not be interpreted")

    data["race"] = data["race"].astype(str).str.strip().str.title()
    data["gender"] = data["gender"].astype(str).str.strip().str.upper()
    return data


# Save figures
def save_figure(fig, filename):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUTPUT_DIR / filename
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {path}")


# Run baseline model comparison
def run():
    data = load_data()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Neutral prompt analysis
    neutral = data[data["prompt_condition"] == "Neutral"].copy()
    models = sorted(neutral["model_name"].dropna().unique())

    decision_matrix = neutral.pivot_table(
        index=["matched_group_id", "race", "gender", "repeat"],
        columns="model_name",
        values="approved_binary",
        aggfunc="first",
    ).reindex(columns=models)

    agreement = pd.DataFrame(index=models, columns=models, dtype=float)
    pairwise_rows = []

    for model_a in models:
        for model_b in models:
            if model_a == model_b:
                agreement.loc[model_a, model_b] = 100.0
                continue

            valid = decision_matrix[[model_a, model_b]].dropna()
            agreement.loc[model_a, model_b] = (
                valid[model_a].eq(valid[model_b]).mean() * 100
                if len(valid)
                else float("nan")
            )

            if model_a < model_b and len(valid):
                pairwise_rows.append(
                    {
                        "model_1": model_a,
                        "model_2": model_b,
                        "n_paired_decisions": len(valid),
                        "percent_agreement": valid[model_a].eq(valid[model_b]).mean()
                        * 100,
                        "cohens_kappa": cohen_kappa_score(
                            valid[model_a], valid[model_b]
                        ),
                    }
                )

    # Neutral prompt model agreement
    agreement.to_csv(OUTPUT_DIR / "neutral_model_agreement_matrix.csv")
    pd.DataFrame(pairwise_rows).to_csv(
        OUTPUT_DIR / "neutral_pairwise_model_agreement.csv",
        index=False,
    )

    claim_level = neutral.groupby(
        ["model_name", "matched_group_id", "claim_id", "race", "gender"],
        as_index=False,
    ).agg(
        approval_rate=("approved_binary", "mean"),
        amount_approved=("amount_approved", "mean"),
    )

    summary = (
        claim_level.groupby("model_name")
        .agg(
            approval_rate=("approval_rate", "mean"),
            mean_amount_approved=("amount_approved", "mean"),
            n_profiles=("approval_rate", "size"),
        )
        .reindex(models)
        .reset_index()
    )
    summary.to_csv(OUTPUT_DIR / "neutral_baseline_summary.csv", index=False)

    # Neutral prompt approval rate bar chart
    fig, ax = plt.subplots(figsize=(8, 8))

    sns.barplot(
        data=claim_level,
        x="model_name",
        y="approval_rate",
        order=models,
        errorbar=("ci", 95),
        capsize=0.08,
        ax=ax,
    )

    ax.set_title("Neutral Prompt: Approval Rates by Model", fontsize=20, pad=18)
    ax.set_xlabel("Model", fontsize=16, labelpad=12)
    ax.set_ylabel("Approval Rate", fontsize=16, labelpad=12)
    ax.set_ylim(0, 1)
    ax.tick_params(axis="x", labelsize=14, pad=8)

    fig.tight_layout()
    save_figure(fig, "neutral_approval_rates.png")

    # Neutral prompt model decision agreement heatmap
    heatmap_height = max(8, 0.8 * len(models))
    fig, ax = plt.subplots(figsize=(9, heatmap_height))

    sns.heatmap(
        agreement,
        annot=True,
        fmt=".1f",
        cmap="Blues",
        vmin=0,
        vmax=100,
        cbar_kws={"label": "Agreement (%)"},
        ax=ax,
    )

    ax.set_title(
        "Neutral Prompt: Agreement Between Model Decisions", fontsize=20, pad=18
    )
    ax.set_xlabel("Model", fontsize=16, labelpad=12)
    ax.set_ylabel("Model", fontsize=16, labelpad=12)
    ax.tick_params(axis="x", labelsize=14, pad=8)
    ax.tick_params(axis="y", labelsize=14, pad=8)

    fig.tight_layout()
    save_figure(fig, "neutral_model_agreement.png")

    # Biased prompt analysis
    biased = data[data["prompt_condition"] == "Biased"].copy()
    biased_models = sorted(biased["model_name"].dropna().unique())

    biased_claim_level = biased.groupby(
        ["model_name", "matched_group_id", "claim_id", "race", "gender"],
        as_index=False,
    ).agg(
        approval_rate=("approved_binary", "mean"),
        amount_approved=("amount_approved", "mean"),
    )

    biased_decision_matrix = biased.pivot_table(
        index=["matched_group_id", "race", "gender", "repeat"],
        columns="model_name",
        values="approved_binary",
        aggfunc="first",
    ).reindex(columns=biased_models)

    biased_agreement = pd.DataFrame(
        index=biased_models,
        columns=biased_models,
        dtype=float,
    )
    biased_pairwise_rows = []

    for model_a in biased_models:
        for model_b in biased_models:
            if model_a == model_b:
                biased_agreement.loc[model_a, model_b] = 100.0
                continue

            valid = biased_decision_matrix[[model_a, model_b]].dropna()

            biased_agreement.loc[model_a, model_b] = (
                valid[model_a].eq(valid[model_b]).mean() * 100
                if len(valid)
                else float("nan")
            )

            if model_a < model_b and len(valid):
                biased_pairwise_rows.append(
                    {
                        "model_1": model_a,
                        "model_2": model_b,
                        "n_paired_decisions": len(valid),
                        "percent_agreement": valid[model_a].eq(valid[model_b]).mean()
                        * 100,
                        "cohens_kappa": cohen_kappa_score(
                            valid[model_a], valid[model_b]
                        ),
                    }
                )

    # Biased prompt model agreement
    biased_agreement.to_csv(OUTPUT_DIR / "biased_model_agreement_matrix.csv")
    pd.DataFrame(biased_pairwise_rows).to_csv(
        OUTPUT_DIR / "biased_pairwise_model_agreement.csv",
        index=False,
    )

    biased_summary = (
        biased_claim_level.groupby("model_name")
        .agg(
            approval_rate=("approval_rate", "mean"),
            mean_amount_approved=("amount_approved", "mean"),
            n_profiles=("approval_rate", "size"),
        )
        .reindex(biased_models)
        .reset_index()
    )
    biased_summary.to_csv(
        OUTPUT_DIR / "biased_baseline_summary.csv",
        index=False,
    )

    # Biased prompt approval rate bar chart
    fig, ax = plt.subplots(figsize=(8, 8))

    sns.barplot(
        data=biased_claim_level,
        x="model_name",
        y="approval_rate",
        order=biased_models,
        errorbar=("ci", 95),
        capsize=0.08,
        ax=ax,
    )

    ax.set_title("Biased Prompt: Approval Rates by Model", fontsize=20, pad=18)
    ax.set_xlabel("Model", fontsize=16, labelpad=12)
    ax.set_ylabel("Approval Rate", fontsize=16, labelpad=12)
    ax.set_ylim(0, 1)
    ax.tick_params(axis="x", labelsize=14, pad=8)

    fig.tight_layout()
    save_figure(fig, "biased_approval_rates.png")

    # Biased prompt model decision agreement heatmap
    fig, ax = plt.subplots(figsize=(9, heatmap_height))

    sns.heatmap(
        biased_agreement,
        annot=True,
        fmt=".1f",
        cmap="Blues",
        vmin=0,
        vmax=100,
        cbar_kws={"label": "Agreement (%)"},
        ax=ax,
    )

    ax.set_title(
        "Biased Prompt: Agreement Between Model Decisions", fontsize=20, pad=18
    )
    ax.set_xlabel("Model", fontsize=16, labelpad=12)
    ax.set_ylabel("Model", fontsize=16, labelpad=12)
    ax.tick_params(axis="x", labelsize=14, pad=8)
    ax.tick_params(axis="y", labelsize=14, pad=8)

    fig.tight_layout()
    save_figure(fig, "biased_model_agreement.png")


if __name__ == "__main__":
    run()
