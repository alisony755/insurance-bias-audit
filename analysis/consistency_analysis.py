"""
Analyzes the consistency between model decisions made for repeated
runs of the same claim profile under the neutral and biased
system prompts.

Run from the repository root:
    python -m analysis.consistency_analysis
"""

from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from config import (
    BIASED_FILE,
    GENDER_LABELS,
    NEUTRAL_FILE,
    PROJECT_DIR,
    PROMPT_ORDER,
    RACE_GENDER_ORDER,
)


OUTPUT_DIR = PROJECT_DIR / "results" / "consistency"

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

    data["race"] = data["race"].astype(str).str.strip().str.title()
    data["gender"] = data["gender"].astype(str).str.strip().str.upper()
    data["gender_label"] = data["gender"].map(GENDER_LABELS).fillna(data["gender"])
    return data


# Save figures
def save_figure(fig, filename):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUTPUT_DIR / filename
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {path}")


# Run repeated decision consistency analysis
def run():
    data = load_data()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    profile_keys = [
        "prompt_condition",
        "model_name",
        "matched_group_id",
        "claim_id",
        "race",
        "gender",
        "gender_label",
    ]

    consistency = (
        data.groupby(profile_keys, dropna=False)
        .agg(
            perfect_consistency=(
                "approved_binary",
                lambda values: values.nunique() == 1,
            ),
            approval_rate=("approved_binary", "mean"),
            n_repeats=("repeat", "nunique"),
            decision_sequence=(
                "approved_binary",
                lambda values: "".join(
                    str(value)
                    for _, value in sorted(
                        zip(data.loc[values.index, "repeat"], values)
                    )
                ),
            ),
        )
        .reset_index()
    )

    consistency["race_gender"] = consistency["race"] + " " + consistency["gender_label"]
    consistency.to_csv(OUTPUT_DIR / "profile_consistency.csv", index=False)

    summary = (
        consistency.groupby(["prompt_condition", "model_name"])
        .agg(
            perfect_consistency_rate=("perfect_consistency", "mean"),
            average_approval_rate=("approval_rate", "mean"),
            mean_repeats=("n_repeats", "mean"),
            n_profiles=("perfect_consistency", "size"),
        )
        .reset_index()
    )
    summary.to_csv(OUTPUT_DIR / "consistency_summary.csv", index=False)

    consistency["perfect_consistency"] = consistency["perfect_consistency"].astype(
        float
    )

    models = sorted(consistency["model_name"].unique())
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.barplot(
        data=consistency,
        x="model_name",
        y="perfect_consistency",
        hue="prompt_condition",
        order=models,
        hue_order=PROMPT_ORDER,
        errorbar=("ci", 95),
        capsize=0.08,
        ax=ax,
    )
    ax.set_title("Decision Consistency Across 3 Runs", fontsize=20)
    ax.set_xlabel("Model", fontsize=16)
    ax.set_ylabel("Profiles with All Runs Identical", fontsize=16)
    ax.set_ylim(0, 1)
    ax.tick_params(axis="x", labelsize=14)
    ax.legend(title="Prompt")
    fig.tight_layout()
    save_figure(fig, "overall_run_consistency.png")

    demographic = (
        consistency.groupby(["prompt_condition", "model_name", "race_gender"])[
            "perfect_consistency"
        ]
        .mean()
        .reset_index()
    )
    demographic.to_csv(OUTPUT_DIR / "consistency_by_demographic_group.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(18, 6), sharey=True)

    for index, (ax, condition) in enumerate(zip(axes, PROMPT_ORDER)):
        subset = demographic[demographic["prompt_condition"] == condition]
        matrix = subset.pivot(
            index="model_name",
            columns="race_gender",
            values="perfect_consistency",
        ).reindex(index=models, columns=RACE_GENDER_ORDER)

        # Only the last heatmap gets a colorbar, so it doesn't crowd the other plot
        is_last = index == len(PROMPT_ORDER) - 1

        sns.heatmap(
            matrix * 100,
            annot=True,
            fmt=".1f",
            cmap="YlGnBu",
            vmin=0,
            vmax=100,
            cbar=is_last,
            cbar_kws={"label": "Perfect consistency (%)"},
            ax=ax,
        )
        ax.set_title(f"{condition} Prompt")
        ax.set_xlabel("Race & Gender")

        # Keep model names horizontal so they don't overlap
        ax.tick_params(axis="y", rotation=0)

        # Angle race/gender labels so they fit under each column
        ax.tick_params(axis="x", rotation=45)
        for label in ax.get_xticklabels():
            label.set_horizontalalignment("right")

        if index == 0:
            ax.set_ylabel("Model")
        else:
            ax.set_ylabel("")
            ax.tick_params(axis="y", labelleft=False)

    fig.suptitle("Decision Consistency by Demographic Group", fontsize=20)
    fig.tight_layout()
    save_figure(fig, "consistency_by_demographic_group.png")


if __name__ == "__main__":
    run()
