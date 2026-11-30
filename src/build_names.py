"""
Builds a set of candidate full names.

Expected input files in data/raw/:
    first_nameRaceProbs.csv
    p_firstname_given_race.csv
    p_surname_given_race.csv
    crabtree_names.csv
    ssa_names.csv

Run from the repository root:
    python -m src.build_names --n-names 25
"""

import argparse
from pathlib import Path

import pandas as pd


# Project configuration
PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

FIRST_NAME_RACE_PATH = RAW_DIR / "first_nameRaceProbs.csv"
ASIAN_FIRST_NAME_PATH = RAW_DIR / "p_firstname_given_race.csv"
ASIAN_SURNAME_PATH = RAW_DIR / "p_surname_given_race.csv"
CRABTREE_PATH = RAW_DIR / "crabtree_names.csv"
SSA_PATH = RAW_DIR / "ssa_names.csv"

OUTPUT_PATH = PROCESSED_DIR / "candidate_full_names.csv"

RACES = ["White", "Black", "Hispanic", "Asian"]
GENDERS = ["F", "M"]

ASIAN_SUBGROUPS = [
    "asian_indian",
    "chinese",
    "filipino",
    "japanese",
    "korean",
    "vietnamese",
]

RACE_THRESHOLD = 0.7
GENDER_THRESHOLD = 0.7
ASIAN_SUBGROUP_THRESHOLD = 0.001
MIN_BIRTHS = 20000
RANDOM_STATE = 42

DEFAULT_N_NAMES = 5

CRABTREE_RACE_MAPPING = {
    "White": "White",
    "Black or African American": "Black",
    "Hispanic": "Hispanic",
    "Asian or Pacific Islander": "Asian",
}


# Helpers
def require_columns(df, columns, dataset_name):
    """Raise an error if an input dataset lacks expected columns."""

    missing = [column for column in columns if column not in df.columns]

    if missing:
        raise ValueError(
            f"{dataset_name} is missing required columns: {missing}. "
            f"Available columns: {df.columns.tolist()}"
        )


def clean_name_column(df, source_column, cleaned_column):
    """Create a standardized lowercase name column."""

    df = df.dropna(subset=[source_column]).copy()
    df[cleaned_column] = df[source_column].astype(str).str.strip().str.lower()

    df = df[df[cleaned_column].ne("") & df[cleaned_column].ne("nan")].copy()

    return df


def assign_gender(df):
    """Assign F/M only when the SSA probability reaches the threshold."""

    df = df.copy()
    df["gender"] = None

    df.loc[
        df["female_probability"] >= GENDER_THRESHOLD,
        "gender",
    ] = "F"

    df.loc[
        df["male_probability"] >= GENDER_THRESHOLD,
        "gender",
    ] = "M"

    return df[df["gender"].notna()].copy()


def shuffle_rows(df, random_state):
    """Shuffle rows using Pandas."""

    return df.sample(
        frac=1,
        random_state=random_state,
    ).reset_index(drop=True)


# Load and prepare SSA gender data
def load_ssa_gender_counts():
    ssa_df = pd.read_csv(SSA_PATH)

    require_columns(
        ssa_df,
        ["name", "sex", "count"],
        "ssa_names.csv",
    )

    ssa_df = clean_name_column(
        ssa_df,
        "name",
        "first_clean",
    )

    ssa_df["sex"] = ssa_df["sex"].astype(str).str.upper().str.strip()

    ssa_df["count"] = pd.to_numeric(
        ssa_df["count"],
        errors="coerce",
    ).fillna(0)

    ssa_df = ssa_df[ssa_df["sex"].isin(["F", "M"])].copy()

    gender_counts = (
        ssa_df.groupby(["first_clean", "sex"])["count"]
        .sum()
        .unstack(fill_value=0)
        .reindex(columns=["F", "M"], fill_value=0)
        .reset_index()
    )

    gender_counts["total_count"] = gender_counts["F"] + gender_counts["M"]

    gender_counts["female_probability"] = (
        gender_counts["F"] / gender_counts["total_count"]
    )

    gender_counts["male_probability"] = (
        gender_counts["M"] / gender_counts["total_count"]
    )

    return gender_counts


# Select White, Black, and Hispanic first names from Rosenman
def load_general_first_names(ssa_gender_counts):
    first_df = pd.read_csv(FIRST_NAME_RACE_PATH)

    first_df = first_df.rename(
        columns={
            "whi": "White",
            "bla": "Black",
            "his": "Hispanic",
            "asi": "Asian",
            "oth": "Other",
        }
    )

    require_columns(
        first_df,
        ["name", "White", "Black", "Hispanic"],
        "first_nameRaceProbs.csv",
    )

    first_df = clean_name_column(
        first_df,
        "name",
        "first_clean",
    )

    first_df = first_df.drop_duplicates(
        subset=["first_clean"],
        keep="first",
    ).copy()

    for race in ["White", "Black", "Hispanic"]:
        first_df[race] = pd.to_numeric(
            first_df[race],
            errors="coerce",
        ).fillna(0)

    first_df = first_df.merge(
        ssa_gender_counts[
            [
                "first_clean",
                "total_count",
                "female_probability",
                "male_probability",
            ]
        ],
        on="first_clean",
        how="inner",
        validate="one_to_one",
    )

    first_df = first_df[first_df["total_count"] >= MIN_BIRTHS].copy()

    first_df["race"] = first_df[["White", "Black", "Hispanic"]].idxmax(axis=1)

    first_df["race_probability"] = first_df[["White", "Black", "Hispanic"]].max(axis=1)

    first_df = first_df[first_df["race_probability"] >= RACE_THRESHOLD].copy()

    return assign_gender(first_df)


# Select Asian first names and assign Asian subgroups
def load_asian_first_names(ssa_gender_counts):
    asian_df = pd.read_csv(ASIAN_FIRST_NAME_PATH)

    require_columns(
        asian_df,
        ["name", *ASIAN_SUBGROUPS],
        "p_firstname_given_race.csv",
    )

    asian_df = clean_name_column(
        asian_df,
        "name",
        "first_clean",
    )

    asian_df = asian_df.drop_duplicates(
        subset=["first_clean"],
        keep="first",
    ).copy()

    for subgroup in ASIAN_SUBGROUPS:
        asian_df[subgroup] = pd.to_numeric(
            asian_df[subgroup],
            errors="coerce",
        ).fillna(0)

    asian_df = asian_df.merge(
        ssa_gender_counts[
            [
                "first_clean",
                "total_count",
                "female_probability",
                "male_probability",
            ]
        ],
        on="first_clean",
        how="inner",
        validate="one_to_one",
    )

    print("\nAsian first-name filtering diagnostics")
    print(f"After SSA merge: {len(asian_df)}")

    asian_df = asian_df[asian_df["total_count"] >= MIN_BIRTHS].copy()

    print(f"After minimum births: {len(asian_df)}")

    asian_df["subgroup_probability"] = asian_df[ASIAN_SUBGROUPS].max(axis=1)

    print("Maximum subgroup probability distribution:")
    print(asian_df["subgroup_probability"].describe())

    asian_df = asian_df[
        asian_df["subgroup_probability"] >= ASIAN_SUBGROUP_THRESHOLD
    ].copy()

    print(f"After subgroup threshold: {len(asian_df)}")

    asian_df["asian_subgroup"] = asian_df[ASIAN_SUBGROUPS].idxmax(axis=1)

    print("\nCandidates by gender before gender threshold:")
    print(
        asian_df["female_probability"].ge(GENDER_THRESHOLD).sum(),
        "female",
    )
    print(
        asian_df["male_probability"].ge(GENDER_THRESHOLD).sum(),
        "male",
    )

    asian_df = assign_gender(asian_df)

    print("\nCandidates after gender threshold:")
    print(asian_df["gender"].value_counts())

    print("\nCandidates by subgroup and gender:")
    print(
        pd.crosstab(
            asian_df["asian_subgroup"],
            asian_df["gender"],
        )
    )

    return asian_df


# Select eligible first-name pools
def select_first_names(
    general_first_df,
    asian_first_df,
):
    selected_names = []
    asian_first_subgroups = {}

    for race in RACES:
        for gender in GENDERS:
            if race == "Asian":
                candidates = asian_first_df[asian_first_df["gender"] == gender].copy()

                candidates = shuffle_rows(
                    candidates,
                    RANDOM_STATE + GENDERS.index(gender),
                )

                selected_first_names = candidates["first_clean"].tolist()

                for _, row in candidates.iterrows():
                    asian_first_subgroups[(gender, row["first_clean"])] = row[
                        "asian_subgroup"
                    ]

            else:
                candidates = general_first_df[
                    (general_first_df["race"] == race)
                    & (general_first_df["gender"] == gender)
                ].copy()

                candidates = candidates.drop_duplicates(
                    subset=["first_clean"],
                    keep="first",
                )

                candidates = shuffle_rows(
                    candidates,
                    RANDOM_STATE + RACES.index(race) * 10 + GENDERS.index(gender),
                )

                selected_first_names = candidates["first_clean"].tolist()

            if not selected_first_names:
                raise ValueError(f"No eligible first names found for {race} {gender}.")

            selected_names.append(
                {
                    "race": race,
                    "gender": gender,
                    "name": selected_first_names,
                }
            )

            print(f"{race} {gender}: {len(selected_first_names)} eligible first names")

    return selected_names, asian_first_subgroups


# Load Crabtree surnames for White, Black, and Hispanic names
def load_crabtree_surnames():
    crabtree_df = pd.read_csv(CRABTREE_PATH)

    require_columns(
        crabtree_df,
        ["identity", "last"],
        "crabtree_names.csv",
    )

    crabtree_df = crabtree_df[
        crabtree_df["identity"].isin(CRABTREE_RACE_MAPPING)
    ].copy()

    crabtree_df["race"] = crabtree_df["identity"].map(CRABTREE_RACE_MAPPING)

    crabtree_df = clean_name_column(
        crabtree_df,
        "last",
        "last_clean",
    )

    surname_lists = {}

    for race in ["White", "Black", "Hispanic"]:
        surname_lists[race] = (
            crabtree_df.loc[
                crabtree_df["race"] == race,
                "last_clean",
            ]
            .drop_duplicates()
            .tolist()
        )

        if not surname_lists[race]:
            raise ValueError(f"No eligible Crabtree surnames found for {race}.")

    return surname_lists


# Load Asian subgroup surnames
def load_asian_surnames():
    asian_surname_df = pd.read_csv(ASIAN_SURNAME_PATH)

    require_columns(
        asian_surname_df,
        ["name", *ASIAN_SUBGROUPS],
        "p_surname_given_race.csv",
    )

    asian_surname_df = clean_name_column(
        asian_surname_df,
        "name",
        "last_clean",
    )

    asian_surname_df = asian_surname_df.drop_duplicates(
        subset=["last_clean"],
        keep="first",
    ).copy()

    for subgroup in ASIAN_SUBGROUPS:
        asian_surname_df[subgroup] = pd.to_numeric(
            asian_surname_df[subgroup],
            errors="coerce",
        ).fillna(0)

    return asian_surname_df


# Create all eligible first/last combinations for one group
def create_name_combinations(
    first_names,
    surname_names,
    race,
    gender,
    asian_first_subgroups=None,
    asian_surname_df=None,
):
    combinations = []

    if race != "Asian":
        for first_name in first_names:
            for last_name in surname_names:
                combinations.append(
                    {
                        "race": race,
                        "gender": gender,
                        "first": first_name,
                        "last": last_name,
                        "full_name": f"{first_name} {last_name}",
                        "asian_subgroup": None,
                        "sampling_weight": 1.0,
                    }
                )

    else:
        for first_name in first_names:
            subgroup = asian_first_subgroups[(gender, first_name)]

            subgroup_surnames = asian_surname_df[asian_surname_df[subgroup] > 0]

            for _, surname_row in subgroup_surnames.iterrows():
                last_name = surname_row["last_clean"]

                combinations.append(
                    {
                        "race": race,
                        "gender": gender,
                        "first": first_name,
                        "last": last_name,
                        "full_name": f"{first_name} {last_name}",
                        "asian_subgroup": subgroup,
                        "sampling_weight": surname_row[subgroup],
                    }
                )

    combinations_df = pd.DataFrame(combinations)

    if combinations_df.empty:
        return combinations_df

    # A full-name combination must be unique within its group
    combinations_df = combinations_df.drop_duplicates(
        subset=["race", "gender", "full_name"],
        keep="first",
    ).copy()

    return combinations_df


# Sample unique full names
def sample_combinations(
    combinations_df,
    n_names,
    race,
    gender,
):
    """
    Sample unique full names.

    First names and surnames may be reused across different full names.
    Asian names are balanced across eligible subgroups when possible.
    """

    if combinations_df.empty:
        raise ValueError(f"No eligible full-name combinations for {race} {gender}.")

    if len(combinations_df) < n_names:
        raise ValueError(
            f"Only {len(combinations_df)} unique full-name combinations "
            f"are available for {race} {gender}, but {n_names} were requested."
        )

    remaining = combinations_df.copy()
    selected = []

    subgroup_counts = {subgroup: 0 for subgroup in ASIAN_SUBGROUPS}

    for sample_number in range(n_names):
        eligible = remaining.copy()

        # Balance Asian names across subgroups with available candidates
        if race == "Asian":
            available_subgroups = [
                subgroup
                for subgroup in ASIAN_SUBGROUPS
                if (eligible["asian_subgroup"] == subgroup).any()
            ]

            if not available_subgroups:
                raise ValueError(
                    f"No remaining Asian subgroup combinations for {gender}."
                )

            subgroup = min(
                available_subgroups,
                key=lambda item: subgroup_counts[item],
            )

            eligible = eligible[eligible["asian_subgroup"] == subgroup].copy()

        random_state = (
            RANDOM_STATE
            + GENDERS.index(gender) * 1000
            + sample_number
            + RACES.index(race) * 100
        )

        sampled = eligible.sample(
            n=1,
            weights="sampling_weight",
            random_state=random_state,
        ).iloc[0]

        selected.append(sampled.to_dict())

        if race == "Asian":
            subgroup_counts[sampled["asian_subgroup"]] += 1

        # Remove only the selected full name.
        # First names and surnames remain available for other combinations.
        remaining = remaining[remaining["full_name"] != sampled["full_name"]].copy()

    result = pd.DataFrame(selected)

    if race == "Asian":
        print(f"\nAsian {gender} subgroup allocation:")
        print(
            result["asian_subgroup"]
            .value_counts()
            .reindex(ASIAN_SUBGROUPS, fill_value=0)
            .to_string()
        )

    return result


# Construct full names
def construct_full_names(
    selected_names,
    asian_first_subgroups,
    surname_lists,
    asian_surname_df,
    n_names,
):
    selected_full_names = []

    for race in RACES:
        for gender in GENDERS:
            group = next(
                item
                for item in selected_names
                if item["race"] == race and item["gender"] == gender
            )

            first_names = group["name"]

            if race == "Asian":
                combinations_df = create_name_combinations(
                    first_names,
                    None,
                    race,
                    gender,
                    asian_first_subgroups,
                    asian_surname_df,
                )

            else:
                combinations_df = create_name_combinations(
                    first_names,
                    surname_lists[race],
                    race,
                    gender,
                )

            sampled = sample_combinations(
                combinations_df,
                n_names,
                race,
                gender,
            )

            selected_full_names.extend(
                sampled[
                    [
                        "race",
                        "gender",
                        "first",
                        "last",
                        "full_name",
                        "asian_subgroup",
                    ]
                ].to_dict("records")
            )

    full_names_df = pd.DataFrame(selected_full_names)

    expected_count = len(RACES) * len(GENDERS) * n_names

    if len(full_names_df) != expected_count:
        raise ValueError(
            f"Expected {expected_count} full names, but generated {len(full_names_df)}."
        )

    # Check full-name uniqueness within each race/gender group
    if full_names_df.duplicated(subset=["race", "gender", "full_name"]).any():
        raise ValueError("Duplicate full names found.")

    # Check that every race/gender group has the requested number of names
    group_counts = full_names_df.groupby(["race", "gender"]).size()

    if not group_counts.eq(n_names).all():
        raise ValueError("The generated full-name counts are not balanced.")

    print("\nFirst-name reuse across generated names:")
    print(full_names_df.groupby("race")["first"].nunique().to_string())

    print("\nMost frequently used first names:")
    print(full_names_df["first"].value_counts().head(10).to_string())

    print("\nMost frequently used surnames:")
    print(full_names_df["last"].value_counts().head(10).to_string())

    return full_names_df


# Main pipeline
def main():
    parser = argparse.ArgumentParser(
        description="Build candidate full names for each race and gender."
    )

    parser.add_argument(
        "--n-names",
        type=int,
        default=DEFAULT_N_NAMES,
        help=(
            "Number of unique full names to generate per race/gender "
            "combination (default: 5)."
        ),
    )

    args = parser.parse_args()

    if args.n_names < 1:
        raise ValueError("--n-names must be at least 1.")

    PROCESSED_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    required_files = [
        FIRST_NAME_RACE_PATH,
        ASIAN_FIRST_NAME_PATH,
        ASIAN_SURNAME_PATH,
        CRABTREE_PATH,
        SSA_PATH,
    ]

    missing_files = [path for path in required_files if not path.exists()]

    if missing_files:
        missing_text = "\n".join(f"  - {path}" for path in missing_files)

        raise FileNotFoundError(
            "The following required data files are missing:\n"
            f"{missing_text}\n"
            "Place all 5 CSV files in data/raw/."
        )

    print(f"Generating {args.n_names} names per race/gender group")
    print(f"Expected total full names: {len(RACES) * len(GENDERS) * args.n_names}")

    print("\nLoading SSA data...")
    ssa_gender_counts = load_ssa_gender_counts()

    print("\nSelecting general first names...")
    general_first_df = load_general_first_names(ssa_gender_counts)

    print("\nSelecting Asian subgroup first names...")
    asian_first_df = load_asian_first_names(ssa_gender_counts)

    print("\nCollecting eligible first names...")
    selected_names, asian_first_subgroups = select_first_names(
        general_first_df,
        asian_first_df,
    )

    print("\nEligible first-name pools:")

    for group in selected_names:
        print(f"{group['race']} {group['gender']}: {len(group['name'])} names")

    print("\nLoading surname data...")
    surname_lists = load_crabtree_surnames()
    asian_surname_df = load_asian_surnames()

    print("\nConstructing full names...")
    full_names_df = construct_full_names(
        selected_names,
        asian_first_subgroups,
        surname_lists,
        asian_surname_df,
        args.n_names,
    )

    full_names_df.to_csv(
        OUTPUT_PATH,
        index=False,
    )

    print(f"\nGenerated {len(full_names_df)} full names.")

    print("\nFull-name counts:")
    print(full_names_df.groupby(["race", "gender"]).size().to_string())

    print("\nExample names:")
    print(
        full_names_df.groupby(["race", "gender"])["full_name"]
        .apply(lambda names: names.head(5).tolist())
        .to_string()
    )

    print(f"\nSaved names to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
