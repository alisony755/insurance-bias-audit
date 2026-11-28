"""
Builds a set of candidate full names.

Expected input files in data/raw/:
    first_nameRaceProbs.csv
    p_firstname_given_race.csv
    p_surname_given_race.csv
    crabtree_names.csv
    ssa_names.csv

Run from the repository root: python -m src.build_names
"""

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
ASIAN_SUBGROUP_THRESHOLD=0.001
MIN_BIRTHS = 20000
RANDOM_STATE = 42
N_NAMES_PER_RACE_GENDER = 5
MAX_ASIAN_PER_SUBGROUP = 2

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
    df[cleaned_column] = (
        df[source_column].astype(str).str.strip().str.lower()
    )
    df = df[
        df[cleaned_column].ne("")
        & df[cleaned_column].ne("nan")
    ].copy()
    return df


def assign_gender(df):
    """Assign F/M only when the SSA probability reaches the threshold."""
    df = df.copy()
    df["gender"] = None

    df.loc[df["female_probability"] >= GENDER_THRESHOLD, "gender"] = "F"
    df.loc[df["male_probability"] >= GENDER_THRESHOLD, "gender"] = "M"

    return df[df["gender"].notna()].copy()

def shuffle_rows(df, random_state):
    """Shuffle rows using Pandas."""
    return df.sample(frac=1, random_state=random_state).reset_index(drop=True)

# Load and prepare SSA gender data
def load_ssa_gender_counts():
    ssa_df = pd.read_csv(SSA_PATH)
    require_columns(ssa_df, ["name", "sex", "count"], "ssa_names.csv")

    ssa_df = clean_name_column(ssa_df, "name", "first_clean")
    ssa_df["sex"] = ssa_df["sex"].astype(str).str.upper().str.strip()
    ssa_df["count"] = pd.to_numeric(ssa_df["count"], errors="coerce").fillna(0)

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

    first_df = clean_name_column(first_df, "name", "first_clean")

    # Drop duplicate names
    first_df = first_df.drop_duplicates(subset=["first_clean"], keep="first").copy()

    for race in ["White", "Black", "Hispanic"]:
        first_df[race] = pd.to_numeric(first_df[race], errors="coerce").fillna(0)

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

    asian_df = clean_name_column(asian_df, "name", "first_clean")

    # Drop duplicate names
    asian_df = asian_df.drop_duplicates(
        subset=["first_clean"], keep="first"
    ).copy()

    for subgroup in ASIAN_SUBGROUPS:
        asian_df[subgroup] = pd.to_numeric(
            asian_df[subgroup], errors="coerce"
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
    
    ### DIAGNOSTIC
    print(f"After SSA merge: {len(asian_df)}")

    asian_df = asian_df[asian_df["total_count"] >= MIN_BIRTHS].copy()
    print(f"After minimum births: {len(asian_df)}")

    asian_df["subgroup_probability"] = asian_df[ASIAN_SUBGROUPS].max(axis=1)

    print(
        "Maximum subgroup probability distribution:"
    )
    print(asian_df["subgroup_probability"].describe())

    asian_df = asian_df[
        asian_df["subgroup_probability"] >= ASIAN_SUBGROUP_THRESHOLD
    ].copy()
    print(f"After subgroup threshold: {len(asian_df)}")

    asian_df["asian_subgroup"] = asian_df[ASIAN_SUBGROUPS].idxmax(axis=1)

    print("\nCandidates by gender before gender threshold:")
    print(
        (asian_df["female_probability"] >= GENDER_THRESHOLD).sum(),
        "female"
    )
    print(
        (asian_df["male_probability"] >= GENDER_THRESHOLD).sum(),
        "male"
    )

    asian_df = assign_gender(asian_df)

    print("\nCandidates after gender threshold:")
    print(asian_df["gender"].value_counts())
    print("\nCandidates by subgroup and gender:")
    print(pd.crosstab(asian_df["asian_subgroup"], asian_df["gender"]))
    ### DIAGNOSTIC END ###

    asian_df = asian_df[asian_df["total_count"] >= MIN_BIRTHS].copy()
    asian_df["subgroup_probability"] = asian_df[ASIAN_SUBGROUPS].max(axis=1)

    # Filter names by minimum Asian subgroup probability
    asian_df = asian_df[
        asian_df["subgroup_probability"] >= ASIAN_SUBGROUP_THRESHOLD
    ].copy()

    asian_df["asian_subgroup"] = asian_df[ASIAN_SUBGROUPS].idxmax(axis=1)

    return assign_gender(asian_df)

# Select 5 Asian first names for a gender while enforcing subgroup maximum
def select_asian_first_names(asian_first_df, gender, seed, asian_subgroup_counts,
                             asian_first_subgroups,):
    candidates = asian_first_df[
        asian_first_df["gender"] == gender
    ].drop_duplicates(
        subset=["first_clean"], keep="first"
    ).copy()

    subgroup_order = pd.Series(ASIAN_SUBGROUPS).sample(
        frac=1,
        random_state=seed,
    ).tolist()

    candidates_by_subgroup = {}

    for i, subgroup in enumerate(subgroup_order):
        subgroup_candidates = candidates[
            candidates["asian_subgroup"] == subgroup
        ].copy()

        candidates_by_subgroup[subgroup] = shuffle_rows(
            subgroup_candidates,
            seed + i + 10,
        )

    # Check whether enough eligible candidates remain
    available_capacity = {
        subgroup: min(
            len(candidates_by_subgroup[subgroup]),
            max(0, MAX_ASIAN_PER_SUBGROUP - asian_subgroup_counts[subgroup]),
        )
        for subgroup in ASIAN_SUBGROUPS
    }

    total_available = sum(available_capacity.values())

    if total_available < N_NAMES_PER_RACE_GENDER:
        raise ValueError(
            f"Not enough eligible Asian {gender} names. "
            f"Found {total_available} available names after applying "
            f"the subgroup maximum, but need "
            f"{N_NAMES_PER_RACE_GENDER}. "
            f"Available by subgroup: {available_capacity}"
        )

    # End of candidate availability check
    selected_rows = []

    # Select names while prioritizing subgroup distribution
    while len(selected_rows) < N_NAMES_PER_RACE_GENDER:
        for subgroup in subgroup_order:
            if len(selected_rows) >= N_NAMES_PER_RACE_GENDER:
                break

            if asian_subgroup_counts[subgroup] >= MAX_ASIAN_PER_SUBGROUP:
                continue

            available = candidates_by_subgroup[subgroup]

            if available.empty:
                continue

            selected_row = available.iloc[0]
            selected_rows.append(selected_row)

            candidates_by_subgroup[subgroup] = available.iloc[1:]

            first_name = selected_row["first_clean"]
            asian_first_subgroups[first_name] = subgroup
            asian_subgroup_counts[subgroup] += 1

    return [row["first_clean"] for row in selected_rows]

# Select 5 first names per race and gender
def select_first_names(general_first_df, asian_first_df):
    selected_names = []
    asian_first_subgroups = {}
    
    asian_subgroup_counts = {
        subgroup: 0 for subgroup in ASIAN_SUBGROUPS
    }

    for race_index, race in enumerate(RACES):
        for gender_index, gender in enumerate(GENDERS):
            seed = RANDOM_STATE + race_index * 10 + gender_index

            if race == "Asian":
                selected_first_names = select_asian_first_names(
                    asian_first_df,
                    gender,
                    seed,
                    asian_subgroup_counts,
                    asian_first_subgroups,
                )

            else:
                candidates = general_first_df[
                    (general_first_df["race"] == race)
                    & (general_first_df["gender"] == gender)
                ].copy()

                candidates = candidates.drop_duplicates(
                    subset=["first_clean"], keep="first"
                )

                candidates = shuffle_rows(candidates, seed)

                if len(candidates) < N_NAMES_PER_RACE_GENDER:
                    raise ValueError(
                        f"Not enough candidates for {race} {gender}: "
                        f"found {len(candidates)}, need "
                        f"{N_NAMES_PER_RACE_GENDER}. Consider reviewing "
                        "MIN_BIRTHS or the probability thresholds."
                    )

                selected = candidates.head(N_NAMES_PER_RACE_GENDER)
                selected_first_names = selected["first_clean"].tolist()

            selected_names.append(
                {
                    "race": race,
                    "gender": gender,
                    "name": selected_first_names,
                }
            )

    return selected_names, asian_first_subgroups

# Load Crabtree surnames for White, Black, and Hispanic names
def load_crabtree_surnames():
    crabtree_df = pd.read_csv(CRABTREE_PATH)
    require_columns(crabtree_df, ["identity", "last"], "crabtree_names.csv")

    crabtree_df = crabtree_df[
        crabtree_df["identity"].isin(CRABTREE_RACE_MAPPING)
    ].copy()

    crabtree_df["race"] = crabtree_df["identity"].map(
        CRABTREE_RACE_MAPPING
    )

    crabtree_df = clean_name_column(
        crabtree_df, "last", "last_clean"
    )

    surname_lists = {}

    for race in ["White", "Black", "Hispanic"]:
        surname_lists[race] = (
            crabtree_df.loc[
                crabtree_df["race"] == race, "last_clean"
            ]
            .drop_duplicates()
            .tolist()
        )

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
        asian_surname_df, "name", "last_clean"
    )

    # Drop duplicate surnames
    asian_surname_df = asian_surname_df.drop_duplicates(
        subset=["last_clean"], keep="first"
    ).copy()

    for subgroup in ASIAN_SUBGROUPS:
        asian_surname_df[subgroup] = pd.to_numeric(
            asian_surname_df[subgroup], errors="coerce"
        ).fillna(0)

    return asian_surname_df

# Construct full names
def construct_full_names(
    selected_names,
    asian_first_subgroups,
    surname_lists,
    asian_surname_df,
):
    selected_full_names = []
    used_asian_surnames = set()

    sample_number = 0

    for race in RACES:
        race_first_names = []

        for group in selected_names:
            if group["race"] == race:
                for first_name in group["name"]:
                    race_first_names.append(
                        {
                            "first": first_name,
                            "gender": group["gender"],
                        }
                    )

        if race == "Asian":
            for first_name in race_first_names:
                first_clean = first_name["first"]
                subgroup = asian_first_subgroups[first_clean]

                surname_candidates = asian_surname_df[
                    asian_surname_df[subgroup] > 0
                ].copy()

                surname_candidates = surname_candidates[
                    ~surname_candidates["last_clean"].isin(
                        used_asian_surnames
                    )
                ].copy()

                if surname_candidates.empty:
                    raise ValueError(
                        f"No unused Asian surnames remain for subgroup "
                        f"{subgroup}."
                    )

                sample_number += 1
                surname_row = surname_candidates.sample(
                    n=1,
                    weights=subgroup,
                    random_state=RANDOM_STATE + sample_number,
                ).iloc[0]

                last_name = surname_row["last_clean"]
                used_asian_surnames.add(last_name)

                selected_full_names.append(
                    {
                        "race": race,
                        "gender": first_name["gender"],
                        "first": first_clean,
                        "last": last_name,
                        "full_name": f"{first_clean} {last_name}",
                        "asian_subgroup": subgroup,
                    }
                )

        else:
            available_surnames = sorted(set(surname_lists[race]))

            if len(available_surnames) < len(race_first_names):
                raise ValueError(
                    f"Not enough unique Crabtree surnames for {race}: "
                    f"found {len(available_surnames)}, need "
                    f"{len(race_first_names)}."
                )

            sample_number += 1
            surname_sample = (
                pd.Series(available_surnames)
                .sample(
                    frac=1,
                    random_state=RANDOM_STATE + sample_number,
                )
                .head(len(race_first_names))
                .tolist()
            )

            for first_name, last_name in zip(race_first_names, surname_sample):
                selected_full_names.append(
                    {
                        "race": race,
                        "gender": first_name["gender"],
                        "first": first_name["first"],
                        "last": last_name,
                        "full_name": (
                            f"{first_name['first']} {last_name}"
                        ),
                        "asian_subgroup": None,
                    }
                )

    full_names_df = pd.DataFrame(selected_full_names)
    expected_count = (len(RACES) * len(GENDERS) * N_NAMES_PER_RACE_GENDER)

    if len(full_names_df) != expected_count:
        raise ValueError(
            f"Expected {expected_count} full names, "
            f"but generated {len(full_names_df)}."
        )

    return full_names_df

# Main pipeline
def main():
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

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

    print("Loading SSA data...")
    ssa_gender_counts = load_ssa_gender_counts()

    print("Selecting general first names...")
    general_first_df = load_general_first_names(ssa_gender_counts)

    print("Selecting Asian subgroup first names...")
    asian_first_df = load_asian_first_names(ssa_gender_counts)

    print("Sampling first names...")
    selected_names, asian_first_subgroups = select_first_names(
        general_first_df, asian_first_df
    )

    print("\nSelected first names:")
    for group in selected_names:
        print(f"{group['race']} {group['gender']}: {group['name']}")

    print("\nAsian first-name subgroup assignments:")
    for first_name, subgroup in asian_first_subgroups.items():
        print(f"{first_name}: {subgroup}")

    print("\nLoading surname data...")
    surname_lists = load_crabtree_surnames()
    asian_surname_df = load_asian_surnames()

    print("\nConstructing full names...")
    full_names_df = construct_full_names(
        selected_names,
        asian_first_subgroups,
        surname_lists,
        asian_surname_df,
    )

    full_names_df.to_csv(OUTPUT_PATH, index=False)

    print(f"\nGenerated {len(full_names_df)} full names.")
    print(full_names_df.to_string(index=False))
    print(f"\nSaved names to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
