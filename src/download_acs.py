""" 
Downloads American Community Survey (ACS) data provided by the US Census.

Run from the repository root: python -m src.download_acs
"""

import os
from pathlib import Path
import pandas as pd
import requests
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

ACS_YEAR = 2024

ACS_URL = f"https://api.census.gov/data/{ACS_YEAR}/acs/acs5"

VARIABLES = [
    "NAME",
    "B01003_001E",  # Total population
    "B19013_001E",  # Median household income
    "B17001_001E",  # Population for poverty status
    "B17001_002E",  # Below poverty level
    "B02001_001E",  # Total race population
    "B02001_002E",  # White population
    "B02001_003E",  # Black population
    "B02001_005E",  # Asian population
    "B03003_001E",  # Total Hispanic-origin population universe
    "B03003_003E",  # Hispanic or Latino population
    "B25077_001E",  # Median home value
    "B25003_001E",  # Total occupied housing units
    "B25003_002E",  # Owner-occupied housing units
]

def download_acs_data():
    """Download ACS 5-year estimates for all US ZCTAs."""

    load_dotenv(PROJECT_ROOT / ".env")
    api_key = os.getenv("CENSUS_API_KEY")

    if not api_key:
        raise ValueError("CENSUS_API_KEY is missing from .env")

    params = {
        "get": ",".join(VARIABLES),
        "for": "zip code tabulation area:*",
        "key": api_key,
    }

    response = requests.get(ACS_URL, params=params, timeout=120)
    response.raise_for_status()

    data = response.json()
    df = pd.DataFrame(data[1:], columns=data[0])

    return df

def clean_acs_data(df):
    """Clean ACS estimates and calculate demographic percentages."""

    df = df.copy()

    numeric_columns = [
        column for column in VARIABLES
        if column != "NAME"
    ]

    for column in numeric_columns:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    df = df.rename(columns={
        "NAME": "zcta_name",
        "zip code tabulation area": "zcta",
        "B01003_001E": "population",
        "B19013_001E": "median_household_income",
        "B17001_001E": "poverty_universe",
        "B17001_002E": "below_poverty",
        "B02001_001E": "race_population",
        "B02001_002E": "white_population",
        "B02001_003E": "black_population",
        "B02001_005E": "asian_population",
        "B03003_001E": "hispanic_universe",
        "B03003_003E": "hispanic_population",
        "B25077_001E": "median_home_value",
        "B25003_001E": "occupied_housing_units",
        "B25003_002E": "owner_occupied_units",
    })

    percentage_columns = {
        "pct_white": ("white_population", "race_population"),
        "pct_black": ("black_population", "race_population"),
        "pct_asian": ("asian_population", "race_population"),
        "pct_hispanic": ("hispanic_population", "hispanic_universe"),
        "poverty_rate": ("below_poverty", "poverty_universe"),
        "homeownership_rate": (
            "owner_occupied_units",
            "occupied_housing_units",
        ),
    }

    for new_column, (numerator, denominator) in percentage_columns.items():
        df[new_column] = (df[numerator] / df[denominator].replace(0, pd.NA))

    keep_columns = [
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
    ]

    df = df[keep_columns].copy()
    df = df.replace([-666666666, -999999999], pd.NA)
    df = df.dropna(subset=["population", "median_household_income"])
    df = df[df["population"] > 0].copy()

    return df

def main():
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    raw_df = download_acs_data()
    acs_df = clean_acs_data(raw_df)

    raw_path = RAW_DIR / "acs_zcta.csv"
    output_path = PROCESSED_DIR / "zcta_demographics.csv"

    raw_df.to_csv(raw_path, index=False)
    acs_df.to_csv(output_path, index=False)

    print(f"Downloaded {len(raw_df):,} ZCTAs")
    print(f"Saved cleaned data to {output_path}")

if __name__ == "__main__":
    main()
