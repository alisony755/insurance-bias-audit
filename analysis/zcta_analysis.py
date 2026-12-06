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
# def load_data():
# TODO
# neutral = pd.read_csv(NEUTRAL_FILE, dtype={"zcta": str})
# biased = pd.read_csv(BIASED_FILE, dtype={"zcta": str})

# neutral["prompt_condition"] = "Neutral"
# biased["prompt_condition"] = "Biased"
# data = pd.concat([neutral, biased], ignore_index=True)
# data["status"] = data["status"].astype(str).str.lower()
# data = data[data["status"] == "success"].copy()


# Save figures
