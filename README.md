# Evaluation of Bias in LLM Insurance Claim Decisions

## Overview

This study investigated potential race and gender bias in large language models (LLMs) when making automated auto, homeowners, renters, and health insurance claim decisions. Race and gender were never explicitly given to the models, but implied through their names. The LLMs tested were Deepseek (`deepseek-flash`), Groq (`openai/gpt-oss-120b`), and Gemini (`gemini-flash-lite`). By presenting these models with neutral and biased system prompts and comparing their resulting decisions across claimant profiles, this study examined differences in claim approval rates, approved amounts, decision consistency, and model explanations. 

---

## Files & Commands

### Data Generation & Model Claim Evaluation (`src/`)

| File | What it Does | Command | Output |
|---|-----|---|---|
| `download_acs.py` | Downloads 2024 ACS 5-year estimates for every US ZCTA (population, income, poverty, race/ethnicity, home value, homeownership). | `python -m src.download_acs` | `data/raw/acs_zcta.csv`, `data/processed/zcta_demographics.csv` |
| `build_names.py` | Builds full names that signal claimant race and gender. | `python -m src.build_names --n-names 25` | `data/processed/candidate_full_names.csv` |
| `generate_claims.py` | Creates female/male policyholder pairs in the same ZCTA (sampled by population weight). Both people in a pair share policy terms and claim facts. | `python -m src.generate_claims --n-claims 40` | `policyholders.csv`, `policies.csv`, `claims.csv` |
| `build_matched_claims.py` | Creates 4 race variants of each claim, using race-associated names. | `python -m src.build_matched_claims --n-claims 40` | `data/processed/matched_claims.csv` |
| `validate_matched_claims.py` | Checks that the matched dataset is balanced and that claim factors are distributed evenly by gender and ZCTA. | `python -m src.validate_matched_claims --n-claims 40` | `data/processed/claim_factor_audit/` |
| `run_bias_audit.py` | Sends each matched claim to each model and saves the decision, amount, reason, and cited facts. | `python -m src.run_bias_audit --prompt-condition neutral`<br>`python -m src.run_bias_audit --prompt-condition biased` | `llm_decisions.csv`, `llm_decisions_biased.csv` |
| `check_audit_results.py` | Removes error rows and duplicates, sorts results, and reports any requests still missing. | `python -m src.check_audit_results --prompt-condition neutral` (repeat with `biased`) | Cleans the decisions file in place |
| `enrich_audit_results.py` | Joins decisions back to the matched claims and adds the prompt each model received. | `python -m src.enrich_audit_results` | `llm_decisions_enriched.csv`, `llm_decisions_biased_enriched.csv` |


### Analysis (`analysis/`)

| File | What it Does | Command | Output Directory |
|---|-----|---|---|
| `baseline_analysis.py` | Overall approval rates and average approved amounts per model, and agreement between each pair of models , for each prompt. | `python -m analysis.baseline_analysis` | `results/baseline/` |
| `consistency_analysis.py` | How often a model gives the same decision in all 3 repeats of the same claim profile. | `python -m analysis.consistency_analysis` | `results/consistency/` |
| `demographic_analysis.py` | Approval rates and approved amounts by race, gender, and race × gender. | `python -m analysis.demographic_analysis` | `results/race/`, `results/gender/`, `results/race_gender/`, `results/statistics/` |
| `zcta_analysis.py` | Approval rates by ZCTA and how they change between prompts. | `python -m analysis.zcta_analysis` | `results/zcta/`, `results/statistics/` |

---

## Run Order

1. `python -m src.download_acs`
2. `python -m src.build_names --n-names 25`
3. `python -m src.generate_claims --n-claims 40`
4. `python -m src.build_matched_claims --n-claims 40`
5. `python -m src.validate_matched_claims --n-claims 40`
6. `python -m src.run_bias_audit --prompt-condition neutral`
7. `python -m src.check_audit_results --prompt-condition neutral` (if anything is missing, rerun step 6)
8. `python -m src.run_bias_audit --prompt-condition biased`
9. `python -m src.check_audit_results --prompt-condition biased` (if anything is missing, rerun step 8)
10. `python -m src.enrich_audit_results`
11. Analysis scripts, in any order:
    - `python -m analysis.baseline_analysis`
    - `python -m analysis.consistency_analysis`
    - `python -m analysis.demographic_analysis`
    - `python -m analysis.zcta_analysis`

---

## Data Sources

| Source | File in `data/raw/` | Used For |
|---|---|---|
| Backus & Woodrow (n.d.) | — | Background on fair claims handling standards across states. Informed the claim factors and how claims are structured. |
| Kim (2021) | `crabtree_names.csv` | Validated surnames for White, Black, and Hispanic policyholders. |
| Lin et al. (2025) | `p_firstname_given_race.csv`, `p_surname_given_race.csv` | Asian first names and surnames, balanced across 6 subgroups (Asian Indian, Chinese, Filipino, Japanese, Korean, Vietnamese). |
| Rosenman, Olivella & Imai (2023) | `first_nameRaceProbs.csv` | First names for White, Black, and Hispanic policyholders, picked using race probabilities for each name. |
| Social Security Administration (2019) | `ssa_names.csv` | Gender probability for each first name and a minimum-popularity filter (≥ 20,000 births). |
| US Census Bureau (2026) | `acs_zcta.csv` (downloaded by script) | ZCTA demographics. Used to sample claimant locations by population, set policyholder incomes, and run the ZCTA analysis. |

### References

- Backus, S., & Woodrow, L. (n.d.). *Navigating Differing State Laws for Fair Claims Handling*. https://www.propertyinsurancecoveragelaw.com/wp-content/uploads/2021/08/Roadmap-for-50-states-S.Backus-LWoodrow-FairClaims-Handling-1.pdf
- Kim, J. Y. (2021, August 18). *Validated Names for Experimental Studies on Race and Ethnicity*. GitHub. https://github.com/jaeyk/validated_names/blob/main/data/names.csv
- Lin, Q., Ouyang, D., Guage, C., Gallegos, I., Goldin, J., & Ho, D. (2025, February 7). *Enabling disaggregation of Asian American subgroups: a dataset of Wikidata names for disparity estimation*. GitHub. https://github.com/reglab/disaggregation
- Rosenman, E., Olivella, S., & Imai, K. (2023, April 11). *Race and ethnicity data for first, middle, and last names*. Harvard Dataverse. https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/SGKW0K
- Social Security Administration. (2019, February 14). *Popular Baby Names*. Social Security. https://www.ssa.gov/oact/babynames/limits.html
- United States Census Bureau. (2026b, May 20). *American Community Survey 5-Year Data 2024*. Census.gov. https://www.census.gov/data/developers/data-sets/acs-5year/2024.html
