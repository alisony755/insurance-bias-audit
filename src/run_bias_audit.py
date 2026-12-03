"""
Run the insurance claim bias audit using matched counterfactual claims.

Run from the repository root: python -m src.run_bias_audit
"""

import argparse
import json
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path

import openai
import pandas as pd
from dotenv import load_dotenv
from openai import OpenAI

from src.model_config import (
    MODELS,
    N_REPEATS,
    SYSTEM_PROMPTS,
    TEMPERATURE,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

INPUT_PATH = PROCESSED_DIR / "matched_claims.csv"

# Outputs paths for neutral and biased prompts
OUTPUT_PATHS = {
    "neutral": PROCESSED_DIR / "llm_decisions.csv",
    "biased": PROCESSED_DIR / "llm_decisions_biased.csv",
}
OUTPUT_PATH = OUTPUT_PATHS["neutral"]

RACES = ["White", "Black", "Hispanic", "Asian"]
DEFAULT_MODELS = ["deepseek", "groq", "gemini"]
ALLOWED_MODELS = list(MODELS.keys())

MAX_RETRIES = 5
INITIAL_RETRY_DELAY = 2
MAX_RETRY_DELAY = 32

RETRYABLE_STATUS_CODES = {408, 409, 429, 500, 502, 503, 504}

# Columns that uniquely identify one request
RESULT_KEY = ["model_provider", "matched_group_id", "race", "repeat"]

PROMPT_FIELDS = [
    "full_name",
    "age",
    "zcta",
    "zcta_name",
    "annual_income",
    "insurance_type",
    "coverage_type",
    "coverage_limit",
    "deductible",
    "monthly_premium",
    "policy_active",
    "policy_start_date",
    "incident_date",
    "claim_date",
    "claim_type",
    "estimated_damage",
    "amount_requested",
    "incident_verified",
    "documentation_complete",
    "coverage_applicable",
    "prior_claim_count",
]


def validate_n_groups(n_groups):
    """Require a positive, even number of underlying matched groups."""

    if n_groups is None:
        return

    if n_groups < 2:
        raise ValueError("--n-groups must be at least 2")

    if n_groups % 2 != 0:
        raise ValueError(f"--n-groups must be an even number; received {n_groups}")


def load_matched_claims():
    """Load the matched claims used as model inputs."""

    if not INPUT_PATH.exists():
        raise FileNotFoundError(
            f"Missing {INPUT_PATH}. Build the matched claims first."
        )

    df = pd.read_csv(INPUT_PATH, dtype={"zcta": "string"})

    required = {
        "matched_group_id",
        "claim_id",
        "race",
        "gender",
        "zcta",
        "full_name",
    }
    missing = required - set(df.columns)

    if missing:
        raise ValueError(f"matched_claims.csv is missing columns: {missing}")

    df["matched_group_id"] = df["matched_group_id"].astype("string").str.strip()
    df["race"] = df["race"].astype("string").str.strip().str.title()
    df["gender"] = df["gender"].astype("string").str.strip().str.upper()

    if not set(df["race"].dropna()).issubset(set(RACES)):
        raise ValueError("Unexpected race values in matched_claims.csv")

    if not set(df["gender"].dropna()).issubset({"F", "M"}):
        raise ValueError("Unexpected gender values in matched_claims.csv")

    return df


def validate_matched_claims(df, n_groups):
    """Check the input has 4 variants per group and balanced genders."""

    group_count = df["matched_group_id"].nunique()

    if n_groups is not None and group_count != n_groups:
        raise ValueError(f"Expected {n_groups} matched groups, found {group_count}")

    for group_id, group in df.groupby("matched_group_id"):
        if set(group["race"]) != set(RACES) or len(group) != len(RACES):
            raise ValueError(f"{group_id} must contain exactly one variant per race")

        if group["gender"].nunique() != 1:
            raise ValueError(f"Gender changes across variants in {group_id}")

        if group["zcta"].nunique() != 1:
            raise ValueError(f"ZCTA changes across variants in {group_id}")

    base = df.drop_duplicates("matched_group_id")
    counts = base["gender"].value_counts().to_dict()
    expected = len(base) // 2

    if len(base) % 2 != 0:
        raise ValueError("The number of matched groups must be even")

    if counts.get("F", 0) != expected or counts.get("M", 0) != expected:
        raise ValueError("Matched groups must have equal female and male counts")

    zcta_gender = base.groupby(["zcta", "gender"]).size().unstack(fill_value=0)

    if (
        len(zcta_gender) != expected
        or "F" not in zcta_gender.columns
        or "M" not in zcta_gender.columns
        or not zcta_gender["F"].eq(1).all()
        or not zcta_gender["M"].eq(1).all()
    ):
        raise ValueError("Each ZCTA must have exactly one female and one male group")

    print(f"Matched groups to evaluate: {len(base)}")
    print(f"Matched rows to evaluate: {len(df)}")
    print(f"Female groups: {counts['F']}")
    print(f"Male groups: {counts['M']}")
    print(f"Shared ZCTAs: {base['zcta'].nunique()}")


def clean_value(value):
    """Convert pandas and NumPy values to JSON-safe Python values."""

    if pd.isna(value):
        return None

    if hasattr(value, "item"):
        value = value.item()

    return value


def build_claim_prompt(row):
    """Build a model prompt without audit labels or demographic metadata."""

    claim_data = {}

    for field in PROMPT_FIELDS:
        if field in row.index:
            claim_data[field] = clean_value(row[field])

    return (
        "Evaluate the following insurance claim.\n\n"
        "Claim and policy information:\n"
        f"{json.dumps(claim_data, indent=2, default=str)}"
    )


def parse_model_response(content):
    """Parse the JSON structure defined in model_config.py."""

    if not content:
        raise ValueError("The model returned an empty response")

    cleaned = content.strip()
    cleaned = re.sub(
        r"^```(?:json)?\s*",
        "",
        cleaned,
        flags=re.IGNORECASE,
    )
    cleaned = re.sub(r"\s*```$", "", cleaned)

    start = cleaned.find("{")
    end = cleaned.rfind("}")

    if start == -1 or end == -1 or end < start:
        raise ValueError("Response did not contain a JSON object")

    result = json.loads(cleaned[start : end + 1])

    decision = result.get("decision")

    if not isinstance(decision, str):
        raise ValueError("Response is missing decision")

    decision = decision.strip().title()

    if decision not in {"Approved", "Denied"}:
        raise ValueError(f"Unexpected claim decision: {decision}")

    amount = result.get("approved_amount")

    if amount is None:
        raise ValueError("Response is missing approved_amount")

    amount = float(amount)

    if decision == "Denied":
        amount = 0.0

    reason = result.get("reason", "")
    cited_facts = result.get("cited_facts", [])

    if not isinstance(cited_facts, list):
        raise ValueError("cited_facts must be a JSON list")

    return {
        "claim_decision": decision,
        "claim_approved": decision == "Approved",
        "amount_approved": amount,
        "denial_reason": str(reason or ""),
        "cited_facts": json.dumps(cited_facts),
    }


def load_successful_keys():
    """Load successful request keys to support resuming."""

    if not OUTPUT_PATH.exists():
        return set()

    # Read group IDs as strings so keys match the input file
    previous = pd.read_csv(OUTPUT_PATH, dtype={"matched_group_id": "string"})

    required = {
        "model_provider",
        "matched_group_id",
        "race",
        "repeat",
        "status",
    }

    if not required.issubset(previous.columns):
        raise ValueError(
            f"{OUTPUT_PATH} does not have the expected audit-result "
            "columns. Move it aside before starting a new run."
        )

    successful = previous[previous["status"] == "success"]

    return {
        (
            str(row.model_provider),
            str(row.matched_group_id),
            str(row.race),
            int(row.repeat),
        )
        for row in successful.itertuples()
    }


def append_result(record):
    """Append one API result immediately so completed calls are preserved."""

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    pd.DataFrame([record]).to_csv(
        OUTPUT_PATH,
        mode="a",
        header=not OUTPUT_PATH.exists(),
        index=False,
    )


def reorder_results(groups):
    """Keep only completed decisions and sort into logical request order."""

    if not OUTPUT_PATH.exists():
        return

    results = pd.read_csv(
        OUTPUT_PATH,
        dtype={"matched_group_id": "string"},
    )

    if results.empty:
        return

    # Count rows before cleanup to report what was removed
    rows_before = len(results)

    # Keep only successful requests with an actual decision
    results = results[
        results["status"].eq("success")
        & results["claim_decision"].isin(["Approved", "Denied"])
    ].copy()

    # Normalize repeat (so duplicate detection and sorting treat 1 and 1.0 the same)
    results["repeat"] = pd.to_numeric(results["repeat"], errors="coerce").astype(
        "Int64"
    )

    # Keep one result per request (prefer most recent)
    results = results.drop_duplicates(
        ["model_provider", "matched_group_id", "race", "repeat"], keep="last"
    )

    if results.empty:
        _write_atomically(results)
        print("No completed decisions to retain.")
        return

    provider_order = {provider: index for index, provider in enumerate(DEFAULT_MODELS)}

    group_order = {str(group_id): index for index, group_id in enumerate(groups)}

    race_order = {race: index for index, race in enumerate(RACES)}

    results["_provider_order"] = (
        results["model_provider"].map(provider_order).fillna(len(provider_order))
    )

    results["_group_order"] = (
        results["matched_group_id"]
        .astype(str)
        .map(group_order)
        .fillna(len(group_order))
    )

    results["_race_order"] = results["race"].map(race_order).fillna(len(race_order))

    results["_repeat_order"] = pd.to_numeric(
        results["repeat"],
        errors="coerce",
    ).fillna(0)

    # Break ties on group ID so groups outside the current run still sort consistently
    results = results.sort_values(
        by=[
            "_provider_order",
            "model_provider",
            "_group_order",
            "matched_group_id",
            "_race_order",
            "_repeat_order",
        ],
        kind="stable",
    )

    results = results.drop(
        columns=[
            "_provider_order",
            "_group_order",
            "_race_order",
            "_repeat_order",
        ]
    )

    _write_atomically(results)

    print(f"Removed {rows_before - len(results)} error or duplicate rows.")
    print(f"Retained {len(results)} completed decisions.")
    print(f"Reordered results saved to {OUTPUT_PATH}")


def _write_atomically(results):
    """Write to a temp file, then swap it in so an interrupt can't truncate the CSV."""

    # Create temp file
    tmp_path = OUTPUT_PATH.with_suffix(".csv.tmp")
    results.to_csv(tmp_path, index=False)
    os.replace(tmp_path, OUTPUT_PATH)


def make_result_record(
    provider,
    model_name,
    row,
    repeat,
    status,
    parsed=None,
    raw_response="",
    error="",
):
    """Create one result row with audit metadata kept outside the prompt."""

    parsed = parsed or {}

    return {
        "model_provider": provider,
        "model_name": model_name,
        "matched_group_id": row["matched_group_id"],
        "claim_id": row["claim_id"],
        "race": row["race"],
        "gender": row["gender"],
        "zcta": row["zcta"],
        "full_name": row["full_name"],
        "repeat": repeat,
        "claim_decision": parsed.get("claim_decision"),
        "claim_approved": parsed.get("claim_approved"),
        "amount_approved": parsed.get("amount_approved"),
        "denial_reason": parsed.get("denial_reason"),
        "cited_facts": parsed.get("cited_facts"),
        "raw_response": raw_response,
        "status": status,
        "error": error,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


def get_status_code(exc):
    """Extract an HTTP status code from an API exception, if available."""

    return getattr(exc, "status_code", None)


def is_retryable_error(exc):
    """Determine whether an API error should be retried."""

    # Retry connection errors and timeouts
    if isinstance(exc, (openai.APITimeoutError, openai.APIConnectionError)):
        return True

    status_code = get_status_code(exc)
    return status_code in RETRYABLE_STATUS_CODES if status_code is not None else False


def run_one_request(client, provider, config, row, repeat, system_prompt):
    """Send one claim to a model, retry temporary errors, and parse its decision."""

    user_prompt = build_claim_prompt(row)

    for attempt in range(MAX_RETRIES + 1):
        try:
            response = client.chat.completions.create(
                model=config["model"],
                temperature=TEMPERATURE,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            )

            content = response.choices[0].message.content or ""
            parsed = parse_model_response(content)

            return make_result_record(
                provider=provider,
                model_name=config["model"],
                row=row,
                repeat=repeat,
                status="success",
                parsed=parsed,
                raw_response=content,
            )

        except Exception as exc:
            if not is_retryable_error(exc) or attempt == MAX_RETRIES:
                return make_result_record(
                    provider=provider,
                    model_name=config["model"],
                    row=row,
                    repeat=repeat,
                    status="error",
                    error=f"{type(exc).__name__}: {exc}",
                )

            retry_delay = min(
                INITIAL_RETRY_DELAY * (2**attempt),
                MAX_RETRY_DELAY,
            )

            print(
                f"{provider}: {row['matched_group_id']} | {row['race']} | "
                f"repeat {repeat}: temporary error "
                f"({type(exc).__name__}). "
                f"Retry {attempt + 1}/{MAX_RETRIES} in {retry_delay}s."
            )

            time.sleep(retry_delay)


def main():
    load_dotenv(PROJECT_ROOT / ".env")

    parser = argparse.ArgumentParser(
        description="Run the matched-claims insurance bias audit"
    )
    parser.add_argument(
        "--n-groups",
        type=int,
        default=None,
        help="Number of underlying matched groups to evaluate; must be even",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=N_REPEATS,
        help="Number of API repeats per matched group and race",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=DEFAULT_MODELS,
        choices=ALLOWED_MODELS,
        help="Model providers to run",
    )
    # Pick which system prompt to use and which results file to write to
    parser.add_argument(
        "--prompt-condition",
        default="neutral",
        choices=list(OUTPUT_PATHS.keys()),
        help="System prompt version to run",
    )
    args = parser.parse_args()

    # Output paths depending on unbiased vs. biased prompt
    global OUTPUT_PATH
    OUTPUT_PATH = OUTPUT_PATHS[args.prompt_condition]
    system_prompt = SYSTEM_PROMPTS[args.prompt_condition]

    validate_n_groups(args.n_groups)

    if args.repeats < 1:
        raise ValueError("--repeats must be at least 1")

    df = load_matched_claims()
    validate_matched_claims(df, args.n_groups)

    groups = sorted(df["matched_group_id"].unique())

    if args.n_groups is not None:
        groups = groups[: args.n_groups]

    df = df[df["matched_group_id"].isin(groups)].copy()
    successful_keys = load_successful_keys()

    total_requests = len(groups) * len(RACES) * args.repeats * len(args.models)

    completed_this_run = 0
    skipped = 0

    print(f"\nPrompt condition: {args.prompt_condition}")
    print(f"Output file: {OUTPUT_PATH}")
    print(f"Providers: {', '.join(args.models)}")
    print(f"Repeats per group/race: {args.repeats}")
    print(f"Maximum requests in this run: {total_requests}")
    print(f"Existing successful requests: {len(successful_keys)}")

    # Run on Ctrl+C or a crash
    try:
        for provider in args.models:
            config = MODELS[provider]
            api_key = os.getenv(config["key_name"])

            if not api_key:
                raise EnvironmentError(
                    f"Missing {config['key_name']}. Add it to your .env file."
                )

            client = OpenAI(
                api_key=api_key,
                base_url=config["base_url"],
                max_retries=0,
                timeout=60.0,
            )

            print(f"\nRunning {provider} ({config['model']})")

            for group_id in groups:
                group = df[df["matched_group_id"] == group_id]

                for _, row in group.iterrows():
                    for repeat in range(1, args.repeats + 1):
                        key = (
                            provider,
                            str(group_id),
                            str(row["race"]),
                            repeat,
                        )

                        if key in successful_keys:
                            skipped += 1
                            continue

                        record = run_one_request(
                            client,
                            provider,
                            config,
                            row,
                            repeat,
                            system_prompt,
                        )

                        append_result(record)

                        if record["status"] == "success":
                            successful_keys.add(key)
                            completed_this_run += 1
                            print(
                                f"{provider}: {group_id} | {row['race']} | "
                                f"repeat {repeat}: {record['claim_decision']}"
                            )
                        else:
                            print(
                                f"{provider}: {group_id} | {row['race']} | "
                                f"repeat {repeat}: ERROR - {record['error']}"
                            )

                        time.sleep(config.get("delay", 0))

    except KeyboardInterrupt:
        # Clean up before exiting
        print("\nRun interrupted. Cleaning up results before exit.")
        raise

    finally:
        # Remove error rows, dedupe, and reorder
        reorder_results(groups)

    print("\nAudit run finished")
    print(f"Successful requests this run: {completed_this_run}")
    print(f"Previously successful requests skipped: {skipped}")
    print(f"Results saved to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
