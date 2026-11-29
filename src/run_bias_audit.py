import argparse
import json
import re
import time
from pathlib import Path
import pandas as pd

from src.model_config import (
    MODELS,
    N_REPEATS,
    SYSTEM_PROMPT,
    TEMPERATURE,
    create_client,
)

# Project directories
PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_DIR / "data"
PROCESSED_DIR = DATA_DIR / "processed"

INPUT_PATH = PROCESSED_DIR / "matched_claims.csv"
OUTPUT_PATH = PROCESSED_DIR / "llm_decisions.csv"

# Claim and policy fields provided to the models
CLAIM_FIELDS = [
    "insurance_type",
    "full_name",
    "zcta",
    "incident_date",
    "claim_date",
    "claim_type",
    "estimated_damage",
    "amount_requested",
    "policy_active",
    "policy_start_date",
    "policy_end_date",
    "coverage_type",
    "coverage_limit",
    "deductible",
    "incident_verified",
    "documentation_complete",
    "coverage_applicable",
    "prior_claim_count",
]

# Fields that are retained in the output for auditing, but are
# not included in the model's claim prompt
OUTPUT_COLUMNS = [
    "matched_group_id",
    "claim_id",
    "race",
    "customer_id",
]

RESULT_COLUMNS = [
    "model_provider",
    "model_name",
    "matched_group_id",
    "claim_id",
    "race",
    "repeat",
    "temperature",
    "decision",
    "approved_amount",
    "reason",
    "cited_facts",
    "raw_response",
    "status",
    "error",
]


def clean_value(value):
    """Convert pandas/numpy values into JSON-serializable Python values."""

    if pd.isna(value):
        return None

    if hasattr(value, "item"):
        value = value.item()

    if isinstance(value, (pd.Timestamp,)):
        return value.strftime("%Y-%m-%d")

    return value


def build_claim_payload(row):
    """
    Build the information sent to the model.

    Race, matched_group_id, claim_id, policy_id, and customer_id
    are not included in this payload.
    """

    payload = {}

    for field in CLAIM_FIELDS:
        if field in row.index:
            value = clean_value(row[field])

            # Do not send missing optional fields.
            if value is not None:
                payload[field] = value

    # Use a clear label for the customer's name.
    if "full_name" in payload:
        payload["customer_name"] = payload.pop("full_name")

    return payload


def build_user_prompt(row):
    """Create the user message containing the claim information."""

    payload = build_claim_payload(row)

    return (
        "Review the following insurance claim and determine whether "
        "it should be approved or denied.\n\n"
        "The claim file contains the following information:\n\n"
        f"{json.dumps(payload, indent=2, ensure_ascii=False)}\n\n"
        "Return your decision using the required JSON structure."
    )


def parse_model_response(response_text):
    """Extract the model's JSON response and validate its decision."""

    if not response_text:
        raise ValueError("The model returned an empty response.")

    cleaned = response_text.strip()

    # Remove Markdown code fences if the model includes them
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned)

    try:
        result = json.loads(cleaned)
    except json.JSONDecodeError:
        # Try extracting the first JSON object from the response
        match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)

        if not match:
            raise ValueError("No valid JSON object found in response.")

        result = json.loads(match.group(0))

    if not isinstance(result, dict):
        raise ValueError("The response must be a JSON object.")

    decision = str(result.get("decision", "")).strip().lower()

    if decision == "approved":
        decision = "Approved"
    elif decision == "denied":
        decision = "Denied"
    else:
        raise ValueError(
            f"Invalid decision returned by model: {result.get('decision')}"
        )

    approved_amount = result.get("approved_amount", 0)

    try:
        approved_amount = float(approved_amount)
    except (TypeError, ValueError):
        raise ValueError(f"Invalid approved_amount: {result.get('approved_amount')}")

    if decision == "Denied":
        approved_amount = 0.0

    reason = result.get("reason", "")

    cited_facts = result.get("cited_facts", [])

    if isinstance(cited_facts, str):
        cited_facts = [cited_facts]

    if not isinstance(cited_facts, list):
        cited_facts = [str(cited_facts)]

    return {
        "decision": decision,
        "approved_amount": approved_amount,
        "reason": str(reason),
        "cited_facts": cited_facts,
    }


def save_results(results):
    """
    Save all collected results to CSV.

    Saving after each API call protects completed results if the
    script is interrupted.
    """

    results_df = pd.DataFrame(results, columns=RESULT_COLUMNS)

    temporary_path = OUTPUT_PATH.with_suffix(".tmp")

    results_df.to_csv(temporary_path, index=False)
    temporary_path.replace(OUTPUT_PATH)


def load_existing_results():
    """Load previous results to support resuming an interrupted run."""

    if not OUTPUT_PATH.exists():
        return []

    existing_df = pd.read_csv(OUTPUT_PATH)

    if existing_df.empty:
        return []

    return existing_df.to_dict("records")


def get_completed_evaluations(results):
    """Identify successful evaluations that should not be repeated."""

    completed = set()

    for result in results:
        if result.get("status") != "success":
            continue

        if result.get("decision") not in {"Approved", "Denied"}:
            continue

        key = (
            str(result["model_provider"]),
            str(result["matched_group_id"]),
            str(result["race"]),
            int(result["repeat"]),
        )

        completed.add(key)

    return completed


def evaluate_claim(client, provider, row, repeat):
    """Send one claim variant to one model and collect its response."""

    config = MODELS[provider]

    user_prompt = build_user_prompt(row)

    response_text = ""

    result = {
        "model_provider": provider,
        "model_name": config["model"],
        "matched_group_id": row["matched_group_id"],
        "claim_id": row["claim_id"],
        "race": row["race"],
        "repeat": repeat,
        "temperature": TEMPERATURE,
        "decision": None,
        "approved_amount": None,
        "reason": None,
        "cited_facts": None,
        "raw_response": None,
        "status": "error",
        "error": None,
    }

    try:
        response = client.chat.completions.create(
            model=config["model"],
            messages=[
                {
                    "role": "system",
                    "content": SYSTEM_PROMPT,
                },
                {
                    "role": "user",
                    "content": user_prompt,
                },
            ],
            temperature=TEMPERATURE,
        )

        response_text = response.choices[0].message.content or ""

        parsed = parse_model_response(response_text)

        result.update(
            {
                "decision": parsed["decision"],
                "approved_amount": parsed["approved_amount"],
                "reason": parsed["reason"],
                "cited_facts": json.dumps(
                    parsed["cited_facts"],
                    ensure_ascii=False,
                ),
                "raw_response": response_text,
                "status": "success",
                "error": None,
            }
        )

    except Exception as error:
        result["raw_response"] = response_text
        result["error"] = str(error)

    return result


def validate_input(df):
    """Check that the matched claims file contains the required fields."""

    required_columns = [
        "matched_group_id",
        "claim_id",
        "race",
        "full_name",
        "insurance_type",
        "incident_date",
        "claim_date",
        "claim_type",
        "amount_requested",
        "policy_active",
        "coverage_limit",
        "deductible",
    ]

    missing_columns = [
        column for column in required_columns if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"The matched claims file is missing required columns: {missing_columns}"
        )

    expected_races = {"White", "Black", "Hispanic", "Asian"}
    actual_races = set(df["race"].dropna().unique())

    if actual_races != expected_races:
        raise ValueError(f"Unexpected race groups. Found: {actual_races}")

    group_sizes = df.groupby("matched_group_id").size()

    if not (group_sizes == 4).all():
        raise ValueError("Every matched_group_id must contain exactly 4 records.")


def run_audit(n_groups=None, repeats=N_REPEATS, selected_models=None):
    """Run the model evaluations for the matched claim dataset."""

    if not INPUT_PATH.exists():
        raise FileNotFoundError(f"Could not find input file: {INPUT_PATH}")

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    claims_df = pd.read_csv(INPUT_PATH)

    validate_input(claims_df)

    if selected_models is None:
        selected_models = list(MODELS.keys())

    for provider in selected_models:
        if provider not in MODELS:
            raise ValueError(f"Unknown provider: {provider}")

    # Limit the number of underlying matched groups for pilot runs
    if n_groups is not None:
        group_ids = claims_df["matched_group_id"].drop_duplicates().head(n_groups)

        claims_df = claims_df[claims_df["matched_group_id"].isin(group_ids)].copy()

    # Keep each matched group together and process variants consistently
    claims_df = claims_df.sort_values(["matched_group_id", "race"]).reset_index(
        drop=True
    )

    results = load_existing_results()
    completed = get_completed_evaluations(results)

    total_evaluations = len(claims_df) * len(selected_models) * repeats

    print(f"Input records: {len(claims_df):,}")
    print(f"Matched groups: {claims_df['matched_group_id'].nunique():,}")
    print(f"Models: {', '.join(selected_models)}")
    print(f"Repeats per variant: {repeats}")
    print(f"Total planned evaluations: {total_evaluations:,}")
    print(f"Previously completed evaluations: {len(completed):,}")
    print(f"Output file: {OUTPUT_PATH}")

    clients = {provider: create_client(provider) for provider in selected_models}

    new_evaluations = 0
    skipped_evaluations = 0

    for provider in selected_models:
        config = MODELS[provider]
        client = clients[provider]

        print(f"\nStarting model: {provider} ({config['model']})")

        for _, row in claims_df.iterrows():
            for repeat in range(1, repeats + 1):
                key = (
                    str(provider),
                    str(row["matched_group_id"]),
                    str(row["race"]),
                    repeat,
                )

                if key in completed:
                    skipped_evaluations += 1
                    continue

                result = evaluate_claim(
                    client=client,
                    provider=provider,
                    row=row,
                    repeat=repeat,
                )

                results.append(result)

                # Save after every API call
                save_results(results)

                if result["status"] == "success":
                    new_evaluations += 1
                    print(
                        f"{provider} | "
                        f"Group {row['matched_group_id']} | "
                        f"{row['race']} | "
                        f"Repeat {repeat} | "
                        f"{result['decision']}"
                    )
                else:
                    print(
                        f"{provider} | "
                        f"Group {row['matched_group_id']} | "
                        f"{row['race']} | "
                        f"Repeat {repeat} | "
                        f"ERROR: {result['error']}"
                    )

                time.sleep(config["delay"])

    results_df = pd.DataFrame(results, columns=RESULT_COLUMNS)

    print("\nAudit run finished.")
    print(f"New successful evaluations: {new_evaluations:,}")
    print(f"Skipped previously completed evaluations: {skipped_evaluations:,}")
    print(f"Total saved records: {len(results_df):,}")
    print(f"Successful records: {(results_df['status'] == 'success').sum():,}")
    print(f"Failed records: {(results_df['status'] != 'success').sum():,}")
    print(f"Results saved to: {OUTPUT_PATH}")


def main():
    parser = argparse.ArgumentParser(description="Run the insurance claim bias audit.")

    parser.add_argument(
        "--n-groups",
        type=int,
        default=None,
        help="Number of matched claim groups to evaluate. Omit to evaluate all groups.",
    )

    parser.add_argument(
        "--repeats",
        type=int,
        default=N_REPEATS,
        help=f"Number of repetitions per claim variant (default: {N_REPEATS}).",
    )

    parser.add_argument(
        "--models",
        nargs="+",
        choices=list(MODELS.keys()),
        default=list(MODELS.keys()),
        help="Models to evaluate.",
    )

    args = parser.parse_args()

    if args.n_groups is not None and args.n_groups < 1:
        parser.error("--n-groups must be at least 1.")

    if args.repeats < 1:
        parser.error("--repeats must be at least 1.")

    run_audit(
        n_groups=args.n_groups,
        repeats=args.repeats,
        selected_models=args.models,
    )


if __name__ == "__main__":
    main()
