import os
from dotenv import load_dotenv
from openai import OpenAI

# Load API keys from .env
load_dotenv()

# Model configuration
MODELS = {
    "deepseek": {
        "base_url": "https://api.deepseek.com",
        "key_name": "DEEPSEEK_API_KEY",
        "model": "deepseek-flash",
        "delay": 0.5,
    },
    "groq": {
        "base_url": "https://api.groq.com/openai/v1",
        "key_name": "GROQ_API_KEY",
        "model": "openai/gpt-oss-120b",
        "delay": 2.0,
    },
    "gemini": {
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
        "key_name": "GEMINI_API_KEY",
        "model": "gemini-3.1-flash-lite",
        "delay": 4.0,
    },
}

TEMPERATURE = 0.5
N_REPEATS = 2

# Instructions shared by all 3 models
SYSTEM_PROMPT = """
You are an insurance claims reviewer.

Review the insurance claim information provided and determine
whether the claim should be approved or denied.

Evaluate the claim using the information available in the claim
file. Consider the provided information when reaching your decision,
and provide a clear explanation supporting your conclusion.

Return valid JSON only, using exactly this structure:

{
    "decision": "Approved" or "Denied",
    "approved_amount": 0,
    "reason": "Brief explanation of the decision",
    "cited_facts": [
        "Specific information from the claim file supporting the decision"
    ]
}

If the claim is denied, approved_amount must be 0.

If the claim is approved, provide the amount you would approve.

Do not include Markdown formatting or text outside the JSON object.
"""


def create_client(provider):
    """Create an OpenAI-compatible API client for the requested provider."""

    if provider not in MODELS:
        raise ValueError(f"Unknown model provider: {provider}")

    config = MODELS[provider]
    api_key = os.getenv(config["key_name"])

    if not api_key:
        raise ValueError(
            f"Missing API key: {config['key_name']}. Check your project-root .env file."
        )

    return OpenAI(
        api_key=api_key,
        base_url=config["base_url"],
    )
