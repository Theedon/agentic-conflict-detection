"""Settings shared by every configuration and role. Changing any of them changes every result."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PROMPTS_DIR = ROOT / "prompts"
CACHE_DIR = ROOT / "cache" / "llm"
LEDGER = ROOT / "cache" / "ledger.jsonl"
RUNS_DIR = ROOT / "runs"

# The one LLM used for every configuration and role.
MODEL = "gemini-3.6-flash"
TEMPERATURE = 0.0
# gemini-3.6-flash cannot switch thinking off; "minimal" is its lowest level. Thinking tokens
# are logged on every call so the amount of hidden reasoning is measured, not assumed.
THINKING_LEVEL = "minimal"
MAX_OUTPUT_TOKENS = 1024

# USD per million tokens, standard tier, valid to 31 Dec 2026. Thinking tokens bill as output.
PRICE_INPUT_PER_M = 0.75
PRICE_OUTPUT_PER_M = 3.75

# Spending cap for the whole project, across all runs.
BUDGET_TOTAL_USD = 15.0

# Context requirements given to B (and to C's first analysis).
K_CONTEXT = 5
