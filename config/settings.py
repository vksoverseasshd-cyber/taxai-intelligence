"""Central application configuration for TAXAI INTELLIGENCE.

Values may be overridden via environment variables (loaded from .env).
This module is the single source of truth for tunables and secrets.
"""
import os

from dotenv import load_dotenv

load_dotenv()

# ---------------------------------------------------------------------------
# Application metadata
# ---------------------------------------------------------------------------
APP_NAME = "TAXAI INTELLIGENCE"
APP_DISCLAIMER = (
    "TAXAI INTELLIGENCE is an AI-assisted research tool. Outputs are for "
    "informational purposes only and are not a substitute for professional "
    "tax advice."
)

# ---------------------------------------------------------------------------
# Retrieval / embedding
# ---------------------------------------------------------------------------
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
VECTOR_DB_PATH = os.getenv("VECTOR_DB_PATH", "./chroma_db")
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "tax_documents")
TOP_K = int(os.getenv("TOP_K", "3"))

# Chunking
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "600"))          # characters
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "100"))    # characters

# ---------------------------------------------------------------------------
# LLM (DeepSeek via OpenAI-compatible API)
# ---------------------------------------------------------------------------
DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY", "")
DEEPSEEK_BASE_URL = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
DEEPSEEK_MODEL = os.getenv("DEEPSEEK_MODEL", "deepseek-chat")
LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.1"))
LLM_MAX_TOKENS = int(os.getenv("LLM_MAX_TOKENS", "512"))
LLM_TIMEOUT = int(os.getenv("LLM_TIMEOUT", "60"))

# Print every DeepSeek request and response in full to the terminal that runs
# the app (stdout only, never to log files). Useful while developing; it shows
# the system prompt, retrieved document text and user questions (which may
# contain personal data), so set LLM_TERMINAL_TRACE=false before real use.
LLM_TERMINAL_TRACE = os.getenv("LLM_TERMINAL_TRACE", "true").lower() in ("1", "true", "yes")

# Maximum characters of retrieved context injected into the prompt.
MAX_CONTEXT_CHARS = int(os.getenv("MAX_CONTEXT_CHARS", "4000"))

# Minimum cosine similarity (0-1, higher = more similar) for a hit to be
# used as grounding evidence. Hits below it are dropped; if none remain the
# assistant says the answer is not in the documents.
# 0.35 was picked from a spot check with all-MiniLM-L6-v2 on the sample KB
# (in-document questions ~0.45-0.75, out-of-scope/off-topic ~0.05-0.31).
# Re-tune it with the eval set when one exists.
MIN_RELEVANCE_SCORE = float(os.getenv("MIN_RELEVANCE_SCORE", "0.35"))

# ---------------------------------------------------------------------------
# Guardrails (input safety + output grounding policy)
# ---------------------------------------------------------------------------
# Enable topic/domain restriction to income-tax questions.
GUARDRAIL_ENFORCE_DOMAIN = os.getenv(
    "GUARDRAIL_ENFORCE_DOMAIN", "true"
).lower() in ("1", "true", "yes")

# Max characters accepted for a single question.
GUARDRAIL_MAX_INPUT_CHARS = int(os.getenv("GUARDRAIL_MAX_INPUT_CHARS", "1000"))

# Output trust-score penalties (subtracted from a baseline of 1.0).
GUARDRAIL_PENALTY_NO_CITATION = float(
    os.getenv("GUARDRAIL_PENALTY_NO_CITATION", "0.30")
)
GUARDRAIL_PENALTY_INVALID_CITATION = float(
    os.getenv("GUARDRAIL_PENALTY_INVALID_CITATION", "0.50")
)
GUARDRAIL_PENALTY_LOW_OVERLAP = float(
    os.getenv("GUARDRAIL_PENALTY_LOW_OVERLAP", "0.25")
)
GUARDRAIL_MIN_OVERLAP = float(os.getenv("GUARDRAIL_MIN_OVERLAP", "0.10"))

# Trust thresholds: >= warn_threshold -> allow; >= block_threshold -> warn;
# below block_threshold -> block (if blocking enabled) else warn.
GUARDRAIL_TRUST_WARN_THRESHOLD = float(
    os.getenv("GUARDRAIL_TRUST_WARN_THRESHOLD", "0.75")
)
GUARDRAIL_TRUST_BLOCK_THRESHOLD = float(
    os.getenv("GUARDRAIL_TRUST_BLOCK_THRESHOLD", "0.45")
)
GUARDRAIL_BLOCK_LOW_TRUST = os.getenv(
    "GUARDRAIL_BLOCK_LOW_TRUST", "false"
).lower() in ("1", "true", "yes")

# JSONL file recording every guarded query and decision.
GUARDRAIL_AUDIT_LOG = os.getenv("GUARDRAIL_AUDIT_LOG", "logs/guardrail_audit.jsonl")

# ---------------------------------------------------------------------------
# Misc
# ---------------------------------------------------------------------------
# EXPERIMENT: when True, the app answers general questions from the LLM's
# own knowledge instead of refusing off-topic queries. Off by default so the
# app stays strictly document-grounded; set GENERAL_MODE=true in .env to try it.
GENERAL_MODE = os.getenv("GENERAL_MODE", "false").lower() in ("1", "true", "yes")

LOG_FILE = os.getenv("LOG_FILE", "logs/taxai.log")


def llm_is_configured() -> bool:
    """Return True when an API key is present so the LLM path can be used."""
    return bool(DEEPSEEK_API_KEY.strip())


