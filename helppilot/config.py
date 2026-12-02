"""Central configuration: model IDs, filesystem paths, and tracing setup.

Everything that another module might need to know about "where things live" or
"which model to call" is resolved here exactly once, so the rest of the codebase
never touches os.environ directly.
"""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

# NOTE: the HF token-path workaround for stale ~/.cache/huggingface tokens lives in
# helppilot/__init__.py, so it runs before huggingface_hub is imported anywhere.

# Load .env from the project root (parent of this package) as early as possible.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")


def _setting(name: str, default: str = "") -> str:
    """Read local environment values or Streamlit Cloud secrets."""
    value = os.getenv(name)
    if value is not None:
        return value.strip()
    try:
        import streamlit as st
        value = st.secrets.get(name, default)
    except Exception:  # local scripts and tests may not have Streamlit secrets
        value = default
    return str(value).strip()

# --- Role-specific models and provider credentials ---
TRIAGE_MODEL = _setting("TRIAGE_MODEL", "qwen3.8-flash")
SOLVER_MODEL = _setting("SOLVER_MODEL")
REVIEWER_MODEL = _setting("REVIEWER_MODEL")
QWEN_API_KEY = _setting("QWEN_API_KEY")
QWEN_BASE_URL = _setting("QWEN_BASE_URL")
DEEPSEEK_API_KEY = _setting("DEEPSEEK_API_KEY")
DEEPSEEK_BASE_URL = _setting("DEEPSEEK_BASE_URL")
DATABASE_URL = _setting("DATABASE_URL")

# Retrieval models are independent of the chat providers.
EMBEDDING_MODEL = _setting("EMBEDDING_MODEL", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
# The base cross-encoder is large for Streamlit Cloud's small memory budget.
# Vector similarity alone is the safe hosted default; enable reranking explicitly.
RERANK_MODEL = _setting("RERANK_MODEL", "none" if DATABASE_URL else "BAAI/bge-reranker-base")


def model_config_errors() -> list[str]:
    """Return missing setting names, never credential values."""
    names = ("TRIAGE_MODEL", "QWEN_API_KEY", "QWEN_BASE_URL", "SOLVER_MODEL",
             "REVIEWER_MODEL", "DEEPSEEK_API_KEY", "DEEPSEEK_BASE_URL")
    return [name for name in names if not globals()[name]]


def model_settings(role: str) -> dict:
    """Resolve a role to its model and provider connection settings."""
    if role not in ("triage", "solver", "reviewer"):
        raise ValueError(f"Unknown model role: {role}")
    provider = "QWEN" if role == "triage" else "DEEPSEEK"
    names = (f"{role.upper()}_MODEL", f"{provider}_API_KEY", f"{provider}_BASE_URL")
    missing = [name for name in names if not globals()[name]]
    if missing:
        raise ValueError("Missing .env settings: " + ", ".join(missing))
    return dict(zip(("model", "api_key", "base_url"), (globals()[n] for n in names)))


# --- Filesystem paths ---------------------------------------------------------
DATA_DIR = PROJECT_ROOT / "data"
DB_PATH = DATA_DIR / "helppilot.db"           # business data (customers, orders, ...)
CHROMA_DIR = DATA_DIR / "chroma"              # persistent vector store
CHECKPOINT_DB_PATH = DATA_DIR / "checkpoints.sqlite"  # LangGraph durable state
USE_POSTGRES = bool(DATABASE_URL)

# Chroma collection name for the policy/FAQ knowledge base.
CHROMA_COLLECTION = "helppilot_kb"

if not USE_POSTGRES:
    DATA_DIR.mkdir(parents=True, exist_ok=True)


def setup_tracing() -> bool:
    """Ensure LangSmith env vars are set so every LangChain/LangGraph run traces.

    Returns True if tracing is enabled and an API key is present. Reading .env via
    load_dotenv() above already populates os.environ; this just normalizes the
    flag and reports status so callers can print a helpful message.
    """
    tracing_on = os.getenv("LANGSMITH_TRACING", "false").lower() == "true"
    has_key = bool(os.getenv("LANGSMITH_API_KEY"))
    if tracing_on and has_key:
        # LangChain reads these names; make sure they're present for child procs.
        os.environ.setdefault("LANGSMITH_PROJECT", "helppilot")
        os.environ.setdefault("LANGSMITH_ENDPOINT", "https://api.smith.langchain.com")
        return True
    return False
