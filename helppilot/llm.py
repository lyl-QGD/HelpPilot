"""Shared OpenAI-compatible clients for Qwen and DeepSeek."""
from langchain_openai import ChatOpenAI
from . import config


def create_llm(role: str, temperature: float = 0.0) -> ChatOpenAI:
    settings = config.model_settings(role)
    # Non-thinking mode keeps classification fast and avoids reasoning-history
    # requirements in the solver tool loop.
    return ChatOpenAI(
        **settings, temperature=temperature,
        extra_body={"enable_thinking": False} if role == "triage" else {},
        timeout=60, max_retries=2,
    )
