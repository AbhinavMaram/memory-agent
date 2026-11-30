"""Builds the Mem0 configuration.

Everything runs on this machine by default:
- Embeddings: FastEmbed (ONNX, on CPU, no API key).
- Vector store: Qdrant in embedded mode, persisted to ./data/qdrant (no Docker).
- LLM: local Ollama by default (free); Anthropic or OpenAI if their key is set.
"""

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]  # src/memory_agent/config.py -> project
DATA_DIR = Path(os.getenv("MEMORY_AGENT_DATA", PROJECT_ROOT / "data"))

EMBED_MODEL = "BAAI/bge-small-en-v1.5"
EMBED_DIMS = 384


OLLAMA_DEFAULT_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")

DEFAULT_MODELS = {
    "ollama": "qwen2.5:7b",
    "anthropic": "claude-sonnet-5-5",
    "openai": "gpt-4.1-mini",
}


def pick_provider() -> str:
    """MEMORY_AGENT_PROVIDER wins; else a paid key if present; else free local Ollama."""
    explicit = os.getenv("MEMORY_AGENT_PROVIDER", "").strip().lower()
    if explicit:
        if explicit not in DEFAULT_MODELS:
            raise SystemExit(f"MEMORY_AGENT_PROVIDER must be one of {', '.join(DEFAULT_MODELS)}")
        return explicit
    if os.getenv("ANTHROPIC_API_KEY"):
        return "anthropic"
    if os.getenv("OPENAI_API_KEY"):
        return "openai"
    return "ollama"


def llm_config() -> dict:
    provider = pick_provider()
    config = {"model": os.getenv("MEMORY_AGENT_MODEL", DEFAULT_MODELS[provider]), "max_tokens": 2000}
    if provider == "ollama":
        config["ollama_base_url"] = OLLAMA_DEFAULT_HOST
        config["temperature"] = 0.1  # small models follow the JSON extraction format better when cool
    return {"provider": provider, "config": config}


def mem0_config() -> dict:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    return {
        "llm": llm_config(),
        "embedder": {
            "provider": "fastembed",
            "config": {"model": EMBED_MODEL, "embedding_dims": EMBED_DIMS},
        },
        "vector_store": {
            "provider": "qdrant",
            "config": {
                "collection_name": "memory_agent",
                "path": str(DATA_DIR / "qdrant"),
                "on_disk": True,
                "embedding_model_dims": EMBED_DIMS,
            },
        },
        "history_db_path": str(DATA_DIR / "history.db"),
    }
