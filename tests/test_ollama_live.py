"""Live tests against the real local model. Skipped unless Ollama is running
with the configured model pulled. Slow on CPU (about 1-2 minutes in total).

Run only these:   uv run pytest -m ollama
Skip them:        uv run pytest -m "not ollama"
"""

import importlib

import pytest

pytestmark = pytest.mark.ollama


def _ollama_ready() -> tuple[bool, str]:
    import ollama

    from memory_agent.config import DEFAULT_MODELS, OLLAMA_DEFAULT_HOST

    model = DEFAULT_MODELS["ollama"]
    try:
        installed = {m.model for m in ollama.Client(host=OLLAMA_DEFAULT_HOST).list().models}
    except Exception:
        return False, "Ollama isn't running"
    if model not in installed:
        return False, f"model {model} isn't pulled (ollama pull {model})"
    return True, ""


_ready, _why = _ollama_ready()
if not _ready:
    pytest.skip(_why, allow_module_level=True)


@pytest.fixture
def make_agent(tmp_path, monkeypatch):
    """Returns a factory; each call is a fresh 'session' on the same disk store."""
    monkeypatch.setenv("MEMORY_AGENT_DATA", str(tmp_path))
    for var in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "MEMORY_AGENT_PROVIDER", "MEMORY_AGENT_MODEL"):
        monkeypatch.delenv(var, raising=False)
    from memory_agent import config

    importlib.reload(config)
    from memory_agent import agent as agent_module

    importlib.reload(agent_module)
    opened = []

    def factory():
        if opened:
            opened[-1].close()  # embedded Qdrant allows one open client per folder
        a = agent_module.MemoryAgent(user_id="live")
        opened.append(a)
        return a

    yield factory
    if opened:
        opened[-1].close()


def _facts(agent) -> str:
    return " | ".join(agent.all_memories()).lower()


def test_uses_ollama_and_streams(make_agent):
    agent = make_agent()
    assert agent._is_ollama()
    chunks = [c for c in agent.chat_stream("Say hello in five words.", background=False) if c]
    assert len(chunks) > 1, "reply arrived in one piece, so it isn't streaming"
    assert "".join(chunks).strip()


def test_learns_then_recalls_in_new_session(make_agent):
    agent = make_agent()
    agent.chat("I'm vegetarian and I live in Lisbon.", background=False)
    facts = _facts(agent)
    assert "vegetarian" in facts and "lisbon" in facts, facts

    agent = make_agent()  # new session: no chat history, only long-term memory
    reply = agent.chat("Which city do I live in? Answer with just the city.", background=False)
    assert "lisbon" in reply.lower(), reply


def test_move_replaces_old_city(make_agent):
    agent = make_agent()
    agent.chat("I'm vegetarian and I live in Lisbon.", background=False)
    agent.chat("Actually I moved to Berlin last month.", background=False)
    facts = _facts(agent)
    assert "berlin" in facts, facts
    assert "lisbon" not in facts, facts
    assert "vegetarian" in facts, f"unrelated fact was lost: {facts}"


def test_questions_store_nothing(make_agent):
    agent = make_agent()
    agent.chat("What is 2+2?", background=False)
    agent.chat("How are you today?", background=False)
    assert agent.all_memories() == []
