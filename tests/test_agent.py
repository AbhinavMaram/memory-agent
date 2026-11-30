"""Offline smoke test: real embeddings + real local Qdrant, stubbed LLM.

Verifies the learning loop end to end without an API key:
a fact told in one session is stored on disk and recalled by a new agent
instance (a fresh "session") for a related question.
"""

import importlib
import json


class StubLLM:
    """Plays both roles mem0 needs: fact extractor (JSON mode) and chat model."""

    def __init__(self):
        self.last_system_prompt = ""

    def generate_response(self, messages, response_format=None, **kwargs):
        if response_format:  # the agent's fact-extraction call
            prompt = messages[-1]["content"]
            known, msg = prompt.split("User message:")
            facts, outdated = [], []
            if "vegetarian" in msg:
                facts.append("User is vegetarian")
            if "Lisbon" in msg:
                facts.append("User lives in Lisbon")
            if "Berlin" in msg:
                facts.append("User lives in Berlin")
                outdated += [line.split(":")[0] for line in known.splitlines() if "Lisbon" in line]
            return json.dumps({"new_facts": facts, "outdated": outdated})
        self.last_system_prompt = messages[0]["content"]
        return "ok"


def make_agent(tmp_path, monkeypatch, user="alice"):
    monkeypatch.setenv("MEMORY_AGENT_DATA", str(tmp_path))
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-not-real")
    from memory_agent import config

    importlib.reload(config)
    from mem0 import Memory

    from memory_agent.agent import MemoryAgent

    memory = Memory.from_config(config.mem0_config())
    stub = StubLLM()
    memory.llm = stub
    return MemoryAgent(user_id=user, memory=memory), stub


def test_learns_and_recalls_across_sessions(tmp_path, monkeypatch):
    agent, _ = make_agent(tmp_path, monkeypatch)
    agent.chat("Hi! I'm vegetarian and I live in Lisbon.")
    assert set(agent.all_memories()) == {"User is vegetarian", "User lives in Lisbon"}
    agent.close()  # finish learning and release the embedded Qdrant lock

    # New session, same disk: does the agent use what it learned?
    agent2, stub2 = make_agent(tmp_path, monkeypatch)
    agent2.chat("Suggest a dinner recipe for tonight.")
    assert "User is vegetarian" in stub2.last_system_prompt


def test_memories_are_per_user_and_forgettable(tmp_path, monkeypatch):
    agent, _ = make_agent(tmp_path, monkeypatch, user="alice")
    agent.chat("I'm vegetarian.")
    bob = type(agent)(user_id="bob", memory=agent.memory)
    assert bob.all_memories() == []

    agent.forget_everything()
    assert agent.all_memories() == []


def test_contradicted_facts_are_replaced(tmp_path, monkeypatch):
    agent, _ = make_agent(tmp_path, monkeypatch)
    agent.chat("I'm vegetarian and I live in Lisbon.")
    agent.chat("I moved to Berlin last month.")
    assert set(agent.all_memories()) == {"User is vegetarian", "User lives in Berlin"}


def test_small_talk_stores_nothing(tmp_path, monkeypatch):
    agent, _ = make_agent(tmp_path, monkeypatch)
    agent.chat("what is 2+2?")
    assert agent.all_memories() == []
