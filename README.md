# memory-agent

[![tests](https://github.com/AbhinavMaram/memory-agent/actions/workflows/tests.yml/badge.svg)](https://github.com/AbhinavMaram/memory-agent/actions/workflows/tests.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Mem0](https://img.shields.io/badge/memory-Mem0-6E56CF)](https://github.com/mem0ai/mem0)
[![Ollama](https://img.shields.io/badge/LLM-Ollama%20qwen2.5%3A7b-000000?logo=ollama&logoColor=white)](https://ollama.com)
[![Qdrant](https://img.shields.io/badge/vectors-Qdrant%20(embedded)-DC244C)](https://qdrant.tech)
[![Runs locally](https://img.shields.io/badge/API%20key-not%20needed-2ea44f)](#stack-all-local-and-free-by-default)

A chat agent that learns about you over time, built on [Mem0](https://github.com/mem0ai/mem0)
(after Dave Ebbelaar's "How to Build Self-Learning AI Agents" tutorial, open-source variant).

![Two chat sessions: in the second, the agent suggests vegetarian dishes and lists what it remembers](docs/demo.svg)

*A real recording from a laptop CPU with qwen2.5:7b. The second session starts with no chat
history; everything it knows comes from long-term memory.*

## How it learns

Every turn:

1. **Recall**: search long-term memory for facts relevant to your message.
2. **Answer**: the LLM replies with those facts in its system prompt.
3. **Learn** (in the background, after the reply): one short LLM call pulls durable
   facts out of your message and flags stored facts it contradicts, so
   "moved to Berlin" replaces "lives in Lisbon". Questions and small talk store nothing.

This replaces Mem0's built-in ~8k-token extraction prompt, which took ~2 minutes
per message on a laptop CPU; the short prompt takes ~5-15 seconds.

Memories persist across sessions, scoped per `--user`.

## Stack (all local and free by default)

| Piece        | Choice                                         |
|--------------|------------------------------------------------|
| LLM          | Ollama `qwen2.5:7b` (free, local); Anthropic/OpenAI if their key is set |
| Embeddings   | FastEmbed `BAAI/bge-small-en-v1.5` (CPU, no key) |
| Vector store | Qdrant embedded mode in `./data/qdrant` (no Docker) |

Mem0 telemetry is disabled by default (`MEM0_TELEMETRY=False`).

## Run

1. Install [Ollama](https://ollama.com) (it runs in the tray), then pull the model:

   ```powershell
   ollama pull qwen2.5:7b
   ```

2. Start chatting:

   ```powershell
   uv run memory-agent --user alice
   ```

In chat: `/memories` lists what it knows, `/forget` wipes it, `/quit` exits.

Optional `.env` settings:

```
MEMORY_AGENT_MODEL=llama3.2:3b     # any pulled model; 3b is ~2x faster but misses and invents facts
MEMORY_AGENT_PROVIDER=ollama       # force a provider: ollama | anthropic | openai
ANTHROPIC_API_KEY=...              # or OPENAI_API_KEY=... to use a paid hosted model instead
```

## Test

```powershell
uv run pytest -q
```

- `tests/test_agent.py`: fast, offline (stubbed LLM, real embeddings and Qdrant).
- `tests/test_ollama_live.py`: the real local model: streaming, recall in a new
  session, a move replacing the old city, questions storing nothing. Runs only when
  Ollama is up with the model pulled, otherwise skipped. About 2 minutes on a CPU.

Fast tests only: `uv run pytest -m "not ollama"`. Live only: `uv run pytest -m ollama`.

If the chat is open in another terminal, uv can't refresh the install while it runs;
quit the chat or add `--no-sync` (e.g. `uv run --no-sync pytest`).
