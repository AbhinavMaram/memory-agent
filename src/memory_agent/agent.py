"""A chat agent that learns about its user over time.

Each turn:
1. Retrieve the memories most relevant to the user's message.
2. Answer with those memories (dated) in the system prompt.
3. In the background, one short LLM call pulls durable facts out of the
   user's message and flags stored facts it contradicts; those are
   deleted and the new ones stored in Mem0 (embedded with FastEmbed,
   kept in Qdrant). Dates in the prompt are a fallback: newer facts win.
"""

import json
import threading
from collections.abc import Iterator

from mem0 import Memory

from .config import mem0_config

EXTRACT_PROMPT = """You maintain a list of long-term facts about a user.
Given the known facts and the user's new message, reply with JSON only:
{"new_facts": [...], "outdated": [...]}

new_facts: durable facts the message reveals about the user (identity, preferences,
circumstances, goals, skills, plans). Each is a short sentence starting with "User".
Skip greetings, questions, small talk, one-off requests, and facts already known.
outdated: numbers of known facts the message makes no longer true. Whenever you
mark a fact outdated, new_facts must contain the fact that replaces it.
Questions never make facts outdated.

Examples (known facts: 0: User is vegetarian, 1: User lives in Lisbon):
"I moved to Berlin last month." -> {"new_facts": ["User lives in Berlin"], "outdated": [1]}
"I just started learning Rust." -> {"new_facts": ["User is learning Rust"], "outdated": []}
"Where do I live, and what should I cook?" -> {"new_facts": [], "outdated": []}
"hi, how are you?" -> {"new_facts": [], "outdated": []}"""

OLLAMA_KEEP_ALIVE = "30m"

SYSTEM_PROMPT = """You are a helpful personal assistant with long-term memory.
Use what you remember about the user to personalise your answers, without
reciting the memories back unless asked.

What you remember about this user, oldest first. If two memories conflict,
the later one is true now (e.g. a newer city replaces an older one):
{memories}

IMPORTANT: by default keep replies under 60 words. For suggestions, name 2-3
options in one line each, without recipes, ingredient lists, code or steps.
Exception: when the user explicitly asks for detail ("give me the full recipe",
"show me the steps"), give a complete answer at whatever length it needs."""


class MemoryAgent:
    def __init__(self, user_id: str, memory: Memory | None = None, history_turns: int = 10):
        self.user_id = user_id
        self.memory = memory or Memory.from_config(mem0_config())
        self.history: list[dict] = []  # short-term memory: this session only
        self.history_turns = history_turns
        self._learning: threading.Thread | None = None
        self.last_learn_error: Exception | None = None

    def wait_until_learned(self) -> None:
        """Block until the previous turn's memory extraction has finished."""
        if self._learning:
            self._learning.join()
            self._learning = None

    def recall(self, query: str, limit: int = 8) -> list[dict]:
        self.wait_until_learned()  # don't search a store that's mid-write
        hits = self.memory.search(query, filters={"user_id": self.user_id}, top_k=limit)
        results = hits.get("results", [])
        return sorted(results, key=lambda h: h.get("created_at") or "")

    def extract(self, message: str, known: list[dict]) -> tuple[list[str], list[str]]:
        """One short LLM call: new facts in the message, and known facts it makes untrue.

        Replaces mem0's built-in ~8k-token extraction prompt, which takes minutes on a CPU.
        """
        known_text = "\n".join(f'{i}: {m["memory"]}' for i, m in enumerate(known)) or "(none)"
        raw = "".join(
            self._generate(
                [
                    {"role": "system", "content": EXTRACT_PROMPT},
                    {"role": "user", "content": f"Known facts:\n{known_text}\n\nUser message:\n{message}"},
                ],
                json_mode=True,
            )
        )
        try:
            data = json.loads(raw[raw.find("{") : raw.rfind("}") + 1])
        except (ValueError, AttributeError):
            return [], []
        known_texts = {m["memory"].strip().lower() for m in known}
        facts = [
            f.strip() for f in data.get("new_facts", [])
            if isinstance(f, str) and f.strip() and f.strip().lower() not in known_texts
        ]
        outdated = []
        for i in data.get("outdated", []):
            try:
                outdated.append(known[int(i)]["id"])
            except (ValueError, TypeError, IndexError):
                pass  # model referenced a fact that isn't in the list
        return facts, outdated

    def _learn(self, message: str) -> None:
        try:
            # Only the user's words: small models otherwise record the assistant's replies as facts.
            known = self.memory.search(message, filters={"user_id": self.user_id}, top_k=8).get("results", [])
            facts, outdated = self.extract(message, known)
            if not facts:
                outdated = []  # a fact is only retired when something replaces it
            for memory_id in outdated:
                self.memory.delete(memory_id)
            for fact in facts:
                self.memory.add([{"role": "user", "content": fact}], user_id=self.user_id, infer=False)
        except Exception as e:  # learning failing must never break the chat
            self.last_learn_error = e

    def warm_up(self) -> None:
        """Load the Ollama model into RAM now, so the first reply doesn't pay for it."""
        if self._is_ollama():
            llm = self.memory.llm
            llm.client.generate(model=llm.config.model, prompt="", keep_alive=OLLAMA_KEEP_ALIVE)

    def _is_ollama(self) -> bool:
        return type(self.memory.llm).__name__ == "OllamaLLM"

    def _generate(self, messages: list[dict], json_mode: bool = False) -> Iterator[str]:
        """Yield the reply in chunks. Ollama streams token by token; other providers yield once."""
        if not self._is_ollama():
            fmt = {"type": "json_object"} if json_mode else None
            yield self.memory.llm.generate_response(messages=messages, response_format=fmt)
            return
        llm = self.memory.llm
        kwargs = dict(
            model=llm.config.model,
            messages=messages,
            stream=True,
            keep_alive=OLLAMA_KEEP_ALIVE,  # default is 5 min; reloading the model costs ~15-30s
            options={"temperature": 0.1 if json_mode else 0.6, "num_ctx": 4096},
        )
        if json_mode:
            kwargs["format"] = "json"
        for chunk in llm.client.chat(**kwargs):
            yield chunk.message.content or ""

    def chat_stream(self, message: str, background: bool = True) -> Iterator[str]:
        memories = self.recall(message)
        memory_text = "\n".join(
            f"- [{(m.get('created_at') or '')[:10]}] {m['memory']}" for m in memories
        ) or "(nothing yet)"

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT.format(memories=memory_text)},
            *self.history[-self.history_turns * 2 :],
            {"role": "user", "content": message},
        ]
        parts = []
        for piece in self._generate(messages):
            parts.append(piece)
            yield piece
        reply = "".join(parts)
        self.history += [{"role": "user", "content": message}, {"role": "assistant", "content": reply}]

        # The "learning" step runs after the reply so the user isn't kept waiting.
        self._learning = threading.Thread(target=self._learn, args=(message,), daemon=False)
        self._learning.start()
        if not background:
            self.wait_until_learned()

    def chat(self, message: str, background: bool = True) -> str:
        return "".join(self.chat_stream(message, background))

    def all_memories(self) -> list[str]:
        self.wait_until_learned()
        items = self.memory.get_all(filters={"user_id": self.user_id})
        results = sorted(items.get("results", []), key=lambda m: m.get("created_at") or "")
        return [m["memory"] for m in results]

    def forget_everything(self) -> None:
        self.wait_until_learned()
        self.memory.delete_all(user_id=self.user_id)

    def close(self) -> None:
        self.wait_until_learned()
        self.memory.vector_store.client.close()
