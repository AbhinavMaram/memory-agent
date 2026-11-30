import argparse
import logging
import os
import threading
from pathlib import Path

# mem0 phones home by default and opens a second embedded Qdrant in ~/.mem0
# for it, which also locks out a second agent instance. Opt out unless the
# user explicitly set it. Must run before mem0 is imported.
os.environ.setdefault("MEM0_TELEMETRY", "False")

from dotenv import load_dotenv

HELP = "Commands: /memories  /forget  /quit"


def check_ollama(base_url: str, model: str) -> None:
    import ollama

    try:
        installed = {m.model for m in ollama.Client(host=base_url).list().models}
    except Exception:
        raise SystemExit(
            f"Can't reach Ollama at {base_url}. Install it from https://ollama.com and make sure "
            "it's running (it starts in the tray after install)."
        )
    if model not in installed and f"{model}:latest" not in installed:
        raise SystemExit(f"Model '{model}' isn't downloaded yet. Run:  ollama pull {model}")


def main() -> None:
    load_dotenv(Path(__file__).resolve().parents[2] / ".env")
    logging.getLogger("mem0").setLevel(logging.ERROR)

    parser = argparse.ArgumentParser(description="Chat with an agent that remembers you.")
    parser.add_argument("--user", default="default", help="whose memories to use")
    args = parser.parse_args()

    from .config import llm_config

    llm = llm_config()
    if llm["provider"] == "ollama":
        check_ollama(llm["config"]["ollama_base_url"], llm["config"]["model"])

    from .agent import MemoryAgent  # imported late so --help is fast

    print("Loading memory (first run downloads a small embedding model)...")
    agent = MemoryAgent(user_id=args.user)
    threading.Thread(target=agent.warm_up, daemon=True).start()  # load the model while you type
    print(f"Chatting as '{args.user}' using {llm['provider']}:{llm['config']['model']}. {HELP}\n")

    while True:
        try:
            text = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not text:
            continue
        if text == "/quit":
            break
        if text == "/memories":
            mems = agent.all_memories()
            print("\n".join(f"  - {m}" for m in mems) if mems else "  (no memories yet)", "\n")
            continue
        if text == "/forget":
            agent.forget_everything()
            print("  All memories deleted.\n")
            continue
        if agent._learning and agent._learning.is_alive():
            print("  (still saving what it learned last turn...)")
        print("agent> ", end="", flush=True)
        for piece in agent.chat_stream(text):  # words appear as the model writes them
            print(piece, end="", flush=True)
        print("\n")
        if agent.last_learn_error:
            print(f"  (couldn't save memories: {agent.last_learn_error})\n")
            agent.last_learn_error = None

    print("Saving memories...")
    agent.close()
