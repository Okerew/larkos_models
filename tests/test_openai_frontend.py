"""Basic client script for the Larkos OpenAI frontend.

Curls http://127.0.0.1:8421/v1/chat/completions the python way:
plants three facts about the user (forcing memorize calls), then
asks in a second request what it remembers (forcing recall calls),
and prints both answers. Stdlib only, no extra deps.

Start the frontend and the api first, then: python test_openai_frontend.py
"""

import json
import urllib.error
import urllib.request

BASE_URL = "http://127.0.0.1:8421/v1/chat/completions"

PROMPT = (
    "You have a persistent memory service available through tools: "
    "larkos_memorize, larkos_recall, larkos_check_consistency, "
    "larkos_infer, larkos_train, larkos_memory_status, "
    "larkos_memory_locate, larkos_memory_reencode and "
    "larkos_memory_remove. This "
    "memory survives between sessions - it is "
    "your ONLY long-term memory. Follow these rules strictly: "
    "before answering anything that could depend on earlier "
    "context, call larkos_recall with the topic as the query, "
    "never claim "
    "you don't remember something without recalling first. Every "
    "durable fact the user states - call larkos_memorize with that "
    "fact rephrased as one clear self-contained sentence, in the "
    "same turn. Before asserting 'you told me X', call "
    "larkos_check_consistency and report the verdict. At the end, "
    "list every memory operation you performed with its step "
    "number and tier.\n\n"
    "Now: remember that my name is Witold, my cat is called Moss, "
    "and I am building Larkos - a self-learning model with a C-side "
    "memory hierarchy. Then tell me what you now know about me, "
    "citing each memory tool call you made."
)

FOLLOW_UP = (
    "New session. What do you remember about me? Recall before you "
    "answer and cite the memories you found with their tier and "
    "similarity."
)


def chat(messages: list[dict]) -> str:
    body = json.dumps(
        {
            "model":    "larkos",
            "messages": messages,
        }
    ).encode()
    req = urllib.request.Request(
        BASE_URL,
        data=body,
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=300) as resp:
            out = json.loads(resp.read())
    except urllib.error.HTTPError as e:
        # the 502 body carries the real upstream error message
        print(f"HTTP {e.code} from the frontend:")
        print(e.read().decode(errors="replace"))
        raise SystemExit(1)
    return out["choices"][0]["message"]["content"]


def main() -> None:
    print("turn 1: planting facts (forces memorize)")
    print("-" * 60)
    print(chat([{"role": "user", "content": PROMPT}]))
    print()

    print("turn 2: fresh session, asking what it remembers")
    print("(forces recall, no conversation history carried over)")
    print("-" * 60)
    print(chat([{"role": "user", "content": FOLLOW_UP}]))
    print()

    print(
        "VERDICT: if turn 2 knows Witold / Moss / Larkos without "
        "any prior context, the memory roundtrip works"
    )


if __name__ == "__main__":
    main()
