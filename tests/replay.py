"""Replay a saved chat at a chosen point, with today's rules and settings, and check the answer.

A case file, tests/replays/NAME.json, holds one real failure (see the lyons-first-spelling one):

    {"chat": "ddfbe7c9-fda1-41ec-ad21-d2450059b1ab", "upto": 14, "think": "xhigh", "context": 32768,
     "question": "Sorry, for length, it's l-y-o-n-s.", "expect": ["lyons"], "reject": ["\\blions (galach|gulch)"]}

`context` (default ollama-web's 128k) must hold the kept chat: one that doesn't fit isn't replayed, because
Ollama would drop its start and the replay would test a different chat.

It loads that chat (find_chat), keeps its first `upto` messages, builds the system prompt as a new chat
would (the date, today's WORKING_RULES, the notes, the servers' instructions and the instruction files)
and sends the question with the tools off (answer(..., tools_off=True)): the question is about what the
chat already holds, so the model answers from the text it has. Each `expect`/`reject` pattern is a
case-insensitive regex; a run prints pass or fail for each, the seconds taken and the prompt/answer
tokens, writes the answer to scratch/replays/NAME-TIME.md, and exits non-zero if any check fails.

    .venv/bin/python tests/replay.py lyons-first-spelling  # the letters the user spelled (l-y-o-n-s), not "Lions"
    .venv/bin/python tests/replay.py lyons-first-spelling --think off --host http://127.0.0.1:11434 --chats DIR
    .venv/bin/python tests/replay.py lyons-first-spelling --model qwen4:35b-a3b-nvfp4  # another model than the default

This uses the real model and takes minutes per run (a 93k-token replay took 21 minutes with thinking).
"""

import argparse
import datetime
import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import ollama_web  # noqa: E402

HERE = Path(__file__).resolve().parent
REPLAYS = HERE / "replays"
REPLAY_ROOM = 0.9  # the kept chat may fill this much of the context; the system prompt and the answer need the rest


def load_case(name):
    """tests/replays/NAME.json, or NAME.json somewhere, or NAME as a path."""
    for path in (REPLAYS / f"{name}.json", Path(name), Path(name).with_suffix(".json")):
        if path.exists():
            return path, json.loads(path.read_text())
    raise SystemExit(f"no case file for {name!r} (looked in {REPLAYS}, and as a path)")


def run(case, case_path, host=None, chats_dir=None):
    """Ask a saved chat a question at a chosen point, with today's settings, and check the answer."""
    if host:
        ollama_web.OLLAMA_HOST = host
    if chats_dir:
        chats = Path(chats_dir)
        ollama_web.CHATS_DIR, ollama_web.DATA_DIR = chats, chats.parent
    found = ollama_web.find_chat(case["chat"])
    if not found:
        raise SystemExit(f"no saved chat has the ID {case['chat']} (use --chats to point at another folder)")
    path, data = found
    kept = data.get("messages", []) if case.get("upto") is None else data["messages"][:case["upto"]]
    think = case.get("think")  # true/false, or a level: "low", "medium", "xhigh"
    think = think if isinstance(think, str) else "on" if think else "off"
    context = case.get("context", ollama_web.DEFAULT_CONTEXT)
    need = sum(ollama_web.rough_tokens(m) for m in kept) + len(case["question"]) // 3
    if need > REPLAY_ROOM * context:
        raise SystemExit(f"the chat up to upto (~{need:,} tokens) doesn't fit in a {context:,}-token context, so "
                         f"Ollama would drop its start: set \"context\" in the case")

    ollama_web.start_ollama()
    model = case.get("model", ollama_web.DEFAULT_MODEL)
    capabilities = ollama_web.check_model(model)
    hub = ollama_web.McpHub(ollama_web.HERE / "mcp.json")
    opts = argparse.Namespace(model=model, think=think, keepalive="30m",
                             context=context, plain=True, private=True, verbose=False,
                             notify_after=0)
    try:
        chat = ollama_web.Chat(hub, opts, capabilities)
        chat._wait_for_warm_up()
        question = case["question"]
        # today's system prompt, the kept messages, then the question; nothing is saved
        chat.messages = [chat.messages[0], *kept, ollama_web.user_message(question, chat.cfg.vision)]  # as ask() does
        chat.unsaved = True
        print(f"[replaying {path.stem}: {len(kept)} messages, thinking {think}]")
        started = time.monotonic()
        stats = ollama_web.answer(hub, chat.cfg, chat.messages, False, markdown=False,
                                  context_limit=chat.cfg.num_ctx, tools_off=True)
        seconds = time.monotonic() - started
    finally:
        hub.close()
    # Only this run's messages: an empty answer must fail the checks, not match one from the saved chat.
    answer = next((m["content"] for m in reversed(chat.messages[len(kept) + 2:])
                   if m["role"] == "assistant" and (m.get("content") or "").strip()), "")
    prompt = stats.get("prompt_eval_count", 0)
    generated = stats.get("eval_count", 0)

    def matches(pattern, negate):
        found = re.search(pattern, answer, re.IGNORECASE)
        return (found is None) if negate else (found is not None), found

    passed = True
    for pattern in case.get("expect", []):
        ok, m = matches(pattern, False)
        passed &= ok
        print(f"  {'PASS' if ok else 'FAIL'} expect {pattern!r}" + (f"  ->  {m.group(0)!r}" if m else ""))
    for pattern in case.get("reject", []):
        ok, m = matches(pattern, True)
        passed &= ok
        print(f"  {'PASS' if ok else 'FAIL'} reject {pattern!r}" + (f"  ->  found {m.group(0)!r}" if m else ""))

    when = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    out_dir = ollama_web.HERE / "scratch" / "replays"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{case_path.stem}-{when}.md"
    out.write_text(f"# replay of {path.stem}, messages[:{len(kept)}], thinking {think}\n\n"
                   f"[{seconds:.0f}s, {prompt} prompt tokens, {generated} answer tokens] "
                   f"{'PASS' if passed else 'FAIL'}\n\n## question\n\n{question}\n\n## answer\n\n{answer}\n")
    print(f"[{seconds:.0f}s, {prompt} prompt tokens, {generated} answer tokens, answer in {out}]\n"
          f"{'PASS' if passed else 'FAIL'}")
    return 0 if passed else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("name", help="a case in tests/replays/NAME.json, or a path to one")
    ap.add_argument("--think", choices=["on", "off", "low", "medium", "high", "xhigh", "max"], help="override the case's thinking")
    ap.add_argument("--model", help="override the case's model (default ollama_web.DEFAULT_MODEL)")
    ap.add_argument("--host", help="Ollama URL (default ollama_web.OLLAMA_HOST)")
    ap.add_argument("--chats", help="a folder of saved chats (default ~/.ollama_web/chats)")
    args = ap.parse_args()
    case_path, case = load_case(args.name)
    if args.think:
        case["think"] = {"on": True, "off": False}.get(args.think, args.think)
    if args.model:
        case["model"] = args.model
    sys.exit(run(case, case_path, host=args.host, chats_dir=args.chats))


if __name__ == "__main__":
    main()
