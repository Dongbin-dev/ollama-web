ollama-web is a terminal chat with a local Ollama model and MCP tool servers. You run on this code: a mistake here
can stop the next start. The user restarts ollama-web to try a change; you never start it yourself.

Files
- ollama_web.py (~2,000 lines), the chat itself:
  - answer() runs the model and its tool calls.
  - Chat holds one conversation (save, load, compact, retry).
  - check_context() and after_answer() handle a full context.
  - WORKING_RULES is the system prompt's rules.
  - Find a function with grep (e.g. "def answer"), then read_file with start_line. Don't read the whole file.
- servers/: the MCP servers, each run as its own process.
  - code.py has the file and command tools you use.
  - instructions.py loads OLLAMA.md files like this one.
- tests/run.py has all the tests. tests/fake_ollama.py is a fake Ollama: its reply depends on the last user
  message, and its docstring lists the trigger words.
- README.md is what users read: update it when behavior changes.

Testing
- `.venv/bin/python tests/run.py` runs everything (1-2 minutes; use timeout 300).
- `.venv/bin/python tests/run.py NAME` runs only the tests whose name contains NAME.
- All tests must pass before you call a task done.
- Test only with the fake Ollama. Never call the real model or start ollama-web from run_command: you are that
  model, and a second user slows this chat or evicts its cache.
- A new behavior gets a fake trigger (a word like "editme" in fake_ollama.py) and a check in tests/run.py.
- Write the check first and run it: it must fail before your change and pass after. Tell the user which check it was.

Rules
- Keep the secret-file blocklist in servers/code.py.
- Asking before a change stays the default; --yes and --dangerously-skip-permissions stay opt-in.
- ~/Desktop stays images-only for the model.
- Don't add API keys or other MCP servers.
- Keep the system prompt, the tool list and earlier messages the same for every step of a chat. A change to any of
  them makes Ollama re-read the whole chat, which takes minutes at 50k tokens.
- Match the code around you:
  - constants at the top, with a comment saying why;
  - short docstrings;
  - messages to the user as dim "[...]" lines in plain words.
- There is no git here. /undo takes back your last file change.
