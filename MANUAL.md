# ollama-web manual

How to install ollama-web and use it day to day. `README.md` has every detail.

## Install on a new Mac

You need an Apple silicon Mac with 32 GB of memory or more (the model is a 19 GB download). On a 16 GB Mac,
add ` qwen3.5:9b` after `install.sh` in step 3 for a smaller model.

1. On this Mac: `~/code/ollama-web/pack.sh`. It makes `ollama-web.tgz` on your Desktop (about 1 MB).
2. Copy that file to the new Mac's Downloads folder (AirDrop, or anything else).
3. On the new Mac, in Terminal:

   ```bash
   mkdir -p ~/code && tar xzf ~/Downloads/ollama-web.tgz -C ~/code && ~/code/ollama-web/install.sh
   ```

That's all. `install.sh` installs what is missing, and asks for your password once if it needs Homebrew:

- Homebrew (with Apple's command line tools), the Ollama app, Python, and the model (about 19 GB, the
  longest part).
- The Python packages, a browser for web pages, Graphviz for diagrams, and the GitHub CLI.
- Voice: the speech model (874 MB) and the small app that records the microphone.
- The `ollama-web` command in `~/.zshrc`, and `M-x ollama-web` in your Emacs `init.el`.

Then restart Emacs and run `M-x ollama-web`. The first time you hold F5, macOS asks whether "ollama-web Mic"
may use the microphone: click **Allow**.

Running `install.sh` again is safe: it skips what is done. `install.sh --dry-run` only shows what it would
do. If it says Emacs needs the `vterm` package, run `M-x package-install RET vterm` in Emacs.

Optional:
- `gh auth login`, so the model can read your GitHub pull requests.
- Claude Code, for `/claude`: on a Pinterest laptop ollama-web runs it through `ai-sandbox claude`, else
  through `claude`. If `install.sh` says it's missing, install it and sign in once
  (https://claude.com/claude-code).
- To keep your saved chats, copy `~/.ollama_web/` from this Mac to the new one.

## Start and stop

| To | Do |
|---|---|
| Open the chat | `M-x ollama-web` in Emacs (or go back to it if it's already open) |
| Continue your last chat | `C-u M-x ollama-web` |
| Use it in a terminal | `ollama-web` (add `--dangerously-skip-permissions` to match Emacs) |
| Quit | `/bye` or Ctrl-D. It prints the chat's ID, for `ollama-web --resume ID` |

While the model works, the Mac doesn't go to sleep by itself, so a long task goes on while you're away. Keep the
lid open: closing it still puts the Mac to sleep.

To get a new version after a change, quit with `/bye` and open it again. The first start after a change to
`requirements.txt` installs the new packages by itself.

## Ask by typing

- Type your question and press **Enter**.
- **Option+Enter** starts a new line. A paste stays one message, however long.
- **↑** brings back your earlier messages, also from past sessions.
- **Ctrl-C** clears the line, or stops an answer (in Emacs vterm: `C-c C-c`).
- **While it answers**, type your next message and press Enter: it waits in a grey line under the answer, and
  the model reads it after its current step (it can change course). Ctrl-C brings it back to the prompt, unsent.
- **Shift+→ / Shift+←** give the model more or less thinking for this chat: off, auto, low, medium, high,
  xhigh, max. It starts at xhigh; max is the most careful and the slowest. `/think LEVEL` changes where later
  chats start.
- The model's thinking shows as one grey line, `▸ thought for 12s`. **Ctrl-O** shows the last answer's
  thinking. In `M-x ollama-web`, **click** the line to read that thinking beside the chat (`q` closes it), or
  press `C-c C-o`.

## Ask by voice

- **Hold F5** (the key with the microphone) while you speak, and let go when you're done. What you said is
  sent at once, and shows as `>>> ...`.
- Or **tap F5**, speak, and tap F5 again. Option+V and `/voice` work too.
- Wait for the dim `● listening` line before you start speaking; it takes a moment to appear.
- **Ctrl-C** (`C-c C-c`) while it listens cancels. Nothing is sent.
- If it heard you wrong, press **↑** to bring the message back, fix it, and press Enter.
- The answer to a spoken question is **read aloud** while it is written, a sentence at a time, without
  code blocks or link addresses. Your next message, F5, or Ctrl-C stops it.
- `/speak on` reads every answer aloud, `/speak off` none, and `/speak voice` only answers to spoken questions
  (the default).
- English and Chinese both work. Answers are read in a voice made on this Mac: English in `af_heart`, Chinese
  in `zf_021`. `/speak NAME` picks another (`/speak` alone lists them; kept for later chats): `af_maple` or
  `hfc_female` for English, `zf_076`, `zf_077`, `zf_083` or `zf_088` for Chinese, or `mac` for macOS's own
  voices (Chinese in Tingting at 1.5 times its speed).
- The voices are set up once (~2 GB, about 3 minutes): `./install.sh` does it, or the first `/speak NAME`.
  Until then macOS reads aloud.
- Everything stays on this Mac, and the recording is deleted once it's text.

## Files, screenshots, pictures

- Put a file's path in your message, or drag the file into the chat: images and common documents (PDF, Word,
  Excel, PowerPoint, OpenDocument, Apple iWork, EPUB, email, notebooks) are attached.
- "Look at my latest screenshot" works: the model can see the pictures on your Desktop (only pictures).
- In Emacs, `M-x ollama-web-send-region` sends the selected text (or the whole buffer) with its file and
  lines; `M-x ollama-web-send-file` sends the file's path.
- When the model draws a diagram or shows a picture from the web, it opens beside the chat.

## Commands

Type `/help` in the chat for this list.

| Command | What it does |
|---|---|
| `/voice` | say your message (or hold F5) |
| `/speak on\|voice\|off` | read answers aloud: every one, only those to spoken questions, or none |
| `/speak NAME` | read them in that voice (`/speak` alone lists them; `mac`: macOS's) |
| `/retry [think]` | answer your last message again (`think`: with the most thinking, max) |
| `/think off\|auto\|low\|medium\|high\|xhigh\|max` | how much the model thinks, for this chat and later ones; `xhigh` is the default, `max` the slowest and most careful |
| `/copy [code]` | copy the last answer, or its last code block |
| `/undo` | take back the last file change the model made |
| `/resume [N\|ID\|WORD]` | list saved chats, search them, or continue one |
| `/clear` | start a new chat (the old one stays saved) |
| `/compact` | summarize the chat to make room (the full chat stays saved) |
| `/private [on\|off]` | stop saving this chat and what you type |
| `/export [FILE]` | save the chat as a Markdown file |
| `/remember TEXT` | add a note that every new chat reads; `/notes` shows them |
| `/claude TASK` | hand a task to Claude Code in `~/code` (costs Claude usage); it answers by `claude-rules.md` |
| `/claude on\|off` | Claude mode: every message goes to Claude Code, in one conversation (one running Claude Code, so only the first message waits for it to start), until `/claude off` |
| `/claude resume ID` | continue one of your Claude Code sessions (by its session ID); alone, show this chat's |
| `/model [NAME]` | list models, or switch to one, for this chat and later ones |
| `/context [SIZE]` | show the context size, or change it (e.g. `128k`) for this chat and later ones |
| `/tools` | list the tools the model can use |

## What the model can do

- Read and change files under `~/code`, and run commands there.
- Inspect, read, render, create, edit and convert common documents (PDF, Office, OpenDocument, iWork, EPUB, email,
  notebooks) under `~/code`, `~/Downloads`, and `~/Desktop`.
- Search the web and read pages; read your GitHub pull requests.
- Draw diagrams, keep a plan for long tasks, and hand big searches to a helper.

With `--dangerously-skip-permissions` (as in the Emacs setup above) it changes files and runs commands
without asking. Every change and command is printed, and `/undo` takes back file changes, but not what a
command did. Without that option it asks `Allow? [y/N]` first.

Chats are saved by themselves after each answer, in `~/.ollama_web/chats/`. A long chat is made shorter
by itself when it fills 85% of the context (about 111k tokens); `/resume` still has the full one.

## When something goes wrong

| What you see | What to do |
|---|---|
| `heard nothing` | Check System Settings > Sound > Input: is the right microphone picked? |
| `macOS hasn't let "ollama-web Mic" use the microphone` | Turn on "ollama-web Mic" in System Settings > Privacy & Security > Microphone |
| Holding F5 doesn't stop the recording | Tap F5 once more. (Emacs isn't passing on the key's repeats.) |
| F5 changes the screen brightness or starts Dictation | Turn on "Use F1, F2, etc. keys as standard function keys" in System Settings > Keyboard, or press fn+F5 |
| The first answer is slow | The model is loading (about 20 s), or a resumed chat is being read. A dim `[reading... 5s]` line shows it's working |
| A dim line says the chat is being read again | Ollama dropped its copy of the chat to free memory; it takes a few minutes, once |
| `Ollama isn't running` or a model is missing | ollama-web opens the Ollama app by itself; `ollama pull muse-glimmer-1.5:30b-nvfp4` gets the model |
| An error in the middle of an answer | It goes on by itself after a short wait (Ctrl-C stops it); after Ctrl-C, say "continue" |

## Tests

`.venv/bin/python tests/run.py` runs all the tests (about 10 minutes); `tests/run.py voice` runs only those
with "voice" in their name.
