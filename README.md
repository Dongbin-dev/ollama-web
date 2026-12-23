# ollama-web

Chat with a local Ollama model that can use tools from MCP servers. To install and use it, see
[MANUAL.md](MANUAL.md); this file has the details. Ships with:

- `web` (`servers/web.py`): `web_search`, and `web_fetch` for pages, PDFs and common office/ebook documents. Search uses DuckDuckGo; when it
  blocks automated searches (its bot check, which can last hours, and is common behind a company VPN, whose one
  address many people share), finds nothing or answers with pages that don't mention the search's words,
  DuckDuckGo Lite, then Brave Search, then Bing, then Wikipedia's own search (only articles, but it answered
  behind the company VPN when the others didn't; Wikipedia gets a program's name, as its robot policy asks).
  If none has matching results, the first ones found come with a note, so the model doesn't take them for
  "it doesn't exist". Or
  Ollama's web search API when `OLLAMA_API_KEY` is set (a key from https://ollama.com/settings/keys; the
  search needs usage credits or a paid plan there; searches then go to ollama.com, and DuckDuckGo is the
  fallback). Put `export OLLAMA_API_KEY=...` in `~/.zshrc` to use it (for `M-x ollama-web`, also
  `(exec-path-from-shell-copy-env "OLLAMA_API_KEY")` in init.el). When a site blocks simple readers with a bot check, or a page needs JavaScript,
  `web_fetch` opens it in a real browser out of sight: Playwright's Chromium (~200 MB; the launcher and
  `install.sh` install it), else Google Chrome, with a fresh profile each time, so none of your logins or
  cookies. Chrome is skipped when the company's settings stop programs from controlling it
  (`RemoteDebuggingAllowed`, as on Pinterest laptops: it would time out). Some bot checks still refuse it. If neither browser starts, later pages don't
  try again (each try can take 30 s) until ollama-web starts again. Addresses as browsers show them, with
  spaces or Chinese in them, work too.
- `github` (`servers/github.py`): read-only pull requests through the GitHub CLI and your own sign-in
  (`gh auth login` once): list (in a repo, or yours anywhere with `@me`), view with reviews and comments,
  diff, and CI checks. It can't change anything: it only runs `gh pr list/view/diff/checks` and
  `gh search prs`.
- `code` (`servers/code.py ROOT --read-only DIR... --images-only DIR... --undo-dir DIR --scratch DIR`): `list_dir`,
  `find_files`, `grep`, `read_file` (text and common documents), `read_image` (also QEMU's `.ppm` screendumps, and SVG drawn
  1024 px long; `region` shows part of an image enlarged, e.g. a 1px text cursor), `git` (status, log, diff, show, blame; read-only, so it needs no
  approval), `edit_file` / `write_file`, and `run_command` under ROOT (`~/code` in `mcp.json`). The file tools
  can also read, never change, the read-only folders, and see only images and folders in the images-only
  ones: `~/Desktop`, for screenshots ("look at my latest screenshot" works through `list_dir` with
  `newest_first`), without its documents, and `~/.ollama_web/pictures`, so the model can look at its own
  pictures again. An SVG counts as a picture there; `read_file` still reads an SVG's text. Paths may be typed in any letter
  case, as macOS disks allow; git, grep and the rest get the names as the disk spells them. They can't reach
  anything else (symlinks included), never write inside `.git`, and never show or write secret files (`.env`,
  `*.pem`, `.npmrc`, ...,
  in any letter case). `run_command` runs a shell command in a folder under ROOT with your terminal's
  environment (`"inheritEnv": true`) and a timeout (default 120s, max 600s); its output shows as it runs,
  and Ctrl-C or quitting stops it. `read_file` shows each line as its number, `→`, then the line. If the
  text `edit_file` should replace has the wrong indentation, off by the same amount on every line (models
  often count the number column into it), it still matches the one place where it is, and the new text is
  shifted the same way; otherwise the error shows the file's closest lines. Every write shows you the diff,
  and every command its text, and asks `Allow? [y/N]` (MCP elicitation). Each write first saves what it
  replaces in `~/.ollama_web/undo`, so `/undo` can put it back. The model keeps its temporary files (test scripts, screenshots, logs) in `scratch/`
  here instead of in your projects; files there older than 7 days are deleted when the server starts.
- `docs` (`servers/docs.py ROOT... --read-only DIR... --undo-dir DIR`): `doc_info`, `doc_read`, `doc_render`,
  `doc_create`, `doc_edit`, and `doc_convert` for common document formats — PDF (`.pdf`, including scanned page
  rendering, merge/split/rotate), Word/rich text (`.docx`, `.doc`, `.rtf`, `.rtfd`), Spreadsheets (`.xlsx`,
  `.xls`, `.ods`, `.csv`, `.tsv`), Presentations (`.pptx`, `.ppt`, `.odp`), Apple iWork (`.pages`, `.numbers`,
  `.key` — genuine Keynote archives/bundles only; private `.key` files are refused), Ebooks (`.epub`), Email
  (`.eml`, `.msg`), Safari WebArchives (`.webarchive`), and Jupyter Notebooks (`.ipynb`). Configured in `mcp.json`
  for `~/code`, `~/Downloads`, and `~/Desktop` (`~/Documents` stays private). Every create, edit, or conversion
  shows a diff/preview for approval (`Allow? [y/N]`) and saves an undo backup in `~/.ollama_web/undo` for `/undo`.

`--yes` skips those questions (they're still printed), except for commands that look destructive or could
send files out (`sudo`, `rm`, `git push`/`reset --hard`/`checkout .`, `curl ... | sh`, `curl -d @file`, `scp`,
...), which always ask. Once web content is in the chat (a web tool's result, a picture from the web, or a
command with a web address, `curl` or `wget` in it), `--yes` pauses and everything asks again until
`/clear`, because a page could be steering the model. The checks are heuristics, not a sandbox: keep
private documents out of the readable folders.

`--dangerously-skip-permissions` never asks: every change and command runs as if you had typed it, including
the destructive ones and after web content (only `/undo` still asks, since you started it). The changes and
commands are still printed, and `/undo` can take back file changes, but not what a command did.

Images and documents: mention a file's path in your message (or drag the file into the terminal) and it is
attached, from anywhere on disk: images for the vision model (scaled to 1568 px with macOS `sips`;
HEIC/WebP/etc. converted to JPEG, SVG drawn as PNG), and common documents (PDF, Word, Excel, PowerPoint,
OpenDocument, Apple iWork, EPUB, email, WebArchive, notebooks, CSV/TSV) as their extracted text (about the first
40,000 characters; private `.key` files are skipped). A screenshot can
also be named alone ("Screenshot 2026-11-19 at 3.58.37 PM", found in the screenshot folder). Names typed with
a plain space where macOS puts a special one (before AM/PM), in another case, or (for the file tools) without
the extension still match.

```bash
./ollama-web                   # interactive chat (/help lists commands)
./ollama-web "question"        # one-shot
./ollama-web --resume          # continue your most recent chat (also works with a one-shot question)
./ollama-web --resume 3f2a1b9c # continue the chat with this ID (its first 8 characters are enough)
cat error.log | ./ollama-web "why does this fail?"   # piped input is added to the question
./ollama-web --model qwen2.5:7b --think on --verbose
./ollama-web --private         # nothing saved: no chat file, no input history
```

The default model is Meta's Muse Glimmer 1.5 30B, `muse-glimmer-1.5:30b-nvfp4`, the MLX build for Apple silicon;
elsewhere use `--model muse-glimmer-1.5:30b`. It takes 19 GB, so it fits a 32 GB Mac. Artificial Analysis's index
scores it 31, `qwen4:35b-a3b-nvfp4` 24 (36 GB, needs a 48 GB Mac), but on an M4 Pro qwen4 reads a chat about 6
times as fast and writes about 3 times as fast (it uses ~3B of its parameters a token; Glimmer uses all of them).
`/model` lists installed models and `/model NAME` switches the chat to one, and later chats start with it
(kept in `~/.ollama_web/settings.json`); `--model NAME` is for one session, and `--resume` continues with the
chat's model. What a model can't do (tools, thinking, images) is turned off for it. If Ollama isn't running, the Ollama app is opened; if the model
isn't installed, startup says so and lists the installed ones.

## In the chat

- ↑/↓ recall earlier messages, also from past sessions. A paste stays one message however many lines it
  has: paste, add your question, press Enter. Option+Enter (Esc, Enter; in Emacs vterm also Shift+Enter)
  starts a new line. Ctrl-C clears the line; Ctrl-D or `/bye` exits. A dim line under each answer marks where
  the next `>>>` prompt starts.
- While the model works you can type your next message, as in Claude Code: it shows in a grey `>>>` line under
  the output (the keys never land in the answer), and Enter queues it (`[1 queued]`; a paste stays one message,
  Option+Enter starts a new line). The model reads queued messages right after its next tool step, so it can
  change course mid-task; if it calls no more tools, they're sent after the answer, in order. A queued command
  (e.g. `/think low`) waits until the answer is done, and so does everything queued after it. Ctrl-C stops the
  answer and puts what was queued or half-typed back at the prompt, unsent (also a message the model got just
  before the stop: the stopped part of the answer is dropped). A question such as `Allow? [y/N]` takes the keys
  while it waits, so a queued message can't answer it.
- Answers are formatted as they stream (bold, `code`, headings, lists, tables), wrapped at words with
  bullets lined up. Links show as their text and a number, with the addresses listed at the end; code
  blocks get a thin frame and print as written so they copy cleanly, and `/copy code` copies the last one
  (`/copy` the whole answer).
  `--plain` (or `NO_COLOR`) prints answers as written. While the model reads, a dim `[reading... 5s]`
  line shows it's working (`[reading the chat... 5s]` while a first prompt waits for the startup pre-read: model
  load and, for `--resume`, the chat; minutes for a big one), and answers that take 45s or more end with a macOS notification
  (`--notify-after`).
- Voice: hold F5 (the key with the microphone; also Option+V) while you say your message, and let go; or tap it,
  speak, and tap it again (or press Enter; `/voice` starts it too). What you said is sent at once, after what
  you had typed, and shows as `>>> ...`; ↑ brings it back to fix and send again, and Ctrl-C stops the answer.
  Ctrl-C while it listens cancels (`C-c C-c` in Emacs vterm). A terminal never hears a key let go, but a held key repeats, so the recording ends half a second after
  the repeats stop. The answer to what you said is read aloud as it is written, a sentence at a time, without
  code blocks or link addresses; your next message, F5 or Ctrl-C stops it. `/speak on` reads every answer,
  `/speak off` none, `/speak voice` goes back to the default. The voices are made on this Mac: English in
  `af_heart` (Kokoro; also `af_maple`, or `hfc_female` of Piper), Chinese in `zf_021` (Kokoro's Chinese model;
  also `zf_076`, `zf_077`, `zf_083`, `zf_088`), each a sentence at a time while the last one plays. `/speak NAME`
  picks one (kept for later chats; `/speak` alone lists them), `/speak mac` goes back to macOS `say` (for Chinese
  a native voice at 1.5 times its speed, Tingting, or a Premium or Enhanced one you downloaded in System
  Settings > Accessibility > Spoken Content). They run in a helper with a Python 3.12 of its own
  (`requirements-voice.txt`), set up once in `~/.ollama_web/voice/tts` (~2 GB, about 3 minutes: by
  `./install.sh`, or the first `/speak NAME`); until then macOS reads aloud, and says how to set them up. The
  helper ends after 10 minutes with nothing to say, freeing its memory: 1.5 GB for English, 2.6 GB with
  Chinese too (2.0 GB with `af_maple`, as it and the Chinese voices share a model).
  It all stays on this Mac: a small app of ollama-web's own records the microphone (built once with `swiftc`
  from `mic.swift` into `~/.ollama_web/voice/`; the first time, macOS asks whether "ollama-web Mic" may use
  the microphone), and Whisper turns the recording into text in about a second, in the language you speak
  (large-v3-turbo through whisper.cpp; 874 MB, downloaded on first use). The recording is deleted at once.
  The app is needed because a program in a terminal counts as the terminal app, and Emacs.app can't be given
  the microphone. If it hears nothing, check System Settings > Sound > Input; if macOS said no, allow it in
  System Settings > Privacy & Security > Microphone.
- Thinking is `xhigh` by default: the model thinks a lot at every step (Artificial Analysis's index scores Glimmer
  1.5 31 at xhigh, qwen4 35B-A3B 24 at xhigh, and qwen3.8 27B 20.1 at xhigh, 17.5 at medium, 15.7 at low and 10.0
  without thinking). **Shift+→ / Shift+←** at the prompt give more or less thinking for that chat: off, auto, then
  the model's own levels (Glimmer 1.5: low, medium, high, xhigh; qwen4: low, high, xhigh; qwen3.8: low, medium,
  xhigh). Glimmer 1.5 has no off: off (and auto's steps without thinking) think about as much as low.
  `/think LEVEL` sets it for this chat and later ones (kept in `~/.ollama_web/settings.json`), and `--think LEVEL` for one
  session; `/think` alone lists the model's levels. `on` is the model's own default level (Glimmer 1.5: xhigh). A model
  without a level (e.g. no max) uses its default one. `auto` thinks for the first step of a message that looks hard
  (errors, code, "why", math, design), and in long tool chains only at the steps that decide most (~2,500 tokens, a
  few minutes in a long chat, each time). `/retry` answers your last message again; `/retry think` does it with the
  most thinking (xhigh for Glimmer 1.5 and qwen4).
- The thinking itself isn't shown: a grey `▸ thinking 5s` line while the model thinks becomes
  `▸ thought for 12s` before its answer or tool call. **Ctrl-O** at the prompt shows the last answer's
  thinking, in grey. In `M-x ollama-web` a click on a `▸ thought for` line shows that step's thinking in a
  window beside the chat (`q` closes it), and `C-c C-o` is the Ctrl-O (Emacs often has C-o for something
  else); a chat started from a shell in vterm has only Ctrl-O. Saved chats
  keep the thinking. Notes (tool calls, `[reading... 5s]`) are grey too: Emacs vterm can't show dim text.
- Before its first file change for a message the model must say what is wrong, with file:line, and every 25
  tool calls what it now knows (with `auto`, it thinks for both). In a replay of a real debugging chat, that
  is what turned a wrong fix into the right one. When it stops calling tools after changing files, it is
  asked once for the check behind each change (a test or run that would have failed without it), so it
  can't end "fixed" untested.
- If Ollama fails mid-answer (e.g. its runner crashed or it restarted), the chat shows the error and goes on by
  itself after a short wait (5 s, then longer each time, up to 5 minutes; Ctrl-C stops it), so a task doesn't wait
  for you while you're away: the message is sent again if none of it was kept; if tools had already run, their
  results are kept and the model is told to continue. After Ctrl-C, say "continue": the results of a step stopped
  midway are kept too, and its other calls say they were stopped, so nothing runs twice unknowingly.
- `/undo` takes back the last file change the model made in this ollama-web (if it made none, the last one
  another ollama-web made, which it says), after showing the diff; the model is told.
- `/claude TASK` hands TASK to Claude Code in `~/code`: through `ai-sandbox claude` on a Pinterest laptop,
  else your own `claude`. It runs unattended like your usual Claude sessions
  (`--dangerously-skip-permissions`), showing each step it takes, and its answer as it writes it. One
  Claude Code process serves the whole conversation, so only its first message waits for Claude Code to
  start (its hooks, MCP servers and the sandbox: about 4 s). Its answer is Claude's own:
  `claude-rules.md` here tells it to answer with only the answer, plus a next step or a question when one
  is really useful (no narration, recaps, praise or offers). Add your own rules to that file; only
  ollama-web's runs read it (`--append-system-prompt`), not your other Claude sessions.
  **`/claude on`** is Claude mode: every message you type or say goes to Claude Code (the prompt is
  `claude>>> `), until `/claude off`; commands still work, and the local model sees what was said when you
  go back to it. `/claude on` starts Claude Code at once, while you type; `/claude off` ends it, and shows
  the conversation's session ID (also shown when you quit): `claude --resume ID` in `~/code` continues it in
  Claude Code itself. Later `/claude` tasks, and `/claude on` after `/claude off`, continue the same Claude
  conversation, also after `--resume`; `/claude new [TASK]` starts over. `/claude resume ID` continues one of
  your own Claude Code sessions instead (any folder's, by its session ID; close it in the other Claude Code
  first); `/claude resume` alone shows this chat's. Every task uses Claude (and its cost); only you can start one, not the
  local model.
- Every chat is saved after each answer, under an ID like Claude Code's session IDs (a UUID), shown when you
  quit: `[resume this chat with: ollama-web --resume ID]`. `/resume` lists recent chats with their IDs,
  `/resume WORD` searches them, and `/resume N` or `/resume ID` continues one; `/clear` starts a new chat and
  keeps the old one. A compacted chat keeps its ID; the full chat before it gets a new one. A resumed chat is pre-read
  while you type (one with images up to the message with the first image). `/export [FILE]` saves the chat as Markdown, and `/private`
  stops saving it (what was saved is deleted: the chat, the full versions kept when it was compacted, and its
  pictures).
- Notes: `/remember TEXT` adds a line to `notes.md` in this folder, which every new chat reads, like Claude
  Code's `~/.claude/CLAUDE.md` (who you are, how you like answers); `/notes` shows it, and you can edit the file.
- Project instructions, like a project's CLAUDE.md: a folder's `OLLAMA.md`, else its `AGENTS.md`, else its
  `CLAUDE.md`. New chats read the files of the folder you start in and of the folders above it, and the model
  gets a folder's file with its first tool result there (once per chat; again after compaction). A line that is
  only `@file.md` pulls in that file. Each file is cut at 12,000 characters (~3k tokens). An empty `OLLAMA.md`
  keeps a folder's other file (e.g. one written for Claude) away from the model. Notes for a folder that you'd
  rather keep out of its repo go in `instructions/` here, by the folder's path under your home folder:
  `instructions/code/Mayax.md` is for `~/code/Mayax`, after the folder's own file. `/notes` lists the files in use.

The context is 128k tokens (Ollama's own default here is 32k). `/context SIZE` (e.g. `/context 256k`) changes it for the chat (Ollama loads the model again with it) and later ones (kept in
`~/.ollama_web/settings.json`), `--context TOKENS` for one session; `/context` alone shows it. Glimmer 1.5 needs
about 13 KB of memory per token of context, so a full 128k chat adds ~1.7 GB (qwen4: 20 KB, ~2.5 GB; qwen3.8 27B:
64 KB, ~8 GB); a longer chat also re-reads more slowly when it isn't cached (Glimmer 1.5: ~120 tokens/s at the
start, ~85 by 90k tokens, so a 97k-token chat took ~16.5 minutes before the answer started; qwen3.8 27B: ~13
minutes for 75k; qwen4 read and answered a 98k-token one in ~5 minutes; ollama-web waits up to an hour for
Ollama's first reply). Ollama drops its copy of a chat when memory runs low;
when a step then reads the chat again for a minute or more, a dim line says so. `--compact-at TOKENS` (default
128k, the context's size; 0 = only near the context's end, whatever its size) keeps a chat under that many tokens:
lower makes that re-read shorter (qwen3.8 27B: ~4 minutes at 32k, ~10 at 64k, ~14 at 82k), but at 32k a long code
task on qwen4 compacted every few minutes, each summary losing detail. Once a chat fills 70% of the context (or
nears `--compact-at`), each answer ends with how full it is. At 85% (or past `--compact-at`) ollama-web first cuts the old tool results (long command output, file reads, images) down
to a short start and end and drops the model's thinking at the older steps (about half of a long task's chat),
leaving the questions, answers, tool calls, decisions and findings word for word; the last 2 questions stay
whole, and of a long task the last 8 steps. If that doesn't bring the chat back under 70%, nothing is cut and it
is compacted automatically, because past 100% Ollama silently drops the oldest messages. A long chain of tool calls stops before it would overflow (or once it passes `--compact-at`), keeping its results; the
chat is shortened or compacted and the model goes on by itself, as often as it takes to finish (Ctrl-C stops it; a
message you type reaches it at its next step). The summary keeps the findings it gave you and marks each conclusion checked or unchecked;
the model goes on with the summary's next step, building on what it marks checked (qwen4 had spent whole stretches
re-checking it).
`/compact` summarizes the chat any time (it doesn't cut first), and the model continues from the summary
(the full chat stays in `/resume`).
The checkpoint and the done-check count the whole request's tool calls, across compactions. If one step's results
would fill the context past 95% (too full even to summarize), its longest ones are cut as old ones are. A tool loop
that paused early (the model was loaded with a bigger context than asked) goes on by itself.
A step with no text and no tool call is asked again, up to twice in a row, and isn't kept, and so is an empty
summary: qwen4 once ended a long task that way while the user was away, its thinking broken off into tool-call tags
(1 step in ~2,800). After a third one, or a summary that fails, it waits and goes on by itself, as after an error. While the model works, the Mac doesn't go to sleep by itself (`caffeinate -i`, until the task is
done); the display may still turn off, and closing the lid still sleeps.

Cutting re-reads the chat from the first cut on (qwen4 on the M4 Pro: 89k tokens in about 2.5 minutes; qwen3.8 27B:
~5 minutes for 40k; Glimmer 1.5 about as long); it runs only where compaction would have run, and only when it
frees enough room, so a chat that is compacted anyway isn't re-read first.

  For a task of 3 or more steps, the model keeps its plan in a built-in `update_plan` tool (`/tools` lists it):
  it calls it at the start and again as a step starts or finishes, sending the whole list each time. The plan
  shows as `✓`/`▶`/`·` lines, is saved with the chat, and—because ollama-web keeps it, not the model—comes back
  after compaction, so a long task keeps its place even when the chat is summarized. Every 25 tool calls the
  checkpoint shows the plan again, so the model updates a step it finished.

  For a question that needs more than about 5 files read (survey a folder, find every place a value is set), the
  model is told to hand it to a built-in `ask_helper` tool instead of reading them itself (`/tools` lists it). The helper runs a second model loop in its own fresh
  context with the read-only tools that stay on this computer, and returns only its short answer (with file:line,
  cut to 4,000 characters), so the main chat keeps the conclusion without the 20-60k tokens of files the helper
  read. The helper's steps show dim and indented (`  helper › [read_file] ...`), and it makes at most 40 tool
  calls; after those, or if its own context fills first, it is asked to answer from what it has read. It can't change files or run commands, and—being a separate loop—it can't start its own helper or touch
  the plan. It can't see the main chat, so the task must carry everything the helper needs to know.

  Pictures: when you ask for one, or when how things connect is hard to follow in words, the model can draw a
  diagram with the built-in `draw_diagram` tool, as SVG it writes or, with Graphviz installed (`brew install
  graphviz`), as a graph Graphviz lays out. With a web server in `mcp.json`, `show_web_picture` shows a picture
  from the web (for a page's address, the model gets the page's pictures to pick from). Each picture is saved in
  `~/.ollama_web/pictures/`, its path is printed (`[picture: ...]`), and in Emacs's vterm it opens in a window
  beside the chat (in Preview when Emacs runs in a terminal). The model gets it back as an image (macOS `sips`
  draws SVG at 1024 px, ~1,000 tokens), so it sees what you see and can redraw a messy one; it's told the
  picture's path, and can look at it again with `read_image`. A web picture counts
  as web content: `--yes` pauses after it. A chat that isn't saved (`/private`) keeps its pictures only until
  ollama-web ends.

  A cost to know (unverified; measure it): Ollama likely keeps one cached prompt per model slot, so the
  helper's requests replace the main chat's cached prompt, and the main chat's next step re-reads its whole
  chat once (~5-7 minutes at 40k tokens). Setting `OLLAMA_NUM_PARALLEL` to 2 or more may avoid that, at the
  cost of more memory. The helper prints its token count when it finishes, so you can see the cost.

Chats, undo copies, pictures and input history live in `~/.ollama_web/` (owner-only). Chats hold everything
you and the tools saw, such as file contents and pasted logs; delete files in `~/.ollama_web/chats/` to
forget a chat. The system prompt also carries working rules (read before editing, verify before claiming
success, trace a bug to its file:line and check every condition on the way, re-read the code when checks fail,
treat summaries and handoffs as leads, report errors, don't re-fetch what's already in the chat, answer only what
was asked). Every 25 tool calls in one answer, the model is asked to tell you in a few lines what it now thinks
and on what evidence, so a long run can't follow a wrong idea unnoticed.

## Setup, Emacs, tests

- `./pack.sh` packs the project for another Mac (`~/Desktop/ollama-web.tgz`), and `./install.sh` sets up a
  new Mac: Homebrew, the Ollama app, Python 3.11+, the model, a browser for web pages (Playwright's
  Chromium), the GitHub CLI, Graphviz for diagrams, voice (`voice.py setup`: the speech model,
  the microphone app and the voices for reading aloud), the `ollama-web` alias, and `M-x ollama-web` in Emacs's `init.el`; it says where to get
  Claude Code (for `/claude`) when neither `claude` nor `ai-sandbox` is there
  (`./install.sh --dry-run` shows what it would do; `./install.sh qwen3.5:9b` for a 16 GB laptop,
  and chats then start with that model). An older `init.el` line that passes `--context` would win over
  `/context`, so it says to remove it. The
  first run of `ollama-web` creates `.venv` and installs `requirements.txt`, and later runs install it again
  when it changes.
- Emacs (`emacs/ollama-web.el`, autoloaded from `~/.emacs.d/init.el`): `M-x ollama-web` opens the chat in a
  vterm buffer (`C-u` resumes the last chat), `M-x ollama-web-send-region` pastes the region (or the buffer)
  into it as one message labeled with its file and lines, and `M-x ollama-web-send-file` puts the file's path
  in for the model to read. The chat's pictures open beside it through vterm (`vterm-eval-cmds`); `init.el`
  registers that, so it also works when `ollama-web` was started from a shell in vterm. Only image files in
  `~/.ollama_web/pictures/` are shown, since any program in a vterm can ask. The thinking click and `C-c C-o`
  are only in `M-x ollama-web`'s buffer, which tells the chat so (`OLLAMA_WEB_EMACS=1`); without it the chat
  doesn't hand Emacs its thinking.
- `.venv/bin/python tests/run.py` runs the tests (about 10 minutes): unit checks and chats against a fake
  Ollama (`tests/fake_ollama.py`). They don't use the model or the network, and keep all their files in a
  temporary folder. The exception is voice input: it runs the real microphone app (reading a file `say` made,
  not the microphone) and Whisper's smallest model, downloaded once (78 MB) into `scratch/whisper/`.
  - Replays: `.venv/bin/python tests/replay.py NAME [--think on|off] [--host URL] [--chats DIR]` asks a saved
    chat a question at a chosen point, with today's rules and settings, and checks the answer against
    `expect`/`reject` regexes, so a change to the rules or to ollama-web can be tried on a real failure
    instead of guessed. A case is `tests/replays/NAME.json` (see `lyons-first-spelling.json`): the chat and the point
    in it (`upto`, the messages kept), the `context` that holds them (default 128k; a chat that doesn't fit isn't
    replayed, since Ollama would drop its start), the question, and the patterns a right answer must say (and must not).
    The chat is cut at that point, the system prompt and tools are built as a new chat's would, and the
    question is asked with the tools off (it's about what the chat already holds). Each run prints pass or
    fail per pattern, the seconds and the prompt/answer tokens, and writes the answer to
    `scratch/replays/NAME-TIME.md`; it exits non-zero if any check fails. `--think on|off` overrides the
    case's thinking. This uses the real model and takes minutes per run: a 93k-token replay took 21 minutes
    with thinking, so it isn't part of `tests/run.py`. Run `.venv/bin/python tests/replay.py
    lyons-first-spelling` when the model is free.

## Adding an MCP server

Add an entry to `mcp.json`. It uses the same `mcpServers` format as Claude Code / Claude Desktop:

```json
{
  "mcpServers": {
    "web": { "command": ".venv/bin/python", "args": ["servers/web.py"] },
    "files": { "command": "npx", "args": ["-y", "@modelcontextprotocol/server-filesystem", "~/Desktop"] },
    "remote": { "type": "http", "url": "https://example.com/mcp", "headers": { "Authorization": "Bearer ${TOKEN}" } },
    "old": { "command": "npx", "args": ["-y", "some-mcp-server"], "disabled": true }
  }
}
```

- Stdio servers start in this directory; relative paths resolve against it. `${VAR}` expands.
- Remote servers: `"type": "http"` (streamable HTTP) or `"sse"`.
- Server stderr goes to `logs/<name>.log`.
- If two servers expose the same tool name, the later one is renamed `<server>__<tool>`.
- Every enabled tool is described to the model on each turn; keep the set small for local models.
- A server's read-only tools that reach the outside world (MCP `readOnlyHint` and `openWorldHint`) pause
  `--yes` once they've been used in a chat.
