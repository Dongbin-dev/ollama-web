#!/usr/bin/env python3
"""Chat with a local Ollama model that can use tools from MCP servers.

Servers are listed in mcp.json, in the "mcpServers" format Claude Code and Claude Desktop use:
  stdio:  {"command": "...", "args": [...], "env": {...}, "cwd": "..."}
  remote: {"type": "http" | "sse", "url": "...", "headers": {...}}
Add "disabled": true to keep a server configured but off, and "inheritEnv": true to give a stdio
server your full environment instead of the SDK's safe subset. Stdio servers start in the config
file's directory, so relative paths resolve against it. ${VAR} in args/env/headers expands.

Usage: ollama-web [--model muse-glimmer-1.5:30b-nvfp4] [--think auto|off|on|low|medium|high|xhigh|max] [--keepalive 30m]
                  [--config mcp.json] [--yes | --dangerously-skip-permissions] [--resume [ID]] [--verbose]
                  [prompt]
"""

import argparse
import asyncio
import atexit
import base64
import codecs
import concurrent.futures
import contextlib
import dataclasses
import datetime
import difflib
import fcntl
import functools
import hashlib
import http.client
import json
import os
import queue
import re
import select
import shutil
import stat
import subprocess
import sys
import signal
import termios
import threading
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
import uuid
from contextlib import AsyncExitStack, contextmanager
from pathlib import Path

import claude_code
import pictures
import voice
from servers.documents import ALL_DOC_EXTENSIONS, doc_text, is_bundle, is_document, is_keynote, is_pdf, pdf_text
from servers import instructions as instruction_files
from servers.images import find_file, image_problem, load_image

try:
    from mcp import Client, StdioServerParameters, stdio_client
    from mcp.client.sse import sse_client
    from mcp.client.streamable_http import streamable_http_client
    from mcp.shared._httpx_utils import create_mcp_http_client
    from mcp.types import ElicitResult
    from prompt_toolkit import PromptSession
    from prompt_toolkit.application import run_in_terminal
    from prompt_toolkit.document import Document
    from prompt_toolkit.history import FileHistory
    from prompt_toolkit.key_binding import KeyBindings
    from wcwidth import wcswidth, wcwidth  # installed with prompt_toolkit
except ImportError:
    sys.exit("A required package is missing: run ./ollama-web, or .venv/bin/pip install -r requirements.txt")

HERE = Path(__file__).resolve().parent
LOG_DIR = HERE / "logs"
DATA_DIR = Path("~/.ollama_web").expanduser()  # owner-only: chats hold whatever you and the tools saw
SESSION = uuid.uuid4().hex  # this ollama-web's: servers/code.py tags the undo copies it saves with it
HISTORY_FILE = DATA_DIR / "history"  # your messages, for ↑ in later sessions
CHATS_DIR = DATA_DIR / "chats"  # one JSON file per conversation, for --resume and /resume
# A chat's ID is its file's name: a UUID like Claude Code's session IDs (or, for chats saved before IDs, the time
# it started, e.g. 2026-11-19_18-43-08). Its first 8 characters are enough to resume it, like a short git hash.
CHAT_ID = re.compile(r"[0-9a-f]{8}[0-9a-f-]{0,28}|\d{4}-\d\d-\d\d_\d\d-\d\d-\d\d(-\d+)?")
NOTES_FILE = HERE / "notes.md"  # the user's notes, read by every new chat (like Claude Code's CLAUDE.md)
MAX_NOTES_CHARS = 4000
# The MLX build of Meta's Muse Glimmer 1.5 30B: Artificial Analysis's index scores it 31 at xhigh, qwen4 35B-A3B 24
# (2026-12-23), and it writes about a quarter of qwen4's tokens per task. It takes 19 GB (qwen4: 36 GB), so it fits a
# 32 GB Mac and leaves room for other programs on a 48 GB one. It is dense (qwen4 uses ~3B parameters a token), so
# on an M4 Pro it reads a chat ~6x slower (~98 tokens/s vs ~650) and writes ~3x slower (~23 vs ~64).
DEFAULT_MODEL = "muse-glimmer-1.5:30b-nvfp4"
# Ollama defaults to 32k here. Glimmer keeps ~13 KB per token of context (13 full-attention layers x 2 KV heads
# x 128 x 2 bytes x K+V; its 39 other layers keep only the last 2,048 tokens), so a full 128k chat adds ~1.7 GB
# (qwen4: ~20 KB, ~2.5 GB; qwen3.8 27B: ~64 KB, ~8 GB); the MLX runner allocates it as the chat grows. 128k holds a
# big paste or many files; /context changes it.
DEFAULT_CONTEXT = 131072
OLLAMA_HOST = "http://127.0.0.1:11434"
CONTEXT_WARN = 0.7  # show how full the context is once a conversation fills this share of it
AUTO_COMPACT = 0.85  # compact automatically past this, leaving room for the next turn's tool results
# The chat is shortened or compacted once it passes this, whatever the context; with the 128k context that comes at
# AUTO_COMPACT (~111k) first. It was 32k, because Ollama drops its copy of a chat when memory runs low and then reads
# it all again (qwen3.8 27B: ~4 minutes at 32k tokens, ~10 at 64k, ~14 at 82k; qwen4 read and answered 98k in ~5;
# Glimmer 1.5 read 97k in ~16.5). But on qwen4 a long code task then compacted every 2-4 minutes, each summary losing
# detail, and stopped after 6 of them, the limit then (2026-12-10), so the user chose 128k.
DEFAULT_COMPACT_AT = 131072


def compact_point(compact_at, limit):
    """Tokens past which the chat is shortened or compacted: --compact-at, or AUTO_COMPACT of the context if
    that comes first (compact_at 0: only that)."""
    return min(compact_at, AUTO_COMPACT * limit) if compact_at else AUTO_COMPACT * limit
MAX_ATTACH_CHARS = 40000  # ~10k tokens of a PDF named in a message, or of piped input
CONNECT_TIMEOUT = 60  # first `npx -y` / `uvx` run of a server downloads it
TOOL_TIMEOUT = 660  # covers run_command's 600s maximum
# Ollama sends nothing while it reads the prompt: a 74.6k-token chat it hadn't cached took qwen3.8 27B over 10
# minutes (~95 tokens/s, slower as the chat grows; Glimmer 1.5 reads about as fast), so a 128k one can take ~30.
# Ctrl-C stops a wait any time.
MODEL_TIMEOUT = 3600
MAX_TOOL_RESULT_CHARS = 20000  # ~5k tokens, ~40-60s of reading for Glimmer 1.5 on an M4 Pro (~20s for qwen4)
MAX_LIVE_LINES = 200  # of a running command's output shown live
# DIM is grey, not the terminal's faint style: Emacs vterm has no faint, so notes looked like the answer.
DIM, RESET, GREEN, RED = "\033[38;5;245m", "\033[0m", "\033[32m", "\033[31m"
# The SDK only passes a few safe variables (HOME, PATH, ...) to stdio servers; servers
# still need these to reach the internet on proxied or corporate networks.
PASSTHROUGH_ENV = (
    "HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY", "ALL_PROXY",
    "http_proxy", "https_proxy", "no_proxy", "all_proxy",
    "SSL_CERT_FILE", "SSL_CERT_DIR", "REQUESTS_CA_BUNDLE", "NODE_EXTRA_CA_CERTS",
    "OLLAMA_API_KEY",  # servers/web.py searches with Ollama's web search API when it's set
    "OLLAMA_WEB_SESSION",  # servers/code.py tags its undo copies with it (/undo)
)


def describe(exc):
    """Readable message for an exception, unwrapping anyio/asyncio exception groups."""
    while isinstance(exc, BaseExceptionGroup) and exc.exceptions:
        exc = exc.exceptions[0]
    return f"{type(exc).__name__}: {exc}" if str(exc) else type(exc).__name__


def tool_result(result):
    """(text, base64 images) from an MCP tool result; images go to the model's vision input."""
    parts, images = [], []
    for block in result.content:
        if block.type == "text":
            parts.append(block.text)
        elif block.type == "image":
            images.append(block.data)
        elif block.type == "resource" and getattr(block.resource, "text", None):
            parts.append(block.resource.text)
        elif block.type == "resource_link":
            parts.append(f"[resource] {block.uri}")
        else:
            parts.append(f"[{block.type} content omitted]")
    if not parts and result.structured_content is not None:
        parts.append(json.dumps(result.structured_content, ensure_ascii=False))
    text = "\n".join(parts) or (f"{len(images)} image(s) attached." if images else "(no output)")
    return (f"Error: {text}" if result.is_error else text), images  # answer() cuts it to MAX_TOOL_RESULT_CHARS


def cap_result(text):
    """A tool result cut to MAX_TOOL_RESULT_CHARS (a huge listing would overflow the context and take minutes to
    read), keeping its folder instructions whole: a cut block has no end, and its start would pass for one the
    chat already has. Run after instruction_files.drop_known, so known blocks don't take the room."""
    if len(text) <= MAX_TOOL_RESULT_CHARS:
        return text
    kept = "".join(m.group(0) for m in instruction_files.BLOCK.finditer(text))
    body = instruction_files.BLOCK.sub("", text)
    room = max(MAX_TOOL_RESULT_CHARS - len(kept), MAX_TOOL_RESULT_CHARS // 2)
    if len(body) > room:
        body = body[:room] + f"\n...[truncated: {len(body):,} chars total; ask for less]"
    return body + kept


# Characters that reorder text on screen (bidi controls, as in "Trojan Source" attacks).
BIDI_CONTROLS = frozenset("؜‎‏‪‫‬‭‮⁦⁧⁨⁩")


def visible(text, keep="\t"):
    """text with control characters (other than keep) and bidi controls written out as escapes like \\x1b.

    Text from the model or a tool can contain terminal escape sequences, which could e.g. hide the real
    command behind a fake approval prompt. Printing them as text makes that impossible. Other invisible
    characters (zero-width joiners in emoji, new emoji Python doesn't know yet) print as they are.
    """
    return "".join(
        ch if ch in keep or (unicodedata.category(ch) != "Cc" and ch not in BIDI_CONTROLS)
        else f"\\x{ord(ch):02x}" if ord(ch) < 0x100 else f"\\u{ord(ch):04x}"
        for ch in text
    )


def ollama_note(message):
    """True for a message ollama-web put in the chat that the user didn't type (BEFORE_CHANGE, the done-check, a
    checkpoint, a summary). It must not be mistaken for the user's own, e.g. when retrying or showing it."""
    return message.get("role") == "user" and message.get("content", "").startswith("[ollama-web: ")


def discard_typeahead():
    """Drop what was typed while the model worked, so it can't answer a question the user hasn't seen yet."""
    if not sys.stdin.isatty():
        return False
    pending = bool(select.select([sys.stdin], [], [], 0)[0])
    termios.tcflush(sys.stdin, termios.TCIFLUSH)
    return pending


class TypeAhead:
    """What the user types while the model works: a grey line under the output, and Enter queues it (like Claude
    Code). The terminal doesn't echo meanwhile, so the keys can't land in the answer, and Ctrl-C still interrupts.

    The line is drawn under the output after each write and erased before the next one, so streamed text, the
    Markdown redraws and the "[reading...]" lines go on as before; VT100's save/restore cursor (ESC 7/8) and
    index/reverse index (ESC D/M) move between the two without losing the output's column or colors. Nothing is
    drawn until the user types. take() hands queued messages to the model after a tool step (answer()); stop()
    returns the rest and the half-typed text. paused() gives the terminal back for a question (ask_user).
    """

    DRAW = "\033D\033M\0337\033D\r\033[K"  # a row below the output (scrolling if needed), then go there
    ERASE = "\0337\033D\r\033[K\0338"
    PASTE_ON, PASTE_OFF = "\033[?2004h", "\033[?2004l"  # a paste arrives whole, its lines one message

    def __init__(self):
        self.lock = threading.RLock()
        self.queued, self.text, self.history = [], "", None
        self.active = self.shown = False
        self._thread, self._stop, self._saved, self._out = None, threading.Event(), None, None

    class _Out:
        """sys.stdout while the line is up: each write erases it first and draws it again after."""

        def __init__(self, owner, real):
            self.owner, self.real = owner, real

        def write(self, data):
            with self.owner.lock:
                self.owner._erase()
                n = self.real.write(data)
                self.owner._draw()
                return n

        def __getattr__(self, name):  # flush, isatty, fileno, encoding...
            return getattr(self.real, name)

    def start(self, history=None, text=""):
        """Take the keys until stop(), going on from text (typed during the last answer); only in a terminal."""
        if self.active or not (sys.stdin.isatty() and sys.stdout.isatty()):
            return
        self.history, self.text, self.active = history, text, True
        self._listen()
        with self.lock:
            self._draw()

    def _listen(self):
        fd = sys.stdin.fileno()
        self._saved = termios.tcgetattr(fd)
        quiet = termios.tcgetattr(fd)
        quiet[3] &= ~(termios.ECHO | termios.ICANON)  # ISIG stays: Ctrl-C interrupts as before
        quiet[6][termios.VMIN], quiet[6][termios.VTIME] = 1, 0
        termios.tcsetattr(fd, termios.TCSANOW, quiet)  # TCSANOW: keys typed already are kept, not dropped
        self._out = self._Out(self, sys.stdout)
        sys.stdout = self._out
        self._out.real.write(self.PASTE_ON)
        self._out.real.flush()
        self._stop.clear()
        self._thread = threading.Thread(target=self._read, args=(fd,), daemon=True)
        self._thread.start()

    def _unlisten(self):
        self._stop.set()
        self._thread.join()
        with self.lock:
            self._erase()
            sys.stdout = self._out.real
            sys.stdout.write(self.PASTE_OFF)
            sys.stdout.flush()
        termios.tcsetattr(sys.stdin.fileno(), termios.TCSANOW, self._saved)

    def stop(self):
        """Give the terminal back; returns (queued messages, the text typed but not sent)."""
        if not self.active:
            return [], ""
        self._unlisten()
        self.active = False
        queued, text, self.queued, self.text = self.queued, self.text, [], ""
        return queued, text

    @contextmanager
    def paused(self):
        """The terminal as it was (echo, the line gone) while the user answers a question; the typing stays."""
        if not self.active:
            yield
            return
        self._unlisten()
        try:
            yield
        finally:
            self._listen()
            with self.lock:
                self._draw()

    def take(self):
        """The queued messages up to the first command (a command waits until the answer is done)."""
        with self.lock:
            n = next((i for i, text in enumerate(self.queued)
                      if text.split(maxsplit=1)[0] in (*COMMANDS, *EXIT_COMMANDS)), len(self.queued))
            taken, self.queued = self.queued[:n], self.queued[n:]
            if taken:
                self._erase()
                self._draw()
            return taken

    def put_back(self, texts):
        """Messages the model didn't get after all (the answer stopped first): first in the queue again."""
        with self.lock:
            self.queued[:0] = texts

    def _read(self, fd):
        decode = codecs.getincrementaldecoder("utf-8")(errors="replace").decode
        pending, pasting = "", False  # pending: an escape sequence so far
        while not self._stop.is_set():
            if not select.select([fd], [], [], 0.05)[0]:
                continue
            try:
                data = os.read(fd, 4096)
            except OSError:
                return
            if not data:
                return
            with self.lock:
                for ch in decode(data):
                    if pending:
                        pending += ch
                        if pending in ("\033[", "\033O") or pending[1] == "[" and not "@" <= ch <= "~":
                            continue  # ESC [ ... goes on until its final byte, ESC O (F1-F4) takes one more
                        if pending == "\033\r":  # Option+Enter: a new line in the message, as at the prompt
                            self.text += "\n"
                        elif pending in ("\033[200~", "\033[201~"):
                            pasting = pending == "\033[200~"
                        pending = ""  # arrows, Shift+arrows, F5, Alt+key and the like do nothing here
                    elif ch == "\033":
                        pending = ch
                    elif ch in "\r\n":
                        if pasting:
                            self.text += "\n"
                        elif self.text.strip():
                            self.queued.append(self.text.strip())
                            if self.history:
                                self.history.append_string(self.queued[-1])  # for ↑, as if sent at the prompt
                            self.text = ""
                    elif ch in "\x7f\b":
                        self.text = self.text[:-1]
                    elif ch == "\x15":  # Ctrl-U
                        self.text = ""
                    elif ch == "\t" or ch >= " ":
                        self.text += ch
                self._erase()
                self._draw()

    def _line(self):
        """The queue's size and the end of what is being typed (where the user types), in one row."""
        start = (f"[{len(self.queued)} queued] " if self.queued else "") + ">>> "
        room = shutil.get_terminal_size().columns - 1 - len(start)  # -1: no wrap
        tail, used = [], 0
        for ch in reversed(self.text):
            ch = {"\n": "↵", "\t": " "}.get(ch, ch)
            width = max(wcwidth(ch), 0)
            if used + width > room - 1:  # 1 for the …
                tail.append("…")
                break
            tail.append(ch)
            used += width
        return start + "".join(reversed(tail))

    def _draw(self):
        if not (self.text or self.queued) or self.shown:
            return
        real = self._out.real
        real.write(f"{self.DRAW}{DIM}{self._line()}{RESET}\0338")
        real.flush()
        self.shown = True

    def _erase(self):
        if self.shown:
            self._out.real.write(self.ERASE)
            self.shown = False


TYPING = TypeAhead()


def ask_user(message, schema, approve=None, paused=False):
    """Show a server's question (e.g. a diff to approve) and return the answer as an ElicitResult.

    approve "yes" (--yes) accepts plain yes/no confirmations without asking, except those the server flags
    with a leading ⚠ (e.g. destructive-looking commands); "all" (--dangerously-skip-permissions) accepts
    those too. paused: --yes is on but suspended, because the chat has web content that could steer the model.
    """
    print()
    for line in message.splitlines():
        line = visible(line)
        color = GREEN if line[:1] == "+" and line[:3] != "+++" else RED if line[:1] == "-" and line[:3] != "---" else ""
        print(f"{color}{line}{RESET}" if color else line)
    properties = schema.get("properties", {})
    yes_no = all(p.get("type") == "boolean" for p in properties.values())  # other answers can't be made up
    if yes_no and (approve == "all" or approve == "yes" and not message.startswith("⚠")):
        print(f"{DIM}[auto-approved: {'--dangerously-skip-permissions' if approve == 'all' else '--yes'}]{RESET}")
        return ElicitResult(action="accept", content={name: True for name in properties})
    if paused:
        print(f"{DIM}[--yes is paused in this chat: it has web content, which could steer the model; /clear resets]{RESET}")
    with TYPING.paused():  # what the user types while the model works stays queued; the answer is typed here
        if discard_typeahead():
            print(f"{DIM}[ignored what you typed while the model was working]{RESET}")
        try:
            if input("Allow? [y/N] ").strip().lower() not in ("y", "yes"):
                return ElicitResult(action="decline")
            content = {}
            for name, prop in properties.items():
                if prop.get("type") == "boolean":
                    content[name] = True  # covered by the "yes" above
                else:
                    raw = input(f"  {prop.get('title') or name}: ")
                    content[name] = {"integer": int, "number": float}.get(prop.get("type"), str)(raw)
        except EOFError:  # no terminal to ask: never approve by default
            return ElicitResult(action="cancel")
        except ValueError:
            return ElicitResult(action="decline")
        return ElicitResult(action="accept", content=content)


def _settle(future, result):
    if not future.done():
        future.set_result(result)


async def list_all_tools(client):
    tools, cursor = [], None
    while True:
        page = await client.list_tools(cursor=cursor)
        tools += page.tools
        cursor = page.next_cursor
        if not cursor:
            return tools


class McpHub:
    """Connects to the configured MCP servers on a background event loop, so the chat loop stays synchronous."""

    def __init__(self, config_path, auto_approve=False, skip_permissions=False):
        self.config_dir = config_path.parent
        self.auto_approve = auto_approve  # --yes: accept servers' yes/no confirmations without asking
        self.skip_permissions = skip_permissions  # --dangerously-skip-permissions: accept all of them
        self.clients = {}  # server name -> connected Client
        self.routes = {}  # tool name shown to the model -> (server name, MCP tool name)
        self.tools = []  # tool definitions in Ollama's format
        self.instructions = []  # per-server usage instructions, added to the system prompt
        self.read_only = {}  # tool name -> True if the server marked it read-only
        # Tools that read from outside this computer (web_search, web_fetch: read-only and open-world). Once
        # their results are in the chat, a page could be steering the model, so --yes pauses (web_seen).
        self.outside_reads = set()
        self.open_world = set()  # tools that change things and may reach the internet (run_command)
        self.local_changes = set()  # tools that change files here (edit_file, write_file); not run_command
        self.web_seen = False
        self._questions = queue.Queue()  # servers' questions for the user, answered on the main thread
        servers = {}
        if config_path.exists():
            servers = json.loads(config_path.read_text()).get("mcpServers", {})
        else:
            print(f"warning: {config_path} not found; running without tools", file=sys.stderr)

        self._loop = asyncio.new_event_loop()
        threading.Thread(target=self._loop.run_forever, daemon=True).start()
        ready = concurrent.futures.Future()
        self._serving = asyncio.run_coroutine_threadsafe(self._serve(servers, ready), self._loop)
        concurrent.futures.wait([ready, self._serving], return_when=concurrent.futures.FIRST_COMPLETED)
        if self._serving.done():
            self._serving.result()  # raises whatever stopped startup

    async def _serve(self, servers, ready):
        # Every connection is opened and closed inside this one task, as anyio requires.
        self._stop = asyncio.Event()
        async with AsyncExitStack() as stack:
            for name, spec in servers.items():
                if spec.get("disabled"):
                    continue
                server_stack = AsyncExitStack()
                try:
                    async with asyncio.timeout(CONNECT_TIMEOUT):
                        client = await self._connect(server_stack, name, spec)
                        tools = await list_all_tools(client)
                except Exception as e:
                    await server_stack.aclose()
                    print(f"warning: MCP server {name!r} failed to start: {describe(e)} "
                          f"(see {LOG_DIR / (name + '.log')})", file=sys.stderr)
                    continue
                await stack.enter_async_context(server_stack)
                self._register(name, client, tools)
            ready.set_result(None)
            await self._stop.wait()

    async def _connect(self, stack, name, spec):
        expand = lambda v: os.path.expandvars(os.path.expanduser(str(v)))
        headers = {k: expand(v) for k, v in (spec.get("headers") or {}).items()}
        kind = spec.get("type", "http" if "url" in spec else "stdio")
        if kind == "stdio":
            command = expand(spec["command"])
            if "/" in command and not os.path.isabs(command):
                command = str(self.config_dir / command)
            if spec.get("inheritEnv"):  # e.g. a server that runs your commands needs your PATH, GOPATH, ...
                env = dict(os.environ)
            else:
                env = {k: os.environ[k] for k in PASSTHROUGH_ENV if k in os.environ}
            env.update({k: expand(v) for k, v in (spec.get("env") or {}).items()})
            params = StdioServerParameters(
                command=command,
                args=[expand(a) for a in spec.get("args", [])],
                env=env,
                cwd=self.config_dir / expand(spec.get("cwd", ".")),
            )
            LOG_DIR.mkdir(exist_ok=True)
            log = stack.enter_context(open(LOG_DIR / f"{name}.log", "a"))
            transport = stdio_client(params, errlog=log)
        elif kind in ("http", "streamable-http"):
            http = await stack.enter_async_context(create_mcp_http_client(headers=headers))
            transport = streamable_http_client(expand(spec["url"]), http_client=http)
        elif kind == "sse":
            transport = sse_client(expand(spec["url"]), headers=headers)
        else:
            raise ValueError(f"unknown server type {kind!r}")
        return await stack.enter_async_context(Client(transport, elicitation_callback=self._elicit))

    async def _elicit(self, context, params):
        """A server asks the user something mid-call (e.g. to approve a write); call_tools asks it."""
        if getattr(params, "mode", "form") != "form":  # URL mode needs a browser flow; not supported
            return ElicitResult(action="decline")
        answer = self._loop.create_future()
        self._questions.put((params.message, params.requested_schema or {}, answer))
        return await answer

    def _register(self, server, client, tools):
        self.clients[server] = client
        if client.instructions:
            self.instructions.append(client.instructions)
        for tool in tools:
            name = tool.name if tool.name not in self.routes else f"{server}__{tool.name}"
            self.routes[name] = (server, tool.name)
            self.read_only[name] = bool(tool.annotations and tool.annotations.read_only_hint)
            if self.read_only[name] and tool.annotations.open_world_hint is not False:
                self.outside_reads.add(name)
            elif not self.read_only[name] and not (tool.annotations and tool.annotations.open_world_hint is False):
                self.open_world.add(name)
            if tool.annotations and tool.annotations.read_only_hint is False and tool.annotations.open_world_hint is False:
                self.local_changes.add(name)
            self.tools.append({
                "type": "function",
                "function": {
                    "name": name,
                    "description": tool.description or tool.title or "",
                    "parameters": tool.input_schema or {"type": "object", "properties": {}},
                },
            })

    def call_tools(self, calls, done=None):
        """Run (name, arguments) calls; returns one (text, images) result per call. done: a list each result is
        added to as it comes, so the ones that ran are known when the rest is stopped (Ctrl-C).

        Read-only tools (MCP readOnlyHint) run concurrently. If any call may change something, all
        run one at a time in order, so e.g. a second edit to a file is planned against the first's result.
        """
        done = [] if done is None else done
        submit = lambda name, args: asyncio.run_coroutine_threadsafe(self._call(name, args), self._loop)
        if all(self.read_only.get(name) for name, _ in calls):
            done.extend(self._wait([submit(name, args) for name, args in calls]))
            return done
        for name, args in calls:
            done.append(self._wait([submit(name, args)])[0])
        return done

    def _wait(self, futures):
        """Wait for tool calls, asking the user any questions servers send meanwhile.

        Questions are asked here, on the main thread, so terminal input never races the chat
        prompt and Ctrl-C works as usual.
        """
        try:
            while not all(f.done() for f in futures):
                try:
                    message, schema, answer = self._questions.get(timeout=0.1)
                except queue.Empty:
                    continue
                result = ElicitResult(action="cancel")
                try:
                    approve = ("all" if self.skip_permissions else
                               "yes" if self.auto_approve and not self.web_seen else None)
                    result = ask_user(message, schema, approve, paused=approve is None and self.auto_approve)
                finally:
                    self._loop.call_soon_threadsafe(_settle, answer, result)
            return [f.result() for f in futures]
        except KeyboardInterrupt:
            while not self._questions.empty():
                self._loop.call_soon_threadsafe(_settle, self._questions.get()[2], ElicitResult(action="cancel"))
            for f in futures:
                f.cancel()
            raise

    async def _call(self, name, arguments):
        if name not in self.routes:
            return f"Error: unknown tool {name}", []
        server, tool = self.routes[name]
        shown = 0

        async def live_output(_done, _total, message):
            # e.g. run_command's output while it runs; the model gets the whole result at the end.
            nonlocal shown
            for line in (message or "").splitlines():
                if shown < MAX_LIVE_LINES:
                    sys.stdout.write(f"{DIM}│ {visible(line)[:500]}{RESET}\n")
                elif shown == MAX_LIVE_LINES:
                    sys.stdout.write(f"{DIM}│ ... (more output; the model gets the end){RESET}\n")
                shown += 1
            sys.stdout.flush()

        try:
            result = await self.clients[server].call_tool(
                tool, arguments, read_timeout_seconds=TOOL_TIMEOUT, progress_callback=live_output)
        except Exception as e:
            return f"Error: {describe(e)}", []
        return tool_result(result)

    def close(self):
        self._loop.call_soon_threadsafe(self._stop.set)
        try:
            self._serving.result(timeout=10)
        except Exception:
            pass
        self._loop.call_soon_threadsafe(self._loop.stop)


class OllamaError(Exception):
    """An error Ollama returned, or Ollama not being reachable."""


class ModelMissing(OllamaError):
    """The model isn't installed (check_model)."""


class UnreadableImage(OllamaError):
    """Ollama couldn't decode an image that couldn't be removed from the chat (e.g. attached in the user's message)."""


class OllamaUnreachable(OllamaError):
    pass


def ollama_open(req, timeout):
    """urlopen, raising Ollama's own error message (e.g. "model 'x' not found") as OllamaError."""
    try:
        return urllib.request.urlopen(req, timeout=timeout)
    except urllib.error.HTTPError as e:
        with e:
            try:
                message = json.load(e)["error"]
            except (ValueError, KeyError, TypeError):
                message = f"HTTP {e.code} {e.reason}"
        raise OllamaError(message) from None
    except urllib.error.URLError as e:
        raise OllamaUnreachable(f"can't reach Ollama at {OLLAMA_HOST} ({e.reason}); is the Ollama app running?") from None
    except TimeoutError:  # the connection is fine; Ollama sent nothing in that time
        waited = f"{timeout // 60} minutes" if timeout >= 120 else f"{timeout} seconds"
        raise OllamaUnreachable(f"Ollama sent nothing for {waited}") from None
    except (OSError, http.client.HTTPException) as e:  # urllib wraps connecting, not waiting for the reply
        raise OllamaUnreachable(f"lost the connection to Ollama ({describe(e)})") from None


def ollama_post(path, payload, timeout=MODEL_TIMEOUT):
    req = urllib.request.Request(
        f"{OLLAMA_HOST}{path}",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    return ollama_open(req, timeout)


def ollama_get(path):
    with ollama_open(urllib.request.Request(f"{OLLAMA_HOST}{path}"), timeout=10) as resp:
        return json.load(resp)


def start_ollama():
    """Open the Ollama app if its server isn't running (macOS), like the `ollama` command does."""
    try:
        ollama_get("/api/version")
        return
    except OllamaUnreachable as e:
        try:
            opened = sys.platform == "darwin" and not subprocess.run(["open", "-g", "-a", "Ollama"],
                                                                     capture_output=True).returncode
        except OSError:
            opened = False
        if not opened:
            raise e from None
    print(f"{DIM}[starting the Ollama app...]{RESET}")
    deadline = time.monotonic() + 30
    while True:
        time.sleep(0.5)
        try:
            ollama_get("/api/version")
            return
        except OllamaUnreachable:
            if time.monotonic() > deadline:
                raise


def think_levels(model):
    """The thinking levels the model takes (e.g. [False, "low", "medium", "xhigh"]) and its default one (e.g.
    "medium"), each None if Ollama doesn't say."""
    try:
        with ollama_post("/api/show", {"model": model}, timeout=10) as resp:
            thinking = json.load(resp).get("thinking") or {}
        return thinking.get("values"), thinking.get("default")
    except (OllamaError, ValueError, AttributeError):
        return None, None


def check_model(model):
    """The model's capabilities (e.g. "tools", "thinking", "vision"; None if Ollama doesn't say).

    Fails fast, before servers start, if the model isn't installed.
    """
    try:
        with ollama_post("/api/show", {"model": model}, timeout=10) as resp:
            return json.load(resp).get("capabilities")
    except OllamaError as e:
        try:
            names = ", ".join(sorted(m["name"] for m in ollama_get("/api/tags")["models"]))
        except (OllamaError, KeyError, TypeError, ValueError):
            raise e from None  # e.g. Ollama isn't running
        raise ModelMissing(f"{e}. Installed models: {names}. `ollama pull {model}` downloads it") from None


def trained_context(model):
    """The longest context the model was trained for (Ollama's model_info), or None if Ollama doesn't say."""
    try:
        with ollama_post("/api/show", {"model": model}, timeout=10) as resp:
            info = json.load(resp).get("model_info") or {}
    except (OllamaError, ValueError):
        return None
    return next((v for k, v in info.items() if k.endswith(".context_length") and isinstance(v, int)), None)


def unload_model(model):
    """Have Ollama unload the model now, so the next request loads it with its options (Ollama doesn't reload a
    loaded model for another num_ctx)."""
    with ollama_post("/api/generate", {"model": model, "keep_alive": 0}, timeout=60) as resp:
        resp.read()


def context_size(text):
    """Tokens from e.g. "131072" or "128k" (k = 1024), or None."""
    match = re.fullmatch(r"(\d+)(k?)", text.strip().lower())
    return int(match[1]) * (1024 if match[2] else 1) if match else None


def size_label(tokens):
    return f"{tokens // 1024}k" if tokens % 1024 == 0 else f"{tokens:,}-token"


def context_usage(model, stats, limit=None):
    """(tokens used, context size) after an answer, or None if Ollama doesn't report the size; with limit, that
    size instead of asking Ollama."""
    # prompt_eval_count covers the whole conversation, cached part included (seen on MLX and llama.cpp);
    # estimated_tokens adds tool results the model hasn't read yet (answer() stopped a tool loop).
    used = max(stats.get("prompt_eval_count", 0) + stats.get("eval_count", 0), stats.get("estimated_tokens", 0))
    limit = limit or loaded_context(model)
    return (used, limit) if limit else None


def loaded_context(model):
    """The context size Ollama has model loaded with, or None (not loaded, or Ollama didn't say)."""
    name = model if ":" in model else f"{model}:latest"
    try:
        return next((m["context_length"] for m in ollama_get("/api/ps")["models"] if m["name"] == name), 0) or None
    except (OllamaError, KeyError, TypeError, ValueError):
        return None


@dataclasses.dataclass
class ModelConfig:
    """What every request to the model carries. Whichever request loads the model sets its context size, and
    Ollama doesn't reload it for a request with another num_ctx (seen with the MLX runner)."""

    name: str
    tools: list  # tool definitions; empty for a model that can't call tools
    think: object  # False, True or a level: "low", "medium", "high", "xhigh", "max"
    vision: bool  # False: images are left out of requests
    keepalive: object
    num_ctx: int

    def request(self, **fields):
        options = {"num_ctx": self.num_ctx, **fields.pop("options", {})}
        return {"model": self.name, "keep_alive": self.keepalive, **fields, "options": options}


def chat_stream(cfg, messages):
    if not cfg.vision:
        messages = [{k: v for k, v in m.items() if k != "images"} for m in messages]
    payload = cfg.request(messages=messages, tools=cfg.tools, stream=True, think=cfg.think)
    with ollama_post("/api/chat", payload) as resp:
        try:
            for line in resp:
                if line.strip():
                    yield json.loads(line)
        except (OSError, http.client.HTTPException) as e:  # e.g. Ollama quit or restarted
            raise OllamaError(f"Ollama stopped mid-answer ({describe(e)})") from None


def warm_up(cfg, conversation):
    """Pre-read the conversation so far (at least system prompt + tool definitions) so the next turn skips it.

    Hybrid models like qwen3.8 can only resume from saved state snapshots, and llama-server takes
    them near the end of each prompt, so a new conversation that shares only the start re-reads
    all of it (~4.5s). A raw prompt ending exactly where the next message starts leaves a snapshot
    there, which the next request restores. A resumed chat is pre-read the same way; one with images up to
    the user message that starts the turn with the first image, since a raw prompt can't carry images and
    the marker, a user message, must take a user message's place. Returns a note for --verbose.
    """
    marker = "OLLAMA_WEB_WARMUP_MARKER"
    first = next((i for i, m in enumerate(conversation) if m.get("images")), None)
    if first is not None:
        conversation = conversation[:max((i for i in range(1, first + 1) if conversation[i]["role"] == "user"),
                                         default=1)]
    messages = [*conversation, {"role": "user", "content": marker}]
    start = time.monotonic()
    try:
        # _debug_render_only returns the exact prompt Ollama would build, without running the model.
        # This request loads the model if it isn't loaded, and later requests don't reload it for another
        # num_ctx (seen with the MLX runner), so it must carry the same options.
        render = cfg.request(messages=messages, tools=cfg.tools, think=cfg.think, stream=False, _debug_render_only=True)
        with ollama_post("/api/chat", render) as resp:
            rendered = json.load(resp)["_debug_info"]["rendered_template"]
        prefix = rendered[: rendered.rindex(marker)]  # the chat may hold the word too (e.g. this file, read)
        generate = cfg.request(prompt=prefix, raw=True, stream=False, options={"num_predict": 1})
        with ollama_post("/api/generate", generate) as resp:
            resp.read()
    except Exception as e:  # best effort: without it the first turn just re-reads the start
        return f"warm-up skipped: {describe(e)}"
    return f"warm-up {time.monotonic() - start:.1f}s"


def print_stats(chunk):
    sec = lambda k: chunk.get(k, 0) / 1e9
    gen = chunk.get("eval_count", 0)
    print(
        f"{DIM}[load {sec('load_duration'):.1f}s | prompt {chunk.get('prompt_eval_count', 0)} tok "
        f"{sec('prompt_eval_duration'):.1f}s | gen {gen} tok {sec('eval_duration'):.1f}s "
        f"({gen / max(sec('eval_duration'), 1e-9):.1f} tok/s) | total {sec('total_duration'):.1f}s]{RESET}"
    )


# The last chat request this process sent, so a step whose start was sent just before can tell when Ollama read
# the chat again instead of using its copy, which it drops when memory runs low (81k tokens: 14 min a step).
_last_sent = {}
REREAD_SECONDS = 60  # a shorter re-read isn't worth a line


def reread_note(cfg, sent, stats):
    """A line saying Ollama read the chat again although the last request was its start; else "".

    sent: a hash of each message of this request. Ollama reports how many prompt tokens came from its copy
    (prompt_eval_cached_count; without it nothing is said). A request with other settings or an old message
    changed (shortened results, compaction, the helper's own requests in between) is expected to re-read,
    so it says nothing either."""
    last = dict(_last_sent)
    key = (cfg.name, cfg.num_ctx, cfg.think, json.dumps(cfg.tools, sort_keys=True))
    count, cached = stats.get("prompt_eval_count", 0), stats.get("prompt_eval_cached_count")
    seconds = stats.get("prompt_eval_duration", 0) / 1e9
    _last_sent.update(key=key, sent=sent, count=count)
    if (cached is None or last.get("key") != key or sent[:len(last["sent"])] != last["sent"]
            or seconds < REREAD_SECONDS or cached >= last["count"] / 2):
        return ""
    took = f"{seconds / 60:.0f} min" if seconds >= 120 else f"{seconds:.0f}s"
    why = (" because it had unloaded the model" if stats.get("load_duration", 0) / 1e9 >= 2 else
           ". It drops its copy of a chat when memory runs low; closing apps or /compact helps")
    return f"[Ollama read {count - cached:,} of the chat's {count:,} tokens again ({took}){why}]"


def rough_tokens(message):
    """A message's size in tokens, roughly: 3 characters each, 800 per image. (Low for code and for Chinese:
    a 170k-character chat measured 2.4 characters per token.)"""
    text = (message.get("content") or "") + (message.get("thinking") or "")
    return len(text) // 3 + 800 * len(message.get("images") or [])


def dedupe_result(messages, result):
    """Replace a tool result the model already has in this conversation with a short note.

    Models often re-fetch a page they already got in full (e.g. again with a query); re-reading
    the identical text costs prompt time and adds nothing.
    """
    if len(result) > 200 and any(m["role"] == "tool" and m["content"] == result for m in messages):
        return "[Identical to an earlier tool result in this conversation; see above.]"
    return result


ANSI = re.compile(r"\x1b\[[0-9;]*m")
BOLD, NO_BOLD, ITALIC, NO_ITALIC = "\033[1m", "\033[22m", "\033[3m", "\033[23m"
UNDERLINE, NO_UNDERLINE, CYAN, DEFAULT_FG = "\033[4m", "\033[24m", "\033[36m", "\033[39m"
TABLE_SEPARATOR = re.compile(r"\s*\|?\s*:?-+:?\s*(\|\s*:?-+:?\s*)*\|?\s*")
FENCE_OPEN = re.compile(r" {0,3}(`{3,}|~{3,})")  # a code block's opening line, e.g. ```python or ````


LINK = re.compile(r"\[([^\]]+)\]\((https?://[^)\s]+)\)")
NO_DIM = DEFAULT_FG


def inline_markdown(text, links=None):
    """Bold, italics, `code` and links in one line of Markdown, as terminal styles.

    With links (a list), a link shows as its text and a number, and its address is added to links, for a list
    at the end of the answer: long addresses in the middle of a sentence make it hard to read.
    """
    def link(m):
        if links is None:
            return f"{UNDERLINE}{m[1]}{NO_UNDERLINE} ({m[2]})"
        if m[2] not in links:
            links.append(m[2])
        return f"{UNDERLINE}{m[1]}{NO_UNDERLINE}{DIM}[{links.index(m[2]) + 1}]{NO_DIM}"

    # Code spans first, so their content stays literal: each becomes a placeholder (\x00 can't be in the text,
    # visible() wrote control characters out), and bold around one, like **`name` grouping**, still matches.
    spans = []

    def stash(m):
        spans.append(f"{CYAN}{m[0][1:-1]}{DEFAULT_FG}")
        return f"\x00{len(spans) - 1}\x00"

    text = re.sub(r"`[^`]+`", stash, text)
    text = LINK.sub(link, text)
    # Only * emphasis: _ and __ would mangle names like __init__.py written without backticks.
    text = re.sub(r"\*\*(?=\S)(.+?)(?<=\S)\*\*", rf"{BOLD}\1{NO_BOLD}", text)
    text = re.sub(r"(?<![\w*])\*(?=\S)(.+?)(?<=\S)\*(?![\w*])", rf"{ITALIC}\1{NO_ITALIC}", text)
    return re.sub(r"\x00(\d+)\x00", lambda m: spans[int(m[1])], text)


def screen_rows(text, cols):
    """Terminal rows text takes when printed from column 0, or None if a character's width is unknown."""
    rows, col = 1, 0
    for ch in text:
        w = wcwidth(ch)
        if w < 0:
            return None
        if col + w > cols:  # a wide character that doesn't fit wraps early
            rows, col = rows + 1, 0
        col += w
    return rows


def wrap(styled, cols, hang=""):
    """styled text (with escape codes) wrapped at spaces to cols columns; later lines start with hang.

    A word longer than a line (a long path) gets a line of its own and the terminal wraps it.
    """
    width = lambda text: wcswidth(ANSI.sub("", text))
    if width(styled) < 0 or width(styled) <= cols:
        return styled
    lines, current, used = [], "", 0
    for word in re.split(r"( )", styled):
        w = width(word)
        if word == " " or not used or used + w <= cols:
            current, used = current + word, used + w
        else:
            lines.append(current.rstrip(" "))
            current, used = hang + word, width(hang) + w
    return "\n".join([*lines, current])


def markdown_line(line, width, links=None):
    """One line of Markdown outside code blocks and tables, formatted for the terminal and wrapped to width."""
    if m := re.fullmatch(r"(#{1,6})\s+(.*?)\s*#*\s*", line):
        style = BOLD + (UNDERLINE if len(m[1]) <= 2 else "")
        return wrap(f"{style}{inline_markdown(m[2], links)}{RESET}", width)
    if re.fullmatch(r"\s*([-*_])(\s*\1){2,}\s*", line):
        return f"{DIM}{'─' * min(width, 60)}{RESET}"
    if m := re.fullmatch(r"(\s*)[-*+]\s+(.*)", line):
        return wrap(f"{m[1]}• {inline_markdown(m[2], links)}", width, " " * (len(m[1]) + 2))
    if m := re.fullmatch(r"(\s*)(\d+[.)])\s+(.*)", line):
        return wrap(f"{m[1]}{m[2]} {inline_markdown(m[3], links)}", width, " " * (len(m[1]) + len(m[2]) + 1))
    if m := re.fullmatch(r"(\s*)>\s?(.*)", line):
        bar = f"{m[1]}{DIM}│{RESET} "
        return wrap(f"{bar}{inline_markdown(m[2], links)}", width, bar)
    indent = re.match(r"\s*", line)[0]
    return wrap(inline_markdown(line, links), width, indent)


def is_label(line):
    """A heading, or a line that is all bold (e.g. "**Control metrics**"): it gets a blank line above it."""
    return bool(re.fullmatch(r"#{1,6}\s+.*|\s*\*\*[^*].*\*\*:?\s*", line))


def table_cells(row):
    row = row.strip()
    return [c.strip() for c in row.removeprefix("|").removesuffix("|").split("|")]


class MarkdownPrinter:
    """Prints a streamed answer, formatting its Markdown as it goes.

    Each line streams as plain text and is redrawn formatted once it ends, so output appears as fast as
    before. Tables are held until complete, then drawn with aligned columns. Code blocks print as typed,
    so they copy cleanly. Disabled (plain passthrough) when output isn't a terminal or with --plain.
    """

    def __init__(self, enabled):
        self.enabled = enabled
        self.line, self.shown = "", 0  # the unfinished line, and how much of it is on screen
        self.fence = None  # inside a code block: its opening fence, e.g. "````"
        self.table = []
        self.links = []  # link addresses, listed at the end
        self.after_blank = True  # the last line printed was empty (or nothing is printed yet)

    @property
    def in_code(self):
        return self.fence is not None

    def write(self, text):
        text = visible(text, keep="\t\n")  # the model's text can't send escape codes to the terminal either
        if not self.enabled:
            sys.stdout.write(text)
            return
        for part in re.split(r"(\n)", text):
            if part == "\n":
                self._end_line()
            elif part:
                self.line += part
                self._show_progress()

    def finish(self):
        """End of the answer: format the last line in place, draw any held table, and list the links."""
        if self.enabled and self.in_code:  # the answer ended inside a code block: end its color, keep it as is
            sys.stdout.write(("" if self.shown or not self.line else CYAN) + self.line[self.shown:] + DEFAULT_FG)
        elif self.enabled and self.line:
            if self._is_table_row(self.line):
                self.table.append(self.line)
            else:
                self._flush_table()
                self._redraw(self.line)
        self._flush_table()
        if self.links:
            sys.stdout.write(("\n" if self.line else "") + f"\n{DIM}Links:{RESET}\n")
            for i, url in enumerate(self.links, 1):
                sys.stdout.write(f"{DIM}[{i}]{RESET} {url}\n")  # the address alone, so it copies cleanly
            self.links = []
        self.line, self.shown = "", 0

    def _is_table_row(self, line):
        return not self.in_code and line.lstrip().startswith("|")

    def _show_progress(self):
        if self.in_code:  # code in the same color as `code` in text; only color, so it copies as plain code
            sys.stdout.write(("" if self.shown else CYAN) + self.line[self.shown:])
            self.shown = len(self.line)
            return
        if not self.line.strip() or self._is_table_row(self.line):
            return  # nothing to show yet, or a table row: held until the table is complete
        self._flush_table()
        sys.stdout.write(self.line[self.shown:])
        self.shown = len(self.line)

    def _fence_change(self, line):
        """The fence state after line: a block opens with ``` or ~~~ (or longer) and closes only with the
        same character, at least as many times and nothing after it, so blocks can nest."""
        if self.fence is None:
            m = FENCE_OPEN.match(line)
            return m[1] if m else None
        ch = self.fence[0]
        closes = re.fullmatch(rf" {{0,3}}{re.escape(ch)}{{{len(self.fence)},}}\s*", line)
        return None if closes else self.fence

    def _end_line(self):
        line, self.line = self.line, ""
        fence = self._fence_change(line)
        if self.in_code and fence:  # a line of code
            sys.stdout.write(("" if self.shown else CYAN) + line[self.shown:] + DEFAULT_FG + "\n")
        elif fence or self.in_code:  # a fence line: a thin frame instead of the ``` marks
            label = re.sub(r"^\s*(`+|~+)", "", line).strip() if fence else ""
            self._redraw(line, f"{DEFAULT_FG}{DIM}╭── {label}{RESET}" if fence else f"{DEFAULT_FG}{DIM}╰──{RESET}")
            sys.stdout.write("\n")
            self.fence = fence
        elif self._is_table_row(line):
            self.table.append(line)
        else:
            self._flush_table()
            self._redraw(line)
            sys.stdout.write("\n")
            self.after_blank = not line.strip()
            return
        self.shown, self.after_blank = 0, False

    def _redraw(self, line, formatted=None):
        """Replace the plain text of line, already on screen, with its formatted (and wrapped) version."""
        cols, height = shutil.get_terminal_size()
        if formatted is None:
            formatted = markdown_line(line, cols, self.links)
            if is_label(line) and not self.after_blank:
                formatted = "\n" + formatted  # a blank line above a heading or label
        shown, self.shown = line[: self.shown], 0
        used = screen_rows(shown, cols)
        if formatted == line or used is None or used >= height:  # unchanged, or can't measure / reach it
            sys.stdout.write(line[len(shown):])
            return
        sys.stdout.write("\r" + "\033[1A" * (used - 1) + "\033[J" + formatted)

    def _flush_table(self):
        rows, self.table = self.table, []
        if not rows:
            return
        cols = shutil.get_terminal_size().columns
        has_header = len(rows) >= 2 and TABLE_SEPARATOR.fullmatch(rows[1])
        body = [table_cells(r) for i, r in enumerate(rows) if not (has_header and i == 1)]
        links = list(self.links)  # only kept if the table is drawn; raw fallback prints URLs inline
        cells = [[inline_markdown(c, links) for c in r] for r in body]
        n = max(map(len, cells))
        widths = [max(wcswidth(ANSI.sub("", r[i])) if i < len(r) else 0 for r in cells) for i in range(n)]
        if not has_header or min(widths) < 0 or sum(widths) + 3 * n > cols:
            sys.stdout.write("\n".join(rows) + "\n")  # not a real table, or too wide: leave it as written
            return
        self.links[:] = links
        pad = lambda text, w: text + " " * (w - wcswidth(ANSI.sub("", text)))
        for i, row in enumerate(cells):
            row = row + [""] * (n - len(row))
            row = [pad(c, w) for c, w in zip(row[:-1], widths)] + [row[-1]]  # no trailing spaces to copy
            row = [f"{BOLD}{c}{NO_BOLD}" if i == 0 else c for c in row]
            sys.stdout.write(f" {DIM}│{RESET} ".join(row) + "\n")
            if i == 0:
                sys.stdout.write(f"{DIM}{'─┼─'.join('─' * w for w in widths)}{RESET}\n")


class Waiting:
    """A grey "[reading... 5s]" line while the model reads its prompt, so a long silence doesn't look like a hang."""

    def __init__(self, enabled, label="reading", delay=1.5, line=None):
        self.enabled, self.delay, self.shown = enabled, delay, False
        self.line = line or (lambda seconds: f"[{label}... {seconds:.0f}s]")
        self._stop, self._thread = threading.Event(), None

    def __enter__(self):
        if self.enabled:
            self._thread = threading.Thread(target=self._run, daemon=True)
            self._thread.start()
        return self

    def _run(self):
        start = time.monotonic()
        while not self._stop.wait(0.5 if self.shown else self.delay):  # by default only if the wait is noticeable
            sys.stdout.write(f"\r{DIM}{self.line(time.monotonic() - start)}{RESET}\033[K")
            sys.stdout.flush()
            self.shown = True

    def stop(self):
        """Remove the line before anything else is printed (the main thread waits for the thread)."""
        if self._thread and not self._stop.is_set():
            self._stop.set()
            self._thread.join()
            if self.shown:
                sys.stdout.write("\r\033[K")
                sys.stdout.flush()

    def __exit__(self, *exc):
        self.stop()


class Thinking:
    """One step's thinking, shown as a grey line instead of its text: "▸ thinking 5s" while the model thinks,
    then "▸ thought for 12s (Ctrl-O shows it)". The text goes to on_thought(text, seconds), for Ctrl-O. In an
    Emacs vterm the line also hands the text to Emacs (emacs/ollama-web.el), where a click on the line shows it."""

    def __init__(self, live, prefix="", on_thought=None):
        self.live, self.prefix, self.on_thought = live, prefix + " " if prefix else "", on_thought
        self.text, self.start, self.ticker = "", None, None

    def feed(self, text):
        if self.start is None:
            self.start = time.monotonic()
            self.ticker = Waiting(self.live, delay=0, line=lambda seconds: f"{self.prefix}▸ thinking {seconds:.0f}s")
            self.ticker.__enter__()
        self.text += text

    def end(self):
        """The thinking is over (the answer or a tool call starts): its line takes the place of the live one."""
        ticker, self.ticker = self.ticker, None
        if not ticker:
            return
        ticker.stop()
        if not self.text.strip():
            return
        seconds = max(1, round(time.monotonic() - self.start))
        # Only M-x ollama-web's buffer (OLLAMA_WEB_EMACS) keeps thinkings and has the click; a chat started from a
        # shell in vterm would make Emacs say "Failed to find command" for each one.
        emacs = pictures.in_emacs_vterm() and os.environ.get("OLLAMA_WEB_EMACS") == "1"
        hint = " (click to show)" if emacs else " (Ctrl-O shows it)" if self.live else ""
        request = f"\x1b]51;Eollama-web-thought {base64.b64encode(self.text.encode()).decode()}\x1b\\" if emacs else ""
        sys.stdout.write(f"{request}{DIM}{self.prefix}▸ thought for {seconds}s{hint}{RESET}\n")
        if self.on_thought:
            self.on_thought(self.text, seconds)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        if self.ticker:  # stopped while thinking (Ctrl-C, an error)
            self.ticker.stop()


class ClaudeOutput:
    """Shows a Claude Code answer as it comes in (ask_claude): its text formatted as Markdown, a grey line for each
    tool it uses, its thinking as a Thinking line, and "[waiting for Claude Code... 5s]" while nothing comes,
    e.g. while it starts or runs a command."""

    def __init__(self, live, on_text=None, on_thought=None):
        self.live, self.on_text, self.on_thought = live, on_text, on_thought
        self.printer = self.thought = self.waiting = None
        self.shown = False  # some of the answer's text was shown

    def _wait(self):
        self.waiting = Waiting(self.live, "waiting for Claude Code").__enter__()

    def _quiet(self):
        if self.waiting:
            self.waiting.stop()
            self.waiting = None

    def _end_thought(self):
        if self.thought:
            self.thought.end()
            self.thought = None

    def _end_text(self):
        if self.printer:
            self.printer.finish()
            print()
            if self.on_text:
                self.on_text("\n")  # the text's last line is whole
            self.printer = None

    def thinking(self, text):
        self._quiet()
        self._end_text()
        if not self.thought:
            self.thought = Thinking(self.live, "", self.on_thought)
        self.thought.feed(text)
        sys.stdout.flush()

    def text(self, text):
        self._quiet()
        self._end_thought()
        if not self.printer:
            self.printer = MarkdownPrinter(self.live)
        self.printer.write(text)
        self.shown = self.shown or bool(text.strip())
        sys.stdout.flush()
        if self.on_text:
            self.on_text(text)

    def step(self, text):
        self._quiet()
        self._end_thought()
        self._end_text()
        print(f"{DIM}  claude: {visible(text)}{RESET}", flush=True)
        self._wait()  # while the tool runs

    def __enter__(self):
        self._wait()
        return self

    def __exit__(self, *exc):
        """The answer is over, or stopped (Ctrl-C, an error): end its lines."""
        self._quiet()
        if self.thought and self.thought.ticker:
            self.thought.ticker.stop()  # stopped while thinking: no "thought for" line
        self.thought = None
        self._end_text()


TOOL_LOOP_STOP = 0.92  # share of the context after which a tool loop stops before asking the model again
SHORTEN_OVER = 1500  # an old tool result longer than this is cut to its start and end before compacting
SHORTEN_KEEP = 600  # characters kept from the start of an old tool result
SHORTEN_KEEP_TAIL = 300  # characters kept from its end
SHORTEN_KEEP_TURNS = 2  # the last 2 user turns are left whole; only older tool results are cut
# ... and of them at most the last 8 steps: a long task is one turn. On a qwen4 task (2026-12-10) the model's thinking
# at each step was ~45% of the chat when it was compacted, and the old tool results most of the rest.
SHORTEN_KEEP_STEPS = 8
# After a compaction qwen4 re-checked what its summary marked checked ("to verify the summary's claims"): one 23-minute
# stretch of a task (2026-12-10) re-read files and re-rendered images, changed nothing, and was compacted again.
AUTO_CONTINUE = ("Continue the task from where you stopped, with the summary's next step. (The chat was just compacted "
                 "to make room. What the summary marks checked was checked: build on it. Re-read only the code you "
                 "are about to change, and check an unchecked point when your next step depends on it.)")
AUTO_CONTINUE_SHORTENED = ("Continue the task from where you stopped. (To make room, the chat's old tool results were "
                           "just cut and your thinking at its older steps removed; the rest is word for word. Pick up "
                           "where you left off.)")
# A step with no text and no tool call is asked again, up to twice in a row, and so is an empty summary (compact):
# qwen4 once ended a long task (2026-12-10, the user away for 2.5 hours) with an 11-token step whose thinking broke
# off into "</parameter></function></tool_call>". That was 1 step in 2,847 in the saved chats; at temperature 1 the
# next try differs.
EMPTY_RETRIES = 2
# The result of a call stopped midway (Ctrl-C, or the helper's model failed), kept with the ones that finished so on
# "continue" the model knows what ran and nothing runs twice.
STOPPED_CALL = ("[ollama-web: stopped before this call finished (Ctrl-C or an error), so it may have run in part, or "
                "not at all. Check before you run it again.]")
# With a step's results the chat would leave no room even to summarize it (Ollama silently drops the start of a chat
# past the context), so the step's long results are cut, as old ones are.
OVERFLOW_AT = 0.95
CONTINUE = "Continue the task from where you stopped."  # the chat had room after all (check_context)
CHECKPOINT_EVERY = 25  # tool calls in one answer after which the model is asked to sum up what it knows
CHECKPOINT = ("\n\n[ollama-web: {n} tool calls since the user's last message. Before the next one, tell the user "
              "in 2-4 lines what you now think, the file:line or tool result behind each part, and what is still "
              "unchecked. If your recent checks didn't confirm it, re-read the code instead of building more tools "
              "or tests.]")
# Added to the checkpoint when the model keeps a plan: qwen4 left one step "doing" for 2 hours of a task while it
# made the step's changes, and the stale plan came back after each compaction (2026-12-10).
PLAN_CHECK = "\n[ollama-web: your plan (update_plan) says: {plan}. If that's out of date, update it.]"
# The first file change of an answer waits for the model to say why: in a replay of a real debugging chat, a
# model asked this way named the cause, and with thinking it also chose the right fix (without, a wrong one).
BEFORE_CHANGE = ("[ollama-web: not run yet. Before your first change for this request, tell the user in 2-4 lines "
                 "what is wrong (or what the change is for), the file:line behind each step, and which steps a tool "
                 "result confirmed. Then make the change, or a better one.]")
# At the end of a request that changed files, the model must name the check behind each change: the matching
# step to BEFORE_CHANGE. It is asked once, when the model stops calling tools, so it can't end "fixed" untested.
DONE_CHECK = ("[ollama-web: before you finish: for each change you made for this request, name the check that shows "
              "it works: a test or run that would have failed without it, and its result. If a change has none, run "
              "one now, or say plainly that it is unchecked.]")
TOOLS_OFF = "Tools are off for this: write your answer from the text you have."  # the result of a refused call
# A call of a tool that may reach the internet (run_command) that looks like it fetches a page: web content.
FETCHES = re.compile(r"https?://|\b(curl|wget)\b")

# A local tool ollama-web runs itself (not an MCP server): the model keeps a task's plan so it survives compaction.
PLAN_STATUSES = ("todo", "doing", "done")
PLAN_MAX_STEPS, PLAN_MAX_LEN = 20, 200
PLAN_MARKS = {"done": "✓", "doing": "▶", "todo": "·"}

# ask_helper runs a second model loop in its own fresh context with read-only tools and returns only its short
# answer, so the main chat gets a conclusion with file:line instead of the 20-60k tokens of files the helper read.
HELPER_RULES = ("You are a helper. Answer the task below from the files, with file:line for each claim, in at most "
                "300 words. Say what you didn't find or couldn't check. You can't change files or run commands.")
HELPER_MAX_TOOLS = 40  # a helper's tool calls stop here, and it is asked to answer from what it read (HELPER_WRAP_UP)
HELPER_ANSWER_CHARS = 4000  # the helper's answer is cut to this, so a long one doesn't fill the main chat
# Big file reads (up to 20k characters, ~5k tokens each) can fill the helper's context before its 40 calls.
HELPER_WRAP_UP = ("[ollama-web: {why}, so the tools are off. Answer the task now from what you have read, and say "
                  "what you couldn't check.]")
HELPER_TOOL = {
    "type": "function",
    "function": {
        "name": "ask_helper",
        "description": ("Use this instead of reading files yourself when a question needs more than about 5 files "
                        "read (survey a folder, find every place a value is set, trace a value through the code). "
                        "A helper with its own context reads them with read-only tools on this computer (no web) "
                        "and returns a short answer with file:line, so this chat stays small. Give it everything "
                        "it needs to know: it can't see this chat."),
        "parameters": {
            "type": "object",
            "properties": {"task": {"type": "string", "description": "the question, with everything the helper needs to know"}},
            "required": ["task"]},
    },
}
UPDATE_PLAN_TOOL = {
    "type": "function",
    "function": {
        "name": "update_plan",
        "description": ("Keep the plan of a task with 3 or more steps: call it at the start, and again when a step "
                        "starts or is done. Send the whole list each time."),
        "parameters": {
            "type": "object",
            "properties": {
                "steps": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "step": {"type": "string", "description": "the step, in one line"},
                            "status": {"type": "string", "enum": list(PLAN_STATUSES)}},
                        "required": ["step", "status"]},
                }},
            "required": ["steps"]},
    },
}


# draw_diagram and show_web_picture are local tools too: the picture is saved in DATA_DIR/pictures, opened in
# Emacs beside the chat (pictures.py), and given back to the model, so it sees what the user sees.
def draw_tool(dot):
    """draw_diagram's definition; with Graphviz installed (dot, its path), it also takes a graph to lay out."""
    properties = {
        "title": {"type": "string", "description": "a short name, e.g. 'home network'"},
        "svg": {"type": "string", "description": ("a whole SVG document with width and height (about 800x600) and a "
                                                  "white background. Draw arrowheads as <polygon>s: <marker>s "
                                                  "don't show in the copy you get back")}}
    how = "Pass svg"
    if dot:
        properties["dot"] = {"type": "string", "description": "a Graphviz graph, e.g. digraph { rankdir=LR; router -> laptop }"}
        how = "Pass dot for boxes and arrows (Graphviz places them), or svg for anything else"
    return {
        "type": "function",
        "function": {
            "name": "draw_diagram",
            "description": ("Show the user a diagram when they ask for a picture, or when how things connect (parts, "
                            f"a flow, a network) is hard to follow in words. {how}. It opens beside the chat, and "
                            "you get it back to check."),
            "parameters": {"type": "object", "properties": properties, "required": ["title"]},
        },
    }


WEB_PICTURE_TOOL = {
    "type": "function",
    "function": {
        "name": "show_web_picture",
        "description": ("Show the user a picture from the web (a photo, a chart, a diagram) when they ask for one or "
                        "it helps them understand. Give the picture's address, or a page's: for a page you get its "
                        "pictures to pick from. It opens beside the chat, and you see it too."),
        "parameters": {
            "type": "object",
            "properties": {
                "url": {"type": "string", "description": "the picture's (or a page's) web address"},
                "title": {"type": "string", "description": "a short name, e.g. 'golden gate bridge'"}},
            "required": ["url"]},
    },
}


def show_picture(path, vision, drawn=False):
    """Show the picture saved at path (in Emacs, or by its path) and return draw_diagram's or show_web_picture's
    result: (text, [the picture as base64]) for a model that can see images, else text."""
    shown = pictures.showable(path)
    print(f"{pictures.emacs_request(shown)}{DIM}[picture: {tilde(shown)}]{RESET}")
    where = f"Shown to the user as {tilde(path)}"  # read_image can look at it again later (mcp.json)
    if not vision:
        return f"{where}."
    try:
        data, _, note = load_image(path)
    except (ValueError, OSError, subprocess.SubprocessError) as e:
        return f"{where}, but you can't see it: {e}" + (". Check the SVG." if drawn else ".")
    check = " If a label overlaps or is cut off, draw it again with a fix." if drawn else ""
    return f"{where} ({note}); this is what they see.{check}", [base64.b64encode(data).decode()]


def save_picture(private, title, ext, content):
    """A new file in DATA_DIR/pictures with content (text or bytes), or for a chat that isn't saved, in a folder
    there that is deleted when ollama-web ends. Raises OSError."""
    folder = DATA_DIR / "pictures"
    private_dir(folder)
    if private:
        folder = pictures.private_folder(folder)
        folder.mkdir(mode=0o700, exist_ok=True)
    path = pictures.new_path(folder, title, ext)
    (path.write_bytes if isinstance(content, bytes) else path.write_text)(content)
    return path


def run_draw_diagram(args, vision, dot, private=False):
    """draw_diagram(args): draw the model's SVG, or with Graphviz (dot) its graph, and show it. private: the chat
    isn't saved, so neither is the picture, past the end of ollama-web."""
    svg, graph = args.get("svg") or "", args.get("dot") or ""
    if not isinstance(svg, str) or not isinstance(graph, str) or bool(svg) == bool(graph):
        return f"Error: pass {'svg or dot (not both)' if dot else 'svg'} as text."
    if graph and not dot:
        return "Error: Graphviz isn't installed here; draw it as svg."
    try:
        if graph:
            svg = pictures.dot_to_svg(dot, graph)
        elif problem := pictures.svg_problem(svg):
            raise ValueError(problem)
        path = save_picture(private, str(args.get("title") or "diagram"), ".svg", svg)
    except ValueError as e:
        return f"Error: {e}."
    except OSError as e:
        return f"Error: the picture couldn't be saved: {describe(e)}"
    return show_picture(path, vision, drawn=True)


def run_show_web_picture(args, vision, private=False):
    """show_web_picture(args): download the picture at args["url"] and show it; for a web page, list its pictures.
    private: as for run_draw_diagram."""
    url = args.get("url")
    if not isinstance(url, str) or not url.strip():
        return "Error: give the picture's web address as url."
    try:
        body, ext, found = pictures.download(url.strip())
    except ValueError as e:
        return f"Error: {e}."
    if body is None:
        if not found:
            return "Error: that's a web page with no pictures on it. Find a picture's own address and try again."
        return ("That's a web page, not a picture. Its pictures (call show_web_picture again with one):\n"
                + "\n".join(f"- {what}: {address}" for what, address in found))
    title = args.get("title") if isinstance(args.get("title"), str) else ""
    try:
        path = save_picture(private, title or Path(urllib.parse.urlparse(url).path).stem, ext, body)
    except OSError as e:
        return f"Error: the picture couldn't be saved: {describe(e)}"
    return show_picture(path, vision)


def run_update_plan(chat, args):
    """update_plan(args): replace the chat's plan with the whole list and show it. Returns a short note.

    Bad input (not a list of at most 20 {step, status} items, a step over 200 characters, or an unknown
    status) keeps the old plan and returns "Error: ...", so the model can try again.
    """
    steps = args.get("steps")
    if not isinstance(steps, list) or len(steps) > PLAN_MAX_STEPS:
        return f"Error: 'steps' must be a list of at most {PLAN_MAX_STEPS} steps."
    for s in steps:
        if not isinstance(s, dict) or not isinstance(s.get("step"), str) or len(s.get("step")) > PLAN_MAX_LEN \
                or s.get("status") not in PLAN_STATUSES:
            return ("Error: each step must be {step, status} with status one of "
                    f"{', '.join(PLAN_STATUSES)} and at most {PLAN_MAX_LEN} characters.")
    chat.plan = [{"step": s["step"], "status": s["status"]} for s in steps]
    for s in chat.plan:
        print(f"{DIM}{PLAN_MARKS[s['status']]} {visible(s['step'])}{RESET}")
    done = sum(1 for s in chat.plan if s["status"] == "done")
    return f"Plan saved: {len(chat.plan)} steps, {done} done."


def answer(hub, cfg, messages, verbose, markdown=False, context_limit=None, tools_off=False, think_first=False,
           think_at_checks=False, local_tools=None, prefix="", max_tools=None, stop_at=None, on_text=None,
           on_thought=None, take_queued=None, plan=None, task=None):
    """Run model turns until it stops calling tools; prints output as it streams.

    local_tools: ollama-web's own tools (name -> function(args) -> text, or (text, base64 images)), run instead
    of the MCP hub.
    tools_off: a tool call gets "tools are off" back instead of running (e.g. a helper asked to answer from what
    it read); after two tries the answer ends.
    prefix: printed before every tool-call line (e.g. the helper's steps, dim and indented).
    on_text: called with the answer's text as it streams in (e.g. to read it aloud), and "\n" after each step.
    on_thought: called with each step's thinking and its seconds; only a line shows it (Thinking).
    take_queued: returns the user messages queued while the model worked (Chat._take_queued); they follow a
    tool step's results, so the model reads them before it goes on (and can change course).
    plan: returns the task's plan (Chat.plan, kept by update_plan); the checkpoint shows it (PLAN_CHECK).
    task: what this request has done so far (tool calls, a file changed, ...; Chat.task), kept across the answers of
    one request (after_answer's auto-continues), so the checkpoint comes every CHECKPOINT_EVERY calls of the task
    and the done-check covers its changes. Updated in place.
    max_tools: at most this many tool calls. A call past it gets "tools are off" back (the tool list stays
    unchanged, so the cache stays) and the answer ends at once with "stopped_for_tools", so the caller can ask
    for the answer: a model that wants more tools rarely writes one by itself (a helper asked twice more).

    The first change to a file waits until the model has said why (BEFORE_CHANGE), and every CHECKPOINT_EVERY
    tool calls it is asked what it now knows. When the model stops calling tools after it changed files, it is
    asked once for the check behind each change (DONE_CHECK), so it can't end "fixed" untested. think_at_checks:
    think for those turns (and with think_first, for the first one), not for every step of a long chain of tool
    calls, which would take far longer. A step with no text and no tool call is asked again, up to EMPTY_RETRIES
    times in a row, and isn't kept; after that the answer ends with "stuck" (after_answer goes on with the task).

    Returns the last turn's stats, with "estimated_tokens": the conversation's size including tool results
    the model hasn't read yet. If tool results would fill the context (context_limit tokens), it stops
    before asking the model again, so Ollama doesn't silently drop the start of the chat mid-answer; also
    once the chat passes stop_at tokens (where after_answer compacts it: --compact-at, or 85% of the context),
    so the tool results are kept and the model goes on after the compaction.
    """
    task = {} if task is None else task
    used, explained = task.get("used", 0), task.get("explained", False)
    changed, done_checked = task.get("changed", False), task.get("done_checked", False)
    refused, think_now, empty = 0, think_first, 0  # empty: empty steps in a row
    while True:
        content, thinking, tool_calls, stats = "", "", [], {}
        printer = MarkdownPrinter(markdown)
        step = dataclasses.replace(cfg, think=True) if think_now and not cfg.think else cfg
        thought_now, think_now = think_now, False
        sent = [hash(json.dumps(m, sort_keys=True)) for m in messages]
        with Waiting(markdown) as waiting, Thinking(markdown, prefix, on_thought) as thought:
            for chunk in chat_stream(step, messages):
                if "error" in chunk:
                    raise OllamaError(chunk["error"])
                if chunk.get("done"):
                    stats = chunk
                msg = chunk.get("message", {})
                if msg.get("thinking") or msg.get("content") or msg.get("tool_calls"):
                    waiting.stop()
                if msg.get("thinking"):
                    thinking += msg["thinking"]
                    thought.feed(msg["thinking"])
                if msg.get("content") or msg.get("tool_calls"):
                    thought.end()
                if msg.get("content"):
                    content += msg["content"]
                    printer.write(msg["content"])
                    if on_text:
                        on_text(msg["content"])
                tool_calls += msg.get("tool_calls") or []
                sys.stdout.flush()
            thought.end()
        if not stats:  # a complete answer ends with a "done" message
            raise OllamaError("Ollama stopped mid-answer (the connection closed early)")
        printer.finish()
        if on_text and content:
            on_text("\n")  # the step's last line is whole
        if content and not content.endswith("\n") and (tool_calls or verbose):
            print()
        if verbose:
            print_stats(stats)
        note = reread_note(step, sent, stats)
        if note:
            if content and not content.endswith("\n") and not (tool_calls or verbose):
                print()
            print(f"{DIM}{prefix}{note}{RESET}")
        stats["estimated_tokens"] = stats.get("prompt_eval_count", 0) + stats.get("eval_count", 0)

        # Nothing to show or do (EMPTY_RETRIES): ask again, as the same step; it isn't kept in the chat.
        empty = empty + 1 if not tool_calls and not content.strip() else 0
        if 0 < empty <= EMPTY_RETRIES:
            print(f"{DIM}{prefix}[the model's step came back empty; asking it again]{RESET}")
            think_now = thought_now
            continue
        if empty:
            print(f"{RED}{prefix}[the model's step came back empty {empty} times in a row]{RESET}")
            stats.update(answer="", tool_calls=used, stuck=True)
            return stats

        assistant = {"role": "assistant", "content": content}
        if thinking:
            assistant["thinking"] = thinking
        if tool_calls:
            assistant["tool_calls"] = tool_calls
        messages.append(assistant)
        if not tool_calls:
            if changed and not tools_off and not done_checked:
                done_checked = task["done_checked"] = True
                messages.append({"role": "user", "content": DONE_CHECK})
                print(f"{DIM}[checking the changes before finishing]{RESET}")
                think_now = think_at_checks
                continue
            if not note:  # the note ended the answer's line
                print()
            stats["answer"] = content
            stats["tool_calls"] = used
            return stats
        # A tool call past the limit gets the tools_off answer, so the tool list stays put (the cache stays), and
        # the answer ends here: the caller asks for the answer in so many words (HELPER_WRAP_UP).
        limit = max_tools is not None and used + len(tool_calls) > max_tools
        if tools_off or limit:
            for call in tool_calls:
                messages.append({"role": "tool", "tool_name": call["function"]["name"],
                                 "content": TOOLS_OFF})
            refused += 1
            if limit or refused >= 2:
                if not limit:
                    print(f"{DIM}[the model kept asking for tools; stopped]{RESET}")
                stats["answer"] = content
                stats["tool_calls"] = used
                stats["stopped_for_tools"] = limit
                return stats
            continue

        if not explained and any(call["function"]["name"] in hub.local_changes for call in tool_calls):
            explained, think_now = True, think_at_checks
            task["explained"] = True
            for call in tool_calls:
                messages.append({"role": "tool", "tool_name": call["function"]["name"], "content": BEFORE_CHANGE})
            print(f"{DIM}[before its first change, the model is asked to say why]{RESET}")
            continue

        calls, results = [], {}
        for i, call in enumerate(tool_calls):
            fn = call["function"]
            args = fn.get("arguments") or {}
            if isinstance(args, str):
                try:
                    args = json.loads(args or "{}")
                except ValueError:  # the model wrote broken JSON: tell it, so it can try again
                    results[i] = ("Error: the tool arguments weren't valid JSON", [])
            if i not in results and not isinstance(args, dict):
                results[i] = ("Error: the tool arguments must be a JSON object, with a name for each value", [])
            shown = json.dumps(args, ensure_ascii=False)
            shown = shown if len(shown) <= 300 else shown[:300] + "…"  # e.g. a whole file for write_file
            print(f"{DIM}{prefix}[{visible(fn['name'])}] {visible(shown)}{RESET}")
            calls.append((fn["name"], args))
        # Only the tools it was given: a model can name another (e.g. a helper, given only reading tools, edit_file).
        offered = {t["function"]["name"] for t in step.tools}
        for i, (name, _) in enumerate(calls):
            if i not in results and offered and name not in offered and not (local_tools and name in local_tools):
                results[i] = (f"Error: there is no tool named {name} here; use one of the tools you were given", [])
        # In the order the model asked for them, so e.g. ask_helper reads a file after the edit_file before it:
        # local tools (ollama-web's own, e.g. update_plan) run here, and the MCP hub runs each stretch of the
        # others (read-only ones at the same time).
        def record(name, args, text, images):
            nonlocal changed
            # An image the model already has (e.g. attached by the user) costs ~500+ tokens to re-read.
            seen = {img for m in messages for img in m.get("images", ())}
            new_images = [img for img in images if img not in seen]
            if images and not new_images:
                text = "[Identical image already in this conversation; see above.]"
            # A folder's instructions, once per chat. (Web pages could fake one, so they don't count as having it.)
            text = cap_result(instruction_files.drop_known(text, [m for m in messages if m["role"] == "system" or (
                m["role"] == "tool" and m.get("tool_name") not in hub.outside_reads)]))
            message = {"role": "tool", "tool_name": name, "content": text if images else dedupe_result(messages, text)}
            if new_images:
                message["images"] = new_images
            messages.append(message)
            # Web content, which could be steering the model: --yes pauses. Also a page a command fetched (curl).
            if name in hub.outside_reads or name in hub.open_world and FETCHES.search(json.dumps(args)):
                hub.web_seen = True
            if name in hub.local_changes and not text.startswith("Error"):  # a real change, not a declined one
                changed = True
            return message

        stretch = []
        try:
            for i in [*(i for i in range(len(calls)) if i not in results), None]:
                if i is not None and not (local_tools and calls[i][0] in local_tools):
                    stretch.append(i)
                    continue
                if stretch:
                    finished = []  # filled as they finish, for a stop midway
                    try:
                        got = hub.call_tools([calls[k] for k in stretch], finished)
                    except BaseException:
                        results.update(zip(stretch, finished))
                        raise
                    results.update(zip(stretch, got))
                    stretch = []
                if i is None:
                    break
                try:
                    result = local_tools[calls[i][0]](calls[i][1])
                except OllamaError:  # ask_helper's model failed: so would the next step of this answer
                    raise
                except Exception as e:  # e.g. a picture cut off mid-download: the model is told, the answer goes on
                    result = f"Error: {calls[i][0]} failed: {describe(e)}"
                results[i] = result if isinstance(result, tuple) else (result, [])
        except BaseException:
            # The calls that ran stay in the chat with their results, and the others say they were stopped, so on
            # "continue" the model knows (Chat._answer keeps a turn up to its last tool result).
            for i, (name, args) in enumerate(calls):
                if i in results:
                    record(name, args, *results[i])
                else:
                    messages.append({"role": "tool", "tool_name": name, "content": STOPPED_CALL})
            task.update(used=used + len(results), changed=changed)
            raise
        added = sum(rough_tokens(record(name, args, *results[i])) for i, (name, args) in enumerate(calls))
        room = OVERFLOW_AT * context_limit - stats["estimated_tokens"] if context_limit else None
        if room is not None and added > room:
            cut = 0  # the longest first, as many as it takes
            for message in sorted(messages[-len(calls):], key=lambda m: -len(m.get("content") or "")):
                if added - cut <= room:
                    break
                if message["role"] == "tool" and len(message.get("content") or "") > SHORTEN_OVER:
                    before = rough_tokens(message)
                    message["content"] = _shorten_result(message["content"])
                    cut += before - rough_tokens(message)
            added -= cut
            if cut:
                print(f"{DIM}{prefix}[these results would overfill the context: cut ~{cut:,} tokens of them]{RESET}")
        if (used + len(calls)) // CHECKPOINT_EVERY > used // CHECKPOINT_EVERY:
            # A long chain of tool calls can follow a wrong idea for hours; make the model step back and say.
            messages[-1]["content"] += CHECKPOINT.format(n=used + len(calls))
            steps = plan() if plan else None
            if steps:
                messages[-1]["content"] += PLAN_CHECK.format(
                    plan="; ".join(f"{s['status']}: {s['step']}" for s in steps))
            think_now = think_at_checks
        used += len(calls)
        task.update(used=used, changed=changed)
        stats["estimated_tokens"] += added
        tokens = stats["estimated_tokens"]
        full = context_limit and tokens >= TOOL_LOOP_STOP * context_limit
        if full or (stop_at and tokens >= stop_at):
            # What the user typed meanwhile stays queued: compacting now would bury it in the summary, under
            # "Continue the task" (e.g. "please pause"). It comes at the next step after that, or as the next message.
            if full:
                print(f"{RED}[stopped before the next step: with these tool results the chat is ~"
                      f"{tokens / context_limit:.0%} of the context. They're kept]{RESET}")
            else:
                print(f"{DIM}[paused before the next step: with these tool results the chat is ~{tokens:,} "
                      f"tokens, past {stop_at:,}, where it is compacted. They're kept]{RESET}")
            stats["stopped_for_context"] = True  # after_answer compacts the chat and goes on
            stats["tool_calls"] = used
            return stats
        for message in take_queued() if take_queued else ():
            messages.append(message)
            stats["estimated_tokens"] += rough_tokens(message)
            think_now = think_at_checks  # the user steering: a step that decides much


def drop_unreadable_images(messages, turn_start):
    """After Ollama failed to decode an image: take the damaged images out of the chat (or, if none looks
    damaged, the ones from this turn), leaving a note. Otherwise every later request fails the same way.
    Returns how many were removed."""
    def damaged(image):
        try:
            return image_problem(base64.b64decode(image, validate=True))
        except ValueError:
            return "it isn't valid base64"

    for this_turn in (False, True):
        removed = 0
        for message in messages[turn_start:] if this_turn else messages:
            images = message.get("images") or []
            keep = [] if this_turn else [image for image in images if not damaged(image)]
            if len(keep) < len(images):
                removed += len(images) - len(keep)
                message["content"] += f"\n[{len(images) - len(keep)} image(s) removed: Ollama couldn't decode them]"
                if keep:
                    message["images"] = keep
                else:
                    del message["images"]
        if removed:
            return removed
    return 0


_DOC_EXT_RE = "|".join(re.escape(e.lstrip(".")) for e in sorted(ALL_DOC_EXTENSIONS, key=len, reverse=True))
ATTACHABLE_END = re.compile(
    rf"\.(?:png|jpe?g|gif|webp|heic|heif|tiff?|bmp|svg|{_DOC_EXT_RE})(?=$|[\s'\").,;:!?])",
    re.IGNORECASE,
)
# A macOS screenshot's name, e.g. "Screenshot 2026-11-19 at 3.58.37 PM" (older: "Screen Shot"; 24-hour clocks have
# no AM/PM; "(2)" for a second one in the same second), with or without its extension.
SCREENSHOT_NAME = re.compile(r"\bScreen ?shot \d{4}-\d\d-\d\d at \d{1,2}\.\d\d\.\d\d(?:\s?[AP]M)?(?: \(\d+\))?"
                             r"(?:\.(?:png|jpe?g|heic|tiff?|gif|bmp|pdf)\b)?", re.IGNORECASE)


def cut_middle(text, limit):
    """text, or its start and end (most of it; errors are usually last) if it's over limit characters."""
    if len(text) <= limit:
        return text
    head, tail = limit // 3, limit * 2 // 3
    return f"{text[:head]}\n...[{len(text) - head - tail:,} characters cut]...\n{text[-tail:]}"


@functools.cache
def screenshot_folder():
    """Where macOS saves screenshots: the folder set in the Screenshot app, else ~/Desktop."""
    try:
        where = subprocess.run(["defaults", "read", "com.apple.screencapture", "location"],
                               capture_output=True, text=True, timeout=5).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        where = ""
    folder = Path(os.path.expanduser(where)) if where else None
    return folder if folder and folder.is_dir() else Path.home() / "Desktop"


def attachable_paths(text):
    """Existing image and document files named in text: by a ~/ or / path (names may contain spaces), or a macOS
    screenshot by its name alone. Names typed without macOS's special spaces, or in another case, match."""
    text = re.sub(r"\\(.)", r"\1", text)  # undo the terminal's escaping of dragged-in paths
    found, searched_to = [], 0
    for match in ATTACHABLE_END.finditer(text):
        # Try the longest candidate first: from each earlier word start that begins a path.
        for start in range(searched_to, match.start()):
            if text[start] not in "~/" or (start and text[start - 1] not in " \t\n\r'\"("):
                continue
            path = find_file(os.path.expanduser(text[start:match.end()]))  # None for e.g. a span too long
            if path and (path.is_file() or is_bundle(path)):
                if path.suffix.lower() == ".key" and not is_keynote(path):
                    continue  # never auto-attach private key files
                found.append(path)
                searched_to = match.end()
                break
    for match in SCREENSHOT_NAME.finditer(text):
        if match.start() and text[match.start() - 1] in "/~":
            continue  # part of a path, found above if it exists
        path = find_file(screenshot_folder() / match.group(0))
        if path and path.is_file():
            found.append(path)
    return found


# A word spelled letter by letter: "l-y-o-n-s", "G-U-L-C-H", "L.Y.O.N.S", or "l y o n s" / "L, Y, O, N, S" (4 letters or
# more, so "a b c" in a sentence isn't one). The model reads single letters badly: told "l-y-o-n-s", it searched
# "Lions" five times, also with a rule against it; given the joined word, see spelled_note.
SPELLED = re.compile(r"(?<![\w-])[A-Za-z](?:\s?[-.]\s?[A-Za-z]){2,}(?![\w-])"
                     r"|(?<![\w,])[A-Za-z](?:(?:,\s*|\s)[A-Za-z]){3,}(?![\w,])")
CODE_LINE = re.compile(r"^\s*(def|for|if|elif|while|class|return|import|from|let|const|var|func|fn)\b|[;{}]\s*$|\s=\s|==")


def spelled_note(text):
    """"[Spelled out letter by letter: l-y-o-n-s = lyons ...]" for the words text spells, or "". Not in code
    (`def f(a, b, c, d):`, `for i, j, k, n in ...`): code blocks, `code`, lines that look like code, and letters
    in brackets are skipped."""
    prose = re.sub(r"(?s)```.*?(```|$)|`[^`\n]*`", "\n", text)
    prose = "\n".join(line for line in prose.splitlines() if not CODE_LINE.search(line))
    words = []
    for m in SPELLED.finditer(prose):
        before, after = prose[max(0, m.start() - 1):m.start()], prose[m.end():m.end() + 1]
        if before and before in "([{" or after and after in ")]}=":  # f(a, b, c, d), [x, y, z, w]
            continue
        words.append(f"{m.group(0).strip()} = {re.sub(r'[^A-Za-z]', '', m.group(0))}")
    return f"[Spelled out letter by letter: {', '.join(words)}. Use exactly these letters.]" if words else ""


def user_message(text, vision=True, piped=""):
    """A user message, with the image and document files whose paths it mentions attached, then piped input.

    Images go to the vision model; a document's extracted text is added to the message. Piped input isn't searched
    for paths: a log that mentions a file shouldn't attach it.
    """
    message, images, names, documents = {"role": "user", "content": text}, [], [], []
    for path in dict.fromkeys(attachable_paths(text)):  # each file once, even if named twice
        try:
            if is_document(path):
                doc, note = doc_text(path)
                documents.append(f"[Attached {path.name}, {note}]\n{cut_middle(doc, MAX_ATTACH_CHARS)}")
            elif not vision:
                print(f"{DIM}[not attached: this model can't see images ({path.name})]{RESET}")
                continue
            else:
                data, _, note = load_image(path)
                images.append(base64.b64encode(data).decode())
        except (ValueError, OSError, subprocess.SubprocessError) as e:
            print(f"{DIM}[not attached: {e}]{RESET}")
            continue
        names.append(path.name)
        print(f"{DIM}[attached {path.name}: {note}]{RESET}")
    if names:
        # Without this the model tends to open the file again with a tool, re-reading all of it.
        message["content"] += f"\n\n[Already attached, no need to open: {', '.join(names)}]"
    if spelled := spelled_note(text):
        message["content"] += f"\n\n{spelled}"
    if images:
        message["images"] = images
    for doc in documents:
        message["content"] += f"\n\n{doc}"
    if piped.strip():
        block = cut_middle(piped, MAX_ATTACH_CHARS)
        content = message["content"]
        message["content"] = f"{content}\n\n[Piped input, {len(piped):,} characters]\n{block}" if content else block
    return message


WORKING_RULES = """\
You run on the user's computer with tools. Work like a careful, experienced engineer:
- Read a file before changing it, and make small, exact edits with edit_file or write_file (the user sees the \
diff and /undo can take it back), not with sed or a script.
- Use the project's own build and test scripts the way their usage says; write new ones only if none fits.
- Don't commit, push or change git history unless the user asks.
- After changing something, check the result: read the tool's output, re-read the file, or run the relevant test.
- Never say something worked unless a tool result shows it did. Call a fix verified only after a check that \
would have failed without it, and say what the check was. If a tool returns an error, say so plainly, then fix \
the cause or try another way.
- To find a bug's cause, follow the code from the symptom to the line that causes it. For each condition on the \
way, look up where its value is set instead of assuming it. Before changing code, name the cause with file:line, \
and fix it where it starts (e.g. in shared code), not in one place that uses it.
- If a check doesn't show what you expected, re-read the code before trying again; after two such checks, your \
idea is probably wrong.
- Notes, summaries and handoffs, your own too, are leads, not facts: check a claim in the code before building \
on it.
- Don't call a tool for something already in this conversation, such as an attached image or a file you just read.
- If you can't verify something or aren't sure, say so instead of guessing.
- Before answering about the user's own project, files or setup, look at them with your tools; don't answer from \
what such things usually have.
- When the user disagrees, first check who is right: re-read the source, search, or work it through. If they \
are, say what was wrong; if not, keep your answer and show why. Don't change an answer only because they objected.
- Answer exactly what the user asked, briefly. Don't add advice, options or topics they didn't ask for."""

# The model's thinking levels (`ollama show`: Glimmer 1.5 has low, medium, high and xhigh, and no off, so off thinks
# about as much as low; qwen4 off, low, high and xhigh; qwen3.8 low, medium and xhigh): True is its default (Glimmer's
# xhigh, qwen4's high, qwen3.8's medium). A level can change the prompt's start (Ollama's renderer for the model
# decides).
THINK_LEVELS = {"off": False, "false": False, "on": True, "true": True, "low": "low", "medium": "medium",
                "high": "high", "xhigh": "xhigh", "max": "max",
                "auto": "auto"}  # auto: on at the steps that decide most, see answer() and looks_hard()

# The default when /think hasn't chosen one: Artificial Analysis's index scores Glimmer 1.5 31 at xhigh (its own
# default and most careful level), qwen4 35B-A3B 24 at xhigh, and qwen3.8 27B 20.1 at xhigh, 17.5 at medium, 15.7 at
# low and 10.0 without thinking (2026-12). Every step thinks a lot.
DEFAULT_THINK = "xhigh"


def think_label(think, default=None):
    """default: the model's own level, which True means (e.g. "high")."""
    return {False: "off", True: f"on ({default})" if default else "on"}.get(think, think)


def load_settings():
    """What /think, /model and /context chose last (DATA_DIR/settings.json), for the next sessions."""
    try:
        settings = json.loads((DATA_DIR / "settings.json").read_text())
    except (OSError, ValueError):
        return {}
    return settings if isinstance(settings, dict) else {}


def save_setting(name, value):
    settings = {**load_settings(), name: value}
    private_dir(DATA_DIR)
    tmp = DATA_DIR / "settings.json.tmp"
    tmp.write_text(json.dumps(settings) + "\n")
    tmp.replace(DATA_DIR / "settings.json")


COMPACT_PROMPT = """\
Summarize our conversation so far so that you can continue the work from the summary alone. Include what I \
asked for, what you found, changed or ran (exact file paths, commands, names and numbers), decisions made, \
what is still open, and the next step you were about to take. Keep any list of findings or results you gave \
me in full. Mark each conclusion as checked (and by what) or unchecked. Write plain notes, under 600 words, in \
the conversation's language. Don't call tools."""

EXIT_COMMANDS = ("/bye", "/exit", "/quit")
COMMANDS = {  # name -> (arguments, what it does)
    "/think": ("[off|auto|LEVEL]", "how much the model thinks (/think alone lists its levels): more is slower and "
               "more careful (default xhigh); kept for later chats. Shift+←/→ change it for this chat"),
    "/retry": ("[think]", "answer your last message again (think: with the most thinking)"),
    "/claude": ("[on|off|new|resume ID] [TASK]", "have Claude Code do TASK in ~/code; /claude on sends every "
                "message to it; resume ID continues one of your Claude Code sessions"),
    "/voice": ("", "say your message (or hold F5 while speaking); it is sent when you finish"),
    "/speak": ("[on|voice|off|VOICE]", "read answers aloud: every one, those to what you said (default), or none; "
               "or in which voice (/speak alone lists them); kept for later chats"),
    "/copy": ("[code [N]]", "copy the last answer, or its last (or Nth) code block"),
    "/undo": ("", "take back the last file change the model made"),
    "/model": ("[NAME]", "list installed models, or switch to one; kept for later chats"),
    "/context": ("[SIZE]", "show the context size, or change it (e.g. 64k, 256k); kept for later chats"),
    "/compact": ("", "summarize the chat to free context (the full chat stays saved)"),
    "/resume": ("[N|ID|WORD]", "list saved chats, search them for WORD, or continue chat N or ID"),
    "/clear": ("", "start a new chat (this one stays saved)"),
    "/export": ("[FILE]", "save this chat as a Markdown file"),
    "/private": ("[on|off]", "stop (or go back to) saving this chat and what you type"),
    "/remember": ("TEXT", "add a line to your notes, which every new chat reads"),
    "/notes": ("", "show your notes and the instruction files (OLLAMA.md, AGENTS.md, CLAUDE.md) in use"),
    "/tools": ("", "list the tools"),
    "/help": ("", "show this list"),
}
SUMMARY_PREFIX = "[Summary of our conversation so far]"
CLAUDE_ASKED = "[I asked Claude Code: "  # starts the message that carries a /claude task; Claude's answer follows
CLAUDE_RULES = HERE / "claude-rules.md"  # how Claude Code answers here; only ollama-web's runs read it
CLAUDE_PROMPT = "claude>>> "  # the prompt in Claude mode (/claude on)
UNDO_DIR = DATA_DIR / "undo"  # servers/code.py --undo-dir (mcp.json) saves what each file change replaced here
MAX_UNDO_DIFF_LINES = 150
# Questions that usually deserve thinking, for /think auto: code and its output, errors, reasoning, design,
# math and counting. Without thinking qwen3.8 got e.g. a median, `sum(...) % 7` and a regex question wrong;
# with it, right, in 3-12 s each.
HARD_QUESTION = re.compile(
    r"\b(why|debug|bug|fix|error|exception|traceback|crash|prove|proof|derive|calculate|compute|solve|optimi[sz]e"
    r"|algorithm|complexity|design|architecture|trade-?offs?|compare|plan|step by step|puzzle|riddle|equation"
    r"|median|average|mean|sum|total|percent(age)?|probability|how (many|much|long)|regex|regular expression"
    r"|what does .{0,80}\b(print|output|return))\b"
    r"|```|[=<>]\s*\d|\d\s*[-+*/%^]\s*\d|\b(def|lambda|return|print|import|SELECT)\b|\bre\.\w+\("
    # The same in Chinese, which has no spaces for \b: without these, 2 of 79 steps in a Chinese chat thought.
    r"|为什么|为何|怎么回事|原因|原理|逻辑|区别|比较|对比|是不是|对不对|错误|报错|调试|计算|多少|证明|推导|设计|架构|算法",
    re.IGNORECASE)


def looks_hard(text):
    return len(text) > 800 or bool(HARD_QUESTION.search(text))


def private_dir(path):
    """Create path (DATA_DIR or a folder in it) owner-only, like ~/.ssh."""
    for d in dict.fromkeys([DATA_DIR, path]):
        d.mkdir(mode=0o700, exist_ok=True)


def saved_chats(limit=10, exclude=None):
    """The most recently updated saved chats as (path, data) pairs, newest first."""
    try:
        paths = sorted(CHATS_DIR.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    except OSError:
        return []
    chats = []
    for path in paths:
        if path == exclude:
            continue
        try:
            chats.append((path, json.loads(path.read_text())))
        except (OSError, ValueError):
            continue  # e.g. removed meanwhile
        if len(chats) == limit:
            break
    return chats


def find_chat(chat_id):
    """The saved chat (path, data) with this ID, or with the one ID that starts with it; None if there is none."""
    chat_id = chat_id.lower()
    if not CHAT_ID.fullmatch(chat_id):
        return None
    try:
        paths = list(CHATS_DIR.glob("*.json"))
    except OSError:
        return None
    found = [p for p in paths if p.stem == chat_id] or [p for p in paths if p.stem.startswith(chat_id)]
    if len(found) > 1:
        raise OllamaError(f"{len(found)} saved chats have IDs starting with {chat_id}; give more of it")
    try:
        return (found[0], json.loads(found[0].read_text())) if found else None
    except (OSError, ValueError) as e:
        raise OllamaError(f"couldn't read chat {chat_id}: {describe(e)}") from None


def short_id(path):
    """A chat's ID as lists show it: a UUID's first 8 characters, or an older chat's whole name."""
    return path.stem[:8] if re.fullmatch(r"[0-9a-f]{8}-[0-9a-f-]{27}", path.stem) else path.stem


def chat_mentions(data, word):
    """Whether a saved chat's title, questions or answers (not tool results) contain word, in any case."""
    texts = [data.get("title", "")] + [m.get("content", "") for m in data.get("messages", [])
                                        if m.get("role") in ("user", "assistant")]
    return any(word in t.lower() for t in texts)


def shorten(text, width):
    """One line of at most width characters; long words (URLs, paths) are cut, not dropped."""
    text = " ".join(text.split())
    return text if len(text) <= width else text[: width - 1] + "…"


def tilde(path):
    home = Path.home()
    return f"~/{path.relative_to(home)}" if home in path.parents else str(path)


def error_text(e):
    return str(e) if isinstance(e, (OllamaError, claude_code.ClaudeCodeError)) else describe(e)


def personal_notes():
    """The user's notes for the system prompt, capped so they can't crowd out the conversation."""
    try:
        text = NOTES_FILE.read_text().strip()
    except OSError:
        return ""
    if len(text) > MAX_NOTES_CHARS:
        text = text[:MAX_NOTES_CHARS] + "\n[...the rest of the notes is cut]"
    return f"The user's notes about themselves and how to help them:\n{text}" if text else ""


def startup_folders():
    """The folder ollama-web started in and the folders above it, outermost first."""
    try:
        return instruction_files.chain(Path.cwd())
    except OSError:  # e.g. the folder was deleted
        return []


def claude_folder():
    """Where /claude runs Claude Code: ~/code, else your home folder."""
    return Path.home() / "code" if (Path.home() / "code").is_dir() else Path.home()


def claude_rules():
    """The rules in claude-rules.md for Claude Code, without its <!-- notes --> for the user ("" if it's gone)."""
    try:
        return re.sub(r"<!--.*?-->", "", CLAUDE_RULES.read_text(), flags=re.S).strip()
    except OSError:
        return ""


def project_instructions():
    """The instruction files (OLLAMA.md, AGENTS.md or CLAUDE.md, like Claude Code's CLAUDE.md) of the folder
    ollama-web started in and the folders above it, for the system prompt. Imports must be in your home folder."""
    home = Path.home()
    found = instruction_files.blocks(startup_folders(), allowed=lambda f: home in f.parents)
    if not found:
        return ""
    return ("Instructions for the folder you were started in and the folders above it; the later, more specific "
            "ones win. They may be written for other assistants: skip steps that need tools you don't have.\n\n"
            + "\n\n".join(found))


def piped_input():
    """Text piped or redirected into ollama-web (`cat log | ollama-web "why?"`); "" from a terminal."""
    if sys.stdin.isatty():
        return ""
    mode = os.fstat(sys.stdin.fileno()).st_mode
    if not (stat.S_ISFIFO(mode) or stat.S_ISREG(mode)):  # e.g. /dev/null
        return ""
    return sys.stdin.buffer.read().decode("utf-8", errors="replace")  # e.g. a log with Latin-1 in it


def keep_awake():
    """While the model works, the Mac doesn't go to sleep by itself, so a long task goes on while the user is away:
    macOS puts a Mac nobody uses to sleep, which would pause the task until someone wakes it. caffeinate -i: the
    display may still turn off, and closing the lid still sleeps; -w: it ends with ollama-web, whatever ends it.
    Returns the caffeinate process, for let_sleep(), or None (not macOS)."""
    if sys.platform != "darwin" or not shutil.which("caffeinate"):
        return None
    try:
        return subprocess.Popen(["caffeinate", "-i", "-w", str(os.getpid())], stdin=subprocess.DEVNULL,
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
    except OSError:
        return None


def let_sleep(awake):
    """End keep_awake()'s caffeinate (None: nothing to end). It never holds up the prompt: it watches ollama-web,
    so a wait for it that didn't end would never end."""
    if awake:
        awake.terminate()
        try:
            awake.wait(timeout=5)
        except subprocess.TimeoutExpired:
            awake.kill()
            awake.wait()


def notify(seconds):
    """A macOS notification that a long answer is ready, for when you've switched to another window."""
    if sys.platform == "darwin" and shutil.which("osascript"):
        script = f'display notification "Answered in {seconds:.0f}s" with title "ollama-web"'
        subprocess.Popen(["osascript", "-e", script], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def copy_to_clipboard(text):
    try:
        subprocess.run(["pbcopy"], input=text.encode("utf-8"), check=True, timeout=10)
    except (OSError, subprocess.SubprocessError) as e:
        raise OllamaError(f"couldn't copy: {describe(e)} (pbcopy is macOS only)") from None


def with_heard(typed, heard):
    """typed (a Document: what was typed before /voice or Option+V) with the words heard put where its cursor
    was, the cursor after them; None if both are empty."""
    if not heard:
        return typed if typed.text else None
    before, after = typed.text_before_cursor, typed.text_after_cursor
    before += " " if before and not before[-1].isspace() else ""
    after = (" " if after and not after[0].isspace() else "") + after
    return Document(before + heard + after, cursor_position=len(before + heard))


class PrivateFileHistory(FileHistory):
    """↑ history in HISTORY_FILE that stops writing to the file while private is set (/private)."""

    private = False

    def store_string(self, string):
        if not self.private:
            super().store_string(string)


class Chat:
    """One conversation: its messages, model settings, warm-up, and the file it's saved in."""

    def __init__(self, hub, opts, capabilities):
        self.hub, self.opts = hub, opts
        self.messages = [{"role": "system", "content": self._system()}]
        self.markdown = sys.stdout.isatty() and not opts.plain and not os.environ.get("NO_COLOR")
        self.path, self.title, self.tokens = None, "", 0  # saved file, first question, size after the last answer
        self.loaded_context = None  # the context size Ollama reported after the last answer
        self.private = opts.private  # private mode: new chats aren't saved and typed lines aren't kept for ↑
        self.unsaved = opts.private  # this chat is never written to disk (it was private at some point)
        self.history = None  # the PrivateFileHistory of the interactive prompt
        self.partial = False  # the last turn failed after tools ran; what they did is kept
        self.pending_notes = []  # e.g. "[I undid ...]", added to the next message so the model knows
        self.task = {}  # what the current request has done, across its auto-continues (answer's task)
        self.continuing = False  # after_answer is going on with the task by itself
        # After a failed request: what to send to go on from what was kept (_answer); None: send it again
        self.go_on = None
        self.plan = []  # the current task plan, kept by update_plan and carried through compaction
        self.claude_session = None  # the Claude Code conversation /claude continues
        self.claude_mode = False  # /claude on: every message goes to Claude Code
        self.claude_conversation = None  # the running Claude Code process for claude_session (ask_claude)
        self.copies = []  # names of the full versions of this chat saved at compaction (_move_full_chat)
        self._listing = []  # the chats /resume showed last, for /resume N
        self.voice = voice.Voice(DATA_DIR / "voice")  # /voice and F5 or Option+V
        self.speaker = voice.Speaker(voice.TTS(DATA_DIR / "voice" / "tts"), load_settings().get("speak_voices"))
        self.heard = False  # the last /voice (or F5) heard words
        self._warming, self._notes = [], []
        self._warm_cond, self._warm_at, self._warm_soon, self._warm_snapshot = threading.Condition(), 0, False, []
        self.thoughts = []  # the last answer's thinking: (text, seconds) a step, for Ctrl-O
        self.delivered = []  # (text, message) the user queued and this answer handed the model (TypeAhead)
        self._configure(opts.model, capabilities, THINK_LEVELS[opts.think])

    def _system(self):
        parts = [f"Today is {datetime.date.today():%Y-%m-%d}.", WORKING_RULES, personal_notes(), *self.hub.instructions,
                 project_instructions()]
        return "\n\n".join(p for p in parts if p)

    def _can(self, what):
        return self.capabilities is None or what in self.capabilities

    def _configure(self, name, capabilities, think):
        """Use model name, turning off what it can't do (tools, thinking, images) instead of failing each request."""
        self.capabilities = capabilities
        # Local tools ollama-web runs itself (e.g. update_plan) are offered with the MCP tools, only when
        # the model can use tools. They're never file changes, so they don't trigger BEFORE_CHANGE/DONE_CHECK.
        can_tools = self._can("tools")
        # ask_helper is a local tool that runs a second model loop; it has no local tools itself (a helper can't
        # start a helper or change the plan), so it isn't given one of them either. show_web_picture reads the
        # web, so it's there only when an MCP server does too (the user may run without web access).
        dot = pictures.graphviz()
        self.local_tools, local = {}, []
        if can_tools:
            self.local_tools = {"update_plan": lambda a: run_update_plan(self, a),
                                "ask_helper": lambda a: self.ask_helper(a.get("task")),
                                "draw_diagram": lambda a: run_draw_diagram(a, self.cfg.vision, dot, self.unsaved)}
            local = [UPDATE_PLAN_TOOL, HELPER_TOOL, draw_tool(dot)]
            if any(name in self.hub.outside_reads for name in self.hub.routes):
                self.local_tools["show_web_picture"] = lambda a: run_show_web_picture(a, self.cfg.vision, self.unsaved)
                local.append(WEB_PICTURE_TOOL)
                self.hub.outside_reads.add("show_web_picture")  # --yes pauses once a picture is in the chat
        tools = (list(self.hub.tools) + local) if can_tools else []
        if self.hub.tools and not tools:
            print(f"{DIM}[{name} can't use tools; chatting without them]{RESET}")
        self.auto_think = think == "auto"
        if self.auto_think:
            think = False  # decided per message in ask()
        if (think or self.auto_think) and not self._can("thinking"):
            print(f"{DIM}[{name} can't think; thinking is off]{RESET}")
            think, self.auto_think = False, False
        self.levels, self.default_level = think_levels(name) if self._can("thinking") else (None, None)
        self.cfg = ModelConfig(name, tools, self._level(think, name), self._can("vision"), self.opts.keepalive,
                               self.opts.context)

    def _level(self, think, name):
        """think, or True (model name's default level) for a level it doesn't have (e.g. xhigh)."""
        if isinstance(think, str) and think not in (self.levels or []):
            print(f"{DIM}[{name} has no {think} thinking level; using its default]{RESET}")
            return True
        return think

    def think_label(self):
        return "auto" if self.auto_think else think_label(self.cfg.think, self.default_level)

    def think_order(self):
        """What Shift+←/→ step through, from fastest to most careful (like Claude Code's effort keys): off, auto,
        then the model's own levels (Glimmer 1.5: low, medium, high, xhigh), or on if Ollama doesn't list them.
        Ollama lists qwen4's off as both False and "off": off is first here, and only there."""
        named = [level for level in self.levels or [] if isinstance(level, str) and level != "off"]
        return ["off", "auto", *(named if self.default_level in named else ["on"])]

    def set_think(self, level):
        """level: a THINK_LEVELS name."""
        self.auto_think = level == "auto"
        self.cfg.think = False if self.auto_think else self._level(THINK_LEVELS[level], self.cfg.name)

    def _thought(self, text, seconds):
        self.thoughts.append((text, seconds))

    def show_thoughts(self):
        """Ctrl-O at the prompt: the last answer's thinking, in grey."""
        if not self.thoughts:
            print(f"{DIM}[no thinking in the last answer]{RESET}")
        for text, seconds in self.thoughts:
            text = visible(text.strip(), keep="\t\n")
            print(f"{DIM}▾ thought for {seconds}s\n{text}{RESET}")

    def step_think(self, step):
        """Shift+→ (step 1) or Shift+← (-1) at the prompt: think more or less, for this chat."""
        if not self._can("thinking"):
            print(f"{DIM}[{self.cfg.name} can't think]{RESET}")
            return
        order = self.think_order()
        on = self.default_level if self.default_level in order else "on"
        now = "auto" if self.auto_think else {False: "off", True: on}.get(self.cfg.think, self.cfg.think)
        i = min(max(order.index(now) + step, 0), len(order) - 1)
        self.set_think(order[i])
        end = {0: ": the fastest", len(order) - 1: ": the most careful"}.get(i, "")
        print(f"{DIM}[thinking {self.think_label()}{end}, for this chat (Shift+←/→; /think keeps one)]{RESET}")
        self._warm_up_soon()

    def ask_helper(self, task):
        """Run a second model loop in its own fresh context with read-only tools, and return its short answer.

        The main chat keeps the conclusion (with file:line) instead of the files the helper read. The helper
        gets a system message built the same way as the main chat's (_system + HELPER_RULES), so Ollama can
        reuse that part of its cache; then just the task as the user message. It gets the read-only tools that
        stay on this computer, and no local tools, so it can't start a helper or change the plan. At most
        HELPER_MAX_TOOLS tool calls. Once it has made them, or its context fills first, it is asked to answer from
        what it read (HELPER_WRAP_UP), with the tools off: otherwise the main chat would get an empty answer and
        read it all again itself.
        """
        if not isinstance(task, str) or not task.strip():
            return "Error: give the helper its task as text (task)."
        read_only = [t for t in self.hub.tools
                    if self.hub.read_only[t["function"]["name"]] and t["function"]["name"] not in self.hub.outside_reads]
        cfg = dataclasses.replace(self.cfg, tools=read_only)
        context_limit = self.loaded_context or self.cfg.num_ctx
        messages = [{"role": "system", "content": self._system() + "\n\n" + HELPER_RULES},
                    {"role": "user", "content": task}]
        self._wait_for_warm_up()
        print(f"{DIM}[helper: {visible(cut_middle(task, 60))}]{RESET}")
        try:
            stats = answer(self.hub, cfg, messages, self.opts.verbose, self.markdown, context_limit,
                          think_first=self.auto_think, think_at_checks=self.auto_think,
                          prefix="  helper ›", max_tools=HELPER_MAX_TOOLS, on_thought=self._thought)
            n = stats.get("tool_calls", 0)
            why = ("your context is full" if stats.get("stopped_for_context") else
                   "you have used all your tool calls" if stats.get("stopped_for_tools") else None)
            if why:  # an empty answer would lose everything it read
                print(f"{DIM}  helper ›[asked to answer from what it read]{RESET}")
                messages.append({"role": "user", "content": HELPER_WRAP_UP.format(why=why)})
                stats = answer(self.hub, cfg, messages, self.opts.verbose, self.markdown, context_limit, tools_off=True,
                              prefix="  helper ›", on_thought=self._thought)
        except OllamaError as e:
            if "image" not in str(e).lower():  # the model failed: so would the main chat's next step
                raise
            # A picture the helper read that Ollama can't decode: the main chat's own pictures are fine.
            return f"Error: the helper stopped: Ollama couldn't read a picture it opened ({e})."
        text = cut_middle(stats.get("answer", "").strip() or "(it stopped without an answer)", HELPER_ANSWER_CHARS)
        print(f"{DIM}[helper read {n} tool{'s' if n != 1 else ''}, {stats.get('estimated_tokens', 0)} tokens]{RESET}")
        return f"Helper's answer (after {n} tool calls):\n{text}"

    def warm_up(self):
        """Pre-read the conversation while the user types (this also loads the model)."""
        conversation, cfg, notes = list(self.messages), dataclasses.replace(self.cfg), self._notes
        thread = threading.Thread(target=lambda: notes.append(warm_up(cfg, conversation)), daemon=True)
        thread.start()
        self._warming.append(thread)

    def _warm_up_soon(self, delay=1.0):
        """Warm up once Shift+←/→ have stopped for a moment: a level can change the prompt start, so each
        level pressed through would re-read the chat. Requests wait for it, as for warm_up."""
        with self._warm_cond:
            self._warm_at = time.monotonic() + delay
            self._warm_snapshot = list(self.messages)  # before a prompt sent during delay appends to self.messages
            self._warm_cond.notify()
            if self._warm_soon:
                return  # the running one picks up the new time (and level)
            self._warm_soon = True

        def run():
            while True:
                with self._warm_cond:
                    while self._warm_at > time.monotonic():
                        self._warm_cond.wait(self._warm_at - time.monotonic())
                    due = self._warm_at
                    if due == 0:  # cancelled: a request started before the delay was up
                        self._warm_soon = False
                        return
                    conversation, cfg = self._warm_snapshot, dataclasses.replace(self.cfg)
                self._notes.append(warm_up(cfg, conversation))
                with self._warm_cond:
                    if self._warm_at in (due, 0):  # no key since it started (or cancelled)
                        self._warm_soon = False
                        return

        thread = threading.Thread(target=run, daemon=True)
        thread.start()
        self._warming.append(thread)

    def _wait_for_warm_up(self):
        with self._warm_cond:
            if self._warm_soon:
                self._warm_at = 0  # cancel a pending debounced warm-up: this request sends the chat itself
                self._warm_cond.notify()
        # Requests wait for it, so they don't race it for the model. Loading the model and pre-reading a resumed
        # chat can take minutes (a 34k-token pre-read took 4m44s), so the wait shows instead of looking like a hang.
        with Waiting(self.markdown and any(t.is_alive() for t in self._warming), "reading the chat"):
            while self._warming:
                self._warming[0].join()
                self._warming.pop(0)  # after join, so Ctrl-C doesn't lose track of a still-running warm-up
        while self.opts.verbose and self._notes:
            print(f"{DIM}[{self._notes.pop(0)}]{RESET}")

    def ask(self, text, piped="", continuing=False):
        """Answer a message and save the chat (see _answer for failures). continuing: after_answer going on with
        the same request (its tool calls keep counting); else a new request."""
        self.go_on = None
        if not continuing:
            self.task = {}
            point = compact_point(self.opts.compact_at, self.loaded_context or self.cfg.num_ctx)
            if self.tokens >= point and len(self.messages) > 2:
                # e.g. a resumed chat whose compaction failed: its next request would overfill the context
                print(f"{DIM}[the chat is nearly full: compacting it first]{RESET}")
                self.compact()
        message = user_message(text, self.cfg.vision, piped)
        if self.pending_notes:
            message["content"] = "\n".join(self.pending_notes) + "\n\n" + message["content"]
        self.title = self.title or text or piped.strip()  # before _answer saves the chat the first time
        try:
            return self._answer(message)
        finally:
            if any(m is message for m in self.messages):  # it reached the chat (a failed turn can keep it)
                self.pending_notes = []

    def _answer(self, message):
        """Add message and the model's answer to the chat, then save it.

        On an error or Ctrl-C: if tools already ran (files changed, commands ran), the turn is kept up to
        their results and self.partial is set, so the model knows on "continue" and nothing runs twice. If it
        came during the check after a finished answer (DONE_CHECK), the answer is kept. Otherwise the exchange
        is dropped. self.go_on says what to send to go on from there (None: the same again). The exception is
        raised either way.
        """
        turn_start = len(self.messages)
        self.messages.append(message)
        self.thoughts, self.delivered = [], []
        hard = self.auto_think and looks_hard(message["content"])
        if hard:
            print(f"{DIM}[thinking on for this one]{RESET}")
        try:
            self._wait_for_warm_up()
            if self.loaded_context is None:  # the size Ollama really has the model loaded with, if it has
                self.loaded_context = loaded_context(self.cfg.name)
            stats = answer(self.hub, self.cfg, self.messages, self.opts.verbose, self.markdown,
                           self.loaded_context or self.cfg.num_ctx, think_first=hard,
                           think_at_checks=self.auto_think, local_tools=self.local_tools,
                           stop_at=compact_point(self.opts.compact_at, self.loaded_context or self.cfg.num_ctx),
                           on_text=self.speaker.feed, on_thought=self._thought,
                           take_queued=self._take_queued, plan=lambda: self.plan, task=self.task)
        except BaseException as e:
            turn = range(turn_start, len(self.messages))
            check = next((i for i in turn if self.messages[i] == {"role": "user", "content": DONE_CHECK}), None)
            # Results of tools that ran, not ollama-web's own stand-ins for calls it didn't run
            ran = [i for i in turn if self.messages[i]["role"] == "tool"
                   and self.messages[i]["content"] not in (BEFORE_CHANGE, TOOLS_OFF)]
            if check is not None and not any(i > check for i in ran):
                # The answer was done, and the user has read it: only its check goes, if no tool ran for it yet.
                del self.messages[check:]
                self.partial, self.go_on = False, DONE_CHECK
            else:
                self.partial = bool(ran)
                self.go_on = CONTINUE if ran else None
                del self.messages[ran[-1] + 1 if ran else turn_start:]
            # A queued message cut off with the rest goes back to the queue, so the prompt offers it again.
            TYPING.put_back([text for text, sent in self.delivered if not any(m is sent for m in self.messages)])
            image_error = isinstance(e, OllamaError) and "image" in str(e).lower()
            dropped = image_error and drop_unreadable_images(self.messages, turn_start)
            if dropped:
                print(f"{DIM}[removed {dropped} image{'s' if dropped > 1 else ''} Ollama couldn't read from the chat, "
                      f"so it can go on]{RESET}")
            # The kept part counts, or the next context check is behind by every failed turn's tool results.
            self.tokens += sum(rough_tokens(m) for m in self.messages[turn_start:])
            if len(self.messages) > turn_start or dropped:
                self.save()
            if image_error and not dropped and (message.get("images") or any(m.get("images") for m in self.messages)):
                raise UnreadableImage(str(e)) from None
            raise
        self.partial = False
        self.tokens = stats["estimated_tokens"]
        self.save()
        return stats

    def _take_queued(self):
        """answer()'s take_queued: what the user queued while it worked, shown where the model reads it."""
        messages = []
        for text in TYPING.take():
            print(f">>> {text}{DIM}  [queued: the model reads it now]{RESET}")
            messages.append(user_message(text, self.cfg.vision))
            self.delivered.append((text, messages[-1]))
        return messages

    def listen(self, typed):
        """/voice, F5 and Option+V: record what the user says. Returns typed with the words heard (see with_heard);
        self.heard says whether there were any."""
        self.speaker.stop()  # or the microphone hears it
        heard = self.voice.listen(lambda label: Waiting(True, label))
        self.heard = bool(heard)
        return with_heard(typed, heard)

    def save(self):
        """Write the chat (without the system prompt, which is rebuilt on resume), replacing the file atomically."""
        if self.unsaved:
            return
        try:
            private_dir(CHATS_DIR)
            if not self.path:
                self.path = CHATS_DIR / f"{uuid.uuid4()}.json"  # the chat's ID
            data = {"title": self.title[:200], "model": self.cfg.name, "tokens": self.tokens,
                    "web_seen": self.hub.web_seen, "claude_session": self.claude_session,
                      "plan": self.plan, "copies": self.copies, "messages": self.messages[1:]}
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(data, ensure_ascii=False))
            tmp.replace(self.path)
        except OSError as e:
            print(f"{DIM}[chat not saved: {describe(e)}]{RESET}")

    def load(self, path, data):
        """Continue a saved chat, with the current model and thinking level."""
        self.messages[1:] = data["messages"]
        self.path, self.title, self.tokens = path, data.get("title", ""), data.get("tokens", 0)
        self.partial, self.pending_notes, self.unsaved, self.thoughts = False, [], self.private, []
        self.plan = data.get("plan", [])  # a plan survives compaction and resume; old chats have none
        self.end_claude()  # another chat's Claude Code conversation
        self.claude_session = data.get("claude_session")
        self.copies = list(data.get("copies", []))
        # Web content in it can steer the model, so --yes stays paused (the flag also survives /compact).
        self.hub.web_seen = bool(data.get("web_seen")) or any(
            m.get("role") == "tool" and m.get("tool_name") in self.hub.outside_reads for m in self.messages)
        when = f"{datetime.datetime.fromtimestamp(path.stat().st_mtime):%b %d %H:%M}"
        size = f", ~{self.tokens / 1000:.1f}k tokens" if self.tokens else ""
        print(f"{DIM}[resumed chat {path.stem} from {when}: {len(self.messages) - 1} messages{size}]{RESET}")
        if data.get("model") and data["model"] != self.cfg.name:
            print(f"{DIM}[it was saved with {data['model']}; continuing with {self.cfg.name}]{RESET}")
        last = lambda role: next((m["content"] for m in reversed(self.messages)
                                  if m["role"] == role and m["content"] and not (role == "user" and ollama_note(m))), "")
        print(f"{DIM}  you: {visible(shorten(last('user'), 200))}\n  ai:  {visible(shorten(last('assistant'), 300))}{RESET}")
        self.warm_up()

    def _move_full_chat(self):
        """Move the saved chat to a new ID so /resume still has the full one; this chat keeps its ID for
        --resume. A private chat (self.unsaved) writes nothing, so its file stays as it was."""
        if not self.saved_id():
            return
        try:
            full = CHATS_DIR / f"{uuid.uuid4()}.json"
            self.path.replace(full)
            self.copies.append(full.name)  # /private deletes it too
        except OSError as e:
            print(f"{DIM}[the full chat stays as {self.path.stem}, and this one gets a new ID: {describe(e)}]{RESET}")
            self.path = None

    def compact(self):
        """Replace the conversation with the model's summary of it; the full chat stays saved as it was.

        Like Claude Code's /compact, only the result shows (one line), not the summary.
        """
        if len(self.messages) < 3:
            print("Nothing to compact yet.")
            return
        self._wait_for_warm_up()
        print(f"{DIM}[summarizing the chat...]{RESET}")
        # Same tools as the chat, so the prompt start stays cached; any tool call is ignored.
        request = [*self.messages, {"role": "user", "content": COMPACT_PROMPT}]
        for tries in range(EMPTY_RETRIES + 1):  # an empty summary is asked again, as an empty step is
            summary, stats = "", {}
            # Nothing shows while Ollama reads the chat and writes the summary (minutes when it has to read the
            # chat again), so show the wait.
            with Waiting(self.markdown, "summarizing"):
                for chunk in chat_stream(self.cfg, request):
                    if "error" in chunk:
                        raise OllamaError(chunk["error"])
                    if chunk.get("done"):
                        stats = chunk
                    summary += chunk.get("message", {}).get("content", "")
            if not stats:
                raise OllamaError("Ollama stopped mid-answer (the connection closed early)")
            if summary.strip():
                break
            if tries < EMPTY_RETRIES:
                print(f"{DIM}[the summary came back empty; asking again]{RESET}")
        else:
            raise OllamaError(f"the model wrote no summary {EMPTY_RETRIES + 1} times; the chat is unchanged")
        before = self.tokens
        summary_text = f"{SUMMARY_PREFIX}\n{summary.strip()}"
        if self.plan:  # a plan doesn't depend on the summary, so put it back after compaction
            lines = [f"- {s['status']}: {s['step']}" for s in self.plan]
            summary_text += "\n\n[Your plan when the chat was compacted:]\n" + "\n".join(lines)
        self.messages[1:] = [
            {"role": "user", "content": summary_text},
            {"role": "assistant", "content": "Understood. I'll continue from this summary."},
        ]
        # The full chat moves to a new ID, so /resume still has it, and this chat keeps its ID for --resume.
        self._move_full_chat()
        self.tokens, self.partial = 0, False
        if not self.title.endswith(" (compacted)"):
            self.title += " (compacted)"
        self.save()
        print(f"{DIM}[compacted {before:,} tokens into a {stats.get('eval_count', 0):,}-token summary; "
              f"/resume still has the full chat]{RESET}")
        self.warm_up()

    def shorten_old_results(self, needed=0):
        """Cut what is bulky in the older part of the chat: long tool results (command output, file reads) to a
        short start and end, images, and the model's thinking at each step. The last SHORTEN_KEEP_TURNS user
        turns are left whole, and of them at most the last SHORTEN_KEEP_STEPS steps (a long task is one turn).
        Questions, answers, tool calls, decisions and findings stay word for word, which a summary loses.
        Nothing changes unless it saves more than needed tokens: Ollama reads the chat again from the first cut
        on, which compacting the unchanged chat wouldn't need (at 15:48 on 2026-12-10 a cut too small to help
        made the summary re-read 89k tokens first, 3 minutes). The full chat moves to a new ID (as compact does).
        Returns (whether it cut anything, tokens it saves or would save, as rough_tokens() counts them).
        """
        # The second-to-last real user message: skip ollama-web's own notes (e.g. the checkpoint, done-check)
        # and the compacted summary, so its turn stays whole. The last 2 user turns are left alone, so only
        # the older tool results (before that message) are cut; with fewer than 3 turns nothing is old.
        real = [i for i, m in enumerate(self.messages)
                if m.get("role") == "user" and not ollama_note(m)
                and not m.get("content", "").startswith(SUMMARY_PREFIX)]
        steps = [i for i, m in enumerate(self.messages) if m.get("role") == "assistant"]
        from_index = max(real[-SHORTEN_KEEP_TURNS] if len(real) > SHORTEN_KEEP_TURNS else 0,
                         steps[-SHORTEN_KEEP_STEPS] if len(steps) > SHORTEN_KEEP_STEPS else 0)
        cuts = []  # (index, the message as it becomes)
        for i, m in enumerate(self.messages[:from_index]):
            new = dict(m)
            if m.get("role") == "tool":
                new["content"] = _shorten_result(m.get("content", "") or "")
                if new.pop("images", None):
                    new["content"] = (f"{new['content']}\n[image removed to save room]" if new["content"]
                                      else "[image removed to save room]")
            elif m.get("role") == "assistant":
                new.pop("thinking", None)
            if new != m:
                cuts.append((i, new))
        saved = sum(rough_tokens(self.messages[i]) - rough_tokens(new) for i, new in cuts)
        if not cuts or saved <= needed:
            return False, saved
        for i, new in cuts:
            self.messages[i] = new
        self._move_full_chat()
        self.partial = False
        self.tokens = max(0, self.tokens - saved)
        self.save()
        return True, saved

    def resume(self, arg):
        found = find_chat(arg) if arg else None
        if found:
            if found[0] == self.path:
                print("That's this chat.")
            else:
                self.load(*found)
                self._listing = []
            return
        if arg.isdigit():
            chats = self._listing or saved_chats(exclude=self.path)
            if not 1 <= int(arg) <= len(chats):
                print(f"usage: /resume [1-{len(chats)}]" if chats else "No other saved chats.")
                return
            self.load(*chats[int(arg) - 1])
            self._listing = []
            return
        if arg:
            word = arg.lower()
            chats = [c for c in saved_chats(limit=500, exclude=self.path) if chat_mentions(c[1], word)][:10]
            if not chats:
                print(f"No saved chat {'has that ID or ' if CHAT_ID.fullmatch(word) else ''}mentions {arg!r}.")
                return
        else:
            chats = saved_chats(exclude=self.path)
            if not chats:
                print("No other saved chats.")
                return
        self._listing = chats
        for i, (path, data) in enumerate(chats, 1):
            when = f"{datetime.datetime.fromtimestamp(path.stat().st_mtime):%b %d %H:%M}"
            print(f"  {i:>2}. {when}  {short_id(path)}  {len(data.get('messages', []))} messages  "
                  f"{shorten(data.get('title', ''), 70)}")
        this = f" ({self.path.stem})" if self.saved_id() else ""
        print(f"{DIM}/resume N or /resume ID continues one; this chat{this} stays saved.{RESET}")

    def saved_id(self):
        """This chat's ID once it is saved, else None."""
        return self.path.stem if self.path and not self.unsaved and self.path.exists() else None

    def resume_hint(self):
        if self.saved_id():
            print(f"{DIM}[resume this chat with: ollama-web --resume {self.saved_id()}]{RESET}")
        self.claude_hint()

    def claude_hint(self):
        """Where Claude Code itself continues this chat's Claude conversation (e.g. once ollama-web is closed)."""
        if self.claude_session:
            folder = claude_folder()
            print(f"{DIM}[Claude Code conversation {self.claude_session}: `claude --resume {self.claude_session}` "
                  f"in {tilde(folder) if folder != Path.home() else '~'} continues it]{RESET}")

    def switch_model(self, name):
        if not name:
            for model in sorted(m["name"] for m in ollama_get("/api/tags")["models"]):
                current = model in (self.cfg.name, f"{self.cfg.name}:latest")
                print(f"  {'*' if current else ' '} {model}")
            print(f"{DIM}/model NAME switches this chat to it, and later chats start with it.{RESET}")
            return
        think = "auto" if self.auto_think else self.cfg.think
        self._configure(name, check_model(name), think)
        self.loaded_context = None  # the old model's; _answer asks Ollama for this one's
        save_setting("model", name)
        print(f"{DIM}[switched to {name}, also for later chats; it reads the chat while you type]{RESET}")
        self.warm_up()

    def set_context(self, arg):
        """/context: show the context size, or change it for this chat (Ollama loads the model again with it)
        and later ones."""
        if not arg:
            loaded = self.loaded_context
            note = (f"; Ollama has {self.cfg.name} loaded with {size_label(loaded)}, until it unloads it"
                    if loaded and loaded != self.cfg.num_ctx else "")
            print(f"{DIM}[{size_label(self.cfg.num_ctx)} context{note}] /context SIZE (e.g. 64k or 262144) changes "
                  f"it, also for later chats{RESET}")
            return
        size = context_size(arg)
        if not size or size < 2048:
            print("usage: /context SIZE, e.g. 64k or 262144 (at least 2048 tokens)")
            return
        most = trained_context(self.cfg.name)
        if most and size > most:
            print(f"{self.cfg.name} takes at most {size_label(most)} tokens.")
            return
        if self.tokens > AUTO_COMPACT * size:
            print(f"This chat is ~{self.tokens / 1000:.0f}k tokens, more than a {size_label(size)} context holds; "
                  f"/compact or /clear first.")
            return
        save_setting("context", size)
        if size == self.cfg.num_ctx and self.loaded_context in (None, size):
            print(f"{DIM}[{size_label(size)} context, also for later chats]{RESET}")
            return
        self.opts.context = size
        self.cfg = dataclasses.replace(self.cfg, num_ctx=size)
        self._wait_for_warm_up()  # one still running would load the model again with the old size
        try:
            unload_model(self.cfg.name)
        except OllamaError as e:
            print(f"{DIM}[couldn't unload {self.cfg.name} ({e}); it gets {size_label(size)} once Ollama does]{RESET}")
        self.loaded_context = None
        print(f"{DIM}[{size_label(size)} context, also for later chats; the model loads again with it and reads the "
              f"chat while you type]{RESET}")
        self.warm_up()

    def retry(self, arg):
        """Answer the last user message again, replacing the last answer. Returns the stats, or None."""
        self.go_on = None
        if arg not in ("", "think"):
            print("usage: /retry [think]")
            return None
        if arg == "think" and not self._can("thinking"):
            print(f"{self.cfg.name} can't think.")
            return None
        last = next((i for i in range(len(self.messages) - 1, 0, -1)
                     if self.messages[i]["role"] == "user" and not ollama_note(self.messages[i])), None)
        if last is None or self.messages[last]["content"].startswith(SUMMARY_PREFIX):
            print("Nothing to retry yet.")
            return None
        message, previous = self.messages[last], self.messages[last:]
        if message["content"].startswith(CLAUDE_ASKED):  # the local model shouldn't try Claude's task instead
            print("That answer is Claude Code's; /claude TASK asks it again.")
            return None
        if any(m["role"] == "tool" and m["content"] not in (BEFORE_CHANGE, TOOLS_OFF) and m.get("tool_name") not in
               self.local_tools and not self.hub.read_only.get(m.get("tool_name")) for m in previous):
            how = ("without asking (--dangerously-skip-permissions)" if self.hub.skip_permissions else
                   "asking you first for risky ones (--yes)" if self.hub.auto_approve else "asking you first")
            print(f"{DIM}[the last answer changed files or ran commands; it may do that again, {how}]{RESET}")
        del self.messages[last:]
        print(f"{DIM}[answering again: {shorten(message['content'], 80)}]{RESET}")
        think, auto = self.cfg.think, self.auto_think
        if arg == "think":
            self.set_think(self.think_order()[-1])  # the most careful level (xhigh for Glimmer 1.5 and qwen4)
        self.task = {}  # a new try at the request
        try:
            return self._answer(message)
        except BaseException:
            if len(self.messages) <= last:  # nothing of the new answer was kept: keep the previous one
                self.messages[last:] = previous
                self.save()  # _answer may have saved the chat without it
            raise
        finally:
            self.cfg.think, self.auto_think = think, auto

    def claude(self, arg):
        """/claude on|off: Claude mode, where every message goes to Claude Code (ask_claude), or not.
        /claude new [TASK]: start a new Claude Code conversation. /claude resume ID: continue that Claude Code
        conversation (e.g. one of your own sessions). /claude TASK: have Claude Code do TASK."""
        first, _, rest = arg.partition(" ")
        if first in ("on", "off") and not rest.strip():
            if first == "on":
                self._claude().start(claude_rules())  # it starts while the user types the first message
            else:
                self.end_claude()  # its process ends; /claude on starts it again, in the same conversation
            self.claude_mode = first == "on"
            print(f"{DIM}[Claude mode: your messages go to Claude Code, in one conversation; /claude off goes back "
                  f"to {self.cfg.name}]{RESET}" if self.claude_mode else
                  f"{DIM}[back to {self.cfg.name}; /claude on goes back to Claude Code]{RESET}")
            if not self.claude_mode:
                self.claude_hint()
            return None
        if first == "resume":
            return self.resume_claude(rest.strip().lower())
        if first == "new":
            self.end_claude()
            self.claude_session, arg = None, rest.strip()
            if not arg:
                print(f"{DIM}[the next task for Claude Code starts a new conversation]{RESET}")
                return None
        if not arg:
            print("usage: /claude TASK, /claude on|off (every message goes to Claude Code, or not), /claude new [TASK], "
                  "/claude resume SESSION_ID")
            return None
        return self.ask_claude(arg)

    def resume_claude(self, session_id):
        """/claude resume ID: /claude continues that Claude Code conversation from now on (any folder's: Claude Code
        finds it by its ID). /claude resume alone shows this chat's."""
        if not session_id:
            if self.claude_session:
                self.claude_hint()
            else:
                print(f"{DIM}[this chat has no Claude Code conversation yet]{RESET}")
            print("usage: /claude resume SESSION_ID: /claude continues that Claude Code conversation")
            return None
        if not claude_code.SESSION_ID.fullmatch(session_id):
            print(f"Not a Claude Code session ID (like 0a9f04cd-b6ad-4245-b3cd-a9ab3d97c693): {visible(session_id)}")
            return None
        if not claude_code.session_exists(session_id):
            print(f"Claude Code has no conversation {session_id}.")
            return None
        self.end_claude()
        self.claude_session = session_id
        if self.claude_mode:
            self._claude().start(claude_rules())  # in Claude mode it goes on at once, in that conversation
        print(f"{DIM}[/claude continues Claude Code conversation {session_id} now; close it in any other Claude Code "
              f"first]{RESET}")
        return None

    def ask_claude(self, task):
        """Have Claude Code do task, in the conversation /claude had (claude_session), and show its answer as it
        writes it: claude-rules.md tells it to answer with only what's useful. One Claude Code process serves the
        conversation (claude_code.Conversation), so only its first message waits for Claude Code to start."""
        conversation = self._claude()
        cwd = Path(conversation.cwd)
        starting = "" if conversation.running else ", starting it"
        print(f"{DIM}[asking Claude Code{' (same conversation)' if self.claude_session else ''} in {tilde(cwd)}"
              f"{starting}; Ctrl-C stops it]{RESET}")
        self.thoughts = []  # Ctrl-O shows this answer's thinking
        try:
            with ClaudeOutput(self.markdown, self.speaker.feed, self._thought) as out:
                result = conversation.ask(task, claude_rules(), out.step, out.text, out.thinking)
                if not out.shown:  # e.g. an error that came only in the result
                    out.text(result.answer or "(no answer)")
        finally:
            self.claude_session = conversation.session_id or self.claude_session  # also when stopped: Ctrl-C
        problem = ", and said it failed" if result.error else ""
        print(f"{DIM}[Claude Code: {result.turns} turn{'s' if result.turns != 1 else ''}, {result.seconds:.0f}s, "
              f"${result.cost_usd:.2f}{problem}]{RESET}\n")
        asked = f"{CLAUDE_ASKED}{task}]"
        self.title = self.title or asked  # before the chat is saved
        added = [{"role": "user", "content": asked}, {"role": "assistant", "content": result.answer}]
        self.messages += added
        self.tokens += sum(rough_tokens(m) for m in added)
        self.save()
        return None

    def _claude(self):
        """The Claude Code conversation for claude_session (its process may not be running yet)."""
        conversation = self.claude_conversation
        if not conversation or conversation.session_id != self.claude_session:  # e.g. another chat was resumed
            self.end_claude()
            conversation = claude_code.Conversation(str(claude_folder()), self.claude_session)
            self.claude_conversation = conversation
        return conversation

    def end_claude(self):
        """End the running Claude Code process, if there is one; claude_session keeps the conversation."""
        if self.claude_conversation:
            self.claude_conversation.close()
            self.claude_conversation = None

    def copy(self, arg):
        reply = next((m["content"] for m in reversed(self.messages) if m["role"] == "assistant" and m["content"].strip()), "")
        if not reply:
            print("Nothing to copy yet.")
            return
        parts = arg.split()
        if parts and (parts[0] != "code" or len(parts) > 2 or (len(parts) == 2 and not parts[1].isdigit())):
            print("usage: /copy [code [N]]")
            return
        text, what = reply, "the last answer"
        if parts:
            fenced = r"^ {0,3}(`{3,}|~{3,})[^\n]*\n(.*?)^ {0,3}\1[ \t]*$"  # a code block, by its fences
            blocks = [m[2] for m in re.finditer(fenced, reply, re.S | re.M)]
            if not blocks:
                print("The last answer has no code block.")
                return
            n = int(parts[1]) if len(parts) == 2 else len(blocks)
            if not 1 <= n <= len(blocks):
                print(f"The last answer has {len(blocks)} code block{'s' if len(blocks) > 1 else ''}.")
                return
            text, what = blocks[n - 1], f"code block {n} of {len(blocks)}"
        copy_to_clipboard(text)
        print(f"{DIM}[copied {what}: {len(text.splitlines())} lines]{RESET}")

    def undo(self):
        """Put back what the model's last file change replaced (saved by servers/code.py --undo-dir): the last one
        made in this ollama-web; if it made none, the last one of another, which it says."""
        log = UNDO_DIR / "log.jsonl"
        lines = [line for line in (log.read_text().splitlines() if log.exists() else []) if line.strip()]
        entries = []
        for line in lines:
            try:
                entries.append(json.loads(line))
            except ValueError:
                entries.append({})  # a damaged line: nothing to undo there
        changes = [i for i, entry in enumerate(entries) if entry.get("path")]
        if not changes:
            print("Nothing to undo.")
            return
        mine = [i for i in changes if entries[i].get("session") == SESSION]
        index = (mine or changes)[-1]
        entry = entries[index]
        path = Path(entry["path"])
        current = path.read_bytes() if path.exists() else None
        before = (UNDO_DIR / entry["backup"]).read_bytes() if entry.get("backup") else None
        when = f"{datetime.datetime.fromtimestamp(entry['time']):%b %d %H:%M}"
        elsewhere = "" if mine else " in another ollama-web (none in this one)"
        print(f"Last change{elsewhere}: {tilde(path)} ({when}){'' if before is not None else ', which the model created'}")
        if current is not None and hashlib.sha256(current).hexdigest() != entry["after_sha256"]:
            print(f"{RED}[it was changed again since; undoing also removes those later changes]{RESET}")
        is_bin = b"\0" in (current or b"")[:8192] or b"\0" in (before or b"")[:8192]
        if is_bin:
            now_txt, bef_txt = None, None
            if is_document(path):
                with contextlib.suppress(Exception):
                    now_txt = doc_text(current, ext=path.suffix)[0] if current else ""
                with contextlib.suppress(Exception):
                    bef_txt = doc_text(before, ext=path.suffix)[0] if before else ""
            if now_txt is not None and bef_txt is not None and now_txt != bef_txt:
                diff = difflib.unified_diff(now_txt.splitlines(), bef_txt.splitlines(), "now", "after undo", lineterm="")
                for line in list(diff)[:MAX_UNDO_DIFF_LINES]:
                    line = visible(line)
                    color = GREEN if line[:1] == "+" and line[:3] != "+++" else RED if line[:1] == "-" and line[:3] != "---" else ""
                    print(f"{color}{line}{RESET}" if color else line)
            else:
                after_desc = "deleted" if before is None else f"{len(before):,} bytes"
                now_desc = "missing" if current is None else f"{len(current):,} bytes"
                print(f"{DIM}[binary file: now {now_desc} -> after undo {after_desc}]{RESET}")
        else:
            diff = difflib.unified_diff((current or b"").decode("utf-8", "replace").splitlines(),
                                        (before or b"").decode("utf-8", "replace").splitlines(), "now", "after undo",
                                        lineterm="")
            for line in list(diff)[:MAX_UNDO_DIFF_LINES]:
                line = visible(line)
                color = GREEN if line[:1] == "+" and line[:3] != "+++" else RED if line[:1] == "-" and line[:3] != "---" else ""
                print(f"{color}{line}{RESET}" if color else line)
        discard_typeahead()
        try:
            if input("Undo this change? [y/N] ").strip().lower() not in ("y", "yes"):
                return
        except EOFError:
            return
        if before is None:
            path.unlink(missing_ok=True)
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")  # a kill midway leaves the file as it was
            tmp.write_bytes(before)
            with contextlib.suppress(OSError):
                os.chmod(tmp, path.stat().st_mode & 0o7777)
            os.replace(tmp, path)
        with open(UNDO_DIR / "log.lock", "a") as lock:  # the code server (of any ollama-web) writes it too
            fcntl.flock(lock, fcntl.LOCK_EX)
            now = log.read_text().splitlines() if log.exists() else []
            log.write_text("".join(line + "\n" for line in now if line.strip() and line != lines[index]))
        if entry.get("backup"):
            (UNDO_DIR / entry["backup"]).unlink(missing_ok=True)
        verb = "deleted it again" if before is None else "put back how it was before"
        whose = "your last change" if mine else "a change made outside this chat"
        self.pending_notes.append(f"[Note: I undid {whose} to {path}: {verb}.]")
        print(f"{DIM}[undone; the model is told with your next message]{RESET}")

    def export(self, arg):
        if len(self.messages) < 2:
            print("Nothing to export yet.")
            return
        name = f"chat-{datetime.datetime.now():%Y-%m-%d_%H-%M}.md"
        path = Path(arg).expanduser() if arg else Path.cwd() / name
        if path.is_dir():
            path = path / name
        if path.exists():
            print(f"{tilde(path.resolve())} already exists; /export FILE to pick another name.")
            return
        lines = [f"# {self.title or 'Chat'}", "", f"*{datetime.date.today():%Y-%m-%d}, {self.cfg.name}*", ""]
        for m in self.messages[1:]:
            if m["role"] == "user" and not ollama_note(m):
                text = m["content"].strip()
                lines += ["## You", "", text if len(text) <= 4000 else text[:4000] + "\n\n[...cut]", ""]
            elif m["role"] == "assistant":
                if m["content"].strip():
                    lines += ["## Assistant", "", m["content"].strip(), ""]
                for call in m.get("tool_calls") or []:
                    fn = call["function"]
                    args = json.dumps(fn.get("arguments") or {}, ensure_ascii=False)
                    lines += [f"> used `{fn['name']}` {shorten(args, 200)}", ""]
            # Tool results are left out: they can be long and hold whole files.
        path.write_text("\n".join(lines))
        print(f"{DIM}[saved to {tilde(path.resolve())}]{RESET}")

    def delete_saved(self):
        """Delete what was saved of this chat: its file, the full versions kept when it was compacted, and the
        pictures shown in them (those of a private chat go when ollama-web ends). Returns how many files went."""
        texts = [m.get("content") or "" for m in self.messages]
        files = [CHATS_DIR / name for name in self.copies]
        for path in files:  # their pictures too
            try:
                texts += [m.get("content") or "" for m in json.loads(path.read_text()).get("messages", [])]
            except (OSError, ValueError, AttributeError):
                pass
        folder = DATA_DIR / "pictures"
        shown = re.compile(re.escape(tilde(folder)) + r"/[\w-]+\.(?:svg|png|jpe?g|gif|webp|heic|heif|tiff|bmp)\b")
        for found in {Path(os.path.expanduser(m)) for text in texts for m in shown.findall(text)}:
            files.append(found)
            if found.suffix not in pictures.SHOWABLE:  # and the PNG copy shown for it
                files.append(found.with_suffix(".png"))
        removed = 0
        for path in [self.path, *files] if self.path else files:
            try:
                path.unlink()
                removed += 1
            except FileNotFoundError:
                pass
            except OSError as e:
                print(f"{DIM}[couldn't delete {tilde(path)}: {describe(e)}]{RESET}")
        self.path, self.copies = None, []
        return removed

    def speak(self, arg):
        """/speak: which answers are read aloud (on, voice, off), or in which voice; /speak alone says both."""
        speaker = self.speaker
        if arg in ("on", "voice", "off"):
            speaker.mode = arg
            if arg == "off":
                speaker.stop()
        elif arg == voice.MAC or arg in voice.VOICES:
            if arg != voice.MAC and not speaker.tts.ready():
                try:
                    speaker.tts.setup()  # once, a few minutes; Ctrl-C stops it, as anything
                except voice.VoiceError as e:
                    print(f"{RED}[{e}]{RESET}")
                    return
            for lang in ("en", "zh") if arg == voice.MAC else (voice.VOICES[arg][0],):
                speaker.voices[lang] = arg
            save_setting("speak_voices", speaker.voices)
        elif arg:
            print("usage: /speak [on|voice|off|VOICE]")
            return
        said = {"on": "every answer is read aloud", "voice": "answers to what you say (F5) are read aloud",
                "off": "answers aren't read aloud"}[speaker.mode]
        heard = lambda lang: "macOS's voice" if speaker.voices[lang] == voice.MAC else speaker.voices[lang]
        names = lambda lang: ", ".join(n for n, (l, _) in voice.VOICES.items() if l == lang)
        unready = f" ({' and '.join(speaker.unready())} not set up yet: macOS's until then)" if speaker.unready() else ""
        print(f"{DIM}[{said}, English in {heard('en')} and Chinese in {heard('zh')}{unready}; your next message or "
              f"Ctrl-C stops one. /speak on|voice|off changes which, /speak NAME the voice: {names('en')} (English), "
              f"{names('zh')} (Chinese), or {voice.MAC} (macOS's)]{RESET}")

    def set_private(self, arg):
        if arg not in ("", "on", "off"):
            print("usage: /private [on|off]")
            return
        private = not self.private if not arg else arg == "on"
        self.private = private
        if self.history:
            self.history.private = private
        if private:
            removed = self.delete_saved()  # what was saved of this chat goes too
            self.unsaved = True
            gone = f"; deleted what was saved of it ({removed} file{'s' if removed != 1 else ''})" if removed else ""
            print(f"{DIM}[private: this chat isn't saved and what you type isn't kept for ↑{gone}; /private off "
                  f"ends it]{RESET}")
        else:
            # The whole chat stays private: saving it now would also save what was said in private.
            print(f"{DIM}[not private anymore: what you type is kept for ↑ again, and chats are saved from the "
                  f"next one (/clear){'; this one stays unsaved' if self.unsaved else ''}]{RESET}")

    def command(self, cmd, arg):
        if cmd == "/help":
            for name, (args, text) in [*COMMANDS.items(), ("/bye", ("", "exit (or Ctrl-D)"))]:
                print(f"  {f'{name} {args}':<36}{text}")
            print(f"{DIM}  Option+Enter (or Esc, Enter) starts a new line; a paste stays one message.{RESET}")
            print(f"{DIM}  While the model works, type and press Enter to queue a message: it reads it after its next "
                  f"tool step.{RESET}")
            print(f"{DIM}  Hold F5 (the microphone key) or Option+V while you speak, or tap it to start and again to "
                  f"finish, like /voice.{RESET}")
            print(f"{DIM}  Shift+→ / Shift+← at the prompt: more or less thinking, for this chat (now "
                  f"{self.think_label()}).{RESET}")
            print(f"{DIM}  Ctrl-O at the prompt shows the last answer's thinking (in Emacs: C-c C-o, or click a "
                  f"\"▸ thought for\" line).{RESET}")
        elif cmd == "/clear":
            # A new system prompt, so notes added with /remember apply from now on.
            self.messages = [{"role": "system", "content": self._system()}]
            self.path, self.title, self.tokens, self.partial = None, "", 0, False
            self.hub.web_seen, self.unsaved, self.claude_session = False, self.private, None
            self.end_claude()
            self.plan, self.copies, self.pending_notes, self.task, self.thoughts = [], [], [], {}, []
            self.warm_up()
        elif cmd == "/tools":
            for name, (server, _) in self.hub.routes.items():
                print(f"  {name}  ({server})")
            for name in self.local_tools:
                print(f"  {name}  (built-in)")
            if not self.cfg.tools:
                print(f"{DIM}{self.cfg.name} can't use tools, so they're off for it.{RESET}")
        elif cmd == "/think":
            level = arg.lower()
            if not level:
                print(f"{DIM}[thinking {self.think_label()}] /think {'|'.join(self.think_order())} changes it, also "
                      f"for later chats; Shift+←/→ at the prompt, for this chat{RESET}")
                return
            if level not in THINK_LEVELS:
                print(f"usage: /think [{'|'.join(self.think_order())}]")
                return
            if THINK_LEVELS[level] and not self._can("thinking"):
                print(f"{self.cfg.name} can't think; /model lists models that might.")
                return
            self.set_think(level)
            save_setting("think", level)
            print(f"{DIM}[thinking {self.think_label()}, also in later chats]{RESET}")
            self.warm_up()  # the level can change the prompt start, so cache the new one while the user types
        elif cmd == "/model":
            self.switch_model(arg)
        elif cmd == "/context":
            self.set_context(arg)
        elif cmd == "/compact":
            self.compact()
        elif cmd == "/resume":
            self.resume(arg)
        elif cmd == "/copy":
            self.copy(arg)
        elif cmd == "/undo":
            self.undo()
        elif cmd == "/export":
            self.export(arg)
        elif cmd == "/private":
            self.set_private(arg)
        elif cmd == "/speak":
            self.speak(arg)
        elif cmd == "/remember":
            if not arg:
                print("usage: /remember TEXT")
                return
            private_dir(DATA_DIR)
            with open(NOTES_FILE, "a") as f:
                f.write(f"- {' '.join(arg.split())}\n")
            print(f"{DIM}[added to {tilde(NOTES_FILE)}; new chats read it (/clear starts one)]{RESET}")
        elif cmd == "/notes":
            notes = NOTES_FILE.read_text().strip() if NOTES_FILE.exists() else ""
            print(notes or "No notes yet.")
            print(f"{DIM}Every new chat reads {tilde(NOTES_FILE)}. /remember TEXT adds a line; edit the file "
                  f"to change it.{RESET}")
            files = [f for folder in startup_folders() for f in instruction_files.files(folder)]
            print(f"Instruction files for {tilde(Path.cwd())}: {', '.join(tilde(f) for f in files) or 'none'}")
            print(f"{DIM}A folder's OLLAMA.md, else its AGENTS.md, else its CLAUDE.md, then your notes for it in "
                  f"{tilde(instruction_files.OWN_NOTES)} (e.g. code/Mayax.md for ~/code/Mayax). New chats read the ones "
                  f"above; the model also gets a folder's files the first time it works there.{RESET}")


def _shorten_result(text):
    """A tool result over SHORTEN_OVER characters, cut to its first SHORTEN_KEEP and last SHORTEN_KEEP_TAIL,
    with any "[Instructions in ...]" block kept whole (instruction_files.BLOCK finds it); only the text around
    it is cut. Returns text unchanged when it is short or cutting wouldn't make it shorter."""
    if len(text) <= SHORTEN_OVER:
        return text
    kept = "".join(m.group(0) for m in instruction_files.BLOCK.finditer(text))
    body = instruction_files.BLOCK.sub("", text) if kept else text
    if len(body) <= SHORTEN_KEEP + SHORTEN_KEEP_TAIL:
        return text
    start, end = body[:SHORTEN_KEEP], body[-SHORTEN_KEEP_TAIL:]
    cut = len(body) - len(start) - len(end)
    short = f"{start}\n[... {cut} characters cut to save room; run the tool again if you need them]\n{end}{kept}"
    return short if len(short) < len(text) else text


class GoOn(Exception):
    """after_answer: the task can't go on yet (the model's step came back empty again and again, or compacting
    failed, and it has said why): wait and try again."""


# Seconds after_answer waits before it goes on after a failure (e.g. while Ollama restarts its runner), then the
# last one each time, until something works or Ctrl-C.
RETRY_WAITS = (5, 15, 30, 60, 120, 300)


def after_answer(session, stats=None, ask=None):
    """Take a request to its end. stats: its first answer's; or ask: what gets it (lambda: session.ask(line)).
    If a tool loop stopped only to make room, it goes on by itself once the chat is shortened or compacted, as
    often as it takes to finish the task: the user may be away (it stopped after 6 in a row until 2026-12-10).
    Ctrl-C stops it; a message typed meanwhile reaches the model at its next step, and the model is asked to sum
    up every CHECKPOINT_EVERY tool calls.

    With ask (the chat; a one-shot run stops at a failure), nothing in the middle waits for someone to say
    "continue": the user may be away for hours (2026-12-11: Ollama's runner crashed after a 54-minute step at
    02:00, and the task waited until morning). When a request fails (Ollama's runner crashed or restarted, a
    summary failed, the model's step came back empty again and again), it says why, waits (RETRY_WAITS) and goes
    on from what the chat kept (Chat.go_on: the model is told to continue; else the same request again). Only a
    finished answer, Ctrl-C or a model that isn't installed any more (ModelMissing) end it."""
    failures, keep_going = 0, ask is not None
    while True:
        try:
            if ask:
                stats = ask()
                if stats is None:  # e.g. /retry with nothing to retry
                    return
                if stats.get("stuck"):  # the model's step came back empty EMPTY_RETRIES + 1 times; it said so
                    raise GoOn
                failures = 0
                ask = None  # from here on, a failure tries this again, not the request
            elif stats is None or stats.get("stuck"):  # a one-shot run (no ask) ends here
                return
            made_room, mode = check_context(session, stats)
            if not stats.get("stopped_for_context"):
                return
            if not made_room:  # check_context said why
                if not keep_going:
                    print(f"{DIM}[say \"continue\" to go on once the chat is compacted (/compact)]{RESET}")
                    return
                raise GoOn
            print(f"{DIM}[continuing{'' if mode == 'room' else ' after ' + mode}; Ctrl-C stops]{RESET}")
            text = {"compacted": AUTO_CONTINUE, "shortened": AUTO_CONTINUE_SHORTENED}.get(mode, CONTINUE)
            ask = lambda text=text: session.ask(text, continuing=True)
            session.continuing = True  # if it fails, "continue" goes on (↑ would send the task's first message again)
        except (ModelMissing, UnreadableImage):
            raise
        except Exception as e:  # not KeyboardInterrupt: Ctrl-C stops, here as anywhere
            if not keep_going:
                if isinstance(e, GoOn):  # it said why
                    return
                raise
            if not isinstance(e, GoOn):
                print(f"{RESET}\n{RED}[error: {error_text(e)}]{RESET}")
            failures += 1
            wait = RETRY_WAITS[min(failures, len(RETRY_WAITS)) - 1]
            print(f"{DIM}[going on by itself in {wait} s; Ctrl-C stops]{RESET}")
            time.sleep(wait)
            if isinstance(e, OllamaUnreachable):
                try:
                    start_ollama()  # e.g. the Ollama app quit
                except OllamaError:
                    pass  # it says so again at the next try
            go_on = CONTINUE if isinstance(e, GoOn) and ask is not None else getattr(session, "go_on", None)
            if ask is not None and go_on:  # a request failed after it kept something: go on from there
                ask = lambda text=go_on: session.ask(text, continuing=True)
            # else: ask is the same request again (none of it was kept), or None: compacting again
            session.continuing = True


def check_context(session, stats):
    """After an answer: say how full the context is, and free room before Ollama starts dropping the chat.
    Cutting old tool results and the model's old thinking keeps the chat word for word, so it is tried first;
    compact (a summary) is the fallback. Returns (whether there is room now, how: "shortened", "compacted" or "room",
    when the chat had room: e.g. a tool loop paused early because the model was loaded with a bigger context than
    asked), or (False, None). Ctrl-C while it compacts stops as Ctrl-C does anywhere."""
    usage = context_usage(session.cfg.name, stats) or context_usage(
        session.cfg.name, stats, session.loaded_context or session.cfg.num_ctx)  # Ollama didn't say (e.g. unloaded)
    used, limit = usage
    if limit != session.cfg.num_ctx and limit != session.loaded_context:
        # Ollama doesn't reload a model for another context size, e.g. after `ollama run` loaded it at 32k.
        print(f"{DIM}[{session.cfg.name} was already loaded with a {size_label(limit)} context, which this chat uses; "
              f"it gets {size_label(session.cfg.num_ctx)} once Ollama unloads the model (/context SIZE does that)]{RESET}")
    session.loaded_context = limit
    point = compact_point(session.opts.compact_at, limit)
    by_context = point == AUTO_COMPACT * limit  # else --compact-at comes first
    full = f"context {used / limit:.0%} full" if by_context else f"chat at {used:,} tokens"
    if used >= point:
        # Cutting old tool results and thinking keeps the chat word for word; compact (a summary) is the fallback.
        # It cuts only if that brings the chat under CONTEXT_WARN, so it isn't cut again at the next answer.
        shortened, saved = session.shorten_old_results(needed=used - point * CONTEXT_WARN / AUTO_COMPACT)
        if shortened:
            print(f"{DIM}[{full}: shortened the chat by ~{saved:,} tokens (old tool results and thinking) "
                  f"instead of summarizing; /compact summarizes]{RESET}")
            return True, "shortened"
        if by_context:
            print(f"{DIM}[context {used / limit:.0%} full ({used:,} of {limit:,} tokens): compacting the chat so "
                  f"Ollama doesn't silently drop its start; /resume keeps the full chat]{RESET}")
        else:
            print(f"{DIM}[chat at {used:,} tokens, past --compact-at {point:,}: compacting it so a re-read stays "
                  f"short; /resume keeps the full chat]{RESET}")
        try:
            session.compact()
            return True, "compacted"
        except KeyboardInterrupt:  # a stop: what was queued meanwhile waits at the prompt, unsent
            print(f"{RESET}[compacting interrupted; the chat is unchanged]")
            raise
        except Exception as e:
            print(f"{RESET}{RED}[error: {error_text(e)}]{RESET}")
            return False, None
    elif used >= point * CONTEXT_WARN / AUTO_COMPACT:
        if by_context:
            print(f"{DIM}[context {used / limit:.0%} full: {used:,} of {limit:,} tokens. At {AUTO_COMPACT:.0%} the "
                  f"chat is compacted automatically; /compact does it now]{RESET}")
        else:
            print(f"{DIM}[chat at {used:,} tokens. At {point:,} (--compact-at) it is compacted automatically; "
                  f"/compact does it now]{RESET}")
    return True, "room"


class VoiceKey:
    """What the prompt returns when F5 or Option+V is pressed: the text typed so far (a Document, with its cursor)."""

    def __init__(self, document):
        self.document = document


def prompt_keys(on_think=None, on_thoughts=None):
    """Option+Enter (sent as Esc, Enter) adds a line to the message instead of sending it. F5 (the key with the
    microphone on a Mac keyboard) or Option+V (Esc, v) records the message (/voice): the prompt ends with a VoiceKey,
    and starts again with the words heard. Shift+→ / Shift+← call on_think(1) / on_think(-1) (Chat.step_think),
    Ctrl-O on_thoughts() (Chat.show_thoughts)."""
    keys = KeyBindings()

    if on_thoughts:
        @keys.add("c-o")
        def _(event):
            run_in_terminal(on_thoughts)

    if on_think:
        @keys.add("s-right")
        def _(event):
            run_in_terminal(lambda: on_think(1))

        @keys.add("s-left")
        def _(event):
            run_in_terminal(lambda: on_think(-1))

    @keys.add("escape", "enter")
    def _(event):
        event.current_buffer.insert_text("\n")

    @keys.add("f5")
    @keys.add("escape", "v")
    def _(event):
        event.app.exit(result=VoiceKey(event.current_buffer.document))

    return keys


def chat(hub, opts, capabilities, resume=None):
    session = Chat(hub, opts, capabilities)
    piped = piped_input()
    one_shot = bool(opts.prompt or piped.strip())
    if not one_shot:
        private = ", private (nothing saved)" if session.private else ""
        at = compact_point(opts.compact_at, session.cfg.num_ctx)
        compacts = f", compacted at {at / 1024:.0f}k" if at < AUTO_COMPACT * session.cfg.num_ctx else ""
        print(f"{session.cfg.name} ({session.cfg.num_ctx // 1024}k context{compacts}) with {len(session.cfg.tools)} MCP tools, "
              f"thinking {session.think_label()}{private}. /help lists commands, /bye or Ctrl-D exits.")
    if resume:
        session.load(*resume)
    else:
        session.warm_up()
    # Closing the vterm buffer (SIGHUP) or `kill` ends ollama-web as Ctrl-D does, so these stop too: reading aloud
    # (say) and Claude Code run in sessions of their own, which the hangup doesn't reach. (Claude Code in the middle
    # of a task is stopped by ClaudeConversation.ask; between tasks it ends once its input does.)
    atexit.register(lambda: (session.speaker.stop(), session.end_claude()))
    if one_shot:  # ask() compacts a nearly full chat first (e.g. after many `--resume "..."` runs)
        started, awake = time.monotonic(), keep_awake()
        try:
            after_answer(session, session.ask(" ".join(opts.prompt), piped))
        finally:
            let_sleep(awake)
        if sys.stdout.isatty():
            session.resume_hint()
        if opts.notify_after and sys.stdout.isatty() and time.monotonic() - started >= opts.notify_after:
            notify(time.monotonic() - started)
        return

    read = input  # e.g. /dev/null as input: exits at once
    if sys.stdin.isatty():
        private_dir(DATA_DIR)
        session.history = PrivateFileHistory(HISTORY_FILE)
        session.history.private = session.private
        # Line editing, ↑ for earlier messages, and bracketed paste: a pasted log stays one message.
        read = PromptSession(history=session.history, key_bindings=prompt_keys(session.step_think, session.show_thoughts),
                             prompt_continuation="... ").prompt

    ruled = True  # nothing to set apart before the first prompt
    draft = None  # the next prompt's text: typed before a recording that heard nothing, or while the model worked
    waiting = []  # messages queued while the model worked that it didn't read yet: sent next, in order
    while True:
        if not ruled:  # a line under each answer, so the next >>> is easy to find in a long scrollback
            print(f"{DIM}{'─' * max(10, shutil.get_terminal_size().columns - 1)}{RESET}")  # -1: no wrap
            ruled = True
        prompt = CLAUDE_PROMPT if session.claude_mode else ">>> "
        if waiting:
            line = waiting.pop(0)
            print(f"{prompt}{line}")
        else:
            try:
                line = read(prompt, default=draft) if draft else read(prompt)
            except KeyboardInterrupt:  # like `ollama run`: Ctrl-C drops what was typed or pasted, not the chat
                if session.speaker.stop():
                    print(f"{DIM}[stopped reading aloud]{RESET}")
                else:
                    print(f"{DIM}Use Ctrl-D or /bye to exit.{RESET}")
                draft = None
                continue
            except EOFError:
                print()
                break
            draft = None
        voiced = False
        if not isinstance(line, VoiceKey) and line.split(maxsplit=1)[:1] == ["/voice"]:
            line = VoiceKey(Document(line.strip().removeprefix("/voice").strip()))  # typed after it comes first
        if isinstance(line, VoiceKey):  # F5 or Option+V, or /voice: what was said is sent at once
            try:
                message = session.listen(line.document)
            except Exception as e:  # e.g. the recording or the speech model timed out: the chat goes on
                print(f"{RED}[voice: {error_text(e)}]{RESET}")
                draft = line.document
                continue
            if not session.heard:
                draft = message  # nothing heard: what was typed comes back
                continue
            line, voiced = message.text, True
            print(f"{prompt}{line}")
            if session.history:
                session.history.append_string(line)  # for ↑, to fix and send again
        line = line.strip()
        if not line:
            continue
        session.speaker.stop()  # the last answer's, if it's still being read
        cmd, arg = (line.split(maxsplit=1) + [""])[:2]
        ruled = False
        if cmd in EXIT_COMMANDS:
            break
        is_command = cmd in COMMANDS  # anything else, e.g. a dragged-in /Users/... image path, is a message
        started = time.monotonic()
        kept = " The tools that already ran are kept; say \"continue\" to let the model finish."
        mode = session.speaker.mode
        turn = not is_command or cmd in ("/retry", "/claude")  # the model works: the user can type the next ones
        if turn and (mode == "on" or mode == "voice" and voiced):
            session.speaker.begin()  # read aloud as it's written
        if turn:
            TYPING.start(session.history, draft.text if isinstance(draft, Document) else draft or "")
            draft = None
        stopped, session.continuing = True, False
        awake = keep_awake() if turn else None  # until the task is done, also past each compaction (after_answer)
        try:
            # The model's turns go on to the end without anyone there, past failures too (after_answer's ask).
            if cmd == "/retry":
                after_answer(session, ask=lambda: session.retry(arg.strip()))
            elif cmd == "/claude":
                after_answer(session, session.claude(arg.strip()))
            elif is_command:
                session.command(cmd, arg.strip())
                continue
            elif session.claude_mode:
                after_answer(session, session.ask_claude(line))
            else:
                after_answer(session, ask=lambda: session.ask(line))
            session.speaker.end()
            stopped = False
        except KeyboardInterrupt:
            session.speaker.stop()
            print(RESET + "\n[interrupted]" + (kept if session.partial else ""))
        except Exception as e:  # e.g. Ollama restarted or ran out of memory: say so and keep the conversation
            session.speaker.end()
            again = (kept if session.partial else ' Say "continue" to go on.' if session.continuing else
                     "" if not turn else " Press ↑ to send it again.")
            print(f"{RESET}\n{RED}[error: {error_text(e)}]{RESET}{again}")
        finally:
            let_sleep(awake)
            queued, typed = TYPING.stop()
        if stopped:  # what was queued isn't sent after a stop: it waits at the prompt, to send or change
            draft = "\n".join(waiting + queued + ([typed] if typed else [])) or None
            waiting = []
            continue
        waiting += queued
        draft = typed or None
        if opts.notify_after and time.monotonic() - started >= opts.notify_after:
            notify(time.monotonic() - started)
    session.speaker.stop()
    session.resume_hint()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", help=f"Ollama model for this session (default: what /model chose last, else "
                                    f"{DEFAULT_MODEL}, the MLX build for Apple silicon; elsewhere use "
                                    "muse-glimmer-1.5:30b). "
                                    "With --resume, the chat's model")
    ap.add_argument("--resume", nargs="?", const=True, metavar="ID",
                    help="Continue the saved chat with this ID (or the first 8 characters of it), or without one your "
                         "most recent chat. /resume in the chat lists them")
    ap.add_argument("--think", choices=list(THINK_LEVELS),
                    help="Thinking for this session: xhigh (the default, or what /think chose last: every step "
                         "thinks a lot), max (the most, slowest, if the model has it), high, medium, low (the model's "
                         "own levels; on is its default one, xhigh for Glimmer 1.5), off (fastest), or auto (for the "
                         "first step of questions that look hard, before the first file change and at the checks in "
                         "long tool chains)")
    ap.add_argument("--keepalive", default="30m", help="How long the model stays loaded after a request (default 30m, -1 = forever)")
    ap.add_argument("--config", default=str(HERE / "mcp.json"), help="MCP server config (default: mcp.json next to this script)")
    ap.add_argument("--yes", action="store_true",
                    help="Don't ask before file changes and commands (destructive-looking ones, and all of them "
                         "once the chat has web content, still ask)")
    ap.add_argument("--dangerously-skip-permissions", action="store_true",
                    help="Never ask: every file change and command runs, including rm, sudo and git push, also "
                         "after the model read web pages")
    ap.add_argument("--context", type=int,
                    help=f"Context size in tokens for this session (default: what /context chose last, else "
                         f"{DEFAULT_CONTEXT}); longer chats re-read more slowly")
    ap.add_argument("--compact-at", type=int, default=DEFAULT_COMPACT_AT, metavar="TOKENS",
                    help=f"Shorten or compact the chat once it passes this many tokens (default {DEFAULT_COMPACT_AT}, "
                         "the context's size: so when the context is 85%% full; 0 = only then, whatever the context). "
                         "Lower keeps a re-read short after Ollama drops its copy of the chat (Glimmer 1.5: ~16 "
                         "minutes at 97k), but compacts long tasks often")
    ap.add_argument("--plain", action="store_true", help="Print answers as written, without Markdown formatting")
    ap.add_argument("--private", action="store_true", help="Don't save this chat or what you type (/private toggles it)")
    ap.add_argument("--notify-after", type=float, default=45, metavar="SECONDS",
                    help="macOS notification when an answer takes at least this long (default 45; 0 = never)")
    ap.add_argument("--verbose", action="store_true", help="Show timings for each model turn")
    ap.add_argument("prompt", nargs="*", help="One-shot prompt; omit for interactive chat. Piped input is added to it")
    opts = ap.parse_args()
    if opts.think is None:  # what /think chose last, else the default
        saved = load_settings().get("think")
        opts.think = saved if saved in THINK_LEVELS else DEFAULT_THINK
    # Ollama treats a bare number as seconds but rejects numeric strings like "-1".
    if re.fullmatch(r"-?\d+", opts.keepalive):
        opts.keepalive = int(opts.keepalive)
    resume = None
    if opts.resume:
        chat_id = opts.resume if isinstance(opts.resume, str) else None
        if chat_id and not CHAT_ID.fullmatch(chat_id.lower()):
            opts.prompt.insert(0, chat_id)  # `--resume "question"`: a question for the most recent chat
            chat_id = None
        if chat_id:
            try:
                resume = find_chat(chat_id)
            except OllamaError as e:
                sys.exit(f"error: {e}")
            if not resume:
                sys.exit(f"error: no saved chat has the ID {chat_id} (/resume in the chat lists them)")
        else:
            latest = saved_chats(limit=1)
            resume = latest[0] if latest else None
            if not resume:
                print("No saved chats yet; starting a new one.")
    kept = load_settings().get("model")  # what /model chose last
    kept = kept if isinstance(kept, str) and kept.strip() else None
    chosen = opts.model or (resume and resume[1].get("model"))
    opts.model = chosen or kept or DEFAULT_MODEL
    if opts.context is None:  # what /context chose last, else the default
        kept_size = load_settings().get("context")
        opts.context = kept_size if isinstance(kept_size, int) and kept_size >= 2048 else DEFAULT_CONTEXT

    if opts.context < 2048:
        ap.error("--context must be at least 2048")
    if opts.compact_at < 0:
        ap.error("--compact-at must be 0 or more")

    try:
        start_ollama()
        capabilities = check_model(opts.model)
    except OllamaError as e:
        if isinstance(e, ModelMissing) and not chosen and kept:
            e = f"{e}. {kept} is the model /model chose last: --model NAME starts with another, and /model NAME keeps it"
        sys.exit(f"error: {e}")
    if opts.dangerously_skip_permissions:
        print(f"{RED}[--dangerously-skip-permissions: every file change and command runs without asking, "
              f"including rm, sudo and git push, also after the model read web pages]{RESET}", file=sys.stderr)
    try:
        private_dir(DATA_DIR / "pictures")  # before the code server starts: it reads pictures there (mcp.json)
    except OSError:
        pass  # saving a picture reports it
    os.environ["OLLAMA_WEB_SESSION"] = SESSION  # for the code server, which /undo's copies come from
    hub = McpHub(Path(opts.config).expanduser().resolve(), auto_approve=opts.yes,
                 skip_permissions=opts.dangerously_skip_permissions)
    def end(signum, _frame):  # as Ctrl-D: the finally blocks set the terminal back and stop the servers
        raise SystemExit(128 + signum)

    for sig in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, end)
    try:
        chat(hub, opts, capabilities, resume)
    except OllamaError as e:  # one-shot mode; the interactive chat reports errors and goes on
        print(RESET)
        sys.exit(f"error: {e}")
    except KeyboardInterrupt:  # one-shot mode (the chat itself handles Ctrl-C); what ran is saved
        print(f"{RESET}\n[interrupted]")
        sys.exit(130)
    finally:
        TYPING.stop()  # the terminal echoes again, whatever ended the chat (e.g. a second Ctrl-C as it stopped)
        hub.close()
        pictures.remove_private(DATA_DIR / "pictures")  # a private chat's pictures go with it


if __name__ == "__main__":
    main()
